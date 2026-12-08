//! Audio-only transcription of completed audition WAVs. Every rendering has the
//! same expected probe, so sorting by edit count also sorts by unit error rate.
use std::time::Duration;

use ftts_core::transcript::{
    TranscriptComparison, VERIFIER_SCHEMA_VERSION, VerifierRequest, VerifierResponse,
};
use ftts_core::{SynthesisLanguage, SynthesisRequest};
use serde_json::{Value, json};

use super::{AuditionArgs, RATE, require_report_schema};
use crate::{CancelState, FttsError, enrollment_budget::EnrollmentBudget, transcript_verifier};

pub(super) fn add_comparison(
    report: &mut Value,
    args: &AuditionArgs,
    probe: &SynthesisRequest,
    cancellation: &CancelState,
    stage_budget: Duration,
) -> Result<(), FttsError> {
    let helper = args.transcript_verifier.as_deref().ok_or_else(|| {
        FttsError::Usage("--score-transcript requires --transcript-verifier".into())
    })?;
    let candidates = report["candidates"].as_array().expect("candidate list");
    let mut scores = Vec::with_capacity(candidates.len() + 1);
    for entry in candidates.iter().chain(report.get("mean_comparison")) {
        let budget = EnrollmentBudget::new(stage_budget, cancellation);
        budget.checkpoint()?;
        let wav = &entry["audition"];
        let filename = wav["file"].as_str().expect("published audition filename");
        let path = args
            .output_dir
            .join(filename)
            .canonicalize()
            .map_err(|error| {
                FttsError::Input(format!("cannot resolve rendered probe {filename}: {error}"))
            })?;
        let verify_wav = || {
            if !path.is_file() {
                return Err(FttsError::Input(format!(
                    "rendered probe {filename} must remain a regular file"
                )));
            }
            let digest = ftts_artifacts::sha256::hex_digest_file_with_checkpoint(
                &path,
                || budget.checkpoint(),
                |error| FttsError::Input(format!("cannot hash rendered probe {filename}: {error}")),
            )?;
            if Some(digest.as_str()) != wav["sha256"].as_str() {
                return Err(FttsError::Input(format!(
                    "rendered probe {filename} has changed since synthesis"
                )));
            }
            Ok(())
        };
        verify_wav()?;
        let request = VerifierRequest {
            schema_version: VERIFIER_SCHEMA_VERSION,
            audio_path: path
                .to_str()
                .ok_or_else(|| {
                    FttsError::Input("recognizer JSON requires a UTF-8 probe path".into())
                })?
                .to_owned(),
            sample_rate_hz: RATE,
            sample_count: wav["sample_count"]
                .as_u64()
                .expect("published sample count"),
            // Supplying the expected words here would leak the answer to the scorer.
            transcript: String::new(),
            language: (probe.language != SynthesisLanguage::Auto)
                .then(|| probe.language.as_str().to_owned()),
        };
        let timeout = Duration::from_millis(args.verifier_timeout_ms.unwrap_or(30_000));
        let response =
            transcript_verifier::verify(helper, &request, timeout.min(budget.remaining()), &|| {
                budget.stop_requested()
            });
        budget.checkpoint()?;
        let response = response.map_err(|message| {
            FttsError::Input(format!(
                "cannot transcribe rendered probe {filename}: {message}"
            ))
        })?;
        verify_wav()?;
        let (edits, mut score) = score_response(&probe.text, &response)?;
        score["file"] = json!(filename);
        score["sha256"] = wav["sha256"].clone();
        budget.checkpoint()?;
        scores.push((edits, score));
    }
    scores.sort_by_key(|(edits, _)| *edits);
    require_report_schema(report, 11);
    report["ranking"] = if report.get("identity_comparison").is_some() {
        json!("source_signal_rendered_speaker_cosine_and_transcript_error")
    } else {
        json!("source_signal_and_rendered_transcript_error")
    };
    report["transcript_comparison"] = json!({
        "metric": "recognition_unit_error_rate",
        "units": "normalized_words_and_individual_cjk_characters",
        "interpretation": "Lower rates mean the recognition matches more of the intended probe. The recognizer can make errors.",
        "ranked_probes": scores.into_iter().map(|(_, value)| value).collect::<Vec<_>>(),
    });
    Ok(())
}

fn score_response(
    expected: &str,
    response: &VerifierResponse,
) -> Result<(usize, Value), FttsError> {
    if !(0.0..=1.0).contains(&response.confidence)
        || response
            .alignment_confidence
            .is_some_and(|value| !(0.0..=1.0).contains(&value))
    {
        return Err(FttsError::Input(
            "invalid recognizer confidence for a rendered probe".into(),
        ));
    }
    let comparison = TranscriptComparison::between(expected, &response.recognized_transcript)
        .ok_or_else(|| FttsError::Input(
            "probe comparison requires spoken reference text and at most 2048 units per transcript".into()
        ))?;
    Ok((
        comparison.edit_distance,
        json!({
            "expected_units": comparison.transcript_units,
            "recognized_units": comparison.recognized_units,
            "substitutions": comparison.substitutions,
            // Core describes edits from enrollment's perspective. An extra unit in
            // the recognition is an insertion relative to the expected probe.
            "insertions": comparison.omitted_units,
            "deletions": comparison.added_units,
            "unit_error_rate": comparison.edit_distance as f64 / comparison.transcript_units as f64,
            "recognizer_confidence": response.confidence,
            "alignment_confidence": response.alignment_confidence,
        }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn recognized(text: &str) -> VerifierResponse {
        VerifierResponse {
            schema_version: VERIFIER_SCHEMA_VERSION,
            recognized_transcript: text.into(),
            confidence: 0.5,
            alignment_confidence: None,
        }
    }

    #[test]
    fn omissions_insertions_and_substitutions_use_expected_probe_units() {
        let (_, extra) = score_response("It works!", &recognized("IT works a lot now")).unwrap();
        assert_eq!(extra["insertions"], 3);
        assert_eq!(extra["deletions"], 0);
        assert_eq!(extra["unit_error_rate"], 1.5);
        let (_, silent) = score_response("你好。", &recognized("")).unwrap();
        assert_eq!(silent["expected_units"], 2);
        assert_eq!(silent["deletions"], 2);
        assert_eq!(silent["unit_error_rate"], 1.0);
        let (_, changed) = score_response("read this now", &recognized("read that now")).unwrap();
        assert_eq!(changed["substitutions"], 1);
        assert_eq!(changed["recognizer_confidence"], 0.5);
    }

    #[test]
    fn invalid_evidence_never_becomes_an_edit_score() {
        let mut response = recognized("two");
        assert!(score_response("?!", &response).is_err());
        assert!(score_response("go", &recognized(&"go ".repeat(2049))).is_err());
        response.alignment_confidence = Some(1.1);
        assert!(score_response("two", &response).is_err());
    }
}

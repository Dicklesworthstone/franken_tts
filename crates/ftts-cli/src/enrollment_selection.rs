//! Bounded recognition-backed selection for automatic single-voice enrollment.
//!
//! Selection never loads an encoder. A successful response may refuse an excerpt's
//! content; a failed helper invocation cannot justify trying different audio.

use ftts_artifacts::voice::ReferenceSegment;
use ftts_core::transcript::{
    TranscriptIssueCode, TranscriptReport, VerifierResponse, assess_transcription,
};

use crate::{
    EnrollArgs, FttsError, diagnostics, enrollment_budget::EnrollmentBudget,
    reference_source::ReferenceSource,
};

#[derive(Debug)]
pub(super) struct RejectedCandidate {
    pub rank: usize,
    /// Core screening explanations never contain the recognized words.
    pub reason: String,
}

#[derive(Debug)]
pub(super) struct TranscribedSelection {
    /// Index in the original signal-ranked list. All-refused AUTO keeps index zero.
    pub index: usize,
    /// Only an accepted transcript can cross this boundary.
    pub transcript: Option<String>,
    pub assessment: TranscriptReport,
    pub rejected: Vec<RejectedCandidate>,
}

pub(super) fn select(
    args: &EnrollArgs,
    pcm: &[f32],
    candidates: &[ReferenceSegment],
    source: &ReferenceSource<'_>,
    budget: &EnrollmentBudget<'_>,
) -> Result<TranscribedSelection, FttsError> {
    select_with(
        pcm,
        candidates,
        &|| budget.checkpoint(),
        &|| source.verify_unchanged(),
        &mut |clip| {
            crate::request_enrollment_recognition(args, "", clip.len(), Some(clip), &|| {
                budget.stop_requested()
            })
        },
    )
}

fn select_with(
    pcm: &[f32],
    candidates: &[ReferenceSegment],
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
    verify_source: &dyn Fn() -> Result<(), FttsError>,
    recognize: &mut impl FnMut(&[f32]) -> Result<VerifierResponse, String>,
) -> Result<TranscribedSelection, FttsError> {
    let mut first_assessment = None;
    let mut rejected = Vec::new();
    for (index, candidate) in candidates
        .iter()
        .take(ReferenceSegment::MAX_CANDIDATES)
        .enumerate()
    {
        checkpoint()?;
        let start = usize::try_from(candidate.start_sample).map_err(|_| {
            FttsError::Input("reference start is too large for this platform".into())
        })?;
        let end = usize::try_from(candidate.end_sample)
            .map_err(|_| FttsError::Input("reference end is too large for this platform".into()))?;
        let clip = pcm
            .get(start..end)
            .filter(|clip| !clip.is_empty())
            .ok_or_else(|| {
                FttsError::Input(
                    "selected reference interval is outside the decoded recording".into(),
                )
            })?;
        let speech_samples: usize = diagnostics::voice_activity_regions(clip)
            .into_iter()
            .map(|(start, end)| end - start)
            .sum();
        checkpoint()?;
        let response = recognize(clip);
        // Cancellation or the single enrollment clock wins over a late helper
        // error or response. In particular, neither can turn into AUTO fallback.
        checkpoint()?;
        // A helper may alter the original file even though it was given only a
        // staged excerpt. Stream-hash it before any retry or acceptance. There
        // are at most three extra passes, all charged to the same source clock.
        let integrity = verify_source();
        checkpoint()?;
        integrity?;
        let response = response.map_err(|message| {
            FttsError::EnrollmentQualityRefusal(format!(
                "reference excerpt rank {} recognition failed: {message}; automatic selection stopped without retrying or downgrading",
                index + 1,
            ))
        })?;
        let assessment = assess_transcription(&response, speech_samples as f64 / 24_000.0);
        checkpoint()?;
        let reason = assessment
            .issues
            .iter()
            .map(|issue| issue.message.as_str())
            .collect::<Vec<_>>()
            .join("; ");
        if assessment.issues.iter().any(|issue| {
            matches!(
                issue.code,
                TranscriptIssueCode::UnsupportedVerifierVersion
                    | TranscriptIssueCode::InvalidConfidence
                    | TranscriptIssueCode::VerifierFailure
            )
        }) {
            return Err(FttsError::EnrollmentQualityRefusal(format!(
                "reference excerpt rank {} recognizer returned invalid metadata: {reason}; automatic selection stopped",
                index + 1,
            )));
        }
        if assessment.is_recognition_backed() {
            return Ok(TranscribedSelection {
                index,
                transcript: Some(response.recognized_transcript),
                assessment,
                rejected,
            });
        }
        if first_assessment.is_none() {
            first_assessment = Some(assessment);
        }
        rejected.push(RejectedCandidate {
            rank: index + 1,
            reason,
        });
    }
    checkpoint()?;
    let assessment = first_assessment.ok_or_else(|| {
        FttsError::Input(
            "automatic transcription selection needs a ranked reference excerpt".into(),
        )
    })?;
    // The caller's existing mode policy refuses QUALITY or loudly selects QUICK.
    // Preserve the original top signal candidate and discard every rejected text.
    Ok(TranscribedSelection {
        index: 0,
        transcript: None,
        assessment,
        rejected,
    })
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::{CancelState, EnrollMode, ResolvedEnrollMode, resolve_enroll_mode};
    use ftts_core::transcript::VERIFIER_SCHEMA_VERSION;

    fn source() -> (Vec<f32>, Vec<ReferenceSegment>) {
        let rate = 24_000;
        let pcm = (0..18 * rate)
            .map(|sample| {
                if sample % rate < rate * 2 / 3 {
                    (sample as f32 * (0.04 + (sample / (6 * rate)) as f32 * 0.003)).sin() * 0.3
                } else {
                    0.0
                }
            })
            .collect();
        let candidates = (0..3)
            .map(|index| ReferenceSegment {
                start_sample: index * 6 * rate as u64,
                end_sample: (index + 1) * 6 * rate as u64,
                score_bps: 9_000 - index as u16 * 100,
            })
            .collect();
        (pcm, candidates)
    }

    fn response(text: &str, confidence: f64) -> VerifierResponse {
        VerifierResponse {
            schema_version: VERIFIER_SCHEMA_VERSION,
            recognized_transcript: text.to_owned(),
            confidence,
            alignment_confidence: Some(0.98),
        }
    }

    #[test]
    fn accepted_words_and_pcm_belong_to_the_first_recognition_backed_excerpt() {
        let (pcm, candidates) = source();
        let accepted = "  Keep exactly these accepted words.\n";
        let mut calls = 0;
        let selection = select_with(&pcm, &candidates, &|| Ok(()), &|| Ok(()), &mut |clip| {
            let candidate = candidates[calls];
            assert_eq!(
                clip,
                &pcm[candidate.start_sample as usize..candidate.end_sample as usize]
            );
            calls += 1;
            Ok(if calls == 1 {
                response("Rejected words must not become the prompt.", 0.1)
            } else {
                response(accepted, 0.99)
            })
        })
        .unwrap();
        assert_eq!(calls, 2);
        assert_eq!(selection.index, 1);
        assert_eq!(selection.transcript.as_deref(), Some(accepted));
        assert!(selection.assessment.is_recognition_backed());
        assert_eq!(selection.rejected.len(), 1);
        assert_eq!(selection.rejected[0].rank, 1);
        assert!(!selection.rejected[0].reason.contains("Rejected words"));
        assert_eq!(
            resolve_enroll_mode(EnrollMode::Auto, Some(&selection.assessment)).unwrap(),
            ResolvedEnrollMode::Quality,
        );
    }

    #[test]
    fn all_content_refusals_keep_original_top_candidate_without_any_rejected_text() {
        let (pcm, mut candidates) = source();
        // Selection is bounded even if a future caller supplies a larger list.
        candidates.push(candidates[0]);
        let mut calls = 0;
        let selection = select_with(&pcm, &candidates, &|| Ok(()), &|| Ok(()), &mut |_| {
            calls += 1;
            Ok(response(
                "Different rejected words for this candidate.",
                0.2,
            ))
        })
        .unwrap();
        assert_eq!(calls, ReferenceSegment::MAX_CANDIDATES);
        assert_eq!(selection.index, 0);
        assert!(selection.transcript.is_none());
        assert!(!selection.assessment.is_recognition_backed());
        assert_eq!(selection.rejected.len(), 3);
        assert!(matches!(
            resolve_enroll_mode(EnrollMode::Auto, Some(&selection.assessment)).unwrap(),
            ResolvedEnrollMode::Quick { .. },
        ));
        assert!(matches!(
            resolve_enroll_mode(EnrollMode::Quality, Some(&selection.assessment)),
            Err(FttsError::EnrollmentQualityRefusal(_)),
        ));
    }

    #[test]
    fn transport_failure_and_invalid_metadata_stop_without_retry_or_auto_fallback() {
        let (pcm, candidates) = source();
        for failure in ["transport", "confidence", "alignment", "version"] {
            let mut calls = 0;
            let error = select_with(&pcm, &candidates, &|| Ok(()), &|| Ok(()), &mut |_| {
                calls += 1;
                if failure == "transport" {
                    return Err("selected reference changed during transcription".into());
                }
                let mut reply = response("Please read these words clearly.", 0.99);
                match failure {
                    "confidence" => reply.confidence = 1.01,
                    "alignment" => reply.alignment_confidence = Some(f64::NAN),
                    "version" => reply.schema_version += 1,
                    _ => unreachable!(),
                }
                Ok(reply)
            })
            .unwrap_err();
            assert_eq!(calls, 1, "{failure}");
            assert_eq!(
                error.exit_code(),
                crate::FttsExitCode::EnrollmentQualityRefusal
            );
        }
    }

    #[test]
    fn one_deadline_spans_attempts_and_cancellation_wins_over_late_helper_results() {
        let (pcm, candidates) = source();
        for cancelled in [false, true] {
            for helper_failed in [false, true] {
                let cancellation = CancelState::new();
                let started = Instant::now();
                let now = Cell::new(started);
                let budget =
                    EnrollmentBudget::started_at(Duration::from_secs(1), &cancellation, started);
                let mut calls = 0;
                let error = select_with(
                    &pcm,
                    &candidates,
                    &|| budget.checkpoint_at(now.get()),
                    &|| Ok(()),
                    &mut |_| {
                        calls += 1;
                        now.set(started + Duration::from_secs(1));
                        if cancelled {
                            cancellation.token.cancel();
                        }
                        if helper_failed {
                            Err("helper failed just as its budget expired".into())
                        } else {
                            Ok(response("Please read these words clearly.", 0.2))
                        }
                    },
                )
                .unwrap_err();
                assert_eq!(calls, 1);
                assert_eq!(
                    error.exit_code(),
                    if cancelled {
                        crate::FttsExitCode::Cancelled
                    } else {
                        crate::FttsExitCode::BudgetTimeout
                    },
                );
                assert_eq!(cancellation.was_tripped(), cancelled);
            }
        }
    }
}

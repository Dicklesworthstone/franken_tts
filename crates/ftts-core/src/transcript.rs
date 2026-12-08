//! Reference-transcript checks for the voice compiler.
//!
//! Local text and duration checks find structural mistakes; they cannot establish which words
//! a recording contains. [`TranscriptEvidence`] preserves that distinction. An external speech
//! recognizer can supply a [`VerifierResponse`] through the versioned JSON contract, after which
//! this module compares its recognized words with the supplied transcript. No recognizer,
//! subprocess, network access, or model work lives here.
//!
//! The named thresholds below are conservative input-screening policy, not measured quality
//! bounds or a calibrated probability that an enrollment will sound good. In particular, a
//! recognizer's confidence belongs to that recognizer; it is never a speaker-identity score.
//! Input caps bound normalization and the quadratic edit comparison before allocating its two
//! rows. Normalization affects comparison only: callers retain the original transcript for ICL.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

/// Version of the external verifier's request and response JSON objects.
pub const VERIFIER_SCHEMA_VERSION: u32 = 1;
/// Maximum UTF-8 bytes in either the supplied or recognized transcript.
pub const MAX_TRANSCRIPT_BYTES: usize = 64 * 1024;
/// Maximum comparison units on either side: at most 4,194,304 edit-comparison cells.
pub const MAX_TRANSCRIPT_UNITS: usize = 2_048;
/// Broad local floor, in words or CJK characters per second of detected speech.
pub const MIN_UNITS_PER_SECOND: f64 = 0.25;
/// Broad local ceiling, including character-based comparison of unspaced CJK text.
pub const MAX_UNITS_PER_SECOND: f64 = 20.0;
/// Require the optional recognizer to claim at least this confidence in its transcript.
pub const MIN_RECOGNITION_CONFIDENCE: f64 = 0.8;
/// Reject poor alignment evidence when a verifier provides it.
pub const MIN_ALIGNMENT_CONFIDENCE: f64 = 0.8;
/// Maximum normalized edit distance. This is not a measured perceptual-equivalence threshold.
pub const MAX_NORMALIZED_EDIT_DISTANCE: f64 = 0.1;
/// Even in long recordings, a contiguous omitted or added passage this long is not acceptable.
pub const MAX_ALLOWED_GAP_UNITS: usize = 2;
/// Only long duplicated passages trigger the local copy/paste check; short emphasis is valid.
pub const MIN_REPEATED_PASSAGE_UNITS: usize = 8;

/// One request on the verifier's stdin. The process adapter owns transport and time limits.
///
/// `audio_path` is a canonical local source path, not a URL. The sample rate/count describe the
/// decoded mono audio used by enrollment, not necessarily the source container's encoding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifierRequest {
    pub schema_version: u32,
    pub audio_path: String,
    pub sample_rate_hz: u32,
    pub sample_count: u64,
    /// Supplied words to verify. An empty string explicitly requests transcription
    /// from the audio, with the response supplying the words used for enrollment.
    pub transcript: String,
    #[serde(default)]
    pub language: Option<String>,
}

/// One JSON response on the verifier's stdout.
///
/// Both confidence values are finite numbers in `[0, 1]`. `confidence` is required; alignment
/// confidence is optional because a transcriber may not implement forced alignment. Omitting
/// alignment never invents alignment evidence. Unknown fields and wrong JSON types are rejected.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifierResponse {
    pub schema_version: u32,
    pub recognized_transcript: String,
    pub confidence: f64,
    #[serde(default)]
    pub alignment_confidence: Option<f64>,
}

/// What was available when the assessment ran, independent of whether it passed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptEvidence {
    /// Text plausibility only; no claim that the transcript matches the recording.
    LocalChecks,
    /// A recognizer response was considered. Inspect `accepted` before trusting it.
    ExternalRecognition,
    /// The recognizer supplied the enrollment text. No independent text comparison
    /// was performed; confidence and local input screening still apply.
    ExternalTranscription,
}

/// Stable reasons a transcript cannot currently support trustworthy ICL conditioning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptIssueCode {
    MissingTranscript,
    TranscriptTooLong,
    InvalidSpeechDuration,
    ImplausibleDuration,
    RepeatedPassage,
    /// The caller could not obtain a bounded, well-formed response from its selected verifier.
    VerifierFailure,
    UnsupportedVerifierVersion,
    EmptyRecognition,
    RecognitionTooLong,
    InvalidConfidence,
    LowConfidence,
    LowAlignmentConfidence,
    RecognitionMismatch,
    OmittedPassage,
    AddedPassage,
}

/// A machine-readable reason plus an actionable explanation; never embeds transcript text.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptIssue {
    pub code: TranscriptIssueCode,
    pub message: String,
}

/// Minimal-edit alignment of supplied transcript against the recognizer's transcript.
///
/// An omitted unit appears in recognition but not in the supplied transcript. An added unit
/// appears in the supplied transcript but not in recognition. These are deterministic alignment
/// diagnostics, not ground truth: a recognizer can itself be wrong.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TranscriptComparison {
    pub transcript_units: usize,
    pub recognized_units: usize,
    pub substitutions: usize,
    pub omitted_units: usize,
    pub added_units: usize,
    pub longest_omission: usize,
    pub longest_addition: usize,
    pub edit_distance: usize,
    /// Edit distance divided by the longer transcript's unit count, always in `[0, 1]`.
    pub normalized_edit_distance: f64,
}

/// The caller's mode policy decides what to do with local-only or rejected assessments.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TranscriptReport {
    /// All checks for the available evidence passed. Local acceptance is NOT audio verification.
    pub accepted: bool,
    pub evidence: TranscriptEvidence,
    pub issues: Vec<TranscriptIssue>,
    pub unit_count: usize,
    pub speech_duration_s: f64,
    pub comparison: Option<TranscriptComparison>,
}

impl TranscriptReport {
    /// Whether recognized speech supports the transcript under this module's explicit policy.
    /// This does not claim the recognizer is infallible or the resulting voice sounds better.
    #[must_use]
    pub fn is_recognition_verified(&self) -> bool {
        self.accepted && self.evidence == TranscriptEvidence::ExternalRecognition
    }

    /// Accepted text either checked against recognition or supplied by a recognizer.
    #[must_use]
    pub fn is_recognition_backed(&self) -> bool {
        self.accepted
            && matches!(
                self.evidence,
                TranscriptEvidence::ExternalRecognition | TranscriptEvidence::ExternalTranscription
            )
    }

    fn issue(&mut self, code: TranscriptIssueCode, message: impl Into<String>) {
        self.issues.push(TranscriptIssue {
            code,
            message: message.into(),
        });
    }
}

impl TranscriptComparison {
    /// Align expected and recognized speech using the same bounded Unicode units as
    /// enrollment. An empty recognition counts as missing every expected unit.
    /// Returns `None` for an empty reference or if either input exceeds the limits.
    #[must_use]
    pub fn between(expected: &str, recognized: &str) -> Option<Self> {
        let expected = comparison_units(expected)?;
        if expected.is_empty() {
            return None;
        }
        Some(compare_units(&expected, &comparison_units(recognized)?))
    }
}

/// Assess reference text before expensive speaker/codec inference.
///
/// `speech_duration_s` should be the duration of detected speech, excluding long silent margins.
/// With no verifier response, an accepted result means only that no structural defect was found.
/// Comparison folds Unicode compatibility forms, case, and punctuation while retaining lexical
/// content and individual CJK characters. The original text is never rewritten for synthesis.
#[must_use]
pub fn assess_transcript(
    text: &str,
    speech_duration_s: f64,
    response: Option<&VerifierResponse>,
) -> TranscriptReport {
    let mut report = TranscriptReport {
        accepted: false,
        evidence: if response.is_some() {
            TranscriptEvidence::ExternalRecognition
        } else {
            TranscriptEvidence::LocalChecks
        },
        issues: Vec::new(),
        unit_count: 0,
        speech_duration_s,
        comparison: None,
    };
    let units = match comparison_units(text) {
        Some(units) => units,
        None => {
            report.issue(
                TranscriptIssueCode::TranscriptTooLong,
                format!(
                    "reference transcript exceeds {MAX_TRANSCRIPT_BYTES} UTF-8 bytes or \
                     {MAX_TRANSCRIPT_UNITS} comparison units; use a shorter reference segment"
                ),
            );
            return report;
        }
    };
    report.unit_count = units.len();
    if units.is_empty() {
        report.issue(
            TranscriptIssueCode::MissingTranscript,
            "reference transcript contains no spoken text; supply matching words or select quick mode",
        );
    }
    if !speech_duration_s.is_finite() || speech_duration_s <= 0.0 {
        report.issue(
            TranscriptIssueCode::InvalidSpeechDuration,
            "reference has no positive finite speech duration; choose a usable speech segment",
        );
    } else if !units.is_empty() {
        let rate = units.len() as f64 / speech_duration_s;
        if !(MIN_UNITS_PER_SECOND..=MAX_UNITS_PER_SECOND).contains(&rate) {
            report.issue(
                TranscriptIssueCode::ImplausibleDuration,
                format!(
                    "reference transcript has {} units over {speech_duration_s:.2} seconds of \
                     speech ({rate:.2}/s), outside the broad local screening range \
                     {MIN_UNITS_PER_SECOND}..={MAX_UNITS_PER_SECOND}; check for missing or extra text",
                    units.len()
                ),
            );
        }
    }

    let mut recognition_exact = false;
    if let Some(response) = response {
        let issue_count = report.issues.len();
        check_response_metadata(&mut report, response);
        match comparison_units(&response.recognized_transcript) {
            None => report.issue(
                TranscriptIssueCode::RecognitionTooLong,
                format!(
                    "recognized transcript exceeds {MAX_TRANSCRIPT_BYTES} UTF-8 bytes or \
                     {MAX_TRANSCRIPT_UNITS} comparison units"
                ),
            ),
            Some(recognized) if recognized.is_empty() => report.issue(
                TranscriptIssueCode::EmptyRecognition,
                "verifier returned no recognized speech; correct the reference or choose quick mode",
            ),
            Some(recognized) if !units.is_empty() => {
                let comparison = compare_units(&units, &recognized);
                if comparison.normalized_edit_distance > MAX_NORMALIZED_EDIT_DISTANCE {
                    report.issue(
                        TranscriptIssueCode::RecognitionMismatch,
                        format!(
                            "transcript and recognition differ by {} edits over {} units \
                             ({:.1}%, maximum {:.1}%); correct the transcript or choose quick mode",
                            comparison.edit_distance,
                            units.len().max(recognized.len()),
                            comparison.normalized_edit_distance * 100.0,
                            MAX_NORMALIZED_EDIT_DISTANCE * 100.0
                        ),
                    );
                }
                if comparison.longest_omission > MAX_ALLOWED_GAP_UNITS {
                    report.issue(
                        TranscriptIssueCode::OmittedPassage,
                        format!(
                            "recognition contains a passage of {} units missing from the transcript",
                            comparison.longest_omission
                        ),
                    );
                }
                if comparison.longest_addition > MAX_ALLOWED_GAP_UNITS {
                    report.issue(
                        TranscriptIssueCode::AddedPassage,
                        format!(
                            "transcript contains a passage of {} units absent from recognition",
                            comparison.longest_addition
                        ),
                    );
                }
                recognition_exact = comparison.edit_distance == 0
                    && report.issues.len() == issue_count;
                report.comparison = Some(comparison);
            }
            Some(_) => {}
        }
    }
    // A repeated passage is suspicious locally, but a high-confidence exact recognition can
    // substantiate that the recording really does repeat it. Do not reject intentional speech.
    if !recognition_exact && contains_repeated_passage(&units) {
        report.issue(
            TranscriptIssueCode::RepeatedPassage,
            "reference transcript repeats a long passage; check for duplicated text or \
             substantiate it with recognition",
        );
    }
    report.accepted = report.issues.is_empty();
    report
}

/// Screen a recognizer's own transcript for explicit audio-only enrollment.
///
/// There is no supplied transcript to compare against. Local duration, size and
/// repetition screening plus the recognizer's confidence determine acceptance.
/// The response's exact text remains caller-owned and is never normalized here.
#[must_use]
pub fn assess_transcription(
    response: &VerifierResponse,
    speech_duration_s: f64,
) -> TranscriptReport {
    let mut report = assess_transcript(&response.recognized_transcript, speech_duration_s, None);
    report.evidence = TranscriptEvidence::ExternalTranscription;
    check_response_metadata(&mut report, response);
    report.accepted = report.issues.is_empty();
    report
}

fn check_response_metadata(report: &mut TranscriptReport, response: &VerifierResponse) {
    if response.schema_version != VERIFIER_SCHEMA_VERSION {
        report.issue(
            TranscriptIssueCode::UnsupportedVerifierVersion,
            format!(
                "verifier schema version {} is unsupported; expected {VERIFIER_SCHEMA_VERSION}",
                response.schema_version
            ),
        );
    }
    check_confidence(
        report,
        response.confidence,
        MIN_RECOGNITION_CONFIDENCE,
        "recognition",
        TranscriptIssueCode::LowConfidence,
    );
    if let Some(confidence) = response.alignment_confidence {
        check_confidence(
            report,
            confidence,
            MIN_ALIGNMENT_CONFIDENCE,
            "alignment",
            TranscriptIssueCode::LowAlignmentConfidence,
        );
    }
}

fn check_confidence(
    report: &mut TranscriptReport,
    confidence: f64,
    minimum: f64,
    name: &str,
    low_code: TranscriptIssueCode,
) {
    if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
        report.issue(
            TranscriptIssueCode::InvalidConfidence,
            format!("verifier {name} confidence must be finite and in [0, 1]"),
        );
    } else if confidence < minimum {
        report.issue(
            low_code,
            format!(
                "verifier {name} confidence {confidence:.3} is below the screening minimum {minimum:.3}"
            ),
        );
    }
}

fn comparison_units(text: &str) -> Option<Vec<String>> {
    if text.len() > MAX_TRANSCRIPT_BYTES {
        return None;
    }
    let mut units = Vec::new();
    let mut word = String::new();
    for character in text.nfkc().flat_map(char::to_lowercase) {
        if character.is_alphanumeric() && is_cjk(character) {
            if !word.is_empty() {
                units.push(std::mem::take(&mut word));
            }
            units.push(character.to_string());
        } else if character.is_alphanumeric() || (is_combining_mark(character) && !word.is_empty())
        {
            word.push(character);
        } else if matches!(character, '\'' | '’' | 'ʼ') {
            // Compare don't / don’t / dont alike; punctuation never becomes spoken content.
        } else if !word.is_empty() {
            units.push(std::mem::take(&mut word));
        }
        if units.len() > MAX_TRANSCRIPT_UNITS {
            return None;
        }
    }
    if !word.is_empty() {
        units.push(word);
    }
    (units.len() <= MAX_TRANSCRIPT_UNITS).then_some(units)
}

fn is_cjk(character: char) -> bool {
    matches!(character,
        '\u{3040}'..='\u{30ff}' // Hiragana / Katakana.
        | '\u{3100}'..='\u{312f}' // Bopomofo.
        | '\u{3400}'..='\u{4dbf}' // CJK extension A.
        | '\u{4e00}'..='\u{9fff}' // CJK unified ideographs.
        | '\u{ac00}'..='\u{d7af}' // Hangul syllables.
        | '\u{f900}'..='\u{faff}' // CJK compatibility ideographs.
        | '\u{20000}'..='\u{323af}' // Supplementary CJK extensions.
    )
}

fn contains_repeated_passage(units: &[String]) -> bool {
    // Index fixed-length passages without copying their text. Require disjoint occurrences:
    // sliding windows over a short emphasis such as "yes yes yes" cannot manufacture a defect.
    // This also finds an accidentally copied line separated from its original by other text.
    let mut first_occurrence = BTreeMap::new();
    for (start, passage) in units.windows(MIN_REPEATED_PASSAGE_UNITS).enumerate() {
        if let Some(&first) = first_occurrence.get(passage) {
            if start - first >= MIN_REPEATED_PASSAGE_UNITS {
                return true;
            }
        } else {
            first_occurrence.insert(passage, start);
        }
    }
    false
}

#[derive(Clone, Copy, Default)]
struct AlignmentCell {
    edits: usize,
    substitutions: usize,
    omitted: usize,
    added: usize,
    omission_run: usize,
    addition_run: usize,
    longest_omission: usize,
    longest_addition: usize,
}

impl AlignmentCell {
    fn omit(mut self) -> Self {
        self.edits += 1;
        self.omitted += 1;
        self.omission_run += 1;
        self.addition_run = 0;
        self.longest_omission = self.longest_omission.max(self.omission_run);
        self
    }

    fn add(mut self) -> Self {
        self.edits += 1;
        self.added += 1;
        self.addition_run += 1;
        self.omission_run = 0;
        self.longest_addition = self.longest_addition.max(self.addition_run);
        self
    }

    fn diagonal(mut self, same: bool) -> Self {
        self.omission_run = 0;
        self.addition_run = 0;
        if !same {
            self.edits += 1;
            self.substitutions += 1;
        }
        self
    }
}

fn compare_units(transcript: &[String], recognized: &[String]) -> TranscriptComparison {
    let mut previous = vec![AlignmentCell::default(); recognized.len() + 1];
    for index in 1..previous.len() {
        previous[index] = previous[index - 1].omit();
    }
    let mut current = previous.clone();
    for supplied in transcript {
        current[0] = previous[0].add();
        for (index, spoken) in recognized.iter().enumerate() {
            // Stable ties: diagonal, then added transcript unit, then omitted transcript unit.
            // No traceback matrix is needed; diagnostics follow the chosen minimal-cost path.
            let mut best = previous[index].diagonal(supplied == spoken);
            let added = previous[index + 1].add();
            let omitted = current[index].omit();
            if added.edits < best.edits {
                best = added;
            }
            if omitted.edits < best.edits {
                best = omitted;
            }
            current[index + 1] = best;
        }
        std::mem::swap(&mut previous, &mut current);
    }
    let cell = previous[recognized.len()];
    TranscriptComparison {
        transcript_units: transcript.len(),
        recognized_units: recognized.len(),
        substitutions: cell.substitutions,
        omitted_units: cell.omitted,
        added_units: cell.added,
        longest_omission: cell.longest_omission,
        longest_addition: cell.longest_addition,
        edit_distance: cell.edits,
        normalized_edit_distance: cell.edits as f64
            / transcript.len().max(recognized.len()).max(1) as f64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPOKEN: &str = "Please call Stella and ask her to bring these things. \
                         Six spoons of fresh snow peas and five thick slabs of blue cheese.";

    fn recognition(text: &str) -> VerifierResponse {
        VerifierResponse {
            schema_version: VERIFIER_SCHEMA_VERSION,
            recognized_transcript: text.to_owned(),
            confidence: 0.97,
            alignment_confidence: Some(0.95),
        }
    }

    fn has_issue(report: &TranscriptReport, code: TranscriptIssueCode) -> bool {
        report.issues.iter().any(|issue| issue.code == code)
    }

    #[test]
    fn local_plausibility_never_claims_recognition_verification() {
        let report = assess_transcript(SPOKEN, 12.0, None);
        assert!(report.accepted, "{report:?}");
        assert_eq!(report.evidence, TranscriptEvidence::LocalChecks);
        assert!(!report.is_recognition_verified());
        assert!(report.comparison.is_none());
        let report = assess_transcript(SPOKEN, 12.0, Some(&recognition(SPOKEN)));
        assert!(report.is_recognition_verified(), "{report:?}");
        assert_eq!(report.comparison.unwrap().edit_distance, 0);
    }

    #[test]
    fn missing_text_and_impossible_duration_refuse_before_comparison() {
        for text in ["", " \n\t", "… ! ??"] {
            let report = assess_transcript(text, 4.0, None);
            assert!(!report.accepted);
            assert!(has_issue(&report, TranscriptIssueCode::MissingTranscript));
        }
        for duration in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let report = assess_transcript(SPOKEN, duration, None);
            assert!(!report.accepted);
            assert!(has_issue(
                &report,
                TranscriptIssueCode::InvalidSpeechDuration
            ));
        }
        for (text, duration) in [(SPOKEN, 0.1), ("Hello", 90.0)] {
            let report = assess_transcript(text, duration, None);
            assert!(has_issue(&report, TranscriptIssueCode::ImplausibleDuration));
        }
    }

    #[test]
    fn wrong_transcript_missing_sentence_and_duplicate_lines_are_detected() {
        let spoken = recognition(SPOKEN);
        let wrong = assess_transcript(
            "Tomorrow morning the train departs for a quiet mountain village beside the river.",
            12.0,
            Some(&spoken),
        );
        assert!(has_issue(&wrong, TranscriptIssueCode::RecognitionMismatch));
        let missing = assess_transcript(
            "Please call Stella and ask her to bring these things.",
            12.0,
            Some(&spoken),
        );
        assert!(has_issue(&missing, TranscriptIssueCode::OmittedPassage));
        assert!(missing.comparison.unwrap().omitted_units >= 10);
        let duplicated = format!("{SPOKEN}\n{SPOKEN}");
        let local = assess_transcript(&duplicated, 24.0, None);
        assert!(has_issue(&local, TranscriptIssueCode::RepeatedPassage));
        let nonadjacent =
            format!("{SPOKEN}\nNow say something else between those lines.\n{SPOKEN}");
        assert!(has_issue(
            &assess_transcript(&nonadjacent, 30.0, None),
            TranscriptIssueCode::RepeatedPassage
        ));
        let report = assess_transcript(&duplicated, 12.0, Some(&spoken));
        assert!(has_issue(&report, TranscriptIssueCode::AddedPassage));
        assert!(!report.is_recognition_verified());
    }

    #[test]
    fn actual_repeated_speech_can_be_substantiated_by_recognition() {
        let repeated = format!("{SPOKEN}\n{SPOKEN}");
        let report = assess_transcript(&repeated, 24.0, Some(&recognition(&repeated)));
        assert!(report.is_recognition_verified(), "{report:?}");
        let report = assess_transcript("Very very good, yes yes yes.", 3.0, None);
        assert!(report.accepted, "short emphasis is not a copied passage");
    }

    #[test]
    fn a_short_missing_passage_is_caught_even_in_a_long_transcript() {
        let supplied = (0..100)
            .map(|index| format!("word{index}"))
            .collect::<Vec<_>>()
            .join(" ");
        let recognized = format!("{supplied} also these words");
        let report = assess_transcript(&supplied, 40.0, Some(&recognition(&recognized)));
        assert!(has_issue(&report, TranscriptIssueCode::OmittedPassage));
        assert!(!has_issue(
            &report,
            TranscriptIssueCode::RecognitionMismatch
        ));
        let comparison = report.comparison.unwrap();
        assert_eq!(comparison.omitted_units, 3);
        assert_eq!(comparison.longest_omission, 3);
    }

    #[test]
    fn comparison_handles_cjk_case_punctuation_and_unicode_normalization() {
        for (supplied, recognized) in [
            ("你好，今天的天气很好。", "你好今天的天气很好"),
            ("こんにちは世界。", "こんにちは世界"),
            ("안녕하세요 세계", "안녕하세요세계"),
            ("CAFÉ — Don't stop!", "cafe\u{301} dont STOP"),
            ("Ｆｕｌｌ ｗｉｄｔｈ", "full width"),
            ("Привет, мир!", "ПРИВЕТ МИР"),
        ] {
            let report = assess_transcript(supplied, 3.0, Some(&recognition(recognized)));
            assert!(report.is_recognition_verified(), "{supplied:?}: {report:?}");
            assert_eq!(report.comparison.unwrap().edit_distance, 0);
        }
        let report = assess_transcript("你好今天的天气很好", 3.0, None);
        assert_eq!(report.unit_count, 9, "unspaced CJK is not one word");
        let report = assess_transcript(
            "你好今天的天气很好",
            3.0,
            Some(&recognition("你好今天的生活很好")),
        );
        assert!(has_issue(&report, TranscriptIssueCode::RecognitionMismatch));
    }

    #[test]
    fn schema_and_confidence_fail_closed_but_alignment_is_optional() {
        let mut response = recognition(SPOKEN);
        response.schema_version += 1;
        let report = assess_transcript(SPOKEN, 12.0, Some(&response));
        assert!(has_issue(
            &report,
            TranscriptIssueCode::UnsupportedVerifierVersion
        ));
        response.schema_version = VERIFIER_SCHEMA_VERSION;
        for confidence in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            response.confidence = confidence;
            let report = assess_transcript(SPOKEN, 12.0, Some(&response));
            assert!(has_issue(&report, TranscriptIssueCode::InvalidConfidence));
        }
        response.confidence = 0.79;
        assert!(has_issue(
            &assess_transcript(SPOKEN, 12.0, Some(&response)),
            TranscriptIssueCode::LowConfidence
        ));
        response.confidence = 0.99;
        response.alignment_confidence = Some(0.1);
        assert!(has_issue(
            &assess_transcript(SPOKEN, 12.0, Some(&response)),
            TranscriptIssueCode::LowAlignmentConfidence
        ));
        response.alignment_confidence = Some(f64::NAN);
        assert!(has_issue(
            &assess_transcript(SPOKEN, 12.0, Some(&response)),
            TranscriptIssueCode::InvalidConfidence
        ));
        response.alignment_confidence = None;
        assert!(assess_transcript(SPOKEN, 12.0, Some(&response)).is_recognition_verified());
        response.recognized_transcript.clear();
        assert!(has_issue(
            &assess_transcript(SPOKEN, 12.0, Some(&response)),
            TranscriptIssueCode::EmptyRecognition
        ));
    }

    #[test]
    fn caps_prevent_unbounded_normalization_and_quadratic_comparison() {
        let oversized = "a".repeat(MAX_TRANSCRIPT_BYTES + 1);
        let report = assess_transcript(&oversized, 10.0, None);
        assert!(has_issue(&report, TranscriptIssueCode::TranscriptTooLong));
        let too_many = "字".repeat(MAX_TRANSCRIPT_UNITS + 1);
        let report = assess_transcript(&too_many, 200.0, None);
        assert!(has_issue(&report, TranscriptIssueCode::TranscriptTooLong));
        let report = assess_transcript(SPOKEN, 12.0, Some(&recognition(&too_many)));
        assert!(has_issue(&report, TranscriptIssueCode::RecognitionTooLong));
        assert!(report.comparison.is_none());
    }

    #[test]
    fn transcribed_text_requires_confidence_and_has_no_self_comparison() {
        let response = recognition("Bonjour, café! こんにちは。");
        let report = assess_transcription(&response, 3.0);
        assert!(report.is_recognition_backed(), "{report:?}");
        assert!(!report.is_recognition_verified());
        assert_eq!(report.evidence, TranscriptEvidence::ExternalTranscription);
        assert!(report.comparison.is_none());
        for confidence in [0.0, 0.79, 1.1, f64::NAN, f64::INFINITY] {
            let mut invalid = response.clone();
            invalid.confidence = confidence;
            assert!(!assess_transcription(&invalid, 3.0).accepted);
        }
        let mut invalid = response.clone();
        invalid.alignment_confidence = Some(0.2);
        assert!(has_issue(
            &assess_transcription(&invalid, 3.0),
            TranscriptIssueCode::LowAlignmentConfidence
        ));
        invalid = response.clone();
        invalid.schema_version += 1;
        assert!(has_issue(
            &assess_transcription(&invalid, 3.0),
            TranscriptIssueCode::UnsupportedVerifierVersion
        ));
        for text in [
            "".to_owned(),
            "字".repeat(MAX_TRANSCRIPT_UNITS + 1),
            "a".repeat(MAX_TRANSCRIPT_BYTES + 1),
        ] {
            let invalid = recognition(&text);
            assert!(!assess_transcription(&invalid, 3.0).accepted);
        }
        assert!(!assess_transcription(&response, 0.0).accepted);
        assert!(!assess_transcription(&response, 0.01).accepted);
        let repeated = format!("{SPOKEN} {SPOKEN}");
        assert!(has_issue(
            &assess_transcription(&recognition(&repeated), 24.0),
            TranscriptIssueCode::RepeatedPassage
        ));
    }

    #[test]
    fn json_contract_rejects_ambiguous_and_malformed_responses() {
        let request = VerifierRequest {
            schema_version: VERIFIER_SCHEMA_VERSION,
            audio_path: "/owned/reference.wav".to_owned(),
            sample_rate_hz: 24_000,
            sample_count: 288_000,
            transcript: SPOKEN.to_owned(),
            language: Some("en".to_owned()),
        };
        let bytes = serde_json::to_vec(&request).unwrap();
        assert_eq!(
            serde_json::from_slice::<VerifierRequest>(&bytes).unwrap(),
            request
        );
        let response: VerifierResponse = serde_json::from_str(
            r#"{"schema_version":1,"recognized_transcript":"hello","confidence":0.95}"#,
        )
        .unwrap();
        assert!(response.alignment_confidence.is_none());
        for invalid in [
            r#"{"schema_version":1,"recognized_transcript":"hello"}"#,
            r#"{"schema_version":1,"recognized_transcript":"hello","confidence":"high"}"#,
            r#"{"schema_version":1,"recognized_transcript":"hello","confidence":null}"#,
            r#"{"schema_version":1,"recognized_transcript":"hello","confidence":0.9,"verified":true}"#,
            r#"{"schema_version":1,"schema_version":2,"recognized_transcript":"hello","confidence":0.9}"#,
        ] {
            assert!(
                serde_json::from_str::<VerifierResponse>(invalid).is_err(),
                "{invalid}"
            );
        }
    }

    #[test]
    fn alignment_diagnostics_preserve_direction_and_account_for_every_edit() {
        let expected = comparison_units("one two three four five six").unwrap();
        let recognized = comparison_units("one two changed four extra five six").unwrap();
        let forward = compare_units(&expected, &recognized);
        assert_eq!(forward.substitutions, 1);
        assert_eq!(forward.omitted_units, 1);
        assert_eq!(forward.added_units, 0);
        assert_eq!(forward.edit_distance, 2);
        let reverse = compare_units(&recognized, &expected);
        assert_eq!(reverse.added_units, 1);
        assert_eq!(reverse.omitted_units, 0);
        assert_eq!(reverse.edit_distance, forward.edit_distance);
        assert_eq!(
            forward.edit_distance,
            forward.substitutions + forward.omitted_units + forward.added_units
        );
    }
}

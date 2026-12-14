//! Listen to the same generated probe from independently enrolled reference candidates.
//!
//! Signal scores decide which excerpts are offered, never which clone sounds best.
//! Each completed candidate is a usable pack. QUICK uses the existing x-vector
//! path; explicit QUALITY recognizes each exact excerpt and preserves its ICL
//! transcript and codec tokens. An optional equal-weight mean can be auditioned
//! alongside QUICK originals from distinct recordings.
//! The caller explicitly chooses a directory, and nothing is overwritten or deleted.

mod identity;
mod transcript_score;

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ftts_artifacts::sha256;
use ftts_artifacts::voice::{
    CleanupRecord, ConsentAttestation, ConsentMethod, PreprocessingRecipe, Provenance,
    ReferenceSegment, VoicePack, VoiceProfile, parse_voice_pack, serialize_voice_pack,
};
use ftts_core::transcript::{
    TranscriptIssueCode, TranscriptReport, VERIFIER_SCHEMA_VERSION, VerifierRequest,
    VerifierResponse, assess_transcription,
};
use ftts_core::{NormalizationOptions, SynthesisLanguage, SynthesisRequest, TtsEngine};
use serde_json::{Value, json};

use crate::{
    AssemblePackInput, CancelState, EffectiveSettings, FttsError, VoicePackProfile,
    assemble_enrollment_pack, diagnostics, diarization, enrollment_budget::EnrollmentBudget,
    install_cancel_handler, mirror_diagnostics, segments, synth, unusable_reference_reason,
};

const RATE: u32 = ftts_core::audio::SAMPLE_RATE_HZ;
const PROBE_ID: &str = "english-reference-audition-v1";
const PROBE_TEXT: &str =
    "The morning light filled the room. Could you read the next sentence clearly?";
const MAX_PROBE_TEXT_BYTES: usize = 4_096;
const REPORT_NAME: &str = "auditions.json";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
enum AuditionMode {
    #[default]
    Quick,
    Quality,
}

#[derive(Debug, clap::Args)]
pub(crate) struct AuditionArgs {
    /// Local WAV/FLAC recordings of the same speaker. Compare up to three excerpts
    /// from one recording, or one excerpt from each of 2–3 recordings. QUALITY tries
    /// up to three signal-ranked excerpts per source until recognition passes.
    #[arg(value_name = "REFERENCE_AUDIO", required = true, num_args = 1..=3)]
    reference_audio: Vec<PathBuf>,

    /// Restrict discovery to annotated speech. Repeat once per input recording, in input order.
    /// Each single-recording RTTM is paired with its corresponding --reference-speaker.
    #[arg(long, value_name = "FILE", requires = "reference_speaker")]
    reference_rttm: Vec<PathBuf>,

    /// Exact speaker ID to audition from each RTTM. Repeat in input order, including repeated IDs.
    #[arg(long, value_name = "ID", requires = "reference_rttm")]
    reference_speaker: Vec<String>,

    /// Explicit local model directory or .fttsq model artifact.
    #[arg(long, value_name = "PATH")]
    pub(crate) model: Option<PathBuf>,

    /// QUICK compares x-vectors. QUALITY recognizes each exact excerpt with the selected
    /// local helper and compares transcript-backed ICL voices; rejected recognition refuses.
    #[arg(long, value_enum, default_value = "quick")]
    mode: AuditionMode,

    /// Local recognizer executable using the enrollment verifier JSON protocol.
    /// QUALITY recognizes each reference excerpt. --score-transcript recognizes the rendered WAVs.
    #[arg(long, value_name = "EXECUTABLE")]
    transcript_verifier: Option<PathBuf>,

    /// Bound each candidate's recognizer call, including its input/output and process exit.
    #[arg(long, requires = "transcript_verifier", value_parser = clap::value_parser!(u64).range(1..=300_000))]
    verifier_timeout_ms: Option<u64>,

    /// Language hint for the reference recordings and recognizer, or auto.
    /// Separate from the generated comparison's --probe-language.
    #[arg(long, value_name = "LANGUAGE")]
    reference_language: Option<SynthesisLanguage>,

    /// Text every candidate and control will speak verbatim (at most 4096 UTF-8 bytes).
    /// Defaults to the fixed English comparison; the report records the chosen text.
    #[arg(long, value_name = "TEXT")]
    probe_text: Option<String>,

    /// Target language for every generated comparison, independent of reference speech.
    /// Non-English or auto requires --probe-text. Accepts the same languages as say.
    #[arg(long, value_name = "LANGUAGE", default_value = "english")]
    probe_language: SynthesisLanguage,

    /// New directory for candidate packs, generated WAVs and auditions.json.
    /// Its parent must exist; an existing destination is never overwritten.
    #[arg(long, value_name = "DIR")]
    output_dir: PathBuf,

    /// Affirm the right to clone every supplied recording. Required before creating auditions.
    #[arg(long)]
    consent_attest: bool,

    /// Also export each original decoded excerpt before cleanup as a lossless WAV.
    /// Private/minimal packs otherwise export no source recording; portable packs
    /// embed the cleaned reference inside the pack itself.
    #[arg(long)]
    export_references: bool,

    /// Include a voice enrolled from each complete recording in the selected mode as a control.
    /// When discovery already uses the whole source, the same candidate serves both roles.
    #[arg(long)]
    whole_recording_baseline: bool,

    /// Score each generated WAV against its conditioning voice, or against the common
    /// whole-recording embedding from the same source with --whole-recording-baseline.
    /// Adds a cosine-similarity ranking to auditions.json. Listen to judge naturalness.
    #[arg(long)]
    score_identity: bool,

    /// Compare a local recognizer's transcription of each generated WAV to the probe text.
    /// Records substitutions, insertions, deletions and the error rate in auditions.json.
    #[arg(long, requires = "transcript_verifier")]
    score_transcript: bool,

    /// Score all generated WAVs against one separate WAV/FLAC take of the same speaker.
    /// Implies --score-identity. Supply a consented recording up to 30 seconds long.
    /// It is used only for measurement, including when comparing whole-recording controls.
    #[arg(long, value_name = "HELD_OUT_AUDIO")]
    identity_reference: Option<PathBuf>,

    /// Number of candidate voices to generate together. Larger groups share model execution
    /// and require separate KV and codec state per voice. The default renders one at a time.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=6))]
    batch_size: u8,

    /// In QUICK mode, also audition the equal-weight mean of the selected x-vectors
    /// from 2–3 distinct recordings. Keep each individual pack and compare by listening.
    /// Add --identity-reference to score the mean and the individuals against one take.
    #[arg(long)]
    compare_mean: bool,

    /// Explicitly denoise candidates, using spectral cleanup if neural weights are absent.
    /// With neural weights present, denoising is on by default, as in enroll.
    #[arg(long, overrides_with = "no_denoise")]
    denoise: bool,

    /// Skip the automatic reference denoiser.
    #[arg(long, overrides_with = "denoise")]
    no_denoise: bool,

    /// Remove late reverberation before extracting each speaker embedding.
    #[arg(long)]
    dereverb: bool,
}

impl AuditionArgs {
    /// Call before model resolution so missing consent and occupied destinations
    /// fail before reading any source or loading any model.
    pub(crate) fn validate(&self) -> Result<(), FttsError> {
        if !self.consent_attest {
            return Err(FttsError::Usage(
                "voice audition requires --consent-attest to affirm the right to clone the recording"
                    .to_owned(),
            ));
        }
        self.validate_probe()?;
        if self.whole_recording_baseline && !self.reference_rttm.is_empty() {
            return Err(FttsError::Usage(
                "a --whole-recording-baseline may include other speakers; compare the selected speaker's exclusive excerpts without this option".into(),
            ));
        }
        if (!self.reference_rttm.is_empty() || !self.reference_speaker.is_empty())
            && (self.reference_rttm.len() != self.reference_audio.len()
                || self.reference_speaker.len() != self.reference_audio.len())
        {
            return Err(FttsError::Usage(
                "supply one --reference-rttm and one --reference-speaker per audition recording, in the same order".into()
            ));
        }
        if self.compare_mean && self.reference_audio.len() < 2 {
            return Err(FttsError::Usage(
                "--compare-mean requires two or three recordings of the same speaker".into(),
            ));
        }
        match self.mode {
            AuditionMode::Quality if self.transcript_verifier.is_none() => {
                return Err(FttsError::Usage(
                    "QUALITY auditions require --transcript-verifier to recognize each exact candidate excerpt".into(),
                ));
            }
            AuditionMode::Quality if self.compare_mean => {
                return Err(FttsError::Usage(
                    "--compare-mean compares QUICK x-vectors; a mean has no single ICL transcript or reference sequence".into(),
                ));
            }
            AuditionMode::Quick
                if !self.score_transcript
                    && (self.transcript_verifier.is_some()
                        || self.verifier_timeout_ms.is_some()) =>
            {
                return Err(FttsError::Usage(
                    "--transcript-verifier requires --mode quality or --score-transcript for voice auditions".into(),
                ));
            }
            _ => {}
        }
        require_new_destination(&self.output_dir)
    }

    pub(crate) fn validate_profile(&self, profile: VoicePackProfile) -> Result<(), FttsError> {
        if self.mode == AuditionMode::Quality && profile == VoicePackProfile::Minimal {
            return Err(FttsError::Usage(
                "QUALITY auditions need transcript and codec features; use --voice-pack private or portable, or choose --mode quick".into(),
            ));
        }
        Ok(())
    }

    fn discover_source(
        &self,
        index: usize,
        pcm: &[f32],
        checkpoint: &dyn Fn() -> Result<(), FttsError>,
    ) -> Result<Vec<Candidate>, FttsError> {
        let ranges = if self.reference_rttm.is_empty() && self.reference_speaker.is_empty() {
            None
        } else {
            let (Some(path), Some(name)) = (
                self.reference_rttm.get(index),
                self.reference_speaker.get(index),
            ) else {
                return Err(FttsError::Usage(format!(
                    "missing speaker annotations for audition recording {}",
                    index + 1
                )));
            };
            Some(diarization::read_ranges(path, name, pcm.len(), checkpoint)?)
        };
        discover_candidates(pcm, ranges.as_deref(), checkpoint)
    }

    fn reference_language(&self) -> Option<String> {
        self.reference_language
            .filter(|language| *language != SynthesisLanguage::Auto)
            .map(|language| language.as_str().to_owned())
    }

    fn validate_probe(&self) -> Result<(), FttsError> {
        if self.probe_language != SynthesisLanguage::English && self.probe_text.is_none() {
            return Err(FttsError::Usage(
                "--probe-language requires --probe-text when it is not english; provide the comparison words in the intended target language".into(),
            ));
        }
        if let Some(text) = &self.probe_text {
            if text.len() > MAX_PROBE_TEXT_BYTES {
                return Err(FttsError::Usage(format!(
                    "audition probe text exceeds the {MAX_PROBE_TEXT_BYTES}-byte limit; use a short comparison passage"
                )));
            }
            if text.trim().is_empty() {
                return Err(FttsError::Usage(
                    "audition probe text must contain non-whitespace text".into(),
                ));
            }
        }
        if self.score_transcript
            && ftts_core::transcript::TranscriptComparison::between(
                self.probe_text.as_deref().unwrap_or(PROBE_TEXT),
                "",
            )
            .is_none()
        {
            return Err(FttsError::Usage(
                "--score-transcript needs a probe with 1–2048 comparison units (words or CJK characters)".into(),
            ));
        }
        Ok(())
    }

    fn probe_request(&self) -> SynthesisRequest {
        SynthesisRequest::new(self.probe_text.as_deref().unwrap_or(PROBE_TEXT))
            .with_language(self.probe_language)
            .with_normalization_options(NormalizationOptions::default())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Candidate {
    rank: usize,
    start_sample: usize,
    end_sample: usize,
    signal_score_bps: Option<u16>,
}

impl Candidate {
    fn reference_segment(self) -> Option<ReferenceSegment> {
        self.signal_score_bps.map(|score_bps| ReferenceSegment {
            start_sample: self.start_sample as u64,
            end_sample: self.end_sample as u64,
            score_bps,
        })
    }

    fn slice(self, pcm: &[f32]) -> Result<&[f32], FttsError> {
        pcm.get(self.start_sample..self.end_sample)
            .filter(|clip| !clip.is_empty())
            .ok_or_else(|| {
                FttsError::Input("candidate interval is outside the decoded recording".to_owned())
            })
    }
}

#[derive(Default)]
struct CleanupRecords {
    denoise: Option<CleanupRecord>,
    dereverb: Option<CleanupRecord>,
}

struct AuditionSource {
    source_id: usize,
    source_audio_sha256: String,
    source_sample_count: usize,
}

struct HeldOutRecording {
    digest: String,
    pcm: Vec<f32>,
}

impl HeldOutRecording {
    fn read(
        path: &Path,
        checkpoint: &dyn Fn() -> Result<(), FttsError>,
    ) -> Result<Self, FttsError> {
        let (digest, pcm) = read_verified_audio(path, checkpoint)?;
        let request = ftts_core::EnrollmentRequest {
            pcm,
            sample_rate: RATE,
            include_codec_codes: false,
        };
        request
            .validate(&ftts_model_qwen::enrollment::limits(false))
            .map_err(|error| FttsError::Input(format!("invalid identity reference: {error}")))?;
        let dx = diagnostics::diagnose(&request.pcm, None);
        if let Some(reason) = unusable_reference_reason(&dx, request.pcm.len()) {
            return Err(FttsError::EnrollmentQualityRefusal(format!(
                "identity reference cannot be scored: {reason}"
            )));
        }
        Ok(Self {
            digest,
            pcm: request.pcm,
        })
    }

    fn require_distinct(&self, source_digest: &str, pcm: &[f32]) -> Result<(), FttsError> {
        if self.digest == source_digest || self.pcm.as_slice() == pcm {
            return Err(FttsError::Input(
                "the identity reference matches a conditioning recording or excerpt; supply a separate take of the same speaker".to_owned(),
            ));
        }
        Ok(())
    }
}

struct HeldOutTarget {
    digest: String,
    sample_count: usize,
    embedding: Vec<f32>,
}

struct PreparedCandidate {
    source_id: usize,
    candidate: Candidate,
    pack: VoicePack,
    warnings: Vec<String>,
    exported_reference: Option<Vec<u8>>,
    transcription: Option<QualityTranscript>,
}

#[derive(Debug)]
struct QualityTranscript {
    text: String,
    reference_sha256: String,
    confidence: f64,
    alignment_confidence: Option<f64>,
    assessment: TranscriptReport,
}

/// A content refusal is distinct from a failed recognizer invocation. Only this
/// explicit outcome may advance selection to another excerpt of the same source.
enum RecognitionAttempt {
    Accepted(QualityTranscript),
    Rejected { evidence: Value, reason: String },
}

struct VerifiedClip {
    candidate: Candidate,
    pcm: Vec<f32>,
    transcription: QualityTranscript,
}

struct VerifiedSource {
    source: AuditionSource,
    clips: Vec<VerifiedClip>,
    baseline: Option<usize>,
    selection: Value,
}

impl QualityTranscript {
    fn evidence(&self) -> Value {
        json!({
            "reference_sha256": self.reference_sha256,
            "reference_stage": "selected_mono_float_wav_before_cleanup",
            "transcript_sha256": sha256::hex_digest(self.text.as_bytes()),
            "confidence": self.confidence,
            "alignment_confidence": self.alignment_confidence,
            "assessment": self.assessment,
        })
    }
}

/// Compile and synthesize the selected excerpts and any requested controls, using one loaded
/// synthesis model and one shared text/language/seed comparison. The probe remains
/// verbatim and independent of the language hint attached to reference recordings.
pub(crate) fn run(
    args: &AuditionArgs,
    model_path: &Path,
    settings: &EffectiveSettings,
    seed: u64,
    enroll_stage_budget: std::time::Duration,
    stdout: &mut dyn Write,
) -> Result<(), FttsError> {
    args.validate()?;
    args.validate_profile(settings.voice_pack)?;
    let request = args.probe_request();
    let cancellation = Arc::new(CancelState::new());
    install_cancel_handler(Arc::clone(&cancellation));

    let bundle = synth::ModelBundle::resolve(model_path)?;
    let neural_denoise = bundle.root.join(synth::DENOISE_ARTIFACT_RELPATH).is_file();
    let denoise = !args.no_denoise && (args.denoise || neural_denoise);
    let profile = match settings.voice_pack {
        VoicePackProfile::Portable => VoiceProfile::Portable,
        VoicePackProfile::Private => VoiceProfile::Private,
        VoicePackProfile::Minimal => VoiceProfile::Minimal,
    };

    let mut sources = Vec::with_capacity(args.reference_audio.len());
    let mut prepared = Vec::with_capacity(ReferenceSegment::MAX_CANDIDATES);
    // Decoder-only canonical artifacts can select a different codec source than
    // enrollment. Resolve the encoder class explicitly for QUALITY.
    let enrollment_bundle = (args.mode == AuditionMode::Quality)
        .then(|| synth::ModelBundle::resolve_for_enrollment(model_path))
        .transpose()?;
    let enrollment_bundle = enrollment_bundle.as_ref().unwrap_or(&bundle);
    if args.mode == AuditionMode::Quality {
        enrollment_bundle.require_enrollment_codec()?;
    }
    let held_out = args
        .identity_reference
        .as_deref()
        .map(|path| {
            let budget = EnrollmentBudget::new(enroll_stage_budget, &cancellation);
            budget.checkpoint()?;
            let recording = HeldOutRecording::read(path, &|| budget.checkpoint());
            budget.checkpoint()?;
            recording
        })
        .transpose()?;
    // Choose every multi-source QUALITY reference before loading either encoder.
    // Keep only bounded accepted clips, never all decoded source recordings.
    let mut verified_sources =
        if args.mode == AuditionMode::Quality && args.reference_audio.len() > 1 {
            preflight_quality_sources(
                args,
                held_out.as_ref(),
                enroll_stage_budget,
                &cancellation,
                &mut |clip, candidate, budget| {
                    transcribe_candidate_attempt(args, clip, candidate, budget)
                },
            )?
        } else {
            Vec::new()
        }
        .into_iter();
    let mut quality_selections = Vec::new();
    // Integrated artifacts lend the same verified mapping to both encoders.
    let enrollment_artifact = (args.mode == AuditionMode::Quality
        && enrollment_bundle.canonical_main.as_deref() == Some(enrollment_bundle.codec.as_path()))
    .then(|| {
        ftts_artifacts::fttsq::MappedFttsq::open(&enrollment_bundle.codec)
            .map_err(|error| FttsError::ArtifactFormat(error.to_string()))
    })
    .transpose()?;
    let mut enrollment = match &enrollment_artifact {
        Some(artifact) => synth::ReferenceEnrollment::from_mapped(enrollment_bundle, artifact),
        None => synth::ReferenceEnrollment::new(enrollment_bundle),
    };
    let mut codec_encoder = None;
    let mut baselines = Vec::new();
    for (index, path) in args.reference_audio.iter().enumerate() {
        let (source, pcm, candidates, verified_clips) = if let Some(verified) =
            verified_sources.next()
        {
            let candidates = verified.clips.iter().map(|clip| clip.candidate).collect();
            if let Some(id) = verified.baseline {
                baselines.push((verified.source.source_id, id));
            }
            quality_selections.push(verified.selection);
            (verified.source, Vec::new(), candidates, verified.clips)
        } else {
            let source_budget = EnrollmentBudget::new(enroll_stage_budget, &cancellation);
            source_budget.checkpoint()?;
            let decoded = read_source(path, index + 1, &|| source_budget.checkpoint());
            source_budget.checkpoint()?;
            let (source, pcm) = decoded?;
            if args.compare_mean
                && sources.iter().any(|prior: &AuditionSource| {
                    prior.source_audio_sha256 == source.source_audio_sha256
                })
            {
                return Err(FttsError::Input(
                    "--compare-mean needs distinct recordings; a source was supplied twice".into(),
                ));
            }
            if let Some(target) = &held_out {
                let distinct = target.require_distinct(&source.source_audio_sha256, &pcm);
                source_budget.checkpoint()?;
                distinct?;
            }
            let discovered = args.discover_source(index, &pcm, &|| source_budget.checkpoint());
            source_budget.checkpoint()?;
            let mut candidates = candidates_for_source(
                discovered?,
                source.source_id,
                args.reference_audio.len() > 1,
            );
            if args.whole_recording_baseline {
                let id = include_whole_recording(
                    &mut candidates,
                    pcm.len(),
                    source.source_id,
                    args.reference_audio.len(),
                );
                baselines.push((source.source_id, id));
            }
            (source, pcm, candidates, Vec::new())
        };
        let mut verified_clips = verified_clips.into_iter();
        if index == 0 {
            // Create exclusively after checking the first source, before loading any encoder.
            // A failed run never publishes a completion report.
            create_output_directory(&args.output_dir)?;
        }
        for candidate in candidates {
            // Discovery is shared by the source's candidates. Each selected
            // reference gets its own preparation budget. Multi-source QUALITY
            // already charged recognition to its shared source-selection clock.
            let budget = EnrollmentBudget::new(enroll_stage_budget, &cancellation);
            budget.checkpoint()?;
            let (verified_pcm, verified_transcription) = match verified_clips.next() {
                Some(verified) => (verified.pcm, Some(verified.transcription)),
                None => (Vec::new(), None),
            };
            let clip = if verified_transcription.is_some() {
                verified_pcm.as_slice()
            } else {
                candidate.slice(&pcm)?
            };
            if args.mode == AuditionMode::Quality
                && clip.len() > ftts_model_qwen::enrollment::limits(true).max_samples
            {
                return Err(FttsError::EnrollmentQualityRefusal(format!(
                    "candidate {} exceeds the thirty-second QUALITY reference limit; use selected excerpts or a shorter whole-recording control",
                    candidate.rank,
                )));
            }
            let reference = ftts_core::EnrollmentRequest {
                pcm: clip.to_vec(),
                sample_rate: RATE,
                include_codec_codes: args.mode == AuditionMode::Quality,
            };
            if args.mode == AuditionMode::Quality {
                // Refuse invalid references before signal diagnostics, staging
                // recognition, or allocating encoder features.
                reference
                    .validate(&ftts_model_qwen::enrollment::limits(true))
                    .map_err(synth::engine_error)?;
            }
            if let Some(target) = &held_out {
                target.require_distinct(&source.source_audio_sha256, clip)?;
            }
            let dx = diagnostics::diagnose(clip, synth::reverb_time_s(clip).map(f64::from));
            budget.checkpoint()?;
            if let Some(reason) = unusable_reference_reason(&dx, clip.len()) {
                return Err(FttsError::EnrollmentQualityRefusal(format!(
                    "candidate {} cannot be auditioned: {reason}",
                    candidate.rank
                )));
            }
            let warnings = dx.warnings();
            let exported_reference = args
                .export_references
                .then(|| encode_reference(clip))
                .transpose()?;
            let transcription = if let Some(transcript) = verified_transcription {
                Some(transcript)
            } else if args.mode == AuditionMode::Quality {
                Some(transcribe_candidate(args, clip, candidate.rank, &budget)?)
            } else {
                None
            };
            let mut denoise_report = None;
            let mut dereverb_report = None;
            let checkpoint = || budget.engine_checkpoint();
            let encoded = enrollment.encode_with_checkpoint(
                reference.pcm,
                synth::ReferenceCleanup {
                    denoise: denoise.then_some(&mut denoise_report),
                    dereverb: args.dereverb.then_some(&mut dereverb_report),
                },
                &checkpoint,
            );
            budget.checkpoint()?;
            let (embedding, cleaned_pcm) = encoded?;
            let cleanup = CleanupRecords {
                denoise: denoise_report.map(|report| CleanupRecord {
                    engine: report.engine.to_owned(),
                    before: f64::from(report.before_dbfs),
                    after: f64::from(report.after_dbfs),
                }),
                dereverb: dereverb_report.map(|report| CleanupRecord {
                    engine: "spectral-dereverb".to_owned(),
                    before: f64::from(report.before_rt60_s),
                    after: f64::from(report.after_rt60_s),
                }),
            };
            let mut pack = package_candidate(
                profile,
                &source.source_audio_sha256,
                candidate,
                embedding,
                &cleaned_pcm,
                &dx,
                cleanup,
            )?;
            if profile != VoiceProfile::Minimal {
                pack.language = args.reference_language();
            }
            if let Some(transcript) = &transcription {
                // Cleanup's returned PCM is also the exact signal embedded in a
                // portable pack. The codec never encodes the uncleaned source.
                let encoded = encode_quality_reference(
                    enrollment_bundle,
                    enrollment_artifact.as_ref(),
                    &mut codec_encoder,
                    &cleaned_pcm,
                    &checkpoint,
                );
                budget.checkpoint()?;
                let codes = encoded?;
                attach_quality_identity(&mut pack, transcript, codes)?;
            }
            budget.checkpoint()?;
            prepared.push(PreparedCandidate {
                source_id: source.source_id,
                candidate,
                pack,
                warnings,
                exported_reference,
                transcription,
            });
        }
        sources.push(source);
    }
    // Keep the optional speaker scorer, but do not retain codec-encoder weights
    // while the synthesis model and its per-candidate decoder states are loaded.
    drop(codec_encoder);
    check_cancelled(&cancellation)?;

    // Encode the separate take once, without applying any candidate-specific cleanup.
    let held_out = match held_out {
        Some(recording) => {
            let budget = EnrollmentBudget::new(enroll_stage_budget, &cancellation);
            let sample_count = recording.pcm.len();
            let encoded = enrollment.encode_with_checkpoint(
                recording.pcm,
                synth::ReferenceCleanup::default(),
                &|| budget.engine_checkpoint(),
            );
            budget.checkpoint()?;
            let (embedding, _) = encoded?;
            Some(HeldOutTarget {
                digest: recording.digest,
                sample_count,
                embedding,
            })
        }
        None => None,
    };
    check_cancelled(&cancellation)?;
    let score_identity = args.score_identity || held_out.is_some();
    let mut scorer = score_identity.then_some(enrollment);
    // Each excerpt from a source must be compared to the same target to measure the
    // effect of selection. Keep only the small whole-source embeddings for scoring.
    let mut baseline_embeddings = std::collections::BTreeMap::new();
    if score_identity && held_out.is_none() {
        for &(source_id, baseline_id) in &baselines {
            let control = prepared
                .iter()
                .find(|item| item.candidate.rank == baseline_id)
                .ok_or_else(|| {
                    FttsError::Generic("missing prepared whole-recording control".into())
                })?;
            baseline_embeddings.insert(source_id, control.pack.embedding.clone());
        }
    }
    let mut identity_scores = Vec::new();
    let loaded =
        synth::LoadedModel::load_with_checkpoint(&bundle, &|| cancellation.engine_checkpoint())?;
    check_cancelled(&cancellation)?;
    let engine = TtsEngine::from_process_environment()
        .map_err(|error| FttsError::Generic(format!("cannot start audition engine: {error}")))?;
    let plan = (args.mode == AuditionMode::Quick)
        .then(|| {
            synth::prepare_xvector_synthesis_with_policy(
                &loaded,
                &request,
                engine.admission_policy(),
            )
        })
        .transpose()?;
    let observer = |_: ftts_core::SynthesisEvent| {};
    let render = |embedding: &[f32]| {
        check_cancelled(&cancellation)?;
        let audio = synth::synthesize_prepared_xvector(
            &loaded,
            &engine,
            plan.as_ref().expect("QUICK audition has an x-vector plan"),
            embedding,
            seed,
            &cancellation.token,
            &observer,
            usize::from(settings.packet_frames.frames_per_packet()),
            None,
        )?;
        check_cancelled(&cancellation)?;
        complete_probe(audio)
    };
    let mean = args
        .compare_mean
        .then(|| selected_mean(&prepared))
        .transpose()?;
    let mut entries = Vec::with_capacity(prepared.len());
    let mut remaining = prepared.into_iter();
    while remaining.len() > 0 {
        let group: Vec<_> = remaining
            .by_ref()
            .take(usize::from(args.batch_size))
            .collect();
        let speakers: Vec<_> = group
            .iter()
            .map(|candidate| candidate.pack.embedding.as_slice())
            .collect();
        let probes = if args.mode == AuditionMode::Quality {
            render_quality_group(
                &loaded,
                &engine,
                &group,
                &request,
                seed,
                &cancellation,
                usize::from(settings.packet_frames.frames_per_packet()),
            )?
        } else if speakers.len() == 1 {
            vec![render(speakers[0])]
        } else {
            let packet_frames = usize::from(settings.packet_frames.frames_per_packet());
            let mut recordings: Vec<_> = (0..group.len())
                .map(|_| ProbeRecording::default())
                .collect();
            let started = std::time::Instant::now();
            let outcomes = synth::synthesize_prepared_xvectors_to(
                &loaded,
                &engine,
                plan.as_ref().expect("QUICK audition has an x-vector plan"),
                &speakers,
                seed,
                &cancellation.token,
                packet_frames,
                |index, samples, _| recordings[index].append(samples, started),
            )?;
            outcomes
                .into_iter()
                .zip(recordings)
                .map(|(outcome, recording)| {
                    let result = outcome.map_err(synth::engine_error)?;
                    complete_probe(synth::SynthesizedAudio::from_pcm_result(
                        request.language,
                        seed,
                        result.synthesis,
                        recording.samples,
                        recording.ttfa,
                        recording.audible,
                    ))
                })
                .collect::<Vec<_>>()
        };
        let mut first_error = None;
        for (candidate, audio) in group.into_iter().zip(probes) {
            check_cancelled(&cancellation)?;
            let audio = match audio {
                Ok(audio) => audio,
                Err(error) => {
                    first_error.get_or_insert(error);
                    continue;
                }
            };

            if let Some(encoder) = scorer.as_mut() {
                let budget = EnrollmentBudget::new(enroll_stage_budget, &cancellation);
                let id = candidate.candidate.rank;
                let reference = held_out
                    .as_ref()
                    .map(|target| &target.embedding)
                    .or_else(|| baseline_embeddings.get(&candidate.source_id))
                    .unwrap_or(&candidate.pack.embedding);
                let cosine =
                    audio
                        .speaker_cosine(encoder, reference, &budget)
                        .map_err(|error| {
                            if cancellation.was_tripped() {
                                FttsError::Cancelled("voice audition cancelled".into())
                            } else if matches!(&error, FttsError::BudgetTimeout(_)) {
                                error
                            } else {
                                FttsError::Input(format!(
                                    "cannot score audition candidate {id}: {error}"
                                ))
                            }
                        })?;
                identity_scores.push((id, cosine));
                check_cancelled(&cancellation)?;
            }
            entries.push(publish_candidate(&args.output_dir, candidate, audio)?);
        }
        if let Some(error) = first_error {
            return Err(error);
        }
    }
    check_cancelled(&cancellation)?;
    let mut report = completion_report(
        &sources,
        profile,
        seed,
        &request,
        args.export_references,
        entries,
    );
    if !args.reference_speaker.is_empty() {
        require_report_schema(&mut report, 10);
        for (source, name) in report["sources"]
            .as_array_mut()
            .expect("sources array")
            .iter_mut()
            .zip(&args.reference_speaker)
        {
            source["reference_speaker"] = json!(name);
        }
        report["limitations"][2] = json!(
            "Candidate isolation relies on the supplied RTTM speaker labels and overlap annotations."
        );
    }
    if args.whole_recording_baseline {
        add_baseline_comparison(&mut report, &baselines);
    }
    if score_identity {
        add_identity_comparison(&mut report, identity_scores, held_out.as_ref());
    }
    if let Some((members, pack)) = mean {
        let audio = render(&pack.embedding)?;
        let identity_score = if let Some(encoder) = scorer.as_mut() {
            let budget = EnrollmentBudget::new(enroll_stage_budget, &cancellation);
            let (reference, target) =
                mean_score_target(&pack.embedding, held_out.as_ref(), &baseline_embeddings)?;
            Some((reference, audio.speaker_cosine(encoder, &target, &budget)?))
        } else {
            None
        };
        check_cancelled(&cancellation)?;
        require_report_schema(&mut report, 9);
        report["mean_comparison"] =
            publish_mean(&args.output_dir, &members, &pack, audio, identity_score)?;
    }
    if args.mode == AuditionMode::Quality {
        add_quality_metadata(&mut report, args.reference_language());
        if !quality_selections.is_empty() {
            require_report_schema(&mut report, 8);
            report["source_selections"] = json!(quality_selections);
        }
    }
    if args.score_transcript {
        transcript_score::add_comparison(
            &mut report,
            args,
            &request,
            &cancellation,
            enroll_stage_budget,
        )?;
    }
    check_cancelled(&cancellation)?;
    let mut bytes = serde_json::to_vec_pretty(&report).map_err(|error| {
        FttsError::Generic(format!("cannot serialize audition report: {error}"))
    })?;
    bytes.push(b'\n');
    write_new(&args.output_dir.join(REPORT_NAME), &bytes)?;
    crate::write_json_line(stdout, &report)
}

/// Keep the exact staged reference alive through recognition and hash verification.
/// The closure is also the test seam for checking the actual WAV supplied to a helper.
fn recognize_clip(
    pcm: &[f32],
    language: Option<String>,
    recognize: impl FnOnce(&VerifierRequest) -> Result<VerifierResponse, String>,
) -> Result<(VerifierResponse, String), String> {
    let reference = crate::transcript_verifier::TemporaryReference::from_enrollment_pcm(pcm)?;
    let source = crate::reference_source::ReferenceSource::capture(reference.path())
        .map_err(|error| format!("cannot fingerprint audition reference: {error}"))?;
    let path = reference
        .path()
        .canonicalize()
        .map_err(|error| format!("cannot resolve audition reference: {error}"))?;
    let request = VerifierRequest {
        schema_version: VERIFIER_SCHEMA_VERSION,
        audio_path: path
            .to_str()
            .ok_or("recognizer JSON requires a UTF-8 reference path")?
            .to_owned(),
        sample_rate_hz: RATE,
        sample_count: pcm.len() as u64,
        transcript: String::new(),
        language,
    };
    let response = recognize(&request);
    let digest = source
        .verified_digest()
        .map_err(|error| format!("audition reference changed during recognition: {error}"))?;
    response.map(|response| (response, digest))
}

#[cfg(test)]
fn accept_quality_transcription(
    response: VerifierResponse,
    reference_sha256: String,
    speech_duration_s: f64,
    candidate: usize,
) -> Result<QualityTranscript, FttsError> {
    require_accepted_transcription(
        assess_quality_transcription(response, reference_sha256, speech_duration_s, candidate)?,
        candidate,
    )
}

fn require_accepted_transcription(
    attempt: RecognitionAttempt,
    candidate: usize,
) -> Result<QualityTranscript, FttsError> {
    match attempt {
        RecognitionAttempt::Accepted(transcript) => Ok(transcript),
        RecognitionAttempt::Rejected { reason, .. } => {
            Err(FttsError::EnrollmentQualityRefusal(format!(
                "candidate {candidate} cannot support QUALITY: {reason}; correct the recording/recognizer or explicitly choose --mode quick"
            )))
        }
    }
}

fn assess_quality_transcription(
    response: VerifierResponse,
    reference_sha256: String,
    speech_duration_s: f64,
    candidate: usize,
) -> Result<RecognitionAttempt, FttsError> {
    let assessment = assess_transcription(&response, speech_duration_s);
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
        )
    }) {
        // A broken response contract is not evidence about this particular clip.
        return Err(FttsError::EnrollmentQualityRefusal(format!(
            "candidate {candidate} recognizer returned invalid metadata: {reason}; selection stopped"
        )));
    }
    let transcript = QualityTranscript {
        text: response.recognized_transcript,
        reference_sha256,
        confidence: response.confidence,
        alignment_confidence: response.alignment_confidence,
        assessment,
    };
    if transcript.assessment.is_recognition_backed() {
        Ok(RecognitionAttempt::Accepted(transcript))
    } else {
        Ok(RecognitionAttempt::Rejected {
            evidence: transcript.evidence(),
            reason,
        })
    }
}

fn transcribe_candidate(
    args: &AuditionArgs,
    clip: &[f32],
    candidate: usize,
    budget: &EnrollmentBudget<'_>,
) -> Result<QualityTranscript, FttsError> {
    require_accepted_transcription(
        transcribe_candidate_attempt(args, clip, candidate, budget)?,
        candidate,
    )
}

fn transcribe_candidate_attempt(
    args: &AuditionArgs,
    clip: &[f32],
    candidate: usize,
    budget: &EnrollmentBudget<'_>,
) -> Result<RecognitionAttempt, FttsError> {
    budget.checkpoint()?;
    let helper = args.transcript_verifier.as_deref().ok_or_else(|| {
        FttsError::Usage("QUALITY auditions require --transcript-verifier".into())
    })?;
    let response = recognize_clip(clip, args.reference_language(), |request| {
        crate::transcript_verifier::verify(
            helper,
            request,
            std::time::Duration::from_millis(args.verifier_timeout_ms.unwrap_or(30_000))
                .min(budget.remaining()),
            &|| budget.stop_requested(),
        )
    });
    // A deadline or cancellation wins over helper failures and late responses;
    // neither can become a transcript-quality refusal or QUICK downgrade.
    budget.checkpoint()?;
    let (response, digest) = response.map_err(|message| {
        FttsError::EnrollmentQualityRefusal(format!(
            "candidate {candidate} recognition failed: {message}; QUALITY was not downgraded"
        ))
    })?;
    let speech_samples: usize = diagnostics::voice_activity_regions(clip)
        .into_iter()
        .map(|(start, end)| end - start)
        .sum();
    let accepted = assess_quality_transcription(
        response,
        digest,
        speech_samples as f64 / f64::from(RATE),
        candidate,
    );
    budget.checkpoint()?;
    accepted
}

fn encode_quality_reference(
    bundle: &synth::ModelBundle,
    mapped: Option<&ftts_artifacts::fttsq::MappedFttsq>,
    encoder: &mut Option<ftts_model_qwen::speech_encoder::SpeechEncoder>,
    pcm: &[f32],
    checkpoint: &dyn Fn() -> Result<(), ftts_core::EngineError>,
) -> Result<Vec<u32>, FttsError> {
    checkpoint().map_err(synth::engine_error)?;
    if encoder.is_none() {
        let loaded = match mapped {
            Some(mapped) => ftts_model_qwen::speech_encoder::SpeechEncoder::load_fttsq_mapped(
                mapped,
                &bundle.codec,
            ),
            None => bundle.load_speech_encoder(),
        }
        .map_err(|error| {
            FttsError::Input(format!(
                "cannot load QUALITY audition codec encoder: {error}"
            ))
        })?;
        *encoder = Some(loaded);
    }
    encoder
        .as_ref()
        .expect("codec encoder was initialized")
        .encode_24khz_pcm_with_checkpoint(pcm, checkpoint)
        .map_err(synth::engine_error)
}

fn attach_quality_identity(
    pack: &mut VoicePack,
    transcript: &QualityTranscript,
    codes: Vec<u32>,
) -> Result<(), FttsError> {
    if pack.profile == VoiceProfile::Minimal {
        return Err(FttsError::Usage(
            "QUALITY conditioning cannot be retained by a minimal voice pack".into(),
        ));
    }
    if !transcript.assessment.is_recognition_backed()
        || codes.is_empty()
        || !codes
            .len()
            .is_multiple_of(ftts_model_qwen::codec::CODEC_GROUPS)
        || codes
            .iter()
            .any(|&code| code >= ftts_model_qwen::codec::CODEBOOK_SIZE as u32)
    {
        return Err(FttsError::Input(
            "QUALITY audition requires accepted recognition and complete valid reference code frames"
                .into(),
        ));
    }
    pack.transcript = Some(transcript.text.clone());
    pack.codec_codes = Some(codes);
    Ok(())
}

fn quality_conditioning(
    candidate: &PreparedCandidate,
) -> Result<synth::VoiceConditioning, FttsError> {
    let bytes = serialize_voice_pack(&candidate.pack)
        .map_err(|error| FttsError::ArtifactFormat(error.to_string()))?;
    let voice = synth::VoiceConditioning::from_voice_pack(&bytes)?;
    if voice.is_xvector() {
        return Err(FttsError::Input(format!(
            "candidate {} is missing QUALITY ICL conditioning",
            candidate.candidate.rank,
        )));
    }
    Ok(voice)
}

fn render_quality_group(
    model: &synth::LoadedModel,
    engine: &TtsEngine,
    group: &[PreparedCandidate],
    request: &SynthesisRequest,
    seed: u64,
    cancellation: &CancelState,
    packet_frames: usize,
) -> Result<Vec<Result<CompleteProbe, FttsError>>, FttsError> {
    check_cancelled(cancellation)?;
    let voices = group
        .iter()
        .map(quality_conditioning)
        .collect::<Result<Vec<_>, _>>()?;
    let requests: Vec<_> = voices
        .iter()
        .map(|voice| synth::BatchSynthesisRequest {
            request,
            voice,
            seed,
            cancellation: cancellation.token.clone(),
            packet_frames,
        })
        .collect();
    let mut recordings: Vec<_> = group.iter().map(|_| ProbeRecording::default()).collect();
    let started = std::time::Instant::now();
    let outcomes = synth::synthesize_batch_to(
        model,
        engine,
        &requests,
        ftts_core::batching::BatchSchedulerConfig {
            policy: ftts_core::batching::BatchingPolicy::Throughput {
                max_batch_size: group.len(),
                queue_delay: std::time::Duration::ZERO,
            },
            max_admitted_streams: group.len(),
            ..Default::default()
        },
        |index, samples, _| recordings[index].append(samples, started),
    )?;
    check_cancelled(cancellation)?;
    Ok(outcomes
        .into_iter()
        .zip(recordings)
        .map(|(outcome, recording)| {
            let result = outcome?;
            complete_probe(synth::SynthesizedAudio::from_pcm_result(
                request.language,
                seed,
                result.synthesis,
                recording.samples,
                recording.ttfa,
                recording.audible,
            ))
        })
        .collect())
}

fn mean_score_target(
    mean: &[f32],
    held_out: Option<&HeldOutTarget>,
    baseline_embeddings: &std::collections::BTreeMap<usize, Vec<f32>>,
) -> Result<(&'static str, Vec<f32>), FttsError> {
    if let Some(target) = held_out {
        return Ok(("held_out_recording_embedding", target.embedding.clone()));
    }
    if baseline_embeddings.is_empty() {
        return Ok(("mean_conditioning_embedding", mean.to_vec()));
    }
    let controls: Vec<_> = baseline_embeddings.values().map(Vec::as_slice).collect();
    let target = identity::mean_embedding(&controls, mean.len())
        .map_err(|reason| FttsError::Input(reason.into()))?;
    Ok(("mean_whole_recording_embedding", target))
}

// Multi-source discovery gives the selected excerpt the source ID. A
// whole-recording control either aliases that excerpt or has a separate ID.
fn selected_mean(candidates: &[PreparedCandidate]) -> Result<(Vec<usize>, VoicePack), FttsError> {
    let (ids, members): (Vec<_>, Vec<_>) = candidates
        .iter()
        .filter(|c| c.candidate.rank == c.source_id)
        .map(|c| (c.candidate.rank, c.pack.clone()))
        .unzip();
    let pack = VoicePack::from_mean_members(members)
        .map_err(|error| FttsError::ArtifactFormat(error.to_string()))?;
    Ok((ids, pack))
}

fn publish_mean(
    directory: &Path,
    members: &[usize],
    pack: &VoicePack,
    CompleteProbe(audio): CompleteProbe,
    identity_score: Option<(&str, f64)>,
) -> Result<Value, FttsError> {
    let pack_file = "mean.ftvoice";
    let pack_bytes =
        serialize_voice_pack(pack).map_err(|error| FttsError::ArtifactFormat(error.to_string()))?;
    let vector_file = "mean.spk";
    let pcm_file = "mean.audition.wav";
    let pack_hash = write_new(&directory.join(pack_file), &pack_bytes)?;
    let vector_bytes: Vec<u8> = pack
        .embedding
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let vector_hash = write_new(&directory.join(vector_file), &vector_bytes)?;
    let audio_hash = write_new(
        &directory.join(pcm_file),
        &ftts_core::audio::encode_wav(&audio.pcm, RATE),
    )?;
    Ok(json!({
        "method": "equal_weight_arithmetic_mean_raw_xvectors",
        "member_candidates": members,
        "voice_pack": {"file": pack_file, "sha256": pack_hash},
        "speaker_vector": {"file": vector_file, "sha256": vector_hash},
        "audition": {
            "file": pcm_file, "sha256": audio_hash, "stop_reason": audio.stop_reason.as_str(),
            "codec_frames": audio.frames, "sample_count": audio.pcm.len(),
        },
        "identity_comparison": identity_score.map(|(reference, cosine)| json!({
            "reference": reference, "cosine": cosine, "metric": "qwen_speaker_encoder_cosine",
        })),
    }))
}

fn check_cancelled(state: &CancelState) -> Result<(), FttsError> {
    if state.was_tripped() {
        Err(FttsError::Cancelled("voice audition cancelled".to_owned()))
    } else {
        Ok(())
    }
}

fn read_verified_audio(
    path: &Path,
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
) -> Result<(String, Vec<f32>), FttsError> {
    let source =
        crate::reference_source::ReferenceSource::capture_with_checkpoint(path, checkpoint)?;
    let pcm = synth::decode_reference_audio_with_checkpoint(path, checkpoint)?;
    Ok((source.verified_digest()?, pcm))
}

fn read_source(
    path: &Path,
    source_id: usize,
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
) -> Result<(AuditionSource, Vec<f32>), FttsError> {
    let (source_hash, pcm) = read_verified_audio(path, checkpoint)?;
    Ok((
        AuditionSource {
            source_id,
            source_audio_sha256: source_hash,
            source_sample_count: pcm.len(),
        },
        pcm,
    ))
}

/// Preflight the entire multi-source selection before the caller loads encoders.
/// A source owns one clock across reading, all alternatives and its optional
/// explicit control. The accepted snapshots are bounded by the codec's limit.
fn preflight_quality_sources(
    args: &AuditionArgs,
    held_out: Option<&HeldOutRecording>,
    limit: std::time::Duration,
    cancellation: &CancelState,
    recognize: &mut impl FnMut(
        &[f32],
        usize,
        &EnrollmentBudget<'_>,
    ) -> Result<RecognitionAttempt, FttsError>,
) -> Result<Vec<VerifiedSource>, FttsError> {
    let mut verified = Vec::with_capacity(args.reference_audio.len());
    for (index, path) in args.reference_audio.iter().enumerate() {
        let source_id = index + 1;
        let budget = EnrollmentBudget::new(limit, cancellation);
        budget.checkpoint()?;
        let checkpoint = || budget.checkpoint();
        let captured =
            crate::reference_source::ReferenceSource::capture_with_checkpoint(path, &checkpoint);
        budget.checkpoint()?;
        let captured = captured?;
        let decoded = synth::decode_reference_audio_with_checkpoint(path, &checkpoint);
        budget.checkpoint()?;
        let pcm = decoded?;
        if let Some(target) = held_out {
            let distinct = target.require_distinct("", &pcm);
            budget.checkpoint()?;
            distinct?;
        }
        let discovered = args.discover_source(index, &pcm, &checkpoint);
        budget.checkpoint()?;
        let candidates = discovered?;
        let (selected, selection) = select_quality_candidate(
            &pcm,
            &candidates,
            source_id,
            &|| budget.checkpoint(),
            &mut |clip, candidate| recognize(clip, candidate.rank, &budget),
        )?;
        let mut clips = vec![selected];
        let mut selected_candidates = vec![clips[0].candidate];
        let baseline = if args.whole_recording_baseline {
            let id = include_whole_recording(
                &mut selected_candidates,
                pcm.len(),
                source_id,
                args.reference_audio.len(),
            );
            if let [_, control] = selected_candidates.as_slice() {
                let refusal = quality_clip_refusal(&pcm);
                budget.checkpoint()?;
                if let Some(reason) = refusal {
                    return Err(FttsError::EnrollmentQualityRefusal(format!(
                        "source {source_id} whole-recording control cannot support QUALITY: {reason}"
                    )));
                }
                // A control is requested explicitly and never rescues a refused
                // selected reference. It has no retry or QUICK downgrade.
                let attempt = recognize(&pcm, control.rank, &budget);
                budget.checkpoint()?;
                let transcription = require_accepted_transcription(attempt?, control.rank)?;
                clips.push(VerifiedClip {
                    candidate: *control,
                    pcm: pcm.clone(),
                    transcription,
                });
            }
            Some(id)
        } else {
            None
        };
        // Keep the original fingerprint alive through every helper invocation,
        // as well as independently verifying each staged excerpt's fingerprint.
        let digest = captured.verified_digest();
        budget.checkpoint()?;
        let source_audio_sha256 = digest?;
        if let Some(target) = held_out {
            let distinct = target.require_distinct(&source_audio_sha256, &pcm);
            budget.checkpoint()?;
            distinct?;
            for clip in &clips {
                let distinct = target.require_distinct(&source_audio_sha256, &clip.pcm);
                budget.checkpoint()?;
                distinct?;
            }
        }
        budget.checkpoint()?;
        verified.push(VerifiedSource {
            source: AuditionSource {
                source_id,
                source_audio_sha256,
                source_sample_count: pcm.len(),
            },
            clips,
            baseline,
            selection,
        });
    }
    Ok(verified)
}

fn quality_clip_refusal(clip: &[f32]) -> Option<String> {
    let limits = ftts_model_qwen::enrollment::limits(true);
    if clip.len() > limits.max_samples {
        return Some(
            "reference exceeds the thirty-second QUALITY limit; use a shorter recording".into(),
        );
    }
    if clip.len() < limits.min_samples {
        return Some("reference is too short for speaker encoding".into());
    }
    let dx = diagnostics::diagnose(clip, synth::reverb_time_s(clip).map(f64::from));
    unusable_reference_reason(&dx, clip.len())
}

/// The checkpoint seam makes the shared deadline deterministic in selection
/// tests. Production passes the same source budget used by every helper call.
fn select_quality_candidate(
    pcm: &[f32],
    candidates: &[Candidate],
    source_id: usize,
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
    recognize: &mut impl FnMut(&[f32], Candidate) -> Result<RecognitionAttempt, FttsError>,
) -> Result<(VerifiedClip, Value), FttsError> {
    let mut attempts = Vec::new();
    let mut reasons = Vec::new();
    for &candidate in candidates.iter().take(ReferenceSegment::MAX_CANDIDATES) {
        checkpoint()?;
        let clip = candidate.slice(pcm)?;
        let refusal = quality_clip_refusal(clip);
        checkpoint()?;
        let mut record = json!({
            "signal_rank": candidate.rank,
            "start_sample": candidate.start_sample,
            "end_sample": candidate.end_sample,
            "signal_score_bps": candidate.signal_score_bps,
        });
        if let Some(reason) = refusal {
            record["outcome"] = json!("refused_signal");
            record["reason"] = json!(reason);
            reasons.push(format!("rank {}: {reason}", candidate.rank));
            attempts.push(record);
            continue;
        }
        // Do not inspect an outer error's exit class: even a quality-refusal
        // error may describe broken helper I/O or a changed reference file.
        let attempt = recognize(clip, candidate);
        checkpoint()?;
        match attempt? {
            RecognitionAttempt::Accepted(transcription) => {
                record["outcome"] = json!("accepted");
                record["transcription"] = transcription.evidence();
                attempts.push(record);
                let selection = json!({
                    "source_id": source_id,
                    "candidate": source_id,
                    "policy": "first_recognition_backed_signal_candidate",
                    "selected_signal_rank": candidate.rank,
                    "maximum_attempts": ReferenceSegment::MAX_CANDIDATES,
                    "attempts": attempts,
                });
                let selected = VerifiedClip {
                    candidate: Candidate {
                        rank: source_id,
                        ..candidate
                    },
                    pcm: clip.to_vec(),
                    transcription,
                };
                checkpoint()?;
                return Ok((selected, selection));
            }
            RecognitionAttempt::Rejected { evidence, reason } => {
                record["outcome"] = json!("refused_transcription");
                record["transcription"] = evidence;
                record["reason"] = json!(reason);
                reasons.push(format!("rank {}: {reason}", candidate.rank));
                attempts.push(record);
            }
        }
    }
    checkpoint()?;
    Err(FttsError::EnrollmentQualityRefusal(format!(
        "source {source_id} has no recognition-backed QUALITY reference after {} ranked candidate(s): {}; no encoder was run for this selection and QUALITY was not downgraded",
        attempts.len(),
        reasons.join("; "),
    )))
}

// In a cross-recording comparison each source gets one vote. Use command-line
// order for stable names across different recordings and signal rank within one.
fn candidates_for_source(
    mut candidates: Vec<Candidate>,
    source_id: usize,
    compare_recordings: bool,
) -> Vec<Candidate> {
    if compare_recordings {
        candidates.truncate(1);
        candidates[0].rank = source_id;
    }
    candidates
}

/// Preserve existing IDs for every excerpt. In multi-source mode they occupy
/// 1..=source_count, so explicit controls use the following block of IDs.
fn include_whole_recording(
    candidates: &mut Vec<Candidate>,
    samples: usize,
    source_id: usize,
    source_count: usize,
) -> usize {
    if let Some(whole) = candidates
        .iter()
        .find(|c| c.start_sample == 0 && c.end_sample == samples)
    {
        return whole.rank;
    }
    let rank = if source_count == 1 {
        candidates.len() + 1
    } else {
        source_count + source_id
    };
    candidates.push(Candidate {
        rank,
        start_sample: 0,
        end_sample: samples,
        signal_score_bps: None,
    });
    rank
}

fn discover_candidates(
    pcm: &[f32],
    speaker_ranges: Option<&[std::ops::Range<usize>]>,
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
) -> Result<Vec<Candidate>, FttsError> {
    checkpoint()?;
    if pcm.is_empty() || pcm.iter().any(|sample| !sample.is_finite()) {
        return Err(FttsError::Input(
            "reference must contain nonempty, finite decoded audio".to_owned(),
        ));
    }
    let ranked = if let Some(ranges) = speaker_ranges {
        let selected = diarization::ranked(pcm, ranges, checkpoint)?;
        if selected.is_empty() {
            return Err(FttsError::EnrollmentQualityRefusal(
                "no usable exclusive reference excerpt of at least three seconds for the requested audition speaker".into(),
            ));
        }
        selected
    } else {
        segments::ranked_with_checkpoint(pcm, checkpoint)?
    };
    if ranked.is_empty() {
        return Ok(vec![Candidate {
            rank: 1,
            start_sample: 0,
            end_sample: pcm.len(),
            signal_score_bps: None,
        }]);
    }
    ranked
        .into_iter()
        .take(ReferenceSegment::MAX_CANDIDATES)
        .enumerate()
        .map(|(index, segment)| {
            let candidate = Candidate {
                rank: index + 1,
                start_sample: usize::try_from(segment.start_sample).map_err(|_| {
                    FttsError::Input("candidate start is too large for this platform".to_owned())
                })?,
                end_sample: usize::try_from(segment.end_sample).map_err(|_| {
                    FttsError::Input("candidate end is too large for this platform".to_owned())
                })?,
                signal_score_bps: Some(segment.score_bps),
            };
            candidate.slice(pcm)?;
            Ok(candidate)
        })
        .collect()
}

fn encode_reference(pcm: &[f32]) -> Result<Vec<u8>, FttsError> {
    ftts_core::audio::encode_reference_wav(pcm, RATE)
        .map_err(|error| FttsError::Input(format!("cannot preserve reference excerpt: {error}")))
}

fn package_candidate(
    profile: VoiceProfile,
    source_hash: &str,
    candidate: Candidate,
    embedding: Vec<f32>,
    cleaned_pcm: &[f32],
    dx: &diagnostics::AudioDiagnostics,
    cleanup: CleanupRecords,
) -> Result<VoicePack, FttsError> {
    let reference_audio = (profile == VoiceProfile::Portable)
        .then(|| encode_reference(cleaned_pcm))
        .transpose()?;
    Ok(assemble_enrollment_pack(AssemblePackInput {
        profile,
        consent: ConsentAttestation {
            attested: true,
            method: ConsentMethod::Flag,
        },
        language: None,
        transcript: None,
        speech_regions: diagnostics::voice_activity_regions(cleaned_pcm)
            .into_iter()
            .map(|(start, end)| (start as u64, end as u64))
            .collect(),
        diagnostics: mirror_diagnostics(dx),
        preprocessing: PreprocessingRecipe {
            target_sample_rate_hz: RATE,
            resampler: "lanczos6".to_owned(),
            // Alternatives remain in the report. Each independent pack names its
            // own selected interval, even when it was not the highest-ranked one.
            reference_segments: candidate.reference_segment().into_iter().collect(),
            denoise: cleanup.denoise,
            dereverb: cleanup.dereverb,
        },
        provenance: Provenance {
            engine: format!("ftts {}", env!("CARGO_PKG_VERSION")),
            source_audio_sha256: Some(source_hash.to_owned()),
            source_frames: None,
        },
        embedding,
        codec_codes: None,
        reference_audio,
    }))
}

// Make validation a prerequisite for both scoring and publishing; a partial utterance
// can otherwise look like a very good match to its reference.
struct CompleteProbe(synth::SynthesizedAudio);

#[derive(Default)]
struct ProbeRecording {
    samples: Vec<f32>,
    ttfa: Option<std::time::Duration>,
    audible: Option<std::time::Duration>,
}

impl ProbeRecording {
    fn append(
        &mut self,
        samples: &[f32],
        started: std::time::Instant,
    ) -> Result<(), ftts_core::GenerationError> {
        self.samples.try_reserve(samples.len()).map_err(|err| {
            ftts_core::GenerationError::new(format!("cannot retain audition PCM: {err}"))
        })?;
        self.samples.extend_from_slice(samples);
        let elapsed = started.elapsed();
        self.ttfa.get_or_insert(elapsed);
        if self.audible.is_none() && samples.iter().any(|s| s.abs() > synth::AUDIBLE_FLOOR) {
            self.audible = Some(elapsed);
        }
        Ok(())
    }
}

impl CompleteProbe {
    /// Reconstruct the normalized PCM16 samples in the audition WAV. Symphonia decodes
    /// signed 16-bit samples with a 2^-15 scale, including asymmetric full scale.
    fn playback_pcm(&self) -> Vec<f32> {
        self.0
            .pcm
            .iter()
            .map(|&sample| f32::from(ftts_core::audio::sample_to_i16(sample)) / 32_768.0)
            .collect()
    }

    fn speaker_cosine(
        &self,
        encoder: &mut synth::ReferenceEnrollment<'_>,
        conditioning: &[f32],
        budget: &EnrollmentBudget<'_>,
    ) -> Result<f64, FttsError> {
        let encoded = encoder.encode_with_checkpoint(
            self.playback_pcm(),
            synth::ReferenceCleanup::default(),
            &|| budget.engine_checkpoint(),
        );
        budget.checkpoint()?;
        let (embedding, _) = encoded?;
        let score = identity::speaker_cosine(&embedding, conditioning)
            .map_err(|reason| FttsError::Input(reason.to_string()));
        budget.checkpoint()?;
        score
    }
}

fn complete_probe(audio: synth::SynthesizedAudio) -> Result<CompleteProbe, FttsError> {
    // Do this before any pack/reference/audio write: a generated prefix is not a
    // completed audition, even if it contains many plausible-sounding samples.
    let audio = audio.into_complete()?;
    if audio.frames == 0
        || audio.pcm.is_empty()
        || audio.pcm.iter().any(|sample| !sample.is_finite())
        || audio
            .pcm
            .iter()
            .all(|&sample| ftts_core::audio::sample_to_i16(sample) == 0)
    {
        return Err(FttsError::Generic(
            "audition synthesis produced no finite, nonzero PCM16 audio".to_owned(),
        ));
    }
    Ok(CompleteProbe(audio))
}

fn publish_candidate(
    directory: &Path,
    candidate: PreparedCandidate,
    CompleteProbe(audio): CompleteProbe,
) -> Result<Value, FttsError> {
    let stem = format!("candidate-{}", candidate.candidate.rank);
    let pack_name = format!("{stem}.ftvoice");
    let audio_name = format!("{stem}.audition.wav");
    let pack_bytes = serialize_voice_pack(&candidate.pack)
        .map_err(|error| FttsError::ArtifactFormat(error.to_string()))?;
    // Reader validation also checks the serialized metadata; do not publish a
    // nominally written pack that a later --voice invocation cannot open.
    parse_voice_pack(&pack_bytes).map_err(|error| FttsError::ArtifactFormat(error.to_string()))?;
    let audio_bytes = ftts_core::audio::encode_wav(&audio.pcm, RATE);
    let pack_sha256 = write_new(&directory.join(&pack_name), &pack_bytes)?;
    let audio_sha256 = write_new(&directory.join(&audio_name), &audio_bytes)?;
    let reference = candidate
        .exported_reference
        .as_deref()
        .map(|bytes| {
            let name = format!("{stem}.reference.wav");
            let digest = write_new(&directory.join(&name), bytes)?;
            Ok::<Value, FttsError>(json!({
                "file": name,
                "sha256": digest,
                "stage": "decoded_source_before_cleanup",
            }))
        })
        .transpose()?;
    let mut entry = json!({
        "candidate": candidate.candidate.rank,
        "source_id": candidate.source_id,
        "source_interval": {
            "start_sample": candidate.candidate.start_sample,
            "end_sample": candidate.candidate.end_sample,
        },
        "signal_score_bps": candidate.candidate.signal_score_bps,
        "voice_pack": { "file": pack_name, "sha256": pack_sha256 },
        "audition": {
            "file": audio_name,
            "sha256": audio_sha256,
            "stop_reason": audio.stop_reason.as_str(),
            "codec_frames": audio.frames,
            "sample_count": audio.pcm.len(),
        },
        "reference": reference,
        "warnings": candidate.warnings,
    });
    if let Some(transcript) = candidate.transcription {
        entry["conditioning"] = json!("quality_icl");
        entry["transcription"] = transcript.evidence();
    }
    Ok(entry)
}

fn add_identity_comparison(
    report: &mut Value,
    mut scores: Vec<(usize, f64)>,
    held_out: Option<&HeldOutTarget>,
) {
    identity::rank_scores(&mut scores);
    let (version, reference) = if held_out.is_some() {
        (5, "held_out_recording_embedding")
    } else if report.get("whole_recording_baselines").is_some() {
        (4, "same_source_whole_recording_embedding")
    } else {
        (3, "candidate_conditioning_embedding")
    };
    require_report_schema(report, version);
    report["ranking"] = json!("source_signal_and_rendered_speaker_cosine");
    report["identity_comparison"] = json!({
        "metric": "qwen_speaker_encoder_cosine",
        "reference": reference,
        "probe": "complete_pcm16_audition_wav_no_cleanup",
        "interpretation": "Higher cosine means the model's speaker embeddings are closer. Listen to judge identity and naturalness.",
        "ranked_candidates": scores.into_iter().map(|(candidate, cosine)| {
            json!({ "candidate": candidate, "cosine": cosine })
        }).collect::<Vec<_>>(),
    });
    if let Some(target) = held_out {
        report["identity_comparison"]["held_out_recording"] = json!({
            "source_audio_sha256": target.digest,
            "sample_count": target.sample_count,
            "sample_rate_hz": RATE,
            "preprocessing": "decoded_mono_no_cleanup",
        });
    }
}

fn add_baseline_comparison(report: &mut Value, baselines: &[(usize, usize)]) {
    require_report_schema(report, 4);
    report["whole_recording_baselines"] = json!(
        baselines
            .iter()
            .map(|&(source_id, candidate)| {
                json!({ "source_id": source_id, "candidate": candidate })
            })
            .collect::<Vec<_>>()
    );
    report["candidate_order"] = json!("by_source_signal_rank_then_whole_recording");
}

fn add_quality_metadata(report: &mut Value, reference_language: Option<String>) {
    require_report_schema(report, 7);
    report["conditioning"] = json!("quality_icl");
    report["reference_language"] = json!(reference_language);
    report["limitations"][1] = json!(
        "QUALITY packs retain each recognizer's accepted transcript and same-signal codec tokens. Screening is not a listening-quality guarantee."
    );
}

fn require_report_schema(report: &mut Value, minimum: u64) {
    report["schema_version"] = json!(report["schema_version"].as_u64().unwrap_or(0).max(minimum));
}

fn probe_description(request: &SynthesisRequest, seed: u64) -> Value {
    let default_probe =
        request.text == PROBE_TEXT && request.language == SynthesisLanguage::English;
    let id = if default_probe {
        PROBE_ID.to_owned()
    } else {
        // Bind the identity to both text and target language. The NUL delimiters
        // separate a fixed vocabulary of policy fields from the terminal text.
        let identity = format!(
            "ftts-reference-audition-v1\0verbatim\0{}\0{}",
            request.language.as_str(),
            request.text
        );
        format!(
            "custom-reference-audition-v1-{}",
            sha256::hex_digest(identity.as_bytes())
        )
    };
    let mut probe = json!({
        "id": id,
        "text": request.text,
        "language": request.language.as_str(),
        "normalization": "verbatim",
        "seed": seed,
    });
    if !default_probe {
        probe["text_sha256"] = json!(sha256::hex_digest(request.text.as_bytes()));
    }
    probe
}

fn completion_report(
    sources: &[AuditionSource],
    profile: VoiceProfile,
    seed: u64,
    request: &SynthesisRequest,
    references_exported: bool,
    entries: Vec<Value>,
) -> Value {
    let mut report = json!({
        "schema_version": if sources.len() == 1 { 1 } else { 2 },
        "command": "voice audition",
        "status": "complete",
        "engine": format!("ftts {}", env!("CARGO_PKG_VERSION")),
        "conditioning": "quick_xvector",
        "voice_profile": profile.as_str(),
        "sources": sources.iter().map(|source| json!({
            "source_id": source.source_id,
            "source_audio_sha256": source.source_audio_sha256,
            "source_sample_count": source.source_sample_count,
        })).collect::<Vec<_>>(),
        "source_sample_rate_hz": RATE,
        "source_intervals": "decoded_mono_24000_hz_exclusive_end_before_cleanup",
        "references_exported": references_exported,
        "probe": probe_description(request, seed),
        "ranking": "signal_properties_only",
        "candidate_order": if sources.len() == 1 { "signal_rank" } else { "source_input_order" },
        "selected_candidate": Value::Null,
        "limitations": [
            "Signal scores do not measure synthesized speaker identity or naturalness; listen to choose.",
            "QUICK packs use x-vector conditioning without a transcript or ICL reference tokens.",
            "Candidate discovery does not separate multiple speakers.",
        ],
        "candidates": entries,
    });
    if request.text != PROBE_TEXT || request.language != SynthesisLanguage::English {
        require_report_schema(&mut report, 9);
    }
    // Existing single-source consumers read these top-level fields.
    if let [source] = sources {
        report["source_audio_sha256"] = json!(source.source_audio_sha256);
        report["source_sample_count"] = json!(source.source_sample_count);
    }
    report
}

fn require_new_destination(path: &Path) -> Result<(), FttsError> {
    match fs::symlink_metadata(path) {
        Ok(_) => Err(FttsError::Input(format!(
            "audition destination {} already exists; choose a new directory",
            path.display()
        ))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(FttsError::Input(format!(
            "cannot inspect audition destination {}: {error}",
            path.display()
        ))),
    }
}

fn create_output_directory(path: &Path) -> Result<(), FttsError> {
    let builder = fs::DirBuilder::new();
    #[cfg(unix)]
    let builder = {
        use std::os::unix::fs::DirBuilderExt;
        let mut builder = builder;
        builder.mode(0o700);
        builder
    };
    builder.create(path).map_err(|error| {
        FttsError::Input(format!(
            "cannot create new audition directory {} (its parent must exist): {error}",
            path.display()
        ))
    })
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<String, FttsError> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path).map_err(|error| {
        FttsError::Input(format!(
            "cannot create audition artifact {} without overwriting: {error}",
            path.display()
        ))
    })?;
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(|error| {
            FttsError::Input(format!(
                "cannot finish audition artifact {}: {error}; partial files were retained",
                path.display()
            ))
        })?;
    Ok(sha256::hex_digest(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ftts_artifacts::voice::SPEAKER_EMBEDDING_LEN;
    use ftts_core::admission::StopReason;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn scratch_directory(label: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "ftts-audition-{label}-{}-{nonce}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        // Test artifacts are intentionally retained; this repository forbids deletion.
        create_output_directory(&path).expect("new test directory");
        path
    }

    fn prepared(profile: VoiceProfile, export: bool) -> PreparedCandidate {
        let pcm = vec![0.125; 1_920];
        let dx = diagnostics::diagnose(&pcm, None);
        let candidate = Candidate {
            rank: 2,
            start_sample: 144_000,
            end_sample: 145_920,
            signal_score_bps: Some(7_500),
        };
        PreparedCandidate {
            source_id: 1,
            candidate,
            pack: package_candidate(
                profile,
                &"a".repeat(64),
                candidate,
                vec![0.01; SPEAKER_EMBEDDING_LEN],
                &pcm,
                &dx,
                CleanupRecords::default(),
            )
            .expect("candidate pack"),
            warnings: vec!["fixture warning".to_owned()],
            exported_reference: export.then(|| encode_reference(&pcm).expect("reference WAV")),
            transcription: None,
        }
    }

    fn rendered(stop_reason: StopReason) -> synth::SynthesizedAudio {
        synth::SynthesizedAudio {
            stop_reason,
            frame_limit: 16,
            utterance_start: ftts_core::UtteranceStart::Fresh,
            normalization: None,
            seed: 17,
            language: ftts_core::SynthesisLanguage::English,
            sampling_mode: ftts_model_qwen::sampler::SamplingMode::Production,
            frames: 1,
            prepared_token_count: 10,
            pcm: vec![0.125; 1_920],
            ttfa: None,
            ttfa_audible: None,
        }
    }

    fn parse_args(extra: &[&str]) -> AuditionArgs {
        use clap::Parser;
        let mut argv = vec![
            "ftts",
            "voice",
            "audition",
            "reference.wav",
            "--output-dir",
            "unused-quality-audition-output",
            "--consent-attest",
        ];
        argv.extend_from_slice(extra);
        let cli = crate::Cli::try_parse_from(argv).expect("audition arguments");
        let crate::Command::Voice(crate::VoiceArgs {
            command: crate::VoiceCommand::Audition(args),
        }) = cli.command
        else {
            panic!("expected audition command");
        };
        args
    }

    fn default_probe() -> SynthesisRequest {
        parse_args(&[]).probe_request()
    }

    #[cfg(unix)]
    #[test]
    fn probe_scorer_ranks_published_wavs_including_mean_without_revealing_probe_text() {
        use std::os::unix::fs::PermissionsExt;
        use std::time::Duration;

        let dir = scratch_directory("probe-recognition");
        let helper = dir.join("recognizer.sh");
        fs::write(
            &helper,
            r#"#!/bin/sh
read -r request
case "$request" in *'"transcript":""'*) ;; *) exit 1 ;; esac
case "$request" in *'"language":"french"'*) ;; *) exit 2 ;; esac
case "$request" in *'"sample_count":1920'*) ;; *) exit 3 ;; esac
case "$request" in
    *'mean.audition.wav'*) heard="bonjour tout le monde" ;;
    *'candidate-2.audition.wav'*) heard="bonjour monde" ;;
    *) exit 4 ;;
esac
printf '{"schema_version":1,"recognized_transcript":"%s","confidence":0.94}\n' "$heard"
"#,
        )
        .unwrap();
        fs::set_permissions(&helper, fs::Permissions::from_mode(0o700)).unwrap();
        let mut args = parse_args(&[
            "--score-transcript",
            "--transcript-verifier",
            helper.to_str().unwrap(),
            "--reference-language",
            "german",
            "--probe-language",
            "fr",
            "--probe-text",
            "Bonjour tout le monde!",
        ]);
        args.validate().unwrap();
        args.output_dir = dir.clone();
        let probe = args.probe_request();
        let pack = prepared(VoiceProfile::Private, false);
        let mean_pack = pack.pack.clone();
        let rendered = || complete_probe(rendered(StopReason::EndOfSpeech)).unwrap();
        let entry = publish_candidate(&dir, pack, rendered()).unwrap();
        let mean = publish_mean(&dir, &[1, 2], &mean_pack, rendered(), None).unwrap();
        let mut report =
            json!({"schema_version": 9, "candidates": [entry], "mean_comparison": mean});
        let cancellation = CancelState::new();
        transcript_score::add_comparison(
            &mut report,
            &args,
            &probe,
            &cancellation,
            Duration::from_secs(4),
        )
        .unwrap();
        assert_eq!(report["schema_version"], 11);
        let ranking = &report["transcript_comparison"]["ranked_probes"];
        assert_eq!(ranking[0]["file"], "mean.audition.wav");
        assert_eq!(ranking[0]["unit_error_rate"], 0.0);
        assert_eq!(ranking[1]["deletions"], 2);
        assert_eq!(ranking[1]["unit_error_rate"], 0.5);
        assert_eq!(
            ranking[1]["sha256"],
            report["candidates"][0]["audition"]["sha256"]
        );
        // A replaced rendering cannot inherit the score of its original artifact.
        fs::write(dir.join("candidate-2.audition.wav"), b"different").unwrap();
        assert!(
            transcript_score::add_comparison(
                &mut report,
                &args,
                &probe,
                &cancellation,
                Duration::from_secs(4),
            )
            .unwrap_err()
            .to_string()
            .contains("changed since synthesis")
        );
    }

    #[test]
    fn custom_probe_language_is_independent_of_reference_language_and_normalization() {
        let text = "朝の光が部屋いっぱいに広がりました。次の文を読んでください。";
        let args = parse_args(&[
            "--probe-text",
            text,
            "--probe-language",
            "ja",
            "--reference-language",
            "french",
        ]);
        args.validate().unwrap();
        let request = args.probe_request();
        assert_eq!(request.text, text);
        assert_eq!(request.language, SynthesisLanguage::Japanese);
        assert_eq!(
            request.normalization_options,
            NormalizationOptions::default()
        );
        let mut report = completion_report(&[], VoiceProfile::Private, 17, &request, false, vec![]);
        add_baseline_comparison(&mut report, &[(1, 2)]);
        add_identity_comparison(&mut report, vec![(2, 0.8)], None);
        add_quality_metadata(&mut report, args.reference_language());
        require_report_schema(&mut report, 8);
        assert_eq!(report["schema_version"], 9);
        assert_eq!(report["probe"]["text"], text);
        assert_eq!(report["probe"]["language"], "japanese");
        assert_eq!(report["probe"]["normalization"], "verbatim");
        assert_eq!(report["reference_language"], "french");
        assert_eq!(
            report["probe"]["text_sha256"],
            sha256::hex_digest(text.as_bytes())
        );
        assert_eq!(report["whole_recording_baselines"][0]["candidate"], 2);
        assert_eq!(
            report["identity_comparison"]["ranked_candidates"][0]["candidate"],
            2
        );
    }

    #[test]
    fn probe_identity_binds_text_and_language_and_preserves_the_default_comparison() {
        let original = default_probe();
        assert_eq!(
            probe_description(&original, 17),
            json!({
                "id": PROBE_ID, "text": PROBE_TEXT, "language": "english",
                "normalization": "verbatim", "seed": 17,
            })
        );
        let text = "Please say this name clearly.";
        let custom = parse_args(&["--probe-text", text]).probe_request();
        let described = probe_description(&custom, 17);
        assert_eq!(described, probe_description(&custom, 17));
        assert_eq!(described["id"], probe_description(&custom, 99)["id"]);
        assert_ne!(described["seed"], probe_description(&custom, 99)["seed"]);
        for changed in [
            parse_args(&["--probe-text", "Please say that name clearly."]).probe_request(),
            parse_args(&["--probe-text", text, "--probe-language", "auto"]).probe_request(),
        ] {
            assert_ne!(described["id"], probe_description(&changed, 17)["id"]);
        }
        for language in SynthesisLanguage::ALL {
            let args = parse_args(&["--probe-text", text, "--probe-language", language.as_str()]);
            args.validate_probe().unwrap();
            assert_eq!(args.probe_request().language, language);
        }
    }

    #[test]
    fn invalid_probe_refuses_before_destination_or_model_work() {
        let directory = scratch_directory("invalid-probe");
        let oversized = "é".repeat(MAX_PROBE_TEXT_BYTES / 2 + 1);
        for extra in [
            vec!["--probe-text", " \n\t"],
            vec!["--probe-text", oversized.as_str()],
            vec!["--probe-language", "japanese"],
            vec!["--probe-language", "auto"],
        ] {
            let mut args = parse_args(&extra);
            args.output_dir = directory.clone();
            args.model = Some(directory.join("missing-model"));
            assert!(matches!(args.validate(), Err(FttsError::Usage(_))));
            assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
        }
        let boundary = "é".repeat(MAX_PROBE_TEXT_BYTES / 2);
        parse_args(&["--probe-text", &boundary])
            .validate_probe()
            .unwrap();
    }

    fn recognized(text: &str) -> VerifierResponse {
        VerifierResponse {
            schema_version: VERIFIER_SCHEMA_VERSION,
            recognized_transcript: text.into(),
            confidence: 0.98,
            alignment_confidence: Some(0.95),
        }
    }

    fn quality_transcript(text: &str) -> QualityTranscript {
        accept_quality_transcription(recognized(text), "b".repeat(64), 3.0, 2).unwrap()
    }

    fn retry_recording() -> Vec<f32> {
        (0..12 * RATE as usize)
            .map(|sample| {
                let second = sample / RATE as usize;
                let phase = sample % RATE as usize;
                if phase < 16_800 {
                    let frequency = 160.0 + second as f32 * 11.0;
                    0.25 * (sample as f32 * frequency * std::f32::consts::TAU / RATE as f32).sin()
                } else {
                    0.0
                }
            })
            .collect()
    }

    fn retry_candidates() -> Vec<Candidate> {
        (0..3)
            .map(|index| Candidate {
                rank: index + 1,
                start_sample: index * 3 * RATE as usize,
                end_sample: (index * 3 + 6) * RATE as usize,
                signal_score_bps: Some(9_000 - index as u16 * 100),
            })
            .collect()
    }

    fn refused_recognition() -> RecognitionAttempt {
        let mut response = recognized("Unreliable first candidate text.");
        response.confidence = 0.2;
        assess_quality_transcription(response, "a".repeat(64), 4.0, 1).unwrap()
    }

    #[test]
    fn quality_selection_retries_ranked_content_refusal_and_keeps_exact_accepted_identity() {
        let pcm = retry_recording();
        let candidates = retry_candidates();
        let accepted_text = "  Keep only these accepted words.\n";
        let rejected_text = "Unreliable first candidate text.";
        let mut seen = Vec::new();
        let mut staged_paths = Vec::new();
        let (selected, selection) =
            select_quality_candidate(&pcm, &candidates, 3, &|| Ok(()), &mut |clip, candidate| {
                seen.push(candidate.rank);
                let (response, digest) = recognize_clip(clip, None, |request| {
                    staged_paths.push(PathBuf::from(&request.audio_path));
                    let decoded = synth::decode_reference_audio(Path::new(&request.audio_path))
                        .expect("actual staged candidate WAV");
                    assert_eq!(
                        decoded
                            .iter()
                            .map(|sample| sample.to_bits())
                            .collect::<Vec<_>>(),
                        clip.iter()
                            .map(|sample| sample.to_bits())
                            .collect::<Vec<_>>(),
                    );
                    assert_eq!(request.sample_count as usize, clip.len());
                    assert!(request.transcript.is_empty());
                    let mut response = recognized(if candidate.rank == 1 {
                        rejected_text
                    } else {
                        accepted_text
                    });
                    if candidate.rank == 1 {
                        response.confidence = 0.2;
                    }
                    Ok(response)
                })
                .map_err(FttsError::Input)?;
                assess_quality_transcription(response, digest, 4.0, candidate.rank)
            })
            .unwrap();
        assert_eq!(seen, vec![1, 2]);
        assert_eq!(selected.candidate.rank, 3, "source ID is stable");
        assert_eq!(selected.candidate.start_sample, candidates[1].start_sample);
        assert_eq!(selected.pcm, candidates[1].slice(&pcm).unwrap());
        assert_eq!(selected.transcription.text, accepted_text);
        let exact_hash = sha256::hex_digest(&encode_reference(&selected.pcm).unwrap());
        assert_eq!(selected.transcription.reference_sha256, exact_hash);
        assert_eq!(selection["selected_signal_rank"], 2);
        assert_eq!(selection["attempts"].as_array().unwrap().len(), 2);
        assert_eq!(selection["attempts"][0]["outcome"], "refused_transcription");
        assert_eq!(selection["attempts"][1]["outcome"], "accepted");
        assert_eq!(
            selection["attempts"][1]["transcription"]["reference_sha256"],
            exact_hash
        );
        assert_ne!(
            selection["attempts"][0]["transcription"]["reference_sha256"],
            selection["attempts"][1]["transcription"]["reference_sha256"],
        );
        let metadata = serde_json::to_string(&selection).unwrap();
        assert!(!metadata.contains(accepted_text.trim()));
        assert!(!metadata.contains(rejected_text));
        assert!(staged_paths.iter().all(|path| !path.exists()));

        let mut pack = package_candidate(
            VoiceProfile::Private,
            &"c".repeat(64),
            selected.candidate,
            vec![0.01; SPEAKER_EMBEDDING_LEN],
            &selected.pcm,
            &diagnostics::diagnose(&selected.pcm, None),
            CleanupRecords::default(),
        )
        .unwrap();
        attach_quality_identity(&mut pack, &selected.transcription, vec![1; 16]).unwrap();
        assert_eq!(pack.transcript.as_deref(), Some(accepted_text));
        assert!(pack.reference_audio.is_none());
        let interval = &pack.preprocessing.as_ref().unwrap().reference_segments[0];
        assert_eq!(interval.start_sample, candidates[1].start_sample as u64);
        assert_eq!(interval.end_sample, candidates[1].end_sample as u64);
    }

    #[test]
    fn quality_selection_stops_after_three_content_refusals() {
        let pcm = retry_recording();
        let mut candidates = retry_candidates();
        candidates.push(Candidate {
            rank: 4,
            ..candidates[0]
        });
        let mut calls = 0;
        let error = select_quality_candidate(&pcm, &candidates, 2, &|| Ok(()), &mut |_, _| {
            calls += 1;
            Ok(refused_recognition())
        })
        .err()
        .expect("all ranked candidates were refused");
        assert_eq!(calls, 3);
        assert_eq!(error.exit_code().as_u8(), 8);
        assert!(error.to_string().contains("source 2"));
        assert!(error.to_string().contains("3 ranked candidate(s)"));
        assert!(error.to_string().contains("QUALITY was not downgraded"));
    }

    #[test]
    fn quality_selection_never_retries_transport_or_invalid_response_metadata() {
        let pcm = retry_recording();
        let candidates = retry_candidates();
        for failure in ["transport", "confidence", "schema"] {
            let mut calls = 0;
            let error =
                select_quality_candidate(&pcm, &candidates, 1, &|| Ok(()), &mut |_, candidate| {
                    calls += 1;
                    if failure == "transport" {
                        // The same outward error class as a content refusal is
                        // deliberately fatal; selection must not match on it.
                        return Err(FttsError::EnrollmentQualityRefusal(
                            "staged reference changed during recognition".into(),
                        ));
                    }
                    let mut response = recognized("Please read this clearly.");
                    if failure == "confidence" {
                        response.confidence = 1.2;
                    } else {
                        response.schema_version += 1;
                    }
                    assess_quality_transcription(response, "a".repeat(64), 4.0, candidate.rank)
                })
                .err()
                .expect("operational failure must abort selection");
            assert_eq!(calls, 1, "{failure}");
            assert_eq!(error.exit_code().as_u8(), 8);
        }
    }

    #[test]
    fn quality_selection_keeps_one_deadline_across_attempts_and_cancellation_wins() {
        use std::cell::Cell;
        use std::time::{Duration, Instant};
        let pcm = retry_recording();
        let candidates = retry_candidates();
        for cancel in [false, true] {
            for return_failure in [false, true] {
                let cancellation = CancelState::new();
                let start = Instant::now();
                let now = Cell::new(start);
                let budget =
                    EnrollmentBudget::started_at(Duration::from_secs(1), &cancellation, start);
                let mut calls = 0;
                let error = select_quality_candidate(
                    &pcm,
                    &candidates,
                    1,
                    &|| budget.checkpoint_at(now.get()),
                    &mut |_, _| {
                        calls += 1;
                        now.set(start + Duration::from_secs(1));
                        if cancel {
                            cancellation.token.cancel();
                        }
                        if return_failure {
                            Err(FttsError::Input("late helper I/O failure".into()))
                        } else {
                            Ok(refused_recognition())
                        }
                    },
                )
                .err()
                .expect("a stopped source must not try another excerpt");
                assert_eq!(calls, 1);
                assert_eq!(error.exit_code().as_u8(), if cancel { 6 } else { 5 });
                assert_eq!(cancellation.was_tripped(), cancel);
            }
        }
    }

    #[test]
    fn quality_multisource_preflight_rejects_a_later_source_before_output_or_model_work() {
        let directory = scratch_directory("quality-source-refusals");
        let pcm = retry_recording();
        let candidates_per_source = discover_candidates(&pcm, None, &|| Ok(())).unwrap().len();
        let mut args = parse_args(&["--mode", "quality", "--transcript-verifier", "/unused"]);
        args.output_dir = directory.join("auditions");
        args.reference_audio = vec![directory.join("one.wav"), directory.join("two.wav")];
        for path in &args.reference_audio {
            fs::write(path, encode_reference(&pcm).unwrap()).unwrap();
        }
        let cancellation = CancelState::new();
        let mut calls = 0;
        let error = preflight_quality_sources(
            &args,
            None,
            std::time::Duration::from_secs(30),
            &cancellation,
            &mut |_, _, _| {
                calls += 1;
                Ok(if calls == 1 {
                    RecognitionAttempt::Accepted(quality_transcript("Please read this clearly."))
                } else {
                    refused_recognition()
                })
            },
        )
        .err()
        .expect("the second source has no accepted candidate");
        assert_eq!(calls, 1 + candidates_per_source);
        assert_eq!(error.exit_code().as_u8(), 8);
        assert!(error.to_string().contains("source 2"));
        assert!(!args.output_dir.exists());
    }

    #[test]
    fn diarized_multisource_audition_passes_only_selected_samples_to_recognition() {
        let dir = scratch_directory("exclusive-audition");
        let mut args = parse_args(&[
            "second.wav",
            "--mode",
            "quality",
            "--transcript-verifier",
            "/unused",
            "--reference-rttm",
            "one.rttm",
            "--reference-speaker",
            "guest",
            "--reference-rttm",
            "two.rttm",
            "--reference-speaker",
            "B",
        ]);
        args.output_dir = dir.join("auditions");
        args.reference_audio = vec![dir.join("one.wav"), dir.join("two.wav")];
        args.reference_rttm = vec![dir.join("one.rttm"), dir.join("two.rttm")];
        args.validate().unwrap();
        let pcm = retry_recording();
        fs::write(&args.reference_audio[0], encode_reference(&pcm).unwrap()).unwrap();
        let quieter: Vec<_> = pcm.iter().map(|value| value * 0.7).collect();
        fs::write(
            &args.reference_audio[1],
            encode_reference(&quieter).unwrap(),
        )
        .unwrap();
        fs::write(
            &args.reference_rttm[0],
            concat!(
                "SPEAKER one 1 4 8 <NA> <NA> guest <NA> <NA>\n",
                "SPEAKER one 1 0 8 <NA> <NA> host <NA> <NA>\n",
            ),
        )
        .unwrap();
        fs::write(
            &args.reference_rttm[1],
            concat!(
                "SPEAKER two 1 0 10 <NA> <NA> B <NA> <NA>\n",
                "SPEAKER two 1 5 7 <NA> <NA> A <NA> <NA>\n",
            ),
        )
        .unwrap();
        let rate = RATE as usize;
        let expected = [8 * rate..12 * rate, 0..5 * rate];
        let mut selected = Vec::new();
        for (index, interval) in expected.iter().enumerate() {
            let decoded = synth::decode_reference_audio(&args.reference_audio[index]).unwrap();
            let clips = args.discover_source(index, &decoded, &|| Ok(())).unwrap();
            assert_eq!(clips.len(), 1);
            assert_eq!(clips[0].start_sample..clips[0].end_sample, *interval);
            selected.push(decoded[interval.clone()].to_vec());
        }
        let mut calls = 0;
        let verified = preflight_quality_sources(
            &args,
            None,
            std::time::Duration::from_secs(30),
            &CancelState::new(),
            &mut |clip, _, _| {
                assert_eq!(clip, &selected[calls]);
                calls += 1;
                Ok(RecognitionAttempt::Accepted(quality_transcript(
                    "Please read this clearly.",
                )))
            },
        )
        .unwrap();
        assert_eq!(calls, 2);
        for (source, expected) in verified.iter().zip(&selected) {
            assert_eq!(source.clips.len(), 1);
            assert_eq!(&source.clips[0].pcm, expected);
        }
        assert!(!args.output_dir.exists());
        fs::write(
            &args.reference_rttm[0],
            concat!(
                "SPEAKER one 1 4 8 <NA> <NA> guest <NA> <NA>\n",
                "SPEAKER one 1 0 12 <NA> <NA> host <NA> <NA>\n",
            ),
        )
        .unwrap();
        let error = preflight_quality_sources(
            &args,
            None,
            std::time::Duration::from_secs(30),
            &CancelState::new(),
            &mut |_, _, _| panic!("mixed audio reached the recognizer"),
        )
        .err()
        .unwrap();
        assert!(matches!(error, FttsError::EnrollmentQualityRefusal(_)));
        args.whole_recording_baseline = true;
        assert!(matches!(args.validate(), Err(FttsError::Usage(_))));
        args.whole_recording_baseline = false;
        args.reference_speaker.pop();
        assert!(matches!(args.validate(), Err(FttsError::Usage(_))));
    }

    #[test]
    fn quality_multisource_controls_are_separate_and_source_changes_abort_selection() {
        let directory = scratch_directory("quality-source-controls");
        let pcm = retry_recording();
        let mut args = parse_args(&["--mode", "quality", "--transcript-verifier", "/unused"]);
        args.reference_audio = vec![directory.join("one.wav"), directory.join("two.wav")];
        args.whole_recording_baseline = true;
        for path in &args.reference_audio {
            fs::write(path, encode_reference(&pcm).unwrap()).unwrap();
        }
        let cancellation = CancelState::new();
        let mut seen = Vec::new();
        let verified = preflight_quality_sources(
            &args,
            None,
            std::time::Duration::from_secs(30),
            &cancellation,
            &mut |clip, candidate, _| {
                seen.push((candidate, clip.len()));
                Ok(RecognitionAttempt::Accepted(quality_transcript(
                    "Please read this clearly.",
                )))
            },
        )
        .unwrap();
        assert_eq!(verified.len(), 2);
        assert_eq!(verified[0].clips.len(), 2);
        assert_eq!(verified[1].clips.len(), 2);
        assert_eq!(verified[0].baseline, Some(3));
        assert_eq!(verified[1].baseline, Some(4));
        assert_eq!(verified[0].clips[0].candidate.rank, 1);
        assert_eq!(verified[1].clips[0].candidate.rank, 2);
        assert_eq!(seen[1], (3, pcm.len()));
        assert_eq!(seen[3], (4, pcm.len()));
        assert!(seen[0].1 < pcm.len());
        assert!(seen[2].1 < pcm.len());

        args.whole_recording_baseline = false;
        let mut calls = 0;
        let error = preflight_quality_sources(
            &args,
            None,
            std::time::Duration::from_secs(30),
            &cancellation,
            &mut |_, _, _| {
                calls += 1;
                let path = &args.reference_audio[0];
                let mut bytes = fs::read(path).unwrap();
                *bytes.last_mut().unwrap() ^= 1;
                fs::write(path, bytes).unwrap();
                Ok(RecognitionAttempt::Accepted(quality_transcript(
                    "Please read this clearly.",
                )))
            },
        )
        .err()
        .expect("source mutation must not acquire the old PCM's provenance");
        assert_eq!(calls, 1);
        assert!(error.to_string().contains("changed during enrollment"));
    }

    #[test]
    fn quality_preflight_requires_recognition_and_refuses_incompatible_outputs() {
        let directory = scratch_directory("quality-preflight");
        let mut args = parse_args(&[]);
        args.output_dir = directory.join("new-results");
        assert_eq!(args.mode, AuditionMode::Quick);
        args.validate().unwrap();
        args.validate_profile(VoicePackProfile::Minimal).unwrap();
        args.mode = AuditionMode::Quality;
        assert!(
            args.validate()
                .unwrap_err()
                .to_string()
                .contains("--transcript-verifier")
        );
        args.transcript_verifier = Some(directory.join("unused-recognizer"));
        args.validate().unwrap();
        args.validate_profile(VoicePackProfile::Private).unwrap();
        args.validate_profile(VoicePackProfile::Portable).unwrap();
        assert!(matches!(
            args.validate_profile(VoicePackProfile::Minimal),
            Err(FttsError::Usage(_)),
        ));
        args.reference_audio.push("second.wav".into());
        args.compare_mean = true;
        assert!(
            args.validate()
                .unwrap_err()
                .to_string()
                .contains("no single ICL")
        );
        args.compare_mean = false;
        args.mode = AuditionMode::Quick;
        assert!(
            args.validate()
                .unwrap_err()
                .to_string()
                .contains("--mode quality")
        );
        assert_eq!(fs::read_dir(directory).unwrap().count(), 0);

        let args = parse_args(&[
            "--mode",
            "quality",
            "--transcript-verifier",
            "recognizer",
            "--reference-language",
            "FR",
            "--verifier-timeout-ms",
            "1200",
        ]);
        assert_eq!(args.reference_language().as_deref(), Some("french"));
        assert_eq!(args.verifier_timeout_ms, Some(1200));
        let args = parse_args(&["--reference-language", "auto"]);
        assert_eq!(args.reference_language(), None);
    }

    #[test]
    fn recognizer_receives_exact_candidate_samples_and_source_bound_request() {
        let source = [0.9, 0.8, 0.0, -0.0, -0.987_654_3, f32::MIN_POSITIVE, 0.7];
        let candidate = Candidate {
            rank: 2,
            start_sample: 2,
            end_sample: 6,
            signal_score_bps: Some(8_000),
        };
        let clip = candidate.slice(&source).unwrap();
        let mut staged_path = PathBuf::new();
        let (response, hash) = recognize_clip(clip, Some("french".into()), |request| {
            assert_eq!(request.schema_version, VERIFIER_SCHEMA_VERSION);
            assert_eq!(request.sample_count, 4);
            assert_eq!(request.sample_rate_hz, RATE);
            assert_eq!(request.language.as_deref(), Some("french"));
            assert!(request.transcript.is_empty());
            staged_path = PathBuf::from(&request.audio_path);
            assert!(staged_path.is_absolute());
            let decoded = synth::decode_reference_audio(&staged_path).unwrap();
            assert_eq!(
                decoded.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
                clip.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
            );
            Ok(recognized("Les mots exacts. "))
        })
        .unwrap();
        assert_eq!(response.recognized_transcript, "Les mots exacts. ");
        assert_eq!(hash, sha256::hex_digest(&encode_reference(clip).unwrap()));
        assert!(
            !staged_path.exists(),
            "private reference outlived its request"
        );
    }

    #[test]
    fn recognition_refuses_changed_staged_audio_and_releases_failed_requests() {
        let pcm = [0.1, 0.2, 0.3];
        let mut changed_path = PathBuf::new();
        let result = recognize_clip(&pcm, None, |request| {
            changed_path = PathBuf::from(&request.audio_path);
            let mut bytes = fs::read(&changed_path).unwrap();
            *bytes.last_mut().unwrap() ^= 1;
            fs::write(&changed_path, bytes).unwrap();
            Ok(recognized("A response cannot authorize changed audio."))
        });
        assert!(result.unwrap_err().contains("changed during recognition"));
        assert!(!changed_path.exists());
        let mut failed_path = PathBuf::new();
        let failure = recognize_clip(&pcm, None, |request| {
            failed_path = PathBuf::from(&request.audio_path);
            Err("recognizer unavailable".into())
        })
        .unwrap_err();
        assert!(failure.contains("recognizer unavailable"));
        assert!(!failed_path.exists());
    }

    #[test]
    fn quality_screening_refuses_invalid_recognition_without_quick_fallback() {
        let mut low = recognized("Please read this clearly.");
        low.confidence = 0.2;
        let mut unaligned = recognized("Please read this clearly.");
        unaligned.alignment_confidence = Some(0.1);
        let mut wrong_version = recognized("Please read this clearly.");
        wrong_version.schema_version += 1;
        let mut nonfinite = recognized("Please read this clearly.");
        nonfinite.confidence = f64::NAN;
        for response in [low, unaligned, wrong_version, nonfinite, recognized("")] {
            assert!(matches!(
                accept_quality_transcription(response, "b".repeat(64), 3.0, 2),
                Err(FttsError::EnrollmentQualityRefusal(_)),
            ));
        }
        assert!(
            accept_quality_transcription(
                recognized("Please read this clearly."),
                "b".repeat(64),
                0.0,
                2,
            )
            .is_err()
        );
        let text = "  Please read this clearly.\n";
        let accepted = quality_transcript(text);
        assert_eq!(accepted.text, text);
        assert_eq!(accepted.assessment.comparison, None);
        assert_eq!(
            accepted.evidence()["assessment"]["evidence"],
            "external_transcription"
        );
        assert_eq!(
            accepted.evidence()["transcript_sha256"],
            sha256::hex_digest(text.as_bytes())
        );
    }

    #[test]
    fn quality_packs_keep_individual_identity_and_render_as_icl_across_privacy_profiles() {
        for profile in [VoiceProfile::Private, VoiceProfile::Portable] {
            let mut candidate = prepared(profile, false);
            let text = "  Please read this clearly.\n";
            let transcript = quality_transcript(text);
            let codes: Vec<_> = (0..16).collect();
            attach_quality_identity(&mut candidate.pack, &transcript, codes.clone()).unwrap();
            candidate.pack.language = Some("french".into());
            candidate.transcription = Some(transcript);
            match quality_conditioning(&candidate).unwrap() {
                synth::VoiceConditioning::Icl {
                    transcript,
                    codec_codes,
                    embedding,
                } => {
                    assert_eq!(transcript, text);
                    assert_eq!(codec_codes, (0..16).collect::<Vec<u16>>());
                    assert_eq!(embedding, candidate.pack.embedding);
                }
                synth::VoiceConditioning::XVector(_) => panic!("QUALITY was downgraded"),
            }
            let directory = scratch_directory("quality-pack");
            let entry = publish_candidate(
                &directory,
                candidate,
                complete_probe(rendered(StopReason::EndOfSpeech)).unwrap(),
            )
            .unwrap();
            let pack = parse_voice_pack(&fs::read(directory.join("candidate-2.ftvoice")).unwrap())
                .unwrap();
            assert_eq!(pack.transcript.as_deref(), Some(text));
            assert_eq!(pack.codec_codes, Some(codes));
            assert_eq!(pack.language.as_deref(), Some("french"));
            assert_eq!(
                pack.provenance.source_audio_sha256.as_deref(),
                Some("a".repeat(64).as_str())
            );
            assert_eq!(
                pack.reference_audio.is_some(),
                profile == VoiceProfile::Portable
            );
            if let Some(reference) = pack.reference_audio {
                assert_eq!(reference, encode_reference(&vec![0.125; 1920]).unwrap());
            }
            assert_eq!(entry["conditioning"], "quality_icl");
            assert_eq!(entry["transcription"]["reference_sha256"], "b".repeat(64));
            assert!(entry["reference"].is_null());
            assert_eq!(fs::read_dir(directory).unwrap().count(), 2);
        }
    }

    #[test]
    fn quality_identity_refuses_missing_or_invalid_codes_and_minimal_packs() {
        let transcript = quality_transcript("Please read this clearly.");
        let mut candidate = prepared(VoiceProfile::Private, false);
        assert!(quality_conditioning(&candidate).is_err());
        for codes in [vec![], vec![0; 15], vec![2048; 16]] {
            assert!(attach_quality_identity(&mut candidate.pack, &transcript, codes).is_err());
            assert!(candidate.pack.transcript.is_none());
            assert!(candidate.pack.codec_codes.is_none());
        }
        let mut minimal = prepared(VoiceProfile::Minimal, false);
        assert!(attach_quality_identity(&mut minimal.pack, &transcript, vec![0; 16]).is_err());
        assert!(minimal.pack.transcript.is_none());
    }

    #[test]
    fn quality_reports_preserve_scoring_and_controls_without_claiming_listening_quality() {
        let mut report = completion_report(
            &[],
            VoiceProfile::Private,
            17,
            &default_probe(),
            false,
            vec![],
        );
        add_baseline_comparison(&mut report, &[(1, 2)]);
        add_identity_comparison(&mut report, vec![(2, 0.8)], None);
        add_quality_metadata(&mut report, Some("french".into()));
        assert_eq!(report["schema_version"], 7);
        assert_eq!(report["conditioning"], "quality_icl");
        assert_eq!(report["reference_language"], "french");
        assert_eq!(report["probe"]["language"], "english");
        assert_eq!(report["probe"]["seed"], 17);
        assert_eq!(
            report["identity_comparison"]["ranked_candidates"][0]["candidate"],
            2
        );
        assert_eq!(report["whole_recording_baselines"][0]["candidate"], 2);
        assert!(report["selected_candidate"].is_null());
        assert!(
            report["limitations"][1]
                .as_str()
                .unwrap()
                .contains("not a listening-quality guarantee")
        );
    }

    #[test]
    fn cancelled_quality_transcription_never_starts_a_helper_or_falls_back() {
        let args = parse_args(&["--mode", "quality", "--transcript-verifier", "/nonexistent"]);
        let cancellation = CancelState::new();
        cancellation.token.cancel();
        let budget = EnrollmentBudget::new(std::time::Duration::from_secs(30), &cancellation);
        assert!(matches!(
            transcribe_candidate(&args, &[0.1; 1920], 2, &budget),
            Err(FttsError::Cancelled(_)),
        ));
    }

    #[test]
    fn expired_quality_reference_refuses_before_recognition_and_cancellation_still_wins() {
        let args = parse_args(&["--mode", "quality", "--transcript-verifier", "/nonexistent"]);
        let cancellation = CancelState::new();
        let budget = EnrollmentBudget::started_at(
            std::time::Duration::from_secs(1),
            &cancellation,
            std::time::Instant::now() - std::time::Duration::from_secs(2),
        );
        let error = transcribe_candidate(&args, &[0.1; 1920], 2, &budget)
            .expect_err("expired enrollment must refuse recognition");
        assert_eq!(error.exit_code(), crate::FttsExitCode::BudgetTimeout);
        assert!(!cancellation.was_tripped());
        cancellation.token.cancel();
        let error = transcribe_candidate(&args, &[0.1; 1920], 2, &budget)
            .expect_err("cancelled enrollment must refuse recognition");
        assert_eq!(error.exit_code(), crate::FttsExitCode::Cancelled);
    }

    #[cfg(unix)]
    #[test]
    fn quality_reference_budget_stops_a_longer_lived_recognizer_as_a_timeout() {
        use std::os::unix::fs::PermissionsExt;
        let directory = scratch_directory("recognition-budget");
        let helper = directory.join("recognize");
        fs::write(
            &helper,
            "#!/bin/sh\nIFS= read -r request || exit 9\nwhile :; do :; done\n",
        )
        .unwrap();
        fs::set_permissions(&helper, fs::Permissions::from_mode(0o700)).unwrap();
        let mut args = parse_args(&["--mode", "quality", "--transcript-verifier", "/unused"]);
        args.transcript_verifier = Some(helper);
        args.verifier_timeout_ms = Some(5_000);
        let cancellation = CancelState::new();
        let started = std::time::Instant::now();
        let budget = EnrollmentBudget::new(std::time::Duration::from_millis(150), &cancellation);
        let error = transcribe_candidate(&args, &[0.1; 1920], 2, &budget)
            .expect_err("stalled recognition must exceed the enrollment budget");
        assert_eq!(
            error.exit_code(),
            crate::FttsExitCode::BudgetTimeout,
            "{error}"
        );
        assert!(!cancellation.was_tripped());
        assert!(started.elapsed() < std::time::Duration::from_secs(3));
    }

    #[test]
    fn candidate_discovery_is_bounded_disjoint_and_uses_source_coordinates() {
        let rate = RATE as usize;
        let mut pcm = vec![0.0; rate * 30];
        for (index, sample) in pcm.iter_mut().enumerate() {
            if index % rate < rate * 2 / 3 {
                *sample = (index as f32 * 0.04).sin() * 0.3;
            }
        }
        let candidates = discover_candidates(&pcm, None, &|| Ok(())).expect("valid recording");
        assert_eq!(candidates.len(), ReferenceSegment::MAX_CANDIDATES);
        for (index, candidate) in candidates.iter().enumerate() {
            assert_eq!(candidate.rank, index + 1);
            assert_eq!(candidate.slice(&pcm).unwrap().len(), rate * 6);
            assert!(candidate.signal_score_bps.is_some());
            for previous in &candidates[..index] {
                assert!(
                    previous.end_sample <= candidate.start_sample
                        || candidate.end_sample <= previous.start_sample
                );
            }
        }
        assert_eq!(
            candidates,
            discover_candidates(&pcm, None, &|| Ok(())).unwrap()
        );
        let short = discover_candidates(&[0.125; 200], None, &|| Ok(())).unwrap();
        assert_eq!(short[0].start_sample, 0);
        assert_eq!(short[0].end_sample, 200);
        assert_eq!(short[0].signal_score_bps, None);
        assert!(discover_candidates(&[], None, &|| Ok(())).is_err());
        assert!(discover_candidates(&[f32::NAN], None, &|| Ok(())).is_err());
    }

    #[test]
    fn whole_recording_control_covers_the_source_once_and_keeps_excerpt_ids() {
        let excerpt = Candidate {
            rank: 1,
            start_sample: 5,
            end_sample: 15,
            signal_score_bps: Some(8_500),
        };
        let mut one = vec![excerpt, Candidate { rank: 2, ..excerpt }];
        assert_eq!(include_whole_recording(&mut one, 25, 1, 1), 3);
        assert_eq!(one[0], excerpt);
        let whole = one[2];
        assert_eq!(whole.slice(&[0.5; 25]).unwrap().len(), 25);
        assert!(whole.reference_segment().is_none());
        assert_eq!(include_whole_recording(&mut one, 25, 1, 1), 3);
        assert_eq!(one.len(), 3);
        let mut fallback = vec![Candidate { rank: 1, ..whole }];
        assert_eq!(include_whole_recording(&mut fallback, 25, 1, 3), 1);
        assert_eq!(fallback.len(), 1);
        let mut second = vec![Candidate { rank: 2, ..excerpt }];
        assert_eq!(include_whole_recording(&mut second, 25, 2, 3), 5);
        assert_eq!(second[0].rank, 2);
    }

    #[test]
    fn baseline_manifest_links_controls_and_names_the_shared_scoring_target() {
        for scored in [false, true] {
            let mut report = completion_report(
                &[],
                VoiceProfile::Private,
                19,
                &default_probe(),
                false,
                vec![],
            );
            add_baseline_comparison(&mut report, &[(1, 1), (2, 5)]);
            if scored {
                add_identity_comparison(&mut report, vec![(1, 0.75), (2, 0.5), (5, 0.6)], None);
            }
            assert_eq!(report["schema_version"], 4);
            assert_eq!(
                report["whole_recording_baselines"],
                json!([
                    {"source_id": 1, "candidate": 1}, {"source_id": 2, "candidate": 5}
                ])
            );
            assert_eq!(report["probe"]["seed"], 19);
            if scored {
                assert_eq!(
                    report["identity_comparison"]["reference"],
                    "same_source_whole_recording_embedding"
                );
            } else {
                assert!(report.get("identity_comparison").is_none());
            }
        }
    }

    #[test]
    fn independent_packs_keep_selection_consent_and_profile_boundaries() {
        for profile in [
            VoiceProfile::Private,
            VoiceProfile::Portable,
            VoiceProfile::Minimal,
        ] {
            let candidate = prepared(profile, false);
            let bytes = serialize_voice_pack(&candidate.pack).unwrap();
            let pack = parse_voice_pack(&bytes).unwrap();
            assert_eq!(pack.profile, profile);
            assert!(pack.consent.attested);
            assert_eq!(pack.consent.method, ConsentMethod::Flag);
            assert_eq!(pack.provenance.source_audio_sha256, Some("a".repeat(64)));
            assert!(pack.codec_codes.is_none());
            assert!(pack.transcript.is_none());
            assert_eq!(
                pack.reference_audio.is_some(),
                profile == VoiceProfile::Portable
            );
            assert!(candidate.exported_reference.is_none());
            if profile == VoiceProfile::Minimal {
                assert!(pack.preprocessing.is_none());
                assert!(pack.diagnostics.is_none());
                assert!(pack.speech_regions.is_empty());
            } else {
                let selected = pack.preprocessing.unwrap().reference_segments;
                assert_eq!(selected.len(), 1);
                assert_eq!(selected[0].start_sample, 144_000);
                assert_eq!(selected[0].end_sample, 145_920);
            }
        }
    }

    #[test]
    fn missing_consent_refuses_before_examining_an_occupied_destination() {
        let directory = scratch_directory("consent");
        let args = AuditionArgs {
            reference_rttm: vec![],
            reference_speaker: vec![],
            reference_audio: vec![directory.join("nonexistent-source.wav")],
            model: None,
            mode: AuditionMode::Quick,
            transcript_verifier: None,
            verifier_timeout_ms: None,
            reference_language: None,
            probe_text: None,
            probe_language: SynthesisLanguage::English,
            output_dir: directory.clone(),
            consent_attest: false,
            export_references: false,
            score_identity: false,
            score_transcript: false,
            identity_reference: None,
            compare_mean: false,
            batch_size: 1,
            whole_recording_baseline: false,
            denoise: false,
            no_denoise: false,
            dereverb: false,
        };
        assert!(matches!(args.validate(), Err(FttsError::Usage(_))));
        assert_eq!(fs::read_dir(directory).unwrap().count(), 0);
    }

    #[test]
    fn source_hash_is_one_standard_sha256_and_outputs_never_overwrite() {
        let directory = scratch_directory("exclusive");
        let path = directory.join("source");
        let digest = write_new(&path, b"abc").unwrap();
        assert_eq!(
            digest,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert!(write_new(&path, b"replacement").is_err());
        assert_eq!(fs::read(&path).unwrap(), b"abc");
        assert!(require_new_destination(&directory).is_err());
        assert!(create_output_directory(&directory).is_err());
    }

    #[test]
    fn mean_uses_each_selected_voice_once_and_publishes_the_rendered_vector() {
        let mut first = prepared(VoiceProfile::Private, false);
        first.candidate.rank = 1;
        first.pack.embedding.fill(0.125);
        let mut second = prepared(VoiceProfile::Private, false);
        second.source_id = 2;
        second.pack.embedding.fill(0.375);
        let mut control = prepared(VoiceProfile::Private, false);
        control.candidate.rank = 3;
        second.pack.provenance.source_audio_sha256 = Some("b".repeat(64));
        let (members, pack) = selected_mean(&[first, control, second]).unwrap();
        assert_eq!(members, [1, 2]);
        assert_eq!(pack.embedding, vec![0.25; SPEAKER_EMBEDDING_LEN]);
        let directory = scratch_directory("mean");
        let record = publish_mean(
            &directory,
            &members,
            &pack,
            complete_probe(rendered(StopReason::EndOfSpeech)).unwrap(),
            Some(("held_out_recording_embedding", 0.875)),
        )
        .unwrap();
        assert_eq!(record["member_candidates"], json!([1, 2]));
        assert_eq!(record["identity_comparison"]["cosine"], 0.875);
        let parsed = parse_voice_pack(&fs::read(directory.join("mean.ftvoice")).unwrap()).unwrap();
        assert_eq!(parsed.embedding, pack.embedding);
        assert_eq!(parsed.mean_members.len(), 2);
        assert_eq!(parsed.mean_members[1].embedding[0], 0.375);
        let recovered = directory.join("recovered.ftvoice");
        let archive = directory.join("mean.ftvoice");
        crate::run_voice_extract_member(&archive, 2, &recovered, &mut Vec::new()).unwrap();
        assert_eq!(
            fs::read(&recovered).unwrap(),
            serialize_voice_pack(&pack.mean_members[1]).unwrap()
        );
        assert!(crate::run_voice_extract_member(&archive, 1, &recovered, &mut Vec::new()).is_err());
        let absent = directory.join("missing.ftvoice");
        assert!(crate::run_voice_extract_member(&archive, 3, &absent, &mut Vec::new()).is_err());
        assert!(!absent.exists());
        for key in ["speaker_vector", "audition", "voice_pack"] {
            let path = directory.join(record[key]["file"].as_str().unwrap());
            assert_eq!(
                record[key]["sha256"],
                sha256::hex_digest(&fs::read(path).unwrap())
            );
        }
        assert_eq!(
            synth::read_speaker_vector(&directory.join("mean.spk")).unwrap(),
            pack.embedding
        );
    }

    #[test]
    fn mean_identity_measurement_tracks_the_selected_scoring_protocol() {
        let mut controls = std::collections::BTreeMap::new();
        let mean = [3.0];
        let target = HeldOutTarget {
            digest: "f".repeat(64),
            sample_count: 1920,
            embedding: vec![5.0],
        };
        assert_eq!(
            mean_score_target(&mean, None, &controls).unwrap(),
            ("mean_conditioning_embedding", vec![3.0])
        );
        controls.insert(1, vec![0.5]);
        controls.insert(2, vec![1.5]);
        assert_eq!(
            mean_score_target(&mean, None, &controls).unwrap(),
            ("mean_whole_recording_embedding", vec![1.0])
        );
        assert_eq!(
            mean_score_target(&mean, Some(&target), &controls).unwrap(),
            ("held_out_recording_embedding", vec![5.0])
        );
    }

    #[test]
    fn only_complete_auditions_publish_artifacts_and_reference_export_is_explicit() {
        for reason in [
            StopReason::FrameCapReached,
            StopReason::DurationLimitReached,
            StopReason::Cancelled,
        ] {
            assert!(complete_probe(rendered(reason)).is_err());
        }
        for sample in [0.0, 0.000_001, f32::NAN] {
            let mut audio = rendered(StopReason::EndOfSpeech);
            audio.pcm.fill(sample);
            assert!(complete_probe(audio).is_err());
        }
        for export in [false, true] {
            let directory = scratch_directory(if export { "export" } else { "private" });
            let entry = publish_candidate(
                &directory,
                prepared(VoiceProfile::Private, export),
                complete_probe(rendered(StopReason::EndOfSpeech)).unwrap(),
            )
            .unwrap();
            assert_eq!(entry["candidate"], 2);
            assert_eq!(entry["audition"]["stop_reason"], "end_of_speech");
            assert_eq!(entry["reference"].is_null(), !export);
            assert_eq!(
                fs::read_dir(&directory).unwrap().count(),
                if export { 3 } else { 2 }
            );
            let bytes = fs::read(directory.join("candidate-2.ftvoice")).unwrap();
            assert!(parse_voice_pack(&bytes).unwrap().reference_audio.is_none());
            let audio = fs::read(directory.join("candidate-2.audition.wav")).unwrap();
            assert_eq!(&audio[..4], b"RIFF");
            assert_eq!(entry["audition"]["sha256"], sha256::hex_digest(&audio));
        }
    }

    #[test]
    fn original_audition_decode_uses_the_same_checkpoint_as_capture() {
        let directory = scratch_directory("source-checkpoint");
        let path = directory.join("invalid.wav");
        fs::write(&path, b"invalid audio must never reach the decoder").unwrap();
        let polls = std::cell::Cell::new(0);
        let count = || {
            polls.set(polls.get() + 1);
            Ok(())
        };
        crate::reference_source::ReferenceSource::capture_with_checkpoint(&path, &count).unwrap();
        let hash_polls = polls.replace(0);
        let error = read_verified_audio(&path, &|| {
            polls.set(polls.get() + 1);
            if polls.get() > hash_polls {
                Err(FttsError::BudgetTimeout(
                    "cancel before format probe".into(),
                ))
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert!(matches!(error, FttsError::BudgetTimeout(_)));
        fs::remove_file(path).unwrap();
        fs::remove_dir(directory).unwrap();
    }

    #[test]
    fn several_recordings_keep_one_independent_candidate_and_provenance_per_source() {
        let directory = scratch_directory("multi-source");
        let rate = RATE as usize;
        let mut sources = Vec::new();
        let mut entries = Vec::new();
        for id in [1, 2] {
            let pcm = (0..(rate * if id == 1 { 2 } else { 14 }))
                .map(|n| {
                    if n % rate < rate * 2 / 3 {
                        (n as f32 * 0.04).sin() * 0.3
                    } else {
                        0.0
                    }
                })
                .collect::<Vec<_>>();
            let path = directory.join(format!("private-source-{id}.wav"));
            let hash = write_new(&path, &encode_reference(&pcm).unwrap()).unwrap();
            let (source, decoded) = read_source(&path, id, &|| Ok(())).unwrap();
            assert_eq!(source.source_audio_sha256, hash);
            let candidates = candidates_for_source(
                discover_candidates(&decoded, None, &|| Ok(())).unwrap(),
                id,
                true,
            );
            assert_eq!(candidates.len(), 1);
            let candidate = candidates[0];
            assert_eq!(candidate.rank, id);
            let clip = candidate.slice(&decoded).unwrap();
            assert_eq!(clip.len(), rate * if id == 1 { 2 } else { 6 });
            let pack = package_candidate(
                VoiceProfile::Private,
                &source.source_audio_sha256,
                candidate,
                vec![0.01 * id as f32; SPEAKER_EMBEDDING_LEN],
                clip,
                &diagnostics::diagnose(clip, None),
                CleanupRecords::default(),
            )
            .unwrap();
            entries.push(
                publish_candidate(
                    &directory,
                    PreparedCandidate {
                        source_id: source.source_id,
                        candidate,
                        pack,
                        warnings: Vec::new(),
                        exported_reference: None,
                        transcription: None,
                    },
                    complete_probe(rendered(StopReason::EndOfSpeech)).unwrap(),
                )
                .unwrap(),
            );
            let bytes = fs::read(directory.join(format!("candidate-{id}.ftvoice"))).unwrap();
            let saved = parse_voice_pack(&bytes).unwrap();
            assert_eq!(saved.provenance.source_audio_sha256, Some(hash));
            assert_eq!(saved.embedding[0], 0.01 * id as f32);
            sources.push(source);
        }
        let report = completion_report(
            &sources,
            VoiceProfile::Private,
            17,
            &default_probe(),
            false,
            entries,
        );
        assert_eq!(report["schema_version"], 2);
        assert_eq!(report["candidate_order"], "source_input_order");
        assert!(report.get("source_audio_sha256").is_none());
        assert!(!report.to_string().contains("private-source"));
        for (index, source) in sources.iter().enumerate() {
            assert_eq!(
                report["sources"][index]["source_audio_sha256"],
                source.source_audio_sha256
            );
            assert_eq!(report["candidates"][index]["source_id"], source.source_id);
        }
    }

    #[test]
    fn audition_accepts_at_most_three_input_recordings() {
        use clap::Parser;
        for count in 1..=4 {
            let mut argv = vec!["ftts", "voice", "audition"];
            argv.extend(std::iter::repeat_n("source.wav", count));
            argv.extend(["--output-dir", "auditions", "--consent-attest"]);
            assert_eq!(crate::Cli::try_parse_from(argv).is_ok(), count <= 3);
        }
    }

    #[test]
    fn scored_samples_equal_decoding_the_published_pcm16_probe() {
        let directory = scratch_directory("scored-pcm");
        let mut audio = rendered(StopReason::EndOfSpeech);
        audio.pcm = vec![-3.0, -1.0, -0.5001, 0.0, 0.01, 1.0, 2.0];
        let probe = complete_probe(audio).unwrap();
        let playback = probe.playback_pcm();
        let path = directory.join("audition.wav");
        write_new(&path, &ftts_core::audio::encode_wav(&probe.0.pcm, RATE)).unwrap();
        assert_eq!(playback, synth::decode_reference_audio(&path).unwrap());
    }

    #[test]
    fn scored_report_preserves_candidate_ids_and_ranks_descending_with_stable_ties() {
        let mut report = completion_report(
            &[],
            VoiceProfile::Private,
            17,
            &default_probe(),
            false,
            vec![
                json!({"candidate": 1}),
                json!({"candidate": 2}),
                json!({"candidate": 3}),
            ],
        );
        add_identity_comparison(&mut report, vec![(3, 0.75), (1, -0.4), (2, 0.75)], None);
        assert_eq!(report["schema_version"], 3);
        assert!(report["selected_candidate"].is_null());
        assert_eq!(report["candidates"][0]["candidate"], 1);
        assert_eq!(
            report["identity_comparison"]["ranked_candidates"],
            json!([
                {"candidate": 2, "cosine": 0.75}, {"candidate": 3, "cosine": 0.75},
                {"candidate": 1, "cosine": -0.4}
            ])
        );
    }

    #[test]
    fn held_out_recording_rejects_silence_and_a_reused_conditioning_take() {
        let directory = scratch_directory("held-out");
        let path = directory.join("unused-take.wav");
        let pcm: Vec<_> = (0..2 * RATE as usize)
            .map(|i| {
                if i % (RATE as usize) < RATE as usize / 2 {
                    (i as f32 * 0.04).sin() * 0.3
                } else {
                    0.0
                }
            })
            .collect();
        let digest = write_new(&path, &encode_reference(&pcm).unwrap()).unwrap();
        let recording = HeldOutRecording::read(&path, &|| Ok(())).unwrap();
        assert_eq!(recording.digest, digest);
        assert!(recording.require_distinct(&digest, &[0.1]).is_err());
        assert!(recording.require_distinct("other", &recording.pcm).is_err());
        recording.require_distinct("other", &[0.1]).unwrap();
        let path = directory.join("silence.wav");
        write_new(&path, &encode_reference(&vec![0.0; pcm.len()]).unwrap()).unwrap();
        assert!(matches!(
            HeldOutRecording::read(&path, &|| Ok(())),
            Err(FttsError::EnrollmentQualityRefusal(_))
        ));
    }

    #[test]
    fn held_out_scores_keep_controls_and_disclose_only_the_measurement_provenance() {
        let target = HeldOutTarget {
            digest: "f".repeat(64),
            sample_count: 72_000,
            embedding: vec![1.0],
        };
        for controls in [false, true] {
            let mut report = completion_report(
                &[],
                VoiceProfile::Private,
                19,
                &default_probe(),
                true,
                vec![],
            );
            if controls {
                add_baseline_comparison(&mut report, &[(1, 3)]);
            }
            add_identity_comparison(&mut report, vec![(1, 0.5), (3, 0.7)], Some(&target));
            assert_eq!(report["schema_version"], 5);
            assert_eq!(
                report["identity_comparison"]["reference"],
                "held_out_recording_embedding"
            );
            assert_eq!(
                report["identity_comparison"]["held_out_recording"],
                json!({
                    "source_audio_sha256": target.digest, "sample_count": 72_000,
                    "sample_rate_hz": RATE, "preprocessing": "decoded_mono_no_cleanup",
                })
            );
            assert_eq!(
                report["identity_comparison"]["ranked_candidates"][0]["candidate"],
                3
            );
            assert_eq!(report.get("whole_recording_baselines").is_some(), controls);
            assert!(report["selected_candidate"].is_null());
        }
    }

    #[test]
    fn report_is_deterministic_without_claiming_a_winner_or_retaining_source_paths() {
        let entry = json!({ "candidate": 1, "signal_score_bps": 7_500 });
        let sources = [AuditionSource {
            source_id: 1,
            source_audio_sha256: "a".repeat(64),
            source_sample_count: 240_000,
        }];
        let report = completion_report(
            &sources,
            VoiceProfile::Private,
            17,
            &default_probe(),
            false,
            vec![entry.clone()],
        );
        assert_eq!(
            report,
            completion_report(
                &sources,
                VoiceProfile::Private,
                17,
                &default_probe(),
                false,
                vec![entry],
            )
        );
        assert_eq!(report["schema_version"], 1);
        assert_eq!(report["source_audio_sha256"], "a".repeat(64));
        assert_eq!(report["source_sample_count"], 240_000);
        assert!(report["selected_candidate"].is_null());
        assert_eq!(report["ranking"], "signal_properties_only");
        assert_eq!(report["probe"]["seed"], 17);
        assert_eq!(report["probe"]["text"], default_probe().text);
        assert!(report.get("source_path").is_none());
        assert!(report.get("output_directory").is_none());
        assert_eq!(report["references_exported"], false);
    }
}

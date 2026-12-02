//! Listen to the same generated probe from independently enrolled reference candidates.
//!
//! Signal scores decide which excerpts are offered, never which clone sounds best.
//! Each completed candidate is a usable QUICK pack. An optional equal-weight
//! mean can be auditioned alongside the originals from distinct recordings.
//! The caller explicitly chooses a directory, and nothing is overwritten or deleted.

mod identity;

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ftts_artifacts::sha256;
use ftts_artifacts::voice::{
    CleanupRecord, ConsentAttestation, ConsentMethod, PreprocessingRecipe, Provenance,
    ReferenceSegment, VoicePack, VoiceProfile, parse_voice_pack, serialize_voice_pack,
};
use ftts_core::{NormalizationOptions, SynthesisRequest, TtsEngine};
use serde_json::{Value, json};

use crate::{
    AssemblePackInput, CancelState, EffectiveSettings, FttsError, VoicePackProfile,
    assemble_enrollment_pack, diagnostics, install_cancel_handler, mirror_diagnostics, segments,
    synth, unusable_reference_reason,
};

const RATE: u32 = ftts_core::audio::SAMPLE_RATE_HZ;
const PROBE_ID: &str = "english-reference-audition-v1";
const PROBE_TEXT: &str =
    "The morning light filled the room. Could you read the next sentence clearly?";
const REPORT_NAME: &str = "auditions.json";

#[derive(Debug, clap::Args)]
pub(crate) struct AuditionArgs {
    /// Local WAV/FLAC recordings of the same speaker. Compare up to three excerpts
    /// from one recording, or the best signal-ranked excerpt from each of 2–3 recordings.
    #[arg(value_name = "REFERENCE_AUDIO", required = true, num_args = 1..=3)]
    reference_audio: Vec<PathBuf>,

    /// Explicit local model directory or .fttsq model artifact.
    #[arg(long, value_name = "PATH")]
    pub(crate) model: Option<PathBuf>,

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

    /// Include a QUICK voice enrolled from each complete recording as a listening control.
    /// When discovery already uses the whole source, the same candidate serves both roles.
    #[arg(long)]
    whole_recording_baseline: bool,

    /// Score each generated WAV against its conditioning voice, or against the common
    /// whole-recording embedding from the same source with --whole-recording-baseline.
    /// Adds a cosine-similarity ranking to auditions.json. Listen to judge naturalness.
    #[arg(long)]
    score_identity: bool,

    /// Score all generated WAVs against one separate WAV/FLAC take of the same speaker.
    /// Implies --score-identity. Supply a consented recording up to 30 seconds long.
    /// It is used only for measurement, including when comparing whole-recording controls.
    #[arg(long, value_name = "HELD_OUT_AUDIO")]
    identity_reference: Option<PathBuf>,

    /// Number of candidate voices to generate together. Larger groups share model execution
    /// and require separate KV and codec state per voice. The default renders one at a time.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=6))]
    batch_size: u8,

    /// Also audition the equal-weight mean of the selected x-vectors from 2–3
    /// distinct recordings. Keep each individual pack and compare by listening.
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
        if self.compare_mean && self.reference_audio.len() < 2 {
            return Err(FttsError::Usage(
                "--compare-mean requires two or three recordings of the same speaker".into(),
            ));
        }
        require_new_destination(&self.output_dir)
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
    fn read(path: &Path) -> Result<Self, FttsError> {
        let (digest, pcm) = read_verified_audio(path)?;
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
}

/// Compile and synthesize the selected excerpts and any requested controls, using one loaded
/// synthesis model and one prepared probe. The fixed English/verbatim probe is
/// intentionally separate from any reference-language or target-language option.
pub(crate) fn run(
    args: &AuditionArgs,
    model_path: &Path,
    settings: &EffectiveSettings,
    seed: u64,
    stdout: &mut dyn Write,
) -> Result<(), FttsError> {
    args.validate()?;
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
    let mut enrollment = synth::ReferenceEnrollment::new(&bundle);
    let held_out = args
        .identity_reference
        .as_deref()
        .map(HeldOutRecording::read)
        .transpose()?;
    let mut baselines = Vec::new();
    for (index, path) in args.reference_audio.iter().enumerate() {
        check_cancelled(&cancellation)?;
        let (source, pcm) = read_source(path, index + 1)?;
        if args.compare_mean
            && sources.iter().any(|prior: &AuditionSource| {
                prior.source_audio_sha256 == source.source_audio_sha256
            })
        {
            return Err(FttsError::Input(
                "--compare-mean needs distinct recordings; a source was supplied twice".into(),
            ));
        }
        check_cancelled(&cancellation)?;
        if let Some(target) = &held_out {
            target.require_distinct(&source.source_audio_sha256, &pcm)?;
        }
        let mut candidates =
            candidates_for_source(&pcm, source.source_id, args.reference_audio.len() > 1)?;
        if args.whole_recording_baseline {
            let id = include_whole_recording(
                &mut candidates,
                pcm.len(),
                source.source_id,
                args.reference_audio.len(),
            );
            baselines.push((source.source_id, id));
        }
        if index == 0 {
            // Create exclusively after checking the first source, before loading any encoder.
            // A failed run never publishes a completion report.
            create_output_directory(&args.output_dir)?;
        }
        for candidate in candidates {
            check_cancelled(&cancellation)?;
            let clip = candidate.slice(&pcm)?;
            if let Some(target) = &held_out {
                target.require_distinct(&source.source_audio_sha256, clip)?;
            }
            let dx = diagnostics::diagnose(clip, synth::reverb_time_s(clip).map(f64::from));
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
            let mut denoise_report = None;
            let mut dereverb_report = None;
            let (embedding, cleaned_pcm) = enrollment.encode(
                clip.to_vec(),
                synth::ReferenceCleanup {
                    denoise: denoise.then_some(&mut denoise_report),
                    dereverb: args.dereverb.then_some(&mut dereverb_report),
                },
            )?;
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
            let pack = package_candidate(
                profile,
                &source.source_audio_sha256,
                candidate,
                embedding,
                &cleaned_pcm,
                &dx,
                cleanup,
            )?;
            prepared.push(PreparedCandidate {
                source_id: source.source_id,
                candidate,
                pack,
                warnings,
                exported_reference,
            });
        }
        sources.push(source);
    }
    check_cancelled(&cancellation)?;

    // Encode the separate take once, without applying any candidate-specific cleanup.
    let held_out = match held_out {
        Some(recording) => {
            let sample_count = recording.pcm.len();
            let (embedding, _) =
                enrollment.encode(recording.pcm, synth::ReferenceCleanup::default())?;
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
    let loaded = synth::LoadedModel::load(&bundle)?;
    check_cancelled(&cancellation)?;
    let engine = TtsEngine::from_process_environment()
        .map_err(|error| FttsError::Generic(format!("cannot start audition engine: {error}")))?;
    let request = probe_request();
    let plan =
        synth::prepare_xvector_synthesis_with_policy(&loaded, &request, engine.admission_policy())?;
    let observer = |_: ftts_core::SynthesisEvent| {};
    let render = |embedding: &[f32]| {
        check_cancelled(&cancellation)?;
        let audio = synth::synthesize_prepared_xvector(
            &loaded,
            &engine,
            &plan,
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
        let probes = if speakers.len() == 1 {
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
                &plan,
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
                let id = candidate.candidate.rank;
                let reference = held_out
                    .as_ref()
                    .map(|target| &target.embedding)
                    .or_else(|| baseline_embeddings.get(&candidate.source_id))
                    .unwrap_or(&candidate.pack.embedding);
                let cosine = audio.speaker_cosine(encoder, reference).map_err(|error| {
                    FttsError::Input(format!("cannot score audition candidate {id}: {error}"))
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
    let mut report = completion_report(&sources, profile, seed, args.export_references, entries);
    if args.whole_recording_baseline {
        add_baseline_comparison(&mut report, &baselines);
    }
    if score_identity {
        add_identity_comparison(&mut report, identity_scores, held_out.as_ref());
    }
    if let Some((members, embedding)) = mean {
        let audio = render(&embedding)?;
        let identity_score = if let Some(encoder) = scorer.as_mut() {
            let (reference, target) =
                mean_score_target(&embedding, held_out.as_ref(), &baseline_embeddings)?;
            Some((reference, audio.speaker_cosine(encoder, &target)?))
        } else {
            None
        };
        check_cancelled(&cancellation)?;
        report["schema_version"] = json!(6);
        report["mean_comparison"] = publish_mean(
            &args.output_dir,
            &members,
            &embedding,
            audio,
            identity_score,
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
fn selected_mean(candidates: &[PreparedCandidate]) -> Result<(Vec<usize>, Vec<f32>), FttsError> {
    let selected: Vec<_> = candidates
        .iter()
        .filter(|c| c.candidate.rank == c.source_id)
        .collect();
    let vectors: Vec<_> = selected
        .iter()
        .map(|item| item.pack.embedding.as_slice())
        .collect();
    let mean = identity::mean_embedding(&vectors, ftts_artifacts::voice::SPEAKER_EMBEDDING_LEN)
        .map_err(|reason| FttsError::Input(reason.into()))?;
    Ok((
        selected.iter().map(|item| item.candidate.rank).collect(),
        mean,
    ))
}

fn publish_mean(
    directory: &Path,
    members: &[usize],
    embedding: &[f32],
    CompleteProbe(audio): CompleteProbe,
    identity_score: Option<(&str, f64)>,
) -> Result<Value, FttsError> {
    // No single source waveform, transcript or preprocessing recipe describes
    // a mean. Keep it as a usable raw x-vector with provenance in this report.
    let vector_file = "mean.spk";
    let pcm_file = "mean.audition.wav";
    let vector_bytes: Vec<u8> = embedding.iter().flat_map(|v| v.to_le_bytes()).collect();
    let vector_hash = write_new(&directory.join(vector_file), &vector_bytes)?;
    let audio_hash = write_new(
        &directory.join(pcm_file),
        &ftts_core::audio::encode_wav(&audio.pcm, RATE),
    )?;
    Ok(json!({
        "method": "equal_weight_arithmetic_mean_raw_xvectors",
        "member_candidates": members,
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

fn probe_request() -> SynthesisRequest {
    SynthesisRequest::new(PROBE_TEXT.to_owned())
        .with_normalization_options(NormalizationOptions::default())
}

fn check_cancelled(state: &CancelState) -> Result<(), FttsError> {
    if state.was_tripped() {
        Err(FttsError::Cancelled("voice audition cancelled".to_owned()))
    } else {
        Ok(())
    }
}

fn read_verified_audio(path: &Path) -> Result<(String, Vec<f32>), FttsError> {
    let source = crate::reference_source::ReferenceSource::capture(path)?;
    let pcm = synth::decode_reference_audio(path)?;
    Ok((source.verified_digest()?, pcm))
}

fn read_source(path: &Path, source_id: usize) -> Result<(AuditionSource, Vec<f32>), FttsError> {
    let (source_hash, pcm) = read_verified_audio(path)?;
    Ok((
        AuditionSource {
            source_id,
            source_audio_sha256: source_hash,
            source_sample_count: pcm.len(),
        },
        pcm,
    ))
}

// In a cross-recording comparison each source gets one vote. Use command-line
// order for stable names across different recordings and signal rank within one.
fn candidates_for_source(
    pcm: &[f32],
    source_id: usize,
    compare_recordings: bool,
) -> Result<Vec<Candidate>, FttsError> {
    let mut candidates = discover_candidates(pcm)?;
    if compare_recordings {
        candidates.truncate(1);
        candidates[0].rank = source_id;
    }
    Ok(candidates)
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

fn discover_candidates(pcm: &[f32]) -> Result<Vec<Candidate>, FttsError> {
    if pcm.is_empty() || pcm.iter().any(|sample| !sample.is_finite()) {
        return Err(FttsError::Input(
            "reference must contain nonempty, finite decoded audio".to_owned(),
        ));
    }
    let ranked = segments::ranked(pcm);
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
    ) -> Result<f64, FttsError> {
        let (embedding, _) =
            encoder.encode(self.playback_pcm(), synth::ReferenceCleanup::default())?;
        identity::speaker_cosine(&embedding, conditioning)
            .map_err(|reason| FttsError::Input(reason.to_string()))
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
    Ok(json!({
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
    }))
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
    report["schema_version"] = json!(version);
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
    report["schema_version"] = json!(4);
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

fn completion_report(
    sources: &[AuditionSource],
    profile: VoiceProfile,
    seed: u64,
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
        "probe": {
            "id": PROBE_ID,
            "text": PROBE_TEXT,
            "language": "english",
            "normalization": "verbatim",
            "seed": seed,
        },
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

    #[test]
    fn candidate_discovery_is_bounded_disjoint_and_uses_source_coordinates() {
        let rate = RATE as usize;
        let mut pcm = vec![0.0; rate * 30];
        for (index, sample) in pcm.iter_mut().enumerate() {
            if index % rate < rate * 2 / 3 {
                *sample = (index as f32 * 0.04).sin() * 0.3;
            }
        }
        let candidates = discover_candidates(&pcm).expect("valid recording");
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
        assert_eq!(candidates, discover_candidates(&pcm).unwrap());
        let short = discover_candidates(&[0.125; 200]).unwrap();
        assert_eq!(short[0].start_sample, 0);
        assert_eq!(short[0].end_sample, 200);
        assert_eq!(short[0].signal_score_bps, None);
        assert!(discover_candidates(&[]).is_err());
        assert!(discover_candidates(&[f32::NAN]).is_err());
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
            let mut report = completion_report(&[], VoiceProfile::Private, 19, false, vec![]);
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
            reference_audio: vec![directory.join("nonexistent-source.wav")],
            model: None,
            output_dir: directory.clone(),
            consent_attest: false,
            export_references: false,
            score_identity: false,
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
        let (members, vector) = selected_mean(&[first, control, second]).unwrap();
        assert_eq!(members, [1, 2]);
        assert_eq!(vector, vec![0.25; SPEAKER_EMBEDDING_LEN]);
        let directory = scratch_directory("mean");
        let record = publish_mean(
            &directory,
            &members,
            &vector,
            complete_probe(rendered(StopReason::EndOfSpeech)).unwrap(),
            Some(("held_out_recording_embedding", 0.875)),
        )
        .unwrap();
        assert_eq!(record["member_candidates"], json!([1, 2]));
        assert_eq!(record["identity_comparison"]["cosine"], 0.875);
        for key in ["speaker_vector", "audition"] {
            let path = directory.join(record[key]["file"].as_str().unwrap());
            assert_eq!(
                record[key]["sha256"],
                sha256::hex_digest(&fs::read(path).unwrap())
            );
        }
        assert_eq!(
            synth::read_speaker_vector(&directory.join("mean.spk")).unwrap(),
            vector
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
            let (source, decoded) = read_source(&path, id).unwrap();
            assert_eq!(source.source_audio_sha256, hash);
            let candidates = candidates_for_source(&decoded, id, true).unwrap();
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
        let report = completion_report(&sources, VoiceProfile::Private, 17, false, entries);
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
        let recording = HeldOutRecording::read(&path).unwrap();
        assert_eq!(recording.digest, digest);
        assert!(recording.require_distinct(&digest, &[0.1]).is_err());
        assert!(recording.require_distinct("other", &recording.pcm).is_err());
        recording.require_distinct("other", &[0.1]).unwrap();
        let path = directory.join("silence.wav");
        write_new(&path, &encode_reference(&vec![0.0; pcm.len()]).unwrap()).unwrap();
        assert!(matches!(
            HeldOutRecording::read(&path),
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
            let mut report = completion_report(&[], VoiceProfile::Private, 19, true, vec![]);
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
            false,
            vec![entry.clone()],
        );
        assert_eq!(
            report,
            completion_report(&sources, VoiceProfile::Private, 17, false, vec![entry],)
        );
        assert_eq!(report["schema_version"], 1);
        assert_eq!(report["source_audio_sha256"], "a".repeat(64));
        assert_eq!(report["source_sample_count"], 240_000);
        assert!(report["selected_candidate"].is_null());
        assert_eq!(report["ranking"], "signal_properties_only");
        assert_eq!(report["probe"]["seed"], 17);
        assert_eq!(report["probe"]["text"], probe_request().text);
        assert!(report.get("source_path").is_none());
        assert!(report.get("output_directory").is_none());
        assert_eq!(report["references_exported"], false);
    }
}

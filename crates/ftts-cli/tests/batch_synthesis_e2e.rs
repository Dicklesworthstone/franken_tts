//! Real-weight regression for heterogeneous text, voice, seed, language, and packet cadence.
//!
//! Run with `cargo test --release -p ftts-cli --features ultra-tests
//! --test batch_synthesis_e2e -- --nocapture` and a complete `FTTS_MODEL_DIR`.
//! Missing model assets produce explicit skipped receipts; a configured broken fixture fails.
//! The checked-in speaker presets cover x-vector conditioning. Set `FTTS_BATCH_ICL_VOICE` to
//! a QUALITY `.ftvoice` to include ICL, or install `default.ftvoice` beside the model. Missing
//! ICL assets produce a separate skipped receipt and do not masquerade as ICL coverage.
//!
//! This checks exact f32 PCM on the same build and host, under strict arithmetic with the
//! production seeded sampler. It compares raw packets before file-output tail trimming.
//! Four generated frames bound the cost; this is not an audio-quality or performance claim.

#![cfg(feature = "ultra-tests")]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use ftts_cli::FttsError;
use ftts_cli::synth::{
    self, BatchSynthesisRequest, LoadedModel, ModelBundle, PcmPacketSink, QwenLiveContext,
    QwenLiveSession, VoiceConditioning,
};
use ftts_core::admission::AdmissionPolicy;
use ftts_core::audio::SAMPLES_PER_FRAME;
use ftts_core::batching::{BatchSchedulerConfig, BatchingPolicy, StreamId};
use ftts_core::{CancellationToken, EngineConfig, SynthesisLanguage, SynthesisRequest, TtsEngine};

const TEST: &str = "heterogeneous_batch_matches_singleton_raw_pcm";
const FRAME_CAP: u64 = 4;

fn skipped(seam: &str, reason: &str) {
    eprintln!(
        "receipt: {}",
        serde_json::json!({
            "test": TEST,
            "seam": seam,
            "outcome": "skipped",
            "reason": reason,
        })
    );
}

fn model_bundle() -> Option<ModelBundle> {
    let root = if let Some(configured) = std::env::var_os("FTTS_MODEL_DIR") {
        PathBuf::from(configured)
    } else {
        #[allow(deprecated)]
        let cache = std::env::home_dir()?.join(".cache/franken_tts/model");
        if !cache.exists() {
            return None;
        }
        cache
    };
    Some(ModelBundle::resolve(&root).unwrap_or_else(|error| {
        panic!(
            "cannot resolve synthesis fixture {}: {error}",
            root.display()
        )
    }))
}

fn preset(name: &str) -> VoiceConditioning {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("presets")
        .join(format!("{name}.spk"));
    VoiceConditioning::XVector(
        synth::read_speaker_vector(&path)
            .unwrap_or_else(|error| panic!("cannot read preset {}: {error}", path.display())),
    )
}

fn icl_fixture(root: &Path) -> Option<VoiceConditioning> {
    let configured = std::env::var_os("FTTS_BATCH_ICL_VOICE");
    let path = configured
        .as_ref()
        .map_or_else(|| root.join("default.ftvoice"), PathBuf::from);
    if configured.is_none() && !path.exists() {
        skipped(
            "batch.icl",
            "no QUALITY voice fixture; set FTTS_BATCH_ICL_VOICE",
        );
        return None;
    }
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|error| panic!("cannot read ICL fixture {}: {error}", path.display()));
    let voice = VoiceConditioning::from_voice_pack(&bytes)
        .unwrap_or_else(|error| panic!("invalid ICL fixture {}: {error}", path.display()));
    if voice.is_xvector() {
        assert!(
            configured.is_none(),
            "FTTS_BATCH_ICL_VOICE must contain a transcript-backed QUALITY voice"
        );
        skipped("batch.icl", "default.ftvoice has no ICL reference");
        return None;
    }
    Some(voice)
}

#[derive(Default)]
struct Capture {
    samples: Vec<f32>,
    packet_frames: Vec<usize>,
}

impl Capture {
    fn push(&mut self, samples: &[f32], frames: usize) {
        assert_eq!(samples.len(), frames * SAMPLES_PER_FRAME);
        self.samples.extend_from_slice(samples);
        self.packet_frames.push(frames);
    }
}

impl PcmPacketSink for Capture {
    fn retain_pcm(&self) -> bool {
        false
    }

    fn deliver(&mut self, samples: &[f32], frames: usize) -> Result<(), FttsError> {
        self.push(samples, frames);
        Ok(())
    }
}

struct Case {
    request: SynthesisRequest,
    voice: VoiceConditioning,
    seed: u64,
    packet_frames: usize,
}

fn row(case: &Case) -> BatchSynthesisRequest<'_> {
    BatchSynthesisRequest {
        request: &case.request,
        voice: &case.voice,
        seed: case.seed,
        cancellation: CancellationToken::new(),
        packet_frames: case.packet_frames,
    }
}

// These temporary text/voice allocations must be releasable before any step.
// The live generator/decoder borrow only the shared model and weight views.
fn admit_owned(live: &mut QwenLiveSession<'_, '_>, case: &Case) -> StreamId {
    let request = case.request.clone();
    let voice = case.voice.clone();
    let arrival = BatchSynthesisRequest {
        request: &request,
        voice: &voice,
        seed: case.seed,
        cancellation: CancellationToken::new(),
        packet_frames: case.packet_frames,
    };
    let expected = live
        .admission_plan(&arrival)
        .expect("live preflight succeeds");
    let id = live
        .admit(&arrival)
        .expect("owned live request is admitted");
    assert_eq!(live.stream_admission(id), Some(expected));
    id
}

fn assert_same_samples(index: usize, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "row {index} sample count");
    if let Some((sample, (actual, expected))) = actual
        .iter()
        .zip(expected)
        .enumerate()
        .find(|(_, (actual, expected))| actual.to_bits() != expected.to_bits())
    {
        panic!(
            "row {index} PCM differs at sample {sample} (frame {}, offset {}): \
             batch {actual:?} / {:08x}, singleton {expected:?} / {:08x}",
            sample / SAMPLES_PER_FRAME,
            sample % SAMPLES_PER_FRAME,
            actual.to_bits(),
            expected.to_bits(),
        );
    }
}

#[test]
fn heterogeneous_batch_matches_singleton_raw_pcm() {
    let Some(bundle) = model_bundle() else {
        skipped("batch.xvector", "no model directory; set FTTS_MODEL_DIR");
        skipped("batch.icl", "no model directory; set FTTS_MODEL_DIR");
        skipped(
            "live.late_arrival",
            "no model directory; set FTTS_MODEL_DIR",
        );
        return;
    };
    // This binary has one test, so the process-wide arithmetic policy cannot
    // race another test's policy choice. Strict arithmetic does not disable sampling.
    ftts_kernels::f32ref::set_canonical_norm_enabled(true);
    let model = LoadedModel::load(&bundle).expect("model loads");
    let engine = TtsEngine::new(EngineConfig {
        admission: AdmissionPolicy {
            max_new_tokens: FRAME_CAP,
            heuristic_eos_backstop: false,
            ..Default::default()
        },
        ..Default::default()
    })
    .expect("engine starts");
    let config = BatchSchedulerConfig {
        policy: BatchingPolicy::Throughput {
            max_batch_size: 3,
            queue_delay: Duration::ZERO,
        },
        max_admitted_streams: 8,
        ..Default::default()
    };
    let mut cases = vec![
        Case {
            request: SynthesisRequest::new("Good morning. The river is quiet today.")
                .with_language(SynthesisLanguage::English),
            voice: preset("aria"),
            seed: 11,
            packet_frames: 1,
        },
        Case {
            request: SynthesisRequest::new("Buenos días. Gracias por venir.")
                .with_language(SynthesisLanguage::Spanish),
            voice: preset("james"),
            seed: 29,
            packet_frames: 3,
        },
    ];
    if let Some(voice) = icl_fixture(&bundle.root) {
        cases.push(Case {
            request: SynthesisRequest::new("Please bring the blue book with you.")
                .with_language(SynthesisLanguage::Auto),
            voice,
            seed: 43,
            packet_frames: 2,
        });
    }

    let invalid_voice = VoiceConditioning::XVector(Vec::new());
    let cancellation = CancellationToken::new();
    cancellation.cancel();
    let rejected = [
        BatchSynthesisRequest {
            voice: &invalid_voice,
            ..row(&cases[0])
        },
        BatchSynthesisRequest {
            cancellation: cancellation.clone(),
            ..row(&cases[1])
        },
    ];
    assert!(!model.int8_route_ready(), "route starts unbuilt");
    let refused = synth::synthesize_batch_to(&model, &engine, &rejected, config, |_, _, _| {
        panic!("a rejected row delivered PCM")
    })
    .expect("row failures remain per-row");
    assert!(matches!(refused[0], Err(FttsError::Input(_))));
    assert!(matches!(refused[1], Err(FttsError::Cancelled(_))));
    assert!(
        !model.int8_route_ready(),
        "an all-refused batch must not build the route"
    );
    let context = QwenLiveContext::new(&model);
    {
        let mut live = context
            .session(&engine, config)
            .expect("live lease acquired");
        assert!(matches!(live.admit(&rejected[0]), Err(FttsError::Input(_))));
        assert!(matches!(
            live.admit(&rejected[1]),
            Err(FttsError::Cancelled(_))
        ));
        assert!(live.is_empty());
        assert!(
            !model.int8_route_ready(),
            "refused arrivals must not build the route"
        );
    }

    let references = cases
        .iter()
        .map(|case| {
            let mut capture = Capture::default();
            let audio = synth::synthesize(
                &model,
                &engine,
                &case.request,
                &case.voice,
                case.seed,
                &CancellationToken::new(),
                &|_| {},
                case.packet_frames,
                None,
                Some(&mut capture),
            )
            .expect("singleton raw-packet reference synthesizes");
            assert!(
                audio.pcm.is_empty(),
                "sink opts out of whole-audio retention"
            );
            assert!((1..=FRAME_CAP).contains(&audio.frames));
            (audio, capture)
        })
        .collect::<Vec<_>>();

    // Invalid and cancelled holes must not compact the public callback/result indices.
    let mut rows = vec![
        row(&cases[0]),
        BatchSynthesisRequest {
            voice: &invalid_voice,
            ..row(&cases[0])
        },
        BatchSynthesisRequest {
            cancellation,
            ..row(&cases[1])
        },
        row(&cases[1]),
    ];
    let mut active_indices = vec![0, 3];
    if let Some(case) = cases.get(2) {
        active_indices.push(rows.len());
        rows.push(row(case));
    }
    let mut captures = (0..rows.len())
        .map(|_| Capture::default())
        .collect::<Vec<_>>();
    let results =
        synth::synthesize_batch_to(&model, &engine, &rows, config, |index, samples, frames| {
            assert!((1..=rows[index].packet_frames).contains(&frames));
            captures[index].push(samples, frames);
            Ok(())
        })
        .expect("heterogeneous batch completes");
    assert_eq!(results.len(), rows.len());
    assert!(matches!(results[1], Err(FttsError::Input(_))));
    assert!(matches!(results[2], Err(FttsError::Cancelled(_))));
    assert!(captures[1].samples.is_empty());
    assert!(captures[2].samples.is_empty());
    for (case_index, index) in active_indices.into_iter().enumerate() {
        let result = results[index].as_ref().expect("valid batch row succeeds");
        let (reference, reference_capture) = &references[case_index];
        let capture = &captures[index];
        assert_eq!(result.synthesis.generated_frames, reference.frames);
        assert_eq!(result.synthesis.stop_reason, reference.stop_reason);
        assert_eq!(result.synthesis.frame_limit, reference.frame_limit);
        assert_eq!(
            result.synthesis.prepared_token_count,
            reference.prepared_token_count
        );
        assert_eq!(result.packet_count, capture.packet_frames.len() as u64);
        assert_eq!(result.sample_count, capture.samples.len() as u64);
        assert_eq!(
            result.sample_count,
            reference.frames * SAMPLES_PER_FRAME as u64
        );
        assert_eq!(capture.packet_frames, reference_capture.packet_frames);
        assert_same_samples(index, &capture.samples, &reference_capture.samples);
        eprintln!(
            "receipt: {}",
            serde_json::json!({
                "test": TEST,
                "seam": if cases[case_index].voice.is_xvector() { "batch.xvector" } else { "batch.icl" },
                "outcome": "passed",
                "row": index,
                "seed": cases[case_index].seed,
                "language": cases[case_index].request.language.as_str(),
                "math": "strict",
                "frames": result.synthesis.generated_frames,
                "frame_limit": FRAME_CAP,
                "packet_frames": cases[case_index].packet_frames,
                "samples": result.sample_count,
                "tolerance": "exact f32 bits against same-build singleton raw PCM",
            })
        );
    }

    // Arrive between generation quanta, including after the first request's
    // temporary inputs have dropped. Compare every stream to the same singleton
    // reference used above, with independent seeded sampling and codec history.
    let mut live = context
        .session(&engine, config)
        .expect("live lease acquired");
    let mut ids = BTreeMap::new();
    let mut captures = (0..cases.len())
        .map(|_| Capture::default())
        .collect::<Vec<_>>();
    let first = admit_owned(&mut live, &cases[0]);
    ids.insert(first, 0);
    let first_step = live
        .step(|id, samples, frames| {
            captures[ids[&id]].push(samples, frames);
            Ok(())
        })
        .expect("first live quantum runs");
    assert!(
        first_step.is_empty(),
        "first utterance remains active for the late arrival"
    );
    assert_eq!(live.stream_count(), 1);
    assert!(
        !captures[0].samples.is_empty(),
        "first stream began before later arrivals"
    );
    for (index, case) in cases.iter().enumerate().skip(1) {
        ids.insert(admit_owned(&mut live, case), index);
    }
    let mut completed = BTreeMap::new();
    for _ in 0..FRAME_CAP + 2 {
        for completion in live
            .step(|id, samples, frames| {
                captures[ids[&id]].push(samples, frames);
                Ok(())
            })
            .expect("live cohort advances")
        {
            assert!(
                completed
                    .insert(ids[&completion.stream_id], completion)
                    .is_none()
            );
        }
        if live.is_empty() {
            break;
        }
    }
    assert!(live.is_empty(), "all bounded utterances retired");
    assert_eq!(live.reserved_memory_bytes(), 0);
    assert_eq!(completed.len(), cases.len());
    for (index, (reference, reference_capture)) in references.iter().enumerate() {
        let result = completed[&index]
            .result
            .as_ref()
            .expect("live stream succeeds");
        let capture = &captures[index];
        assert_eq!(result.synthesis.generated_frames, reference.frames);
        assert_eq!(result.synthesis.stop_reason, reference.stop_reason);
        assert_eq!(result.synthesis.frame_limit, reference.frame_limit);
        assert_eq!(
            result.synthesis.prepared_token_count,
            reference.prepared_token_count
        );
        assert_eq!(result.sample_count, capture.samples.len() as u64);
        assert_eq!(result.packet_count, capture.packet_frames.len() as u64);
        assert_eq!(capture.packet_frames, reference_capture.packet_frames);
        assert_same_samples(index, &capture.samples, &reference_capture.samples);
        eprintln!(
            "receipt: {}",
            serde_json::json!({
                "test": TEST,
                "seam": if cases[index].voice.is_xvector() { "live.xvector" } else { "live.icl" },
                "outcome": "passed",
                "row": index,
                "seed": cases[index].seed,
                "language": cases[index].request.language.as_str(),
                "math": "strict",
                "frames": result.synthesis.generated_frames,
                "samples": result.sample_count,
                "arrival": if index == 0 { "initial" } else { "between quanta" },
                "tolerance": "exact f32 bits against same-build singleton raw PCM",
            })
        );
    }
}

//! Warm-engine byte-identity contract: state reused across utterances changes no bytes.
//!
//! Model-gated (bead frankentts-wlvg): without a complete model directory the tests report the
//! skip and pass, per the repository's model-gated e2e convention. With the model they prove,
//! in one process, the invariant the persistent warm engine must hold:
//!
//! 1. the int8 route is built once — not ready before the first utterance, ready after, and
//!    every later utterance borrows it (`LoadedModel::int8_route_ready`);
//! 2. a repeated utterance in a warmed process is bit-identical to the same text+seed on a
//!    freshly loaded model — no ring-buffer samples, sampler RNG, or KV rows leak across
//!    utterances, and route lending produces exactly what a fresh route build would;
//! 3. two different texts interleave before the repeat, so the repeat cannot pass by accident
//!    of adjacency;
//! 4. the soak test (ignored by default; run with
//!    `cargo test --release --test warm_engine_e2e -- --ignored`)
//!    drives 100 utterances and asserts flat RSS via `ps` samples plus per-utterance wall
//!    times on stdout.

#![cfg(feature = "ultra-tests")]

use std::path::PathBuf;
use std::time::Instant;

use ftts_cli::synth::{self, LoadedModel, ModelBundle, SPEAKER_VECTOR_BYTES};
use ftts_core::{CancellationToken, SynthesisEvent, SynthesisRequest, TtsEngine};

const TEXT_A: &str = "Please call Stella. Ask her to bring these things with her from the store.";
const TEXT_B: &str = "When the sunlight strikes raindrops in the air, they act as a prism.";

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
    // Apply the same source-selection rules as synthesis, including embedded
    // and separate .fttsq codecs. A configured or installed broken fixture
    // must fail rather than report a passing parity test.
    Some(ModelBundle::resolve(&root).unwrap_or_else(|error| {
        panic!(
            "cannot resolve synthesis fixture {}: {error}",
            root.display()
        )
    }))
}

/// The shipped default preset's x-vector: a real enrolled speaker vector so generation behaves
/// as it does in production. An absent `default.spk` skips the test rather than synthesizing
/// with a fabricated vector that could hit the zero-frame refusal.
fn default_speaker(root: &std::path::Path) -> Option<Vec<f32>> {
    let path = root.join("default.spk");
    let bytes = std::fs::read(&path).ok()?;
    assert_eq!(
        bytes.len(),
        SPEAKER_VECTOR_BYTES,
        "{} is not a speaker vector",
        path.display()
    );
    Some(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|quad| f32::from_le_bytes(*quad))
            .collect(),
    )
}

fn synthesize_utterance(
    label: &str,
    model: &LoadedModel,
    engine: &TtsEngine,
    speaker: &synth::VoiceConditioning,
    text: &str,
    seed: u64,
) -> ftts_cli::synth::SynthesizedAudio {
    let cancellation = CancellationToken::new();
    let observer = |event: SynthesisEvent| {
        let _ = event; // lifecycle events are not under test here
    };
    let started = Instant::now();
    let audio = synth::synthesize(
        model,
        engine,
        &SynthesisRequest::new(text),
        speaker,
        seed,
        &cancellation,
        &observer,
        4,
        None,
        None,
    )
    .expect("utterance synthesizes");
    println!(
        "{{\"receipt\":\"warm_engine\",\"label\":\"{label}\",\"text_chars\":{},\"seed\":{},\"frames\":{},\"ttfa_ms\":{:?},\"wall_ms\":{}}}",
        text.len(),
        seed,
        audio.frames,
        audio.ttfa.map(|d| d.as_millis() as u64),
        started.elapsed().as_millis() as u64,
    );
    audio
}

fn same_samples(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn warm_reuse_is_bit_identical_to_a_fresh_model() {
    let Some(bundle) = model_bundle() else {
        eprintln!("SKIP: no complete model directory; warm-engine identity untested here");
        return;
    };
    let Some(speaker) = default_speaker(&bundle.root) else {
        eprintln!("SKIP: no default.spk speaker vector beside the model");
        return;
    };
    let engine = TtsEngine::from_process_environment().expect("engine starts");

    // A warms up across two different texts; B stays cold until the final comparison.
    let warm = LoadedModel::load(&bundle).expect("warm model loads");
    let fresh = LoadedModel::load(&bundle).expect("fresh model loads");
    assert!(!warm.int8_route_ready(), "route must start unbuilt");

    let first = synthesize_utterance(
        "warm_first_a",
        &warm,
        &engine,
        &synth::VoiceConditioning::XVector(speaker.clone()),
        TEXT_A,
        0,
    );
    assert!(warm.int8_route_ready(), "first utterance builds the route");

    let _interleaved = synthesize_utterance(
        "warm_b",
        &warm,
        &engine,
        &synth::VoiceConditioning::XVector(speaker.clone()),
        TEXT_B,
        0,
    );
    let repeat = synthesize_utterance(
        "warm_repeat_a",
        &warm,
        &engine,
        &synth::VoiceConditioning::XVector(speaker.clone()),
        TEXT_A,
        0,
    );
    assert_eq!(repeat.frames, first.frames, "same text+seed, same frames");
    assert!(
        same_samples(&repeat.pcm, &first.pcm),
        "warmed-process repeat diverged from its own first utterance: state leaked across \
         utterances (stale ring buffer, RNG, or KV)"
    );

    // The heart of the bead: a brand-new model (its own route build, own codec state) produces
    // byte-identical audio for the same text and seed.
    let cold = synthesize_utterance(
        "fresh_a",
        &fresh,
        &engine,
        &synth::VoiceConditioning::XVector(speaker.clone()),
        TEXT_A,
        0,
    );
    assert!(
        same_samples(&cold.pcm, &first.pcm),
        "fresh-model synthesis diverged from warmed-process synthesis of the same text+seed"
    );
}

#[test]
#[ignore = "soak: run with `cargo test --release --test warm_engine_e2e -- --ignored`; ~100 warm utterances"]
fn soaked_hundred_utterances_hold_rss_flat() {
    let Some(bundle) = model_bundle() else {
        eprintln!("SKIP: no complete model directory");
        return;
    };
    let Some(speaker) = default_speaker(&bundle.root) else {
        eprintln!("SKIP: no default.spk speaker vector beside the model");
        return;
    };
    let model = LoadedModel::load(&bundle).expect("model loads");
    let engine = TtsEngine::from_process_environment().expect("engine starts");
    let pid = std::process::id();

    let mut rss_samples: Vec<u64> = Vec::new();
    for utterance in 0..100u64 {
        let text = if utterance % 2 == 0 { TEXT_A } else { TEXT_B };
        synthesize_utterance(
            "soak",
            &model,
            &engine,
            &synth::VoiceConditioning::XVector(speaker.clone()),
            text,
            utterance % 7,
        );
        if utterance % 10 == 9 {
            let output = std::process::Command::new("ps")
                .args(["-o", "rss=", "-p", &pid.to_string()])
                .output()
                .expect("ps runs");
            let rss_kb: u64 = String::from_utf8_lossy(&output.stdout)
                .trim()
                .parse()
                .expect("ps prints a number");
            rss_samples.push(rss_kb);
            println!("{{\"receipt\":\"soak_rss\",\"utterance\":{utterance},\"rss_kb\":{rss_kb}}}");
        }
    }

    let low = rss_samples.iter().copied().min().expect("samples exist");
    let high = rss_samples.iter().copied().max().expect("samples exist");
    let drift_mb = (high - low) / 1024;
    println!("{{\"receipt\":\"soak_drift_mb\",\"drift_mb\":{drift_mb}}}");
    assert!(
        drift_mb < 256,
        "RSS drifted {drift_mb} MiB across the soak; retained per-utterance allocations are \
         leaking"
    );
}

/// The dcfn certification bench: warm in-process TTFA under the interactive profile.
///
/// Protocol per frankentts-dcfn (doctrine 8): WARM means utterance N >= 2 in one process with
/// the int8 route already built — the first utterance of each class is a discarded warmup. The
/// interactive profile is one 80 ms frame per packet (`packet_frames = 1`). The product metric
/// is `ttfa_audible` (first delivered packet whose samples cross AUDIBLE_FLOOR); `ttfa` (first
/// byte) is reported alongside because the two definitions can differ by leading silence. A
/// pinned seed keeps every run's frame count identical, so the only varying quantity is time.
/// The corpus is a short first clause and a long paragraph, reported SEPARATELY: TTFA and RTF
/// are different products and short-utterance numbers must never be averaged into long-form
/// ones. This test asserts nothing about the absolute number — the 200 ms figure is a target,
/// not a gate; it exists to produce the receipts the PERF_LEDGER entry cites.
#[test]
#[ignore = "ttfa certification: cargo test --release --test warm_engine_e2e ttfa_certification -- --ignored; ~50 warm utterances"]
fn ttfa_certification_warm_interactive_produces_the_dcfn_receipts() {
    const RUNS_PER_CLASS: usize = 24;
    const SEED: u64 = 0x5EED_0001;
    const SHORT: &str = "Please call Stella.";
    const LONG: &str = "Please call Stella. Ask her to bring these things with her from the store: \
six spoons of fresh snow peas, five thick slabs of blue cheese, and maybe a snack for her brother \
Bob. We also need a small plastic snake and a big toy frog for the kids. She can scoop these \
things into three red bags, and we will go meet her Wednesday at the train station. When the \
sunlight strikes raindrops in the air, they act as a prism and form a rainbow.";

    let Some(bundle) = model_bundle() else {
        eprintln!("SKIP: no complete model directory");
        return;
    };
    let Some(speaker) = default_speaker(&bundle.root) else {
        eprintln!("SKIP: no default.spk speaker vector beside the model");
        return;
    };
    let model = LoadedModel::load(&bundle).expect("model loads");
    let engine = TtsEngine::from_process_environment().expect("engine starts");

    let cancellation = CancellationToken::new();
    let observer = |event: SynthesisEvent| {
        let _ = event;
    };

    for (class, text) in [("short", SHORT), ("long", LONG)] {
        // Discarded warmup: builds the int8 route on first use and warms allocator paths, so
        // every measured run is utterance N >= 2 in this process.
        synth::synthesize(
            &model,
            &engine,
            &SynthesisRequest::new(text),
            &synth::VoiceConditioning::XVector(speaker.to_vec()),
            SEED,
            &cancellation,
            &observer,
            1,
            None,
            None,
        )
        .expect("warmup utterance synthesizes");

        let mut audible_ms: Vec<f64> = Vec::with_capacity(RUNS_PER_CLASS);
        let mut raw_ms: Vec<f64> = Vec::with_capacity(RUNS_PER_CLASS);
        for run in 0..RUNS_PER_CLASS {
            let started = Instant::now();
            let audio = synth::synthesize(
                &model,
                &engine,
                &SynthesisRequest::new(text),
                &synth::VoiceConditioning::XVector(speaker.clone()),
                SEED,
                &cancellation,
                &observer,
                1,
                None,
                None,
            )
            .expect("measured utterance synthesizes");
            let wall = started.elapsed().as_secs_f64() * 1000.0;
            let audible = audio
                .ttfa_audible
                .expect("interactive packets deliver audible audio")
                .as_secs_f64()
                * 1000.0;
            let raw = audio.ttfa.map_or(f64::NAN, |d| d.as_secs_f64() * 1000.0);
            let audio_ms = audio.pcm.len() as f64 / 24.0; // 24 kHz f32 samples → ms.
            audible_ms.push(audible);
            raw_ms.push(raw);
            println!(
                "{{\"receipt\":\"ttfa_cert\",\"class\":\"{class}\",\"run\":{run},\"seed\":{SEED},\
\"frames\":{},\"ttfa_audible_ms\":{audible:.3},\"ttfa_first_byte_ms\":{raw:.3},\"wall_ms\":{wall:.3},\
\"audio_ms\":{audio_ms:.3},\"rtf\":{:.4}}}",
                audio.frames,
                wall / audio_ms
            );
        }

        let mean = audible_ms.iter().sum::<f64>() / RUNS_PER_CLASS as f64;
        let variance = audible_ms
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f64>()
            / (RUNS_PER_CLASS - 1) as f64;
        let cv_pct = variance.sqrt() / mean * 100.0;
        let raw_mean = raw_ms.iter().sum::<f64>() / RUNS_PER_CLASS as f64;
        println!(
            "{{\"receipt\":\"ttfa_summary\",\"class\":\"{class}\",\"runs\":{RUNS_PER_CLASS},\
\"packet_frames\":1,\"ttfa_audible_mean_ms\":{mean:.3},\"ttfa_audible_cv_pct\":{cv_pct:.2},\
\"ttfa_first_byte_mean_ms\":{raw_mean:.3}}}"
        );
    }
}

/// Metamorphic invariant (frankentts-v-metamorphic-0wq #2): the packet size is a delivery
/// dial, not an arithmetic one. The same text and seed decoded one frame at a time must be
/// bit-identical to the same stream decoded in four-frame packets — codec state is carried
/// across `stream_push` calls, so a packet boundary that leaked into the arithmetic would show
/// up here as divergent samples rather than as a failed accounting assert.
#[test]
fn packet_one_equals_packet_four_bit_for_bit() {
    const TEXT: &str = "Please call Stella. Ask her to bring these things with her.";
    let Some(bundle) = model_bundle() else {
        eprintln!("SKIP: no complete model directory");
        return;
    };
    let Some(speaker) = default_speaker(&bundle.root) else {
        eprintln!("SKIP: no default.spk speaker vector beside the model");
        return;
    };
    let model = LoadedModel::load(&bundle).expect("model loads");
    let engine = TtsEngine::from_process_environment().expect("engine starts");
    let cancellation = CancellationToken::new();
    let observer = |event: SynthesisEvent| {
        let _ = event;
    };

    let mut by_packet: Vec<(usize, Vec<u32>)> = Vec::new();
    for packet_frames in [1usize, 4] {
        let audio = synth::synthesize(
            &model,
            &engine,
            &SynthesisRequest::new(TEXT),
            &synth::VoiceConditioning::XVector(speaker.to_vec()),
            0x5EED_0002,
            &cancellation,
            &observer,
            packet_frames,
            None,
            None,
        )
        .expect("utterance synthesizes");
        by_packet.push((
            audio.frames as usize,
            audio.pcm.iter().map(|value| value.to_bits()).collect(),
        ));
    }

    let (frames_one, pcm_one) = (&by_packet[0].0, &by_packet[0].1);
    let (frames_four, pcm_four) = (&by_packet[1].0, &by_packet[1].1);
    assert_eq!(
        frames_one, frames_four,
        "packet size changed the frame count"
    );
    assert_eq!(
        pcm_one, pcm_four,
        "packet size changed the samples: streaming arithmetic depends on the \
         packet boundary, which breaks the streaming==batch contract"
    );
}

#[test]
fn prepared_voice_batch_matches_each_speakers_serial_pcm() {
    let Some(bundle) = model_bundle() else {
        eprintln!("SKIP: configure FTTS_MODEL_DIR for the batch-to-serial audio comparison");
        return;
    };
    let model = LoadedModel::load(&bundle).unwrap();
    let engine = TtsEngine::new(ftts_core::EngineConfig {
        admission: ftts_core::admission::AdmissionPolicy {
            max_new_tokens: 4,
            ..Default::default()
        },
        ..Default::default()
    })
    .unwrap();
    let request = SynthesisRequest::new("Good morning.");
    let plan =
        synth::prepare_xvector_synthesis_with_policy(&model, &request, engine.admission_policy())
            .unwrap();
    let speakers = ["aria", "james"].map(|name| {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("presets")
            .join(format!("{name}.spk"));
        synth::read_speaker_vector(&path).unwrap()
    });
    let token = CancellationToken::new();
    let mut pcm = [Vec::new(), Vec::new(), Vec::new()];
    let mut packet_counts = [0_u64; 3];
    let results = synth::synthesize_prepared_xvectors_to(
        &model,
        &engine,
        &plan,
        &[&speakers[0], &[], &speakers[1]],
        7,
        &token,
        3,
        |index, samples, frames| {
            assert!((1..=3).contains(&frames));
            assert_eq!(samples.len(), frames * ftts_core::audio::SAMPLES_PER_FRAME);
            packet_counts[index] += 1;
            pcm[index].extend_from_slice(samples);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(results.len(), 3);
    assert!(results[1].is_err());
    assert!(pcm[1].is_empty());
    assert_eq!(packet_counts[1], 0);
    for (i, slot) in [0, 2].into_iter().enumerate() {
        let row = results[slot].as_ref().unwrap();
        assert!(!pcm[slot].is_empty(), "speaker {i} delivered no PCM");
        assert_eq!(row.packet_count, packet_counts[slot]);
        assert_eq!(row.packet_count, row.synthesis.generated_frames.div_ceil(3));
        assert_eq!(row.sample_count, pcm[slot].len() as u64);
        assert_eq!(
            row.sample_count,
            row.synthesis.generated_frames * ftts_core::audio::SAMPLES_PER_FRAME as u64
        );
        let reference = synth::synthesize_prepared_xvector(
            &model,
            &engine,
            &plan,
            &speakers[i],
            7,
            &token,
            &|_| {},
            3,
            None,
        )
        .unwrap();
        assert_eq!(row.synthesis.stop_reason, reference.stop_reason);
        assert_eq!(row.synthesis.generated_frames, reference.frames);
        assert!(
            same_samples(&pcm[slot], &reference.pcm),
            "PCM differs for speaker {i}"
        );
    }

    // A consumer can refuse one voice's packet after the shared codec step.
    // That failure must not alter the other voice's causal history or allow any
    // subsequent callbacks for the failed row. Reverse the speakers so routing
    // cannot accidentally depend on the compacted indices of the first batch.
    let refused = ftts_core::GenerationError::new("audition output was closed");
    let mut callback_counts = [0_u64; 2];
    let mut survivor_pcm = Vec::new();
    let failed = synth::synthesize_prepared_xvectors_to(
        &model,
        &engine,
        &plan,
        &[&speakers[1], &speakers[0]],
        7,
        &token,
        1,
        |index, samples, frames| {
            assert_eq!(frames, 1);
            callback_counts[index] += 1;
            if index == 0 {
                return Err(refused.clone());
            }
            survivor_pcm.extend_from_slice(samples);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(failed[0], Err(ftts_core::EngineError::Generation(refused)));
    assert_eq!(
        callback_counts[0], 1,
        "failed output received another packet"
    );
    let survivor = failed[1].as_ref().unwrap();
    assert_eq!(survivor.packet_count, callback_counts[1]);
    assert_eq!(survivor.synthesis, results[0].as_ref().unwrap().synthesis);
    assert!(same_samples(&survivor_pcm, &pcm[0]));

    // Reusing the same loaded model, plan and engine after the failure must
    // rebuild both request-local decoder histories, including the failed one.
    // Two-frame packets also exercise a different grouping from the first run.
    let mut retried_pcm = [Vec::new(), Vec::new()];
    let retried = synth::synthesize_prepared_xvectors_to(
        &model,
        &engine,
        &plan,
        &[&speakers[1], &speakers[0]],
        7,
        &token,
        2,
        |index, samples, frames| {
            assert!((1..=2).contains(&frames));
            retried_pcm[index].extend_from_slice(samples);
            Ok(())
        },
    )
    .unwrap();
    for (index, original) in [2, 0].into_iter().enumerate() {
        let retried = retried[index].as_ref().unwrap();
        assert_eq!(
            retried.synthesis,
            results[original].as_ref().unwrap().synthesis
        );
        assert_eq!(retried.sample_count, retried_pcm[index].len() as u64);
        assert_eq!(
            retried.packet_count,
            retried.synthesis.generated_frames.div_ceil(2)
        );
        assert!(same_samples(&retried_pcm[index], &pcm[original]));
    }
}

#[test]
fn heterogeneous_prepared_requests_match_singletons_and_cancel_independently() {
    use ftts_core::{
        EngineError, SynthesisLanguage,
        batching::{BatchSchedulerConfig, BatchingPolicy},
    };

    let Some(bundle) = model_bundle() else {
        eprintln!("SKIP: configure FTTS_MODEL_DIR for heterogeneous native PCM parity");
        return;
    };
    let model = LoadedModel::load(&bundle).unwrap();
    let engine = TtsEngine::new(ftts_core::EngineConfig {
        admission: ftts_core::admission::AdmissionPolicy {
            max_new_tokens: 4,
            ..Default::default()
        },
        ..Default::default()
    })
    .unwrap();
    let plans = [
        ("Good morning.", SynthesisLanguage::English),
        ("Buenos dias, como estas?", SynthesisLanguage::Spanish),
        (
            "A different sentence for automatic language.",
            SynthesisLanguage::Auto,
        ),
    ]
    .map(|(text, language)| {
        let mut request = SynthesisRequest::new(text);
        request.language = language;
        synth::prepare_xvector_synthesis_with_policy(&model, &request, engine.admission_policy())
            .unwrap()
    });
    let speakers = ["aria", "james"].map(|name| {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("presets")
            .join(format!("{name}.spk"));
        synth::read_speaker_vector(&path).unwrap()
    });
    let tokens: [CancellationToken; 6] = std::array::from_fn(|_| CancellationToken::new());
    tokens[3].cancel();
    // Successful rows are separated by an invalid voice and a pre-cancelled request.
    // Text, language, seed and packet schedule differ across all successful rows.
    let specs = [
        (0, 0, 7, 1),
        (0, 2, 8, 1),
        (1, 1, 31, 3),
        (2, 0, 47, 2),
        (2, 0, 83, 2),
        (1, 1, 97, 0),
    ];
    let requests: Vec<_> = specs
        .iter()
        .enumerate()
        .map(
            |(index, &(plan, speaker, seed, packet_frames))| synth::PreparedXVectorBatchRequest {
                plan: &plans[plan],
                speaker: if speaker < speakers.len() {
                    &speakers[speaker]
                } else {
                    &[]
                },
                seed,
                cancellation: &tokens[index],
                packet_frames,
            },
        )
        .collect();
    let config = BatchSchedulerConfig {
        policy: BatchingPolicy::Throughput {
            max_batch_size: 3,
            queue_delay: std::time::Duration::ZERO,
        },
        max_admitted_streams: requests.len(),
        ..Default::default()
    };
    let mut pcm: [Vec<f32>; 6] = std::array::from_fn(|_| Vec::new());
    let mut packets = [0_u64; 6];
    let results = synth::synthesize_prepared_xvector_requests_to(
        &model,
        &engine,
        &requests,
        config,
        |index, samples, frames| {
            assert!([0, 2, 4].contains(&index), "invalid row emitted audio");
            assert!((1..=requests[index].packet_frames).contains(&frames));
            assert_eq!(samples.len(), frames * ftts_core::audio::SAMPLES_PER_FRAME);
            pcm[index].extend_from_slice(samples);
            packets[index] += 1;
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(results.len(), requests.len());
    assert!(matches!(results[1], Err(EngineError::Generation(_))));
    assert_eq!(results[3], Err(EngineError::Cancelled));
    assert!(matches!(
        results[5],
        Err(EngineError::InvalidConfiguration(_))
    ));
    for index in [0, 2, 4] {
        let request = &requests[index];
        let result = results[index].as_ref().unwrap();
        let reference = synth::synthesize_prepared_xvector(
            &model,
            &engine,
            request.plan,
            request.speaker,
            request.seed,
            request.cancellation,
            &|_| {},
            request.packet_frames,
            None,
        )
        .unwrap();
        assert!(!pcm[index].is_empty(), "request {index} emitted no PCM");
        assert_eq!(result.synthesis.generated_frames, reference.frames);
        assert_eq!(result.synthesis.stop_reason, reference.stop_reason);
        assert_eq!(
            result.synthesis.prepared_token_count,
            reference.prepared_token_count
        );
        assert_eq!(result.sample_count, pcm[index].len() as u64);
        assert_eq!(result.packet_count, packets[index]);
        assert_eq!(
            result.packet_count,
            result
                .synthesis
                .generated_frames
                .div_ceil(request.packet_frames as u64)
        );
        assert!(
            same_samples(&pcm[index], &reference.pcm),
            "request {index} lost its own text, language, seed, voice or codec history"
        );
    }

    // Reorder the plans and cancel just one caller after its first delivery.
    // The surviving caller must still match its earlier independently seeded run.
    let cancel_one = CancellationToken::new();
    let keep_one = CancellationToken::new();
    let requests = [
        synth::PreparedXVectorBatchRequest {
            plan: &plans[2],
            speaker: &speakers[0],
            seed: 83,
            cancellation: &cancel_one,
            packet_frames: 1,
        },
        synth::PreparedXVectorBatchRequest {
            plan: &plans[1],
            speaker: &speakers[1],
            seed: 31,
            cancellation: &keep_one,
            packet_frames: 2,
        },
    ];
    let mut cancelled_packets = 0;
    let mut survivor_pcm = Vec::new();
    let results = synth::synthesize_prepared_xvector_requests_to(
        &model,
        &engine,
        &requests,
        config,
        |index, samples, _frames| {
            if index == 0 {
                cancelled_packets += 1;
                cancel_one.cancel();
            } else {
                survivor_pcm.extend_from_slice(samples);
            }
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(cancelled_packets, 1);
    assert_eq!(results[0], Err(EngineError::Cancelled));
    let survivor = results[1].as_ref().unwrap();
    assert_eq!(survivor.sample_count, survivor_pcm.len() as u64);
    assert!(!keep_one.is_cancelled());
    assert!(same_samples(&survivor_pcm, &pcm[2]));
}

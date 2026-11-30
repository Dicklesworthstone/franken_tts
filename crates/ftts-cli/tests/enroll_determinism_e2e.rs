//! Metamorphic invariant: identical voice input → identical enrolled voice bytes.
//!
//! The hash-stability half of `frankentts-v-metamorphic-0wq`'s invariant list. Enrollment
//! is a pure function of the reference audio and the pinned model weights — decode,
//! optional cleanup, log-mel, speaker encoder, and canonical pack serialization carry no
//! clock, no randomness, and no paths — so enrolling the SAME reference twice MUST
//! produce byte-identical `.ftvoice` files. A single differing byte means hidden state
//! (thread-count-dependent reductions, uninitialized scratch, time-based fields) leaked
//! into the pipeline, and every future voice-card or provenance feature that hashes the
//! pack would inherit the flake.
//!
//! Negative control included: two DIFFERENT references must produce different vectors,
//! so the equality above cannot pass against a constant.
//!
//! Model-gated: enrollment needs the real speaker encoder; absence reports an honest
//! skip and passes.

#![cfg(feature = "ultra-tests")]

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use ftts_core::audio::WavWriter;

/// Skip receipts go to stderr as NDJSON in the same shape the conformance crate emits —
/// a skipped test says why, on the record.
fn emit_skip(test: &str, reason: &str) {
    eprintln!(
        "receipt: {{\"test\":\"{test}\",\"outcome\":\"skipped\",\"reason\":\"{reason}\",\
         \"contract\":\"Metamorphic/voice-hash-stability\",\"seam\":\"enroll.voice_pack\"}}"
    );
}

/// Canonical locations first (FTTS_MODEL_DIR, then ~/.cache/franken_tts/model), then the
/// git-ignored in-tree truth-pack snapshot that rsyncs to workers — enrollment must be
/// measurable wherever its checkpoint already is.
fn model_path() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("FTTS_MODEL_DIR") {
        candidates.push(PathBuf::from(dir));
    }
    #[allow(deprecated)]
    let home = std::env::home_dir();
    if let Some(home) = home {
        candidates.push(home.join(".cache/franken_tts/model"));
    }
    candidates
        .push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/truth-pack/snapshots/hf"));
    candidates.into_iter().find_map(|root| {
        [
            "vocab.json",
            "merges.txt",
            "tokenizer_config.json",
            "speech_tokenizer/model.safetensors",
        ]
        .iter()
        .all(|required| root.join(required).is_file())
        .then(|| {
            [
                root.join("qwen3-tts-12hz-0.6b-base.fttsq"),
                root.join("model.safetensors"),
            ]
            .into_iter()
            .find(|candidate| candidate.is_file())
        })
        .flatten()
    })
}

/// A scratch directory for this test's artifacts. Never deleted — small, uniquely named.
fn scratch_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ftts-enroll-determinism-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

/// Writes a mono 24 kHz WAV with a deterministic synthesized contour: `seed` picks the
/// harmonics so different seeds produce genuinely different voice-shaped signals while
/// the same seed reproduces the exact same PCM. The syllabic envelope supplies a genuine
/// pause floor; a constant-energy tone is a tonal bed rather than speech and the enrollment
/// VAD correctly refuses it.
fn write_reference_wav(path: &std::path::Path, seconds: usize, seed: u64) {
    let sample_rate = ftts_core::audio::SAMPLE_RATE_HZ as usize;
    let samples: Vec<f32> = (0..sample_rate * seconds)
        .map(|index| {
            let t = index as f32 / sample_rate as f32;
            let base = (seed as f32 * 13.7) + 90.0;
            let wobble = (2.0 * std::f32::consts::PI * 3.0 * t).sin() * 12.0;
            let f0 = base + wobble;
            let phase = 2.0 * std::f32::consts::PI * f0 * t;
            let carrier = 0.35 * phase.sin()
                + 0.18 * (2.0 * phase).sin()
                + 0.09 * (3.0 * phase).sin()
                + 0.04 * ((index % 97) as f32 / 97.0 - 0.5);
            let envelope = (2.0 * std::f32::consts::PI * 2.5 * t).sin().powi(2);
            carrier * envelope
        })
        .collect();
    let file = std::fs::File::create(path).expect("reference wav");
    let mut writer = WavWriter::new(file, ftts_core::audio::SAMPLE_RATE_HZ).expect("wav writer");
    writer.write_samples(&samples).expect("write samples");
    writer.finish().expect("finish wav");
}
fn enroll(reference: &std::path::Path, output: &std::path::Path, model: &Path) {
    let output = Command::new(env!("CARGO_BIN_EXE_ftts"))
        .args([
            "enroll",
            reference.to_str().expect("utf8 reference"),
            "-o",
            output.to_str().expect("utf8 output"),
            "--no-denoise",
            "--mode",
            "quick",
            "--consent-attest",
            "--model",
            model.to_str().expect("utf8 model"),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("ftts spawns");
    assert!(
        output.status.success(),
        "enroll failed with {} for {}: {}",
        output.status,
        reference.display(),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn identical_reference_enrolls_byte_identical_voice_bytes() {
    const TEST: &str = "identical_reference_enrolls_byte_identical_voice_bytes";
    let Some(model) = model_path() else {
        emit_skip(TEST, "model not present");
        return;
    };

    let scratch = scratch_dir("same");
    let reference = scratch.join("reference.wav");
    write_reference_wav(&reference, 4, 11);

    // Enroll the SAME input twice, into separate outputs, in separate processes.
    let first = scratch.join("first.ftvoice");
    let second = scratch.join("second.ftvoice");
    enroll(&reference, &first, &model);
    enroll(&reference, &second, &model);

    let first_bytes = std::fs::read(&first).expect("first voice pack");
    let second_bytes = std::fs::read(&second).expect("second voice pack");
    let first_pack = ftts_artifacts::voice::parse_voice_pack(&first_bytes)
        .expect("first enrollment must be a valid voice pack");
    let second_pack = ftts_artifacts::voice::parse_voice_pack(&second_bytes)
        .expect("second enrollment must be a valid voice pack");
    assert_eq!(
        first_pack.embedding.len(),
        ftts_artifacts::voice::SPEAKER_EMBEDDING_LEN,
        "enrolled pack does not carry a complete speaker embedding"
    );
    assert_eq!(first_pack.embedding, second_pack.embedding);
    assert_eq!(
        first_bytes, second_bytes,
        "identical reference produced DIFFERENT voice bytes — nondeterminism leaked into \
         the enrollment pipeline (decode, cleanup, mel, encoder, or serialization)"
    );

    // Negative control: a different voice-shaped input must not enroll to the same bytes.
    let other = scratch.join("other.wav");
    write_reference_wav(&other, 4, 19);
    let third = scratch.join("third.ftvoice");
    enroll(&other, &third, &model);
    let third_bytes = std::fs::read(&third).expect("third voice pack");
    let third_pack = ftts_artifacts::voice::parse_voice_pack(&third_bytes)
        .expect("third enrollment must be a valid voice pack");
    assert_ne!(
        first_pack.embedding, third_pack.embedding,
        "different references produced IDENTICAL embeddings; the equality check above \
         would have been vacuous"
    );

    eprintln!(
        "receipt: {{\"test\":\"{TEST}\",\"outcome\":\"passed\",\"bytes\":{},\"note\":\
         \"two-process enroll of one wav is byte-stable; distinct wav diverges\"}}",
        first_bytes.len()
    );
}

#[test]
fn warm_enrollment_matches_standalone_encoder() {
    use ftts_cli::synth::{LoadedModel, ModelBundle, ReferenceCleanup, speaker_from_reference_pcm};

    const TEST: &str = "warm_enrollment_matches_standalone_encoder";
    let Some(path) = model_path() else {
        emit_skip(TEST, "model not present");
        return;
    };
    let bundle = ModelBundle::resolve(&path).expect("model bundle");
    let pcm: Vec<_> = (0..24_000)
        .map(|index| 0.4 * (index as f32 * 0.052).sin())
        .collect();
    let expected = speaker_from_reference_pcm(&bundle, pcm.clone(), ReferenceCleanup::default())
        .expect("standalone enrollment");
    let model = LoadedModel::load(&bundle).expect("load synthesis model");
    let actual = model
        .speaker_from_reference_pcm(pcm, ReferenceCleanup::default())
        .expect("enroll on the loaded model");
    assert_eq!(actual, expected);
}

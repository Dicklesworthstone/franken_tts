//! franken_tts in the browser: the Qwen3-TTS pipeline behind `wasm-bindgen`.
//!
//! The engine here is the same library the CLI runs — same checkpoint hydration, same
//! generator, same codec — loaded from in-memory buffers because wasm has no filesystem.
//! Everything stays on the caller's thread: the KernelTeam is compiled out on wasm32
//! (`ftts_kernels::team::armed` returns `None`), hydration takes its serial walks, and the
//! int8 route hydrates artifact-natively from the digest-verified buffer, so hot weights are
//! never widened to f32 — the difference between fitting in a browser heap and not.
//!
//! JS-facing conventions: methods return plain data (`Float32Array` PCM, JSON strings) and
//! errors surface as thrown strings, never panics — a panic in wasm is an opaque
//! `unreachable`, so every fallible edge maps to `Result<_, JsValue>`.

use ftts_model_qwen::checkpoint::CodecCheckpoint;
use wasm_bindgen::prelude::*;

#[cfg(any(not(unix), test))]
use ftts_core::SynthesisLanguage;
#[cfg(any(not(unix), test))]
use ftts_core::admission::{
    AdmissionPlan, AdmissionPolicy, AdmissionRejection, MAX_CONTEXT_TOKENS,
};
#[cfg(any(not(unix), test))]
use ftts_core::audio::MAX_CODEC_PACKET_FRAMES;
#[cfg(any(not(unix), test))]
use ftts_core::{NormalizationOptions, PreparedText, TextPreparer};
#[cfg(any(not(unix), test))]
use ftts_model_qwen::checkpoint::TalkerCheckpoint;

// The hydration-from-bytes and synthesis surface exists only where there is no filesystem
// (everything `#[cfg(not(unix))]` below); these imports are gated with it so the workspace's
// native `--all-targets` pass stays warning-free.
#[cfg(not(unix))]
use ftts_core::{FrameGenerator, FrameStep, UtteranceStart};
#[cfg(not(unix))]
use ftts_model_qwen::checkpoint::TextEmbeddingTable;
#[cfg(not(unix))]
use ftts_model_qwen::generate::{QwenGenerator, QwenGeneratorConfig, ReferencePrompt};
#[cfg(not(unix))]
use ftts_model_qwen::microdecoder::MicrodecoderConfig;
#[cfg(any(not(unix), test))]
use ftts_model_qwen::prompt::{CloneMode, PromptMode};
#[cfg(not(unix))]
use ftts_model_qwen::sampler::SamplingMode;
#[cfg(not(unix))]
use ftts_model_qwen::speaker::{Encoder as SpeakerEncoder, log_mel_from_24khz_pcm};
#[cfg(not(unix))]
use ftts_model_qwen::talker::TalkerConfig;
#[cfg(any(not(unix), test))]
use ftts_model_qwen::tokenizer::QwenTokenizer;
#[cfg(not(unix))]
use ftts_model_qwen::tokenizer::TokenizerFiles;
#[cfg(not(unix))]
use std::path::Path;
#[cfg(not(unix))]
use std::sync::Arc;

/// Largest browser voice import, including an optional portable reference recording.
pub const MAX_VOICE_FILE_BYTES: usize = 64 * 1024 * 1024;

/// Bound transcript bytes before BPE can allocate its per-byte intermediate state.
/// This is a browser import limit, independent of the portable artifact's native format.
pub const MAX_VOICE_TRANSCRIPT_BYTES: usize = 1024 * 1024;

#[derive(Debug)]
struct VoiceReference {
    transcript: String,
    codec_codes: Vec<u16>,
}

/// Validated, immutable synthesis conditioning from a portable `.ftvoice` or raw `.spk`.
///
/// The original file remains owned by JavaScript for lossless save/export. Rust keeps only
/// the conditioning it needs: a QUALITY pack retains its transcript and reference codes;
/// embedding-only packs and legacy vectors remain quick voices. No model is loaded by import.
#[wasm_bindgen]
#[derive(Debug)]
pub struct WasmVoice {
    embedding: Vec<f32>,
    reference: Option<VoiceReference>,
}

impl WasmVoice {
    fn parse(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_VOICE_FILE_BYTES {
            return Err(format!(
                "voice file exceeds the {MAX_VOICE_FILE_BYTES}-byte import limit"
            ));
        }
        let voice = if bytes.starts_with(ftts_artifacts::voice::VOICE_MAGIC) {
            let pack = ftts_artifacts::voice::parse_voice_pack(bytes)
                .map_err(|error| error.to_string())?;
            let reference = match (pack.transcript, pack.codec_codes) {
                (_, None) => None,
                (Some(transcript), Some(codes)) => Some(VoiceReference {
                    transcript,
                    codec_codes: codes
                        .into_iter()
                        .map(u16::try_from)
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|error| {
                            format!("reference codec code is out of range: {error}")
                        })?,
                }),
                (None, Some(_)) => {
                    return Err(
                        "a reference voice must contain both its transcript and codec codes"
                            .to_owned(),
                    );
                }
            };
            Self {
                embedding: pack.embedding,
                reference,
            }
        } else {
            if bytes.len() != ftts_artifacts::voice::EMBEDDING_BYTES {
                return Err(format!(
                    "voice must be a .ftvoice pack or exactly {} bytes of .spk data",
                    ftts_artifacts::voice::EMBEDDING_BYTES
                ));
            }
            Self {
                embedding: bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|chunk| f32::from_le_bytes(*chunk))
                    .collect(),
                reference: None,
            }
        };
        validate_speaker(&voice.embedding)?;
        if let Some(reference) = &voice.reference {
            if reference.transcript.len() > MAX_VOICE_TRANSCRIPT_BYTES {
                return Err(format!(
                    "reference transcript exceeds the {MAX_VOICE_TRANSCRIPT_BYTES}-byte browser limit"
                ));
            }
            if reference.transcript.trim().is_empty() {
                return Err("a reference voice must contain a nonempty transcript".to_owned());
            }
            let frames = reference.codec_codes.len() / ftts_model_qwen::codec::CODEC_GROUPS;
            if frames == 0
                || !reference
                    .codec_codes
                    .len()
                    .is_multiple_of(ftts_model_qwen::codec::CODEC_GROUPS)
            {
                return Err(
                    "reference codec codes must contain complete, nonempty 16-code frames"
                        .to_owned(),
                );
            }
            if frames >= ftts_core::admission::MAX_CONTEXT_TOKENS as usize {
                return Err("reference codec frames exceed the model context limit".to_owned());
            }
        }
        Ok(voice)
    }
}

#[wasm_bindgen]
impl WasmVoice {
    /// Import a digest-verified voice pack or a finite 1,024-float little-endian vector.
    ///
    /// QUICK packs may retain transcript metadata without codec codes; like native
    /// synthesis, these use only the speaker embedding. Codes require a nonempty
    /// transcript and always select ICL, never an embedding-only fallback.
    ///
    /// # Errors
    ///
    /// Throws for oversized, corrupt, incompatible, or incomplete voice conditioning.
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8]) -> Result<Self, JsValue> {
        Self::parse(bytes).map_err(|error| js_error("voice import rejected", error))
    }

    /// An owned copy for visualization; using this alone intentionally omits ICL conditioning.
    #[must_use]
    pub fn speaker_vector(&self) -> Vec<f32> {
        self.embedding.clone()
    }

    /// Whether synthesis must use this voice's transcript-backed reference continuation.
    #[must_use]
    pub fn uses_reference(&self) -> bool {
        self.reference.is_some()
    }
}

fn validate_speaker(speaker: &[f32]) -> Result<(), String> {
    if speaker.len() != ftts_artifacts::voice::SPEAKER_EMBEDDING_LEN {
        return Err(format!(
            "speaker vector must be exactly 1,024 floats, found {}",
            speaker.len()
        ));
    }
    if let Some(index) = speaker.iter().position(|value| !value.is_finite()) {
        return Err(format!(
            "speaker vector contains a non-finite value at index {index}"
        ));
    }
    Ok(())
}

#[cfg(any(not(unix), test))]
#[derive(Clone, Copy)]
struct SynthesisVoice<'a> {
    speaker: &'a [f32],
    reference: Option<&'a VoiceReference>,
}

#[cfg(any(not(unix), test))]
impl<'a> SynthesisVoice<'a> {
    fn xvector(speaker: &'a [f32]) -> Self {
        Self {
            speaker,
            reference: None,
        }
    }

    fn imported(voice: &'a WasmVoice) -> Self {
        Self {
            speaker: &voice.embedding,
            reference: voice.reference.as_ref(),
        }
    }
}

/// Shared text preparation for row discovery and actual synthesis. No checkpoint rows,
/// projected reference embeddings, or KV state are allocated before this geometry check.
#[cfg(any(not(unix), test))]
struct VoiceText {
    prepared: PreparedText,
    wrapped_reference: Option<Vec<u32>>,
    row_ids: Vec<u32>,
    prompt_mode: PromptMode,
    prompt_positions: usize,
}

#[cfg(any(not(unix), test))]
impl VoiceText {
    fn prepare(
        tokenizer: &QwenTokenizer,
        text: &str,
        voice: SynthesisVoice<'_>,
        language: SynthesisLanguage,
    ) -> Result<Self, String> {
        validate_speaker(voice.speaker)?;
        let raw = tokenizer
            .prepare(text, &NormalizationOptions::default())
            .map_err(|error| format!("text preparation failed: {error}"))?;
        let wrapped = checked_target_ids(&raw.token_ids).map_err(|error| error.to_string())?;
        let wrapped_reference = voice
            .reference
            .map(|reference| {
                let transcript =
                    ftts_model_qwen::prompt::wrap_reference_transcript(&reference.transcript);
                let ids = tokenizer.encode(&transcript).map_err(|_| {
                    "cannot tokenize voice transcript with this tokenizer".to_owned()
                })?;
                validate_text_tokens(ids.len() as u64).map_err(|error| error.to_string())?;
                Ok::<_, String>(ids)
            })
            .transpose()?;
        let reference_inner = wrapped_reference
            .as_deref()
            .map(ftts_model_qwen::prompt::reference_text_ids)
            .transpose()
            .map_err(|error| error.to_string())?;
        let prompt_mode = PromptMode {
            clone_mode: if voice.reference.is_some() {
                CloneMode::Icl
            } else {
                CloneMode::XVector
            },
            non_streaming_mode: false,
        };
        let prompt_positions = ftts_model_qwen::prompt::prefill_positions_for_header(
            prompt_mode,
            ftts_model_qwen::checkpoint::clone_header_positions(language),
            raw.token_ids.len(),
            reference_inner.map(<[u32]>::len),
            voice.reference.map(|reference| {
                reference.codec_codes.len() / ftts_model_qwen::codec::CODEC_GROUPS
            }),
            false,
        )
        .map_err(|error| error.to_string())?;
        if prompt_positions as u64 >= MAX_CONTEXT_TOKENS {
            return Err("voice reference leaves no model context for generated speech".to_owned());
        }
        let mut row_ids = TalkerCheckpoint::utterance_text_ids_with_reference(
            &wrapped,
            reference_inner.unwrap_or_default(),
        );
        row_ids.sort_unstable();
        row_ids.dedup();
        Ok(Self {
            prepared: PreparedText::new(wrapped, raw.normalization_trace),
            wrapped_reference,
            row_ids,
            prompt_mode,
            prompt_positions,
        })
    }

    fn prepare_admitted(
        tokenizer: &QwenTokenizer,
        text: &str,
        voice: SynthesisVoice<'_>,
        options: &SynthesisOptions,
    ) -> Result<(Self, AdmissionPlan), String> {
        let prepared = Self::prepare(tokenizer, text, voice, options.language)?;
        let admission = options
            .admit(
                prepared.prompt_positions as u64,
                prepared.prepared.token_ids.len() as u64,
            )
            .map_err(|error| error.to_string())?;
        Ok((prepared, admission))
    }
}

/// The ICL waveform is a continuation of the reference, so its codec must observe the
/// reference frames too. Keep discarded PCM to one frame and yield at every boundary:
/// a serial browser can process cancellation only while JavaScript owns the event loop.
#[cfg(any(not(unix), test))]
async fn prime_reference_frames<D, F, R, E>(
    reference: &VoiceReference,
    mut decode: D,
    checkpoint: &mut F,
) -> Result<(), E>
where
    D: FnMut(&[i32], usize, &mut Vec<f32>) -> Result<(), E>,
    F: FnMut(&[f32]) -> R,
    R: std::future::Future<Output = Result<(), E>>,
{
    let mut discarded = Vec::new();
    checkpoint(&[]).await?;
    let (frames, _) = reference
        .codec_codes
        .as_chunks::<{ ftts_model_qwen::codec::CODEC_GROUPS }>();
    let frame_count = frames.len();
    for (index, frame) in frames.iter().enumerate() {
        let mut codes = [0_i32; ftts_model_qwen::codec::CODEC_GROUPS];
        for (output, &input) in codes.iter_mut().zip(frame) {
            *output = i32::from(input);
        }
        decode(&codes, frame_count - index, &mut discarded)?;
        discarded.clear();
        checkpoint(&[]).await?;
    }
    Ok(())
}

/// Controls belong to one synthesis call, never to the shared model. The browser worker
/// awaits cold-row reads before entering Rust, so an engine-wide language setter could let
/// another request change the first request's conditioning while those reads are pending.
#[cfg(any(not(unix), test))]
#[derive(Debug, PartialEq)]
struct SynthesisOptions {
    seed: u64,
    max_frames: u32,
    packet_frames: u32,
    language: SynthesisLanguage,
}

#[cfg(any(not(unix), test))]
impl SynthesisOptions {
    fn new(
        seed: u64,
        max_frames: u32,
        packet_frames: u32,
        language: Option<&str>,
    ) -> Result<Self, ftts_core::language::ParseSynthesisLanguageError> {
        Ok(Self {
            seed,
            max_frames,
            packet_frames,
            language: language.map(str::parse).transpose()?.unwrap_or_default(),
        })
    }

    fn packet_target(&self) -> Result<usize, ftts_core::GenerationError> {
        let target = if self.packet_frames == 0 {
            4
        } else {
            self.packet_frames as usize
        };
        if target > MAX_CODEC_PACKET_FRAMES {
            return Err(ftts_core::GenerationError::new(format!(
                "packet_frames must be 0 (default) or between 1 and {MAX_CODEC_PACKET_FRAMES}"
            )));
        }
        Ok(target)
    }

    fn packet_code_capacity(&self, frame_cap: usize) -> Result<usize, ftts_core::GenerationError> {
        self.packet_target()?
            .min(frame_cap)
            .checked_mul(ftts_model_qwen::talker::CODE_GROUP_COUNT)
            .ok_or_else(|| ftts_core::GenerationError::new("codec packet capacity overflow"))
    }

    fn admit(
        &self,
        prompt_positions: u64,
        text_tokens: u64,
    ) -> Result<AdmissionPlan, AdmissionRejection> {
        let mut policy = AdmissionPolicy::default();
        if self.max_frames != 0 {
            // Match native FTTS_MAX_FRAMES: an explicit cap replaces the default and
            // disables the text heuristic, while context and memory limits still apply.
            policy.max_new_tokens = u64::from(self.max_frames);
            policy.heuristic_eos_backstop = false;
        }
        policy.admit_with_text_tokens(prompt_positions, text_tokens)
    }
}

#[cfg(any(not(unix), test))]
fn validate_text_tokens(text_tokens: u64) -> Result<(), AdmissionRejection> {
    if text_tokens >= MAX_CONTEXT_TOKENS {
        return Err(AdmissionRejection::TextExceedsLimit {
            text_tokens,
            ceiling: MAX_CONTEXT_TOKENS,
        });
    }
    Ok(())
}

/// Reject before requesting cold rows or allocating projected text. Check the raw count
/// first so an already oversized token buffer is not copied just to add its wrappers.
#[cfg(any(not(unix), test))]
fn checked_target_ids(token_ids: &[u32]) -> Result<Vec<u32>, AdmissionRejection> {
    validate_text_tokens(token_ids.len() as u64)?;
    let wrapped = TalkerCheckpoint::wrap_target_ids(token_ids);
    validate_text_tokens(wrapped.len() as u64)?;
    Ok(wrapped)
}

/// Whole-buffer browser calls may return PCM only after the model emitted EOS.
/// A frame limit is a refusal, just as in native `SynthesizedAudio::into_complete`;
/// otherwise a clipped utterance looks indistinguishable from successful speech.
#[cfg(any(not(unix), test))]
fn next_bounded_frame(
    generator: &mut dyn ftts_core::FrameGenerator,
    emitted: usize,
    limit: usize,
    checkpoint: &dyn Fn() -> Result<(), ftts_core::EngineError>,
) -> Result<ftts_core::FrameStep, ftts_core::EngineError> {
    checkpoint()?;
    if emitted >= limit {
        return Err(ftts_core::EngineError::Generation(
            ftts_core::GenerationError::new(format!(
                "frame_cap_reached: speech did not finish within {limit} frames; \
             shorten the text or increase the frame limit"
            )),
        ));
    }
    generator.next_frame_with_checkpoint(checkpoint)
}

/// Validate a whole decoded packet before counting it or exposing it to JavaScript.
/// Final partial packets use their actual frame count. Finite samples remain untouched,
/// including overshoots; clipping here would change the native/browser PCM contract.
#[cfg(any(not(unix), test))]
fn validate_codec_packet(pcm: &[f32], frames: usize) -> Result<(), String> {
    let expected = frames
        .checked_mul(ftts_core::audio::SAMPLES_PER_FRAME)
        .ok_or_else(|| "codec sample count overflow".to_owned())?;
    if pcm.len() != expected {
        return Err(format!(
            "codec returned {} samples for {frames} frames; expected {expected}",
            pcm.len(),
        ));
    }
    if let Some(index) = pcm.iter().position(|sample| !sample.is_finite()) {
        return Err(format!(
            "codec returned a non-finite sample at packet index {index}"
        ));
    }
    Ok(())
}

/// Canonical target-language choices, including `auto`, as a JSON array.
#[must_use]
#[wasm_bindgen]
pub fn synthesis_languages() -> String {
    serde_json::json!(ftts_core::SynthesisLanguage::ALL.map(|language| language.as_str()))
        .to_string()
}

/// The built-in voices, mirrored from the CLI's preset table (same files, same names).
const PRESET_VOICES: &[(&str, &str, &[u8])] = &[
    (
        "matt",
        "warm, easy, masculine — the out-of-box default",
        include_bytes!("../../ftts-cli/presets/matt.spk"),
    ),
    (
        "james",
        "natural, conversational, masculine",
        include_bytes!("../../ftts-cli/presets/james.spk"),
    ),
    (
        "leo",
        "relaxed, resonant, masculine",
        include_bytes!("../../ftts-cli/presets/leo.spk"),
    ),
    (
        "robert",
        "steady, measured, masculine",
        include_bytes!("../../ftts-cli/presets/robert.spk"),
    ),
    (
        "judy",
        "bright, articulate, feminine",
        include_bytes!("../../ftts-cli/presets/judy.spk"),
    ),
    (
        "aria",
        "clear, warm, feminine",
        include_bytes!("../../ftts-cli/presets/aria.spk"),
    ),
    (
        "ember",
        "the same character a few semitones deeper",
        include_bytes!("../../ftts-cli/presets/ember.spk"),
    ),
    (
        "liam",
        "thoughtful, engaging, masculine",
        include_bytes!("../../ftts-cli/presets/liam.spk"),
    ),
    (
        "anthony",
        "authoritative, articulate, masculine",
        include_bytes!("../../ftts-cli/presets/anthony.spk"),
    ),
    (
        "russell",
        "rich, warm, masculine",
        include_bytes!("../../ftts-cli/presets/russell.spk"),
    ),
    (
        "steve",
        "direct, energetic, masculine",
        include_bytes!("../../ftts-cli/presets/steve.spk"),
    ),
    (
        "daniel",
        "clear, calm, masculine",
        include_bytes!("../../ftts-cli/presets/daniel.spk"),
    ),
    (
        "meryl",
        "expressive, poised, feminine",
        include_bytes!("../../ftts-cli/presets/meryl.spk"),
    ),
    (
        "laurence",
        "deep, measured, masculine",
        include_bytes!("../../ftts-cli/presets/laurence.spk"),
    ),
    (
        "jack",
        "crisp, confident, masculine",
        include_bytes!("../../ftts-cli/presets/jack.spk"),
    ),
    (
        "michael",
        "warm, dynamic, masculine",
        include_bytes!("../../ftts-cli/presets/michael.spk"),
    ),
    (
        "jodie",
        "warm, expressive, feminine",
        include_bytes!("../../ftts-cli/presets/jodie.spk"),
    ),
    (
        "denzel",
        "commanding, charismatic, masculine",
        include_bytes!("../../ftts-cli/presets/denzel.spk"),
    ),
];

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = error)]
    fn console_error(message: &str);
}

/// Routes Rust panics to `console.error` with the real message and location — without this a
/// release-wasm panic surfaces as an opaque `RuntimeError: unreachable`.
#[wasm_bindgen(start)]
pub fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        console_error(&format!("ftts-wasm panic: {info}"));
    }));
    // DISC-006 seam taps (frankentts-p16p) route through the same console channel. Emission
    // itself stays off until a host calls `set_debug_taps(true)`; the sink only decides WHERE
    // lines would go.
    ftts_model_qwen::generate::install_tap_sink(Box::new(console_error));
}

/// Wasm linear memory in bytes, read from the engine itself.
///
/// The JS side can only sample this between calls, so a spike that happens INSIDE one synchronous
/// synthesize call is invisible there — and synthesis was measured to add 0.56 GB somewhere in
/// that call. This reads the page count directly, which is exact and costs one instruction.
#[cfg(target_arch = "wasm32")]
fn linear_memory_bytes() -> f64 {
    (core::arch::wasm32::memory_size(0) as f64) * 65_536.0
}
// Exists only where its (not-unix) callers do; without the unix bound it is dead code on the
// native hosts the workspace `--all-targets` check compiles.
#[cfg(all(not(target_arch = "wasm32"), not(unix)))]
fn linear_memory_bytes() -> f64 {
    0.0
}

fn js_error(context: &str, error: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&format!("{context}: {error}"))
}

/// Names and one-line characters of the built-in voices, as JSON.
#[wasm_bindgen]
#[must_use]
pub fn presets() -> String {
    let list: Vec<serde_json::Value> = PRESET_VOICES
        .iter()
        .map(|(name, character, _)| serde_json::json!({ "name": name, "character": character }))
        .collect();
    serde_json::Value::Array(list).to_string()
}

/// The 1,024-float x-vector of a built-in voice.
///
/// # Errors
///
/// Throws when the name is not a built-in.
#[wasm_bindgen]
pub fn preset_vector(name: &str) -> Result<Vec<f32>, JsValue> {
    let (_, _, bytes) = PRESET_VOICES
        .iter()
        .find(|(preset, _, _)| *preset == name)
        .ok_or_else(|| js_error("unknown preset", name))?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}

/// Which int8 route this build actually dispatches in the browser.
///
/// Exposed because the browser has no environment variables and no `robot backends`: without a
/// way to ask, a wasm build that silently fell back to the scalar loop would look exactly like
/// one running the SIMD128 island, and that difference is most of the frame time.
#[wasm_bindgen]
#[must_use]
pub fn int8_route() -> String {
    ftts_kernels::int8::Int8Tier::dispatch().as_str().to_owned()
}

/// Times one int8 GEMV at a real model reduction length and returns nanoseconds per dot.
///
/// A kernel benchmark rather than an end-to-end one on purpose: it isolates the thing the SIMD
/// island changes, needs no 2 GB model, and runs in a second. `tier` takes the route names from
/// [`ftts_kernels::int8::Int8Tier::as_str`] so a caller can A/B `scalar` against `wasm-simd128`
/// in the same process — same allocator, same warm caches, same engine — which is the only way
/// the ratio means anything.
///
/// Timing is the caller's job: wasm has no clock, so this returns after `rounds` passes and the
/// JS side divides by its own `performance.now()` delta.
///
/// # Errors
///
/// Throws when `tier` is not a route this build can execute.
#[wasm_bindgen]
pub fn bench_int8_gemv(tier: &str, k: usize, n: usize, rounds: usize) -> Result<f32, JsValue> {
    use ftts_kernels::int8::{Int8Tier, QuantizedMatrix, linear_q8, quantize_row_q8};

    let route = Int8Tier::available()
        .into_iter()
        .find(|candidate| candidate.as_str() == tier)
        .ok_or_else(|| js_error("unavailable int8 route", tier))?;

    // Deterministic operands spanning the full [-127, 127] range, so the measurement cannot be
    // flattered by a sparse or small-magnitude matrix.
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        // Top 16 bits → [0, 1) → [-0.5, 0.5). The earlier `>> 33` kept 31 bits, producing
        // values up to ~32767.5 — all positive and huge, the opposite of the full-sign
        // small-magnitude spread this comment promises (int8.rs:1090 has the honest form).
        ((state >> 48) as f32 / f32::from(u16::MAX)) - 0.5
    };
    let weight: Vec<f32> = (0..n * k).map(|_| next()).collect();
    let matrix = QuantizedMatrix::quantize(&weight, n, k);
    let activation: Vec<f32> = (0..k).map(|_| next()).collect();
    let mut x_q = vec![0_i8; k];
    let scale = quantize_row_q8(&activation, &mut x_q);
    let mut out = vec![0.0_f32; n];

    for _ in 0..rounds {
        linear_q8(&x_q, &[scale], &matrix, None, 1, &mut out, route);
    }
    // Returned so the optimizer cannot delete the loop it was asked to time.
    Ok(out.iter().sum())
}

/// Which int4 route this build dispatches in the browser.
#[wasm_bindgen]
#[must_use]
pub fn int4_route() -> String {
    ftts_kernels::int4::Q4Tier::dispatch().as_str().to_owned()
}

/// Times one int4 GEMV at a real model reduction length.
///
/// Implements the Gate (a) measurement hook for Wasm, allowing direct A/B benchmarking
/// against [`bench_int8_gemv`]. Per Doctrine #2, int4 microdecoder routing is prohibited
/// unless Gate (a) shows an end-to-end speedup over Q8.
#[wasm_bindgen]
pub fn bench_int4_gemv(k: usize, n: usize, rounds: usize) -> Result<f32, JsValue> {
    use ftts_kernels::int4::{QuantizedMatrixQ4, linear_q4};
    use ftts_kernels::int8::quantize_row_q8;

    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 48) as f32 / f32::from(u16::MAX)) - 0.5
    };
    let weight: Vec<f32> = (0..n * k).map(|_| next()).collect();
    let matrix = QuantizedMatrixQ4::quantize(&weight, n, k);
    let activation: Vec<f32> = (0..k).map(|_| next()).collect();
    let mut x_q = vec![0_i8; k];
    let scale = quantize_row_q8(&activation, &mut x_q);
    let mut out = vec![0.0_f32; n];

    for _ in 0..rounds {
        linear_q4(&x_q, &[scale], &matrix, None, 1, &mut out);
    }
    Ok(out.iter().sum())
}

/// Status of the Doctrine #2 double-gate for Wasm int4 microdecoder routing.
///
/// Returns a JSON string detailing the Gate (a) speed gate status and Gate (b) listening status.
/// Per Doctrine #2 and NE-005, routing remains OFF because in-register unpack overhead
/// renders Q4 slower than native Q8 on Wasm SIMD128.
#[wasm_bindgen]
#[must_use]
pub fn wasm_int4_gate_status() -> String {
    r#"{"status":"OFF","gate_a_speed":"FAILED_UNPACK_SLOWER","gate_b_listening":"SKIPPED_GATE_A_RED","disposition":"REVERT_TO_Q8"}"#.to_string()
}

/// Publishes the control block Workers park on, before the team has a size.
///
/// Call from the engine Worker — never the page's main thread, where `atomic.wait` traps. Each
/// Worker then instantiates this same module against the same `WebAssembly.Memory` and calls
/// [`worker_loop_entry`] with its index. Once they report parked, call [`arm_worker_team`] with
/// the count that actually started.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn publish_team_block() {
    ftts_kernels::team::publish_wasm_block();
}

/// Sizes the team once the Workers that will serve it have confirmed they are parked.
///
/// `partitions` counts the dispatcher too, so pass `readyWorkers + 1`. Anything <= 1 arms
/// nothing and the engine runs serially — the correct outcome on a browser without
/// `SharedArrayBuffer`, and on one where every Worker failed to start.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn arm_worker_team(partitions: usize) {
    ftts_kernels::team::arm_wasm_team(partitions);
}

/// The body a spawned Worker runs; never returns.
///
/// # Errors
///
/// Throws if called before [`arm_worker_team`] published the control block, which is a host
/// sequencing bug — parking on a block that does not exist would hang silently instead.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn worker_loop_entry(worker: usize) -> Result<(), JsValue> {
    if worker == 0 {
        return Err(js_error("worker index must be >= 1", "0 is the dispatcher"));
    }
    ftts_kernels::team::wasm_worker_loop(worker);
    Ok(())
}

/// How many partitions the int8 team is running with; 1 means serial.
#[cfg(not(unix))]
#[must_use]
#[wasm_bindgen]
pub fn worker_team_width() -> usize {
    ftts_kernels::team::partitions()
}

/// The loaded model: talker+microdecoder from the canonical artifact, codec from the raw
/// speech-tokenizer checkpoint, tokenizer from its three text files.
///
/// Gated off unix with the rest of the byte-oriented surface: native hosts run the CLI's
/// engine, and the workspace `--all-targets` check compiles this crate natively.
#[cfg(not(unix))]
#[wasm_bindgen]
pub struct WasmEngine {
    talker: TalkerCheckpoint,
    codec: CodecCheckpoint,
    tokenizer: QwenTokenizer,
    /// The fused W8A8 tables, built ONCE at hydration and lent to every utterance.
    ///
    /// This field is what replaced the artifact handle. Fusing QKV and gate‖up is a copy by
    /// definition, ~0.46 GB of Q8 duplicating bytes already in the staged artifact — and it used
    /// to happen on every synthesize call, landing on top of an already-peaked heap that wasm can
    /// never shrink. Built here instead, the artifact becomes dead the moment it exists, so it is
    /// released and the 0.69 GB hot prefix goes back to the allocator for the codec and the
    /// talker's widened tensors to reuse.
    int8: Option<Arc<ftts_model_qwen::generate::Int8Route>>,
    speaker_encoder: Option<SpeakerEncoder>,
    provided_q8_groups: Option<usize>,
    /// A synchronous, caller-owned cancellation signal. The host installs it immediately
    /// before synthesis and clears it after the call settles; no Wasm-memory sharing is needed.
    cancellation_probe: Option<js_sys::Function>,
    #[cfg(not(unix))]
    denoiser: Option<ftts_kernels::enhance::Enhancer>,
}

/// The FastEnhancer-S denoiser weights, embedded like the preset voices: 0.8 MB of
/// inference-form safetensors (see `docs/DENOISER.md` for the pin). Embedding them keeps
/// browser enrollment cleanup working with no extra fetch, no CORS surface, and no
/// divergence between what the CLI and the tab run.
#[cfg(not(unix))]
const DENOISER_SAFETENSORS: &[u8] =
    include_bytes!("../assets/fastenhancer-s-48k-denoise.safetensors");

/// Model bytes accumulated directly inside wasm linear memory, a slice at a time.
///
/// # Why this exists
///
/// Passing the artifact as a `Vec<u8>` makes wasm-bindgen copy it out of the JS `ArrayBuffer`
/// into linear memory, so a 1.3 GB model is **live twice** at the moment of construction. Desktop
/// Chrome absorbs 2.6 GB; an iPhone does not — the tab is reclaimed and the page "crashes while
/// loading". Streaming OPFS slices straight into a buffer that already lives in wasm keeps the JS
/// heap at one slice and the artifact at exactly one copy.
///
/// Capacity is reserved once, exactly, up front. That is the load-bearing detail: a `Vec` that
/// grows by doubling would transiently hold 1.3 GB *plus* its 2.6 GB successor while copying —
/// worse than the problem being solved. `try_reserve_exact` also turns an allocation failure into
/// a thrown error naming the number of bytes, rather than the opaque `unreachable` a wasm abort
/// shows the user.
/// # Why the two files are staged in sequence rather than together
///
/// The order is the whole optimization. Staging both raw files first and hydrating afterwards
/// means that at the moment the codec finishes widening, THREE allocations are live at once:
///
/// ```text
/// artifact raw   1.31 GB   (staged, still untouched)
/// codec raw      0.68 GB   (source, not yet droppable)
/// codec f32     ~1.36 GB   (CodecCheckpoint owns Vec<f32> for every tensor)
///                =======
/// peak          ~3.35 GB
/// ```
///
/// Dropping the codec source after the fact does not help: the peak has already happened. iOS
/// Safari reclaims the tab somewhere below that, which is why the page died the instant it said
/// "hydrating" even though the download had just succeeded.
///
/// Hydrating the codec BEFORE the artifact is staged removes the largest term from the peak
/// instead of from the aftermath:
///
/// ```text
/// phase 1   codec raw 0.68 + codec f32 1.36  = 2.04 GB, then the source drops -> 1.36 GB
/// phase 2   codec f32 1.36 + artifact 1.31   = 2.67 GB
/// ```
///
/// 2.67 GB against 3.35 GB, and nothing is ever read twice. The caller therefore drives:
/// `new(codec_bytes)` -> `push_codec` xN -> `finish_codec()` -> `reserve_fttsq(bytes)` ->
/// `push_fttsq` xN -> `WasmEngine::from_staging`. Each step refuses to run out of order.
#[wasm_bindgen]
pub struct ModelStaging {
    /// Codec tensors, widened as they arrive and moved into the checkpoint by `finish_codec`.
    ///
    /// Never a staged file. Holding the codec's 0.46 GB of source bytes to build a 0.457 GB
    /// checkpoint out of them meant paying for it twice, and wasm cannot hand the first copy
    /// back — linear memory only grows. Each tensor is widened on arrival and its incoming bytes
    /// released immediately, so the high-water mark is the finished set plus one tensor.
    codec_tensors: ftts_model_qwen::checkpoint::WidenedTensors,
    /// Bytes accepted into `codec_tensors`, for progress only.
    codec_filled: usize,
    /// Present only after `finish_codec`. Its presence IS the phase marker.
    codec: Option<CodecCheckpoint>,
    /// Reserved by `reserve_fttsq`, which refuses to run before the codec is hydrated.
    fttsq: Vec<u8>,
    /// The talker side, complete and artifact-free, once `finish_artifact` has run.
    ///
    /// Gated like the type it holds: hydration-from-bytes exists only where there is no
    /// filesystem, and the workspace `--all-targets` check compiles this crate natively.
    #[cfg(not(unix))]
    hydrated: Option<HydratedArtifact>,
    /// Set when the caller reserved only the artifact's hot prefix, holding the 622 MB cold text
    /// embedding out of linear memory. Checked against the artifact's own directory at hydration,
    /// so a caller that truncates at the wrong offset is refused rather than trusted. Carries the
    /// artifact's FULL declared length, because the directory's ranges must be validated against
    /// the real artifact rather than the bytes in hand — the elided section runs past the prefix
    /// by construction, so bounding by what is present rejects every prefix outright.
    cold_elided: Option<u64>,
    /// A combined artifact defers its trailing codec sections along with the cold table.
    /// They are streamed tensor-by-tensor only after the talker prefix has been released.
    codec_elided: bool,
    /// Bytes freed by `finish_codec`, so `filled` can keep reporting monotonic download progress
    /// after the source it was counting has gone away.
    codec_retired: usize,
}

#[wasm_bindgen]
impl ModelStaging {
    /// Reserve exact room for the codec checkpoint, the first file staged.
    ///
    /// The artifact is deliberately NOT reserved here — see the type-level note. Reserving it now
    /// would put its 1.31 GB back into the codec-hydration peak and undo the whole point.
    ///
    /// # Errors
    ///
    /// Throws when linear memory cannot be reserved, naming the byte count that failed — the
    /// honest signal on a device that simply does not have the memory.
    #[wasm_bindgen(constructor)]
    #[allow(clippy::new_without_default)] // a JS-facing constructor; Default has no JS caller
    pub fn new() -> ModelStaging {
        // Reserves NOTHING. Both buffers are claimed explicitly, by the caller, in the order the
        // caller wants them laid out — which is the whole lever now that wasm memory can only
        // grow. Reserving the codec here would pin it below the artifact permanently, and the
        // codec's buffer is the one that becomes a hole.
        ModelStaging {
            codec_tensors: ftts_model_qwen::checkpoint::WidenedTensors::new(),
            codec_filled: 0,
            codec: None,
            fttsq: Vec::new(),
            #[cfg(not(unix))]
            hydrated: None,
            cold_elided: None,
            codec_elided: false,
            codec_retired: 0,
        }
    }

    /// Hydrate the talker from the staged artifact, then RELEASE the artifact.
    ///
    /// The ordering step, and the reason this is a separate call rather than part of the final
    /// assembly. Building the fused int8 tables is what makes the artifact's 0.69 GB hot prefix
    /// dead — and wasm memory only ever grows, so the hole that release leaves is worth exactly
    /// whatever gets allocated after it. Running this BEFORE the codec is staged lets the codec's
    /// 0.46 GB of source and 0.457 GB of checkpoint land INSIDE that hole rather than on top of
    /// it. With the codec first, the same work peaked at 2.10 GB.
    ///
    /// # Errors
    ///
    /// Throws when staging is incomplete, the prefix does not match the artifact's own declared
    /// layout, or hydration fails — each named.
    ///
    /// Gated off unix like `finish_codec` below: [`HydratedArtifact`] is the byte-oriented
    /// loader's product and exists only where there is no filesystem.
    #[cfg(not(unix))]
    pub fn finish_artifact(&mut self) -> Result<(), JsValue> {
        if self.hydrated.is_some() {
            return Err(js_error(
                "artifact already hydrated",
                "finish_artifact twice",
            ));
        }
        if self.fttsq.len() != self.fttsq.capacity() {
            return Err(js_error(
                "artifact staging is incomplete",
                format!("{}/{}", self.fttsq.len(), self.fttsq.capacity()),
            ));
        }
        // `take` moves the bytes out, so the staging buffer is not a second owner keeping the
        // payload alive past the release this whole step exists to perform.
        let fttsq = std::mem::take(&mut self.fttsq);
        self.hydrated = Some(HydratedArtifact::build(
            fttsq,
            self.cold_elided,
            self.codec_elided,
        )?);
        Ok(())
    }

    /// Hand over one codec tensor's little-endian f32 bytes, widened on arrival.
    ///
    /// There is no staged file and no reservation. The codec used to arrive as a 0.46 GB
    /// safetensors buffer that a 0.457 GB checkpoint was then built out of — paying for the same
    /// weights twice, in a heap that can never shrink. Tensor by tensor, the caller's chunk is
    /// widened and released immediately, so the peak is the finished set plus one tensor.
    ///
    /// # Errors
    ///
    /// Throws once the codec is hydrated, for duplicate tensor names, non-finite values,
    /// or when the byte count is not a whole number of f32.
    pub fn push_codec_tensor(&mut self, name: &str, bytes: &[u8]) -> Result<(), JsValue> {
        if self.codec.is_some() {
            return Err(js_error(
                "codec already hydrated",
                "push_codec_tensor after finish",
            ));
        }
        self.codec_tensors
            .insert_f32_le(name, bytes)
            .map_err(|error| js_error("codec tensor rejected", error))?;
        self.codec_filled += bytes.len();
        Ok(())
    }

    /// Parse and widen the codec, then free its source bytes.
    ///
    /// This is the phase boundary. After it returns, the 0.68 GB of BF16 is gone and only the
    /// widened checkpoint remains, so the artifact can be staged against a much lower floor.
    ///
    /// # Errors
    ///
    /// Throws when the staged bytes are short of what was reserved, or when the checkpoint does
    /// not parse.
    ///
    /// Gated off unix for the same reason as the constructors below: `SafetensorsFile::from_bytes`
    /// is the byte-oriented loader that exists only where there is no filesystem. Native hosts go
    /// through the CLI's path-based loader instead, so this arm simply does not exist there — and
    /// the workspace's `--all-targets` check compiles this crate natively, which is what caught it.
    #[cfg(not(unix))]
    pub fn finish_codec(&mut self) -> Result<(), JsValue> {
        if self.codec.is_some() {
            return Err(js_error("codec already hydrated", "finish_codec twice"));
        }
        if self.codec_tensors.is_empty() {
            return Err(js_error(
                "no codec tensors were staged",
                "push_codec_tensor before finish_codec",
            ));
        }
        self.codec_tensors
            .validate_codec_decoder()
            .map_err(|error| js_error("codec inventory rejected", error))?;
        self.codec_retired = self.codec_filled;
        // Each tensor is MOVED out of the store as the checkpoint claims it, so the two never
        // hold the same weights at once. A name the checkpoint asks for and the caller never
        // pushed surfaces here as a missing-tensor error naming it, which is the honest failure
        // for an incomplete stream — never a zero-filled stand-in.
        let codec = CodecCheckpoint::load_from_store(
            &self.codec_tensors,
            Path::new("browser://codec.safetensors"),
        )
        .map_err(|error| js_error("codec hydration failed", error))?;
        self.codec = Some(codec);
        Ok(())
    }

    /// Reserve exact room for the artifact.
    ///
    /// # Why this no longer insists the codec goes first
    ///
    /// It used to, because the codec's source was the whole 0.68 GB file and holding it beside the
    /// artifact restored a ~3.35 GB peak. Both halves of that changed. The caller now stages only
    /// the codec's DECODER (~0.46 GB, since every tensor `CodecCheckpoint` reads is `decoder.*`),
    /// and the artifact is now a hot prefix rather than the whole file — so holding both is
    /// ~1.15 GB, below the peak the old ordering reached anyway.
    ///
    /// Ordering now matters for a different reason, and it points the other way. wasm memory can
    /// only grow, so a freed buffer is not returned; it is a hole, and a hole is only worth having
    /// where something later can land in it. The codec's source is freed the moment the checkpoint
    /// is built, and the checkpoint is ~0.04 GB — so that 0.46 GB hole wants to be the LAST large
    /// allocation, where the talker's 0.34 GB of widened tensors can reuse it. Reserving the
    /// artifact first puts it there. Codec-first instead committed the hole before the artifact
    /// ever grew, and the artifact could not fit in it, so the page paid for both.
    ///
    /// Measured: 1.64 GB committed codec-first, and the artifact streamed while already carrying
    /// ~1.19 GB — which is the phase an iPhone died in.
    ///
    /// # Errors
    ///
    /// When the reservation fails.
    pub fn reserve_fttsq(&mut self, fttsq_bytes: usize) -> Result<(), JsValue> {
        if fttsq_bytes == 0 || self.fttsq.capacity() != 0 || self.cold_elided.is_some() {
            return Err(js_error(
                "artifact reservation rejected",
                "reserve one nonempty artifact once",
            ));
        }
        #[cfg(not(unix))]
        if self.hydrated.is_some() {
            return Err(js_error(
                "artifact already hydrated",
                "reservation after finish_artifact",
            ));
        }
        self.fttsq
            .try_reserve_exact(fttsq_bytes)
            .map_err(|_| js_error("cannot reserve model memory (bytes)", fttsq_bytes))
    }

    /// Reserve room for the artifact's HOT PREFIX only, leaving the cold text embedding on disk.
    ///
    /// The cold section is 622 MB — 47% of the artifact — and an utterance touches a few hundred
    /// of its 4 KB rows. A native host pays for only those rows because it maps the file; wasm has
    /// no mapping, and its heap is grow-only, so every staged byte is resident for the life of the
    /// page. On a device with a ~2 GB per-tab ceiling that ballast is the difference between
    /// running and being killed.
    ///
    /// `hot_bytes` must be exactly the artifact's cold-section offset. It is not taken on trust:
    /// hydration re-derives it from the staged directory and refuses a mismatch, so a caller that
    /// truncates at the wrong place gets a named error instead of silently wrong tensors.
    ///
    /// # Errors
    ///
    /// As [`ModelStaging::reserve_fttsq`].
    pub fn reserve_fttsq_hot_prefix(
        &mut self,
        hot_bytes: usize,
        full_bytes: u64,
    ) -> Result<(), JsValue> {
        if hot_bytes as u64 >= full_bytes {
            return Err(js_error(
                "invalid artifact prefix length",
                "prefix must be shorter than the full artifact",
            ));
        }
        self.reserve_fttsq(hot_bytes)?;
        self.cold_elided = Some(full_bytes);
        self.codec_elided = false;
        Ok(())
    }

    /// Reserve the talker/speaker prefix of a combined artifact. The cold text table and
    /// both codec classes must form a trailing suffix; legacy codec-first bundles are refused.
    /// The caller verifies deferred sections and streams the exact F32 decoder tensors only
    /// after [`ModelStaging::finish_artifact`] has released this prefix.
    ///
    /// # Errors
    ///
    /// As [`ModelStaging::reserve_fttsq_hot_prefix`]. The directory is rechecked by hydration.
    pub fn reserve_fttsq_bundle_prefix(
        &mut self,
        hot_bytes: usize,
        full_bytes: u64,
    ) -> Result<(), JsValue> {
        self.reserve_fttsq_hot_prefix(hot_bytes, full_bytes)?;
        self.codec_elided = true;
        Ok(())
    }

    /// Append one slice of the artifact, in order.
    ///
    /// # Errors
    ///
    /// Throws if the slice would exceed the reserved capacity, or if no reservation was made.
    pub fn push_fttsq(&mut self, chunk: &[u8]) -> Result<(), JsValue> {
        append_exact(&mut self.fttsq, chunk, "artifact")
    }

    /// Bytes accepted so far, so the caller can drive a progress bar without tracking it twice.
    ///
    /// Counts the retired codec source rather than the live buffer, so the number keeps rising
    /// across the phase boundary instead of collapsing when the source is freed.
    #[must_use]
    pub fn filled(&self) -> usize {
        self.codec_retired + self.codec_filled + self.fttsq.len()
    }
}

/// Appends without ever letting the vector reallocate.
fn append_exact(target: &mut Vec<u8>, chunk: &[u8], what: &str) -> Result<(), JsValue> {
    if target.len() + chunk.len() > target.capacity() {
        return Err(js_error(
            "more bytes than reserved for",
            format!(
                "{what}: {} + {} exceeds {}",
                target.len(),
                chunk.len(),
                target.capacity()
            ),
        ));
    }
    target.extend_from_slice(chunk);
    Ok(())
}

#[cfg(not(unix))]
#[wasm_bindgen]
impl WasmEngine {
    /// Hydrate from bytes already resident in wasm memory, consuming the staging buffer.
    ///
    /// The streaming counterpart of [`WasmEngine::new`]: identical hydration, but the artifact is
    /// moved rather than copied, so the peak is one copy instead of two.
    ///
    /// # Errors
    ///
    /// Throws when staging is incomplete, or with the failing hydration stage named.
    #[cfg(not(unix))]
    #[allow(clippy::needless_pass_by_value)]
    pub fn from_staging(
        staging: ModelStaging,
        vocab_json: String,
        merges_txt: String,
        tokenizer_config_json: String,
    ) -> Result<WasmEngine, JsValue> {
        let ModelStaging {
            codec, hydrated, ..
        } = staging;
        let mut hydrated = hydrated.ok_or_else(|| {
            js_error(
                "artifact was never hydrated",
                "call finish_artifact() before from_staging",
            )
        })?;
        let codec = codec.ok_or_else(|| {
            js_error(
                "codec was never hydrated",
                "call finish_codec() before from_staging",
            )
        })?;
        let tokenizer = QwenTokenizer::from_files_using_environment(TokenizerFiles {
            vocab_json: &vocab_json,
            merges_txt: &merges_txt,
            tokenizer_config_json: &tokenizer_config_json,
        })
        .map_err(|error| js_error("tokenizer unusable", error))?;
        Ok(WasmEngine {
            talker: hydrated.talker.take().expect("built by finish_artifact"),
            codec,
            tokenizer,
            int8: hydrated.int8.take(),
            speaker_encoder: hydrated.speaker_encoder.take(),
            provided_q8_groups: hydrated.provided_q8_groups,
            cancellation_probe: None,
            #[cfg(not(unix))]
            denoiser: None,
        })
    }

    /// Hydrate the engine from in-memory buffers.
    ///
    /// `fttsq` is the canonical quantized artifact (digest-verified here before any tensor is
    /// read); `codec` is `speech_tokenizer/model.safetensors`; the three strings are the
    /// tokenizer files, byte-for-byte as pulled.
    ///
    /// # Errors
    ///
    /// Throws with the failing stage named: artifact verification, codec parse, hydration, or
    /// tokenizer construction.
    #[wasm_bindgen(constructor)]
    #[allow(clippy::needless_pass_by_value)]
    #[cfg(not(unix))]
    pub fn new(
        fttsq: Vec<u8>,
        codec: Vec<u8>,
        vocab_json: String,
        merges_txt: String,
        tokenizer_config_json: String,
    ) -> Result<WasmEngine, JsValue> {
        Self::hydrate(
            fttsq,
            codec,
            &vocab_json,
            &merges_txt,
            &tokenizer_config_json,
        )
    }

    /// The whole-buffer constructor's hydration: parse the codec, then delegate.
    ///
    /// This path necessarily holds both raw files at once — that is inherent to being handed two
    /// complete buffers — so it carries the ~3.35 GB peak described on [`ModelStaging`]. It is
    /// kept for callers with memory to spare (desktop Chrome, tests); the streaming path is what
    /// the site uses and what a phone can survive.
    #[cfg(not(unix))]
    fn hydrate(
        fttsq: Vec<u8>,
        codec: Vec<u8>,
        vocab_json: &str,
        merges_txt: &str,
        tokenizer_config_json: &str,
    ) -> Result<WasmEngine, JsValue> {
        let codec_file = ftts_artifacts::safetensors::SafetensorsFile::from_bytes(codec)
            .map_err(|error| js_error("codec checkpoint rejected", error))?;
        let codec =
            CodecCheckpoint::load_from_file(&codec_file, Path::new("browser://codec.safetensors"))
                .map_err(|error| js_error("codec hydration failed", error))?;
        drop(codec_file);
        Self::hydrate_with_codec(
            fttsq,
            codec,
            None,
            vocab_json,
            merges_txt,
            tokenizer_config_json,
        )
    }

    /// Hydration from an artifact buffer plus an ALREADY-widened codec.
    ///
    /// Taking the codec pre-built is what lets the streaming path keep the codec's source bytes
    /// out of the artifact's memory window entirely (see [`ModelStaging`]).
    #[cfg(not(unix))]
    fn hydrate_with_codec(
        fttsq: Vec<u8>,
        codec: CodecCheckpoint,
        cold_elided: Option<u64>,
        vocab_json: &str,
        merges_txt: &str,
        tokenizer_config_json: &str,
    ) -> Result<WasmEngine, JsValue> {
        // The whole-buffer path: run the artifact phase and the codec phase back to back. It
        // carries a higher peak than the streaming path by construction, because both raw files
        // are already in hand; see `ModelStaging` for the ordering that a phone needs.
        let mut hydrated = HydratedArtifact::build(fttsq, cold_elided, false)?;
        let tokenizer = QwenTokenizer::from_files_using_environment(TokenizerFiles {
            vocab_json,
            merges_txt,
            tokenizer_config_json,
        })
        .map_err(|error| js_error("tokenizer unusable", error))?;
        Ok(WasmEngine {
            talker: hydrated.talker.take().expect("built above"),
            codec,
            tokenizer,
            int8: hydrated.int8.take(),
            speaker_encoder: hydrated.speaker_encoder.take(),
            provided_q8_groups: hydrated.provided_q8_groups,
            cancellation_probe: None,
            #[cfg(not(unix))]
            denoiser: None,
        })
    }
}

/// The talker side of hydration, complete and no longer holding the artifact.
///
/// Exists as its own step because ORDER is the lever. Building the fused int8 tables is what
/// makes the artifact's 0.69 GB hot prefix dead, and wasm memory only grows — so the hole that
/// release leaves is worth exactly as much as whatever gets allocated after it. Running this
/// BEFORE the codec is staged lets the codec's 0.46 GB source and 0.457 GB checkpoint land inside
/// that hole instead of on top of it. Measured the wrong way round, the peak was 2.10 GB.
#[cfg(not(unix))]
struct HydratedArtifact {
    talker: Option<TalkerCheckpoint>,
    int8: Option<Arc<ftts_model_qwen::generate::Int8Route>>,
    speaker_encoder: Option<SpeakerEncoder>,
    provided_q8_groups: Option<usize>,
}

#[cfg(not(unix))]
impl HydratedArtifact {
    fn build(
        fttsq: Vec<u8>,
        cold_elided: Option<u64>,
        codec_elided: bool,
    ) -> Result<Self, JsValue> {
        let staged_bytes = fttsq.len() as u64;
        let artifact = Arc::new(match cold_elided {
            Some(full_bytes) => {
                ftts_artifacts::fttsq::MappedFttsq::from_prefix_bytes(fttsq, full_bytes)
                    .map_err(|error| js_error("artifact prefix rejected", error))?
            }
            None => ftts_artifacts::fttsq::MappedFttsq::from_bytes(fttsq)
                .map_err(|error| js_error("artifact rejected", error))?,
        });

        // Re-derive the truncation point from the directory the artifact itself declares, and
        // insist the caller stopped exactly there. Without this the JS side's byte offset is an
        // unchecked assumption about the file layout, and the failure it would produce — hot
        // tensors silently missing their tails — is the kind that reads as a model bug rather
        // than a loader bug. `prefix_len_omitting` also returns None if a future layout puts a
        // retained section after the cold one, which turns a silent 622 MB regression into a
        // refusal to load.
        if cold_elided.is_some() {
            use ftts_artifacts::fttsq::AccessClass;
            let reader = artifact.reader();
            let has_codec = reader.sections().iter().any(|section| {
                matches!(
                    section.access_class,
                    AccessClass::HotCodecDecoder | AccessClass::EnrollmentCodecEncoder
                )
            });
            if has_codec && !codec_elided {
                return Err(js_error(
                    "embedded codec requires bundled-prefix staging",
                    "reserve_fttsq_bundle_prefix before finish_artifact",
                ));
            }
            if codec_elided
                && !reader
                    .sections()
                    .iter()
                    .any(|section| section.access_class == AccessClass::HotCodecDecoder)
            {
                return Err(js_error(
                    "combined artifact has no codec decoder",
                    "missing section",
                ));
            }
            let omitted = if codec_elided {
                &[
                    AccessClass::ColdTextEmbedding,
                    AccessClass::HotCodecDecoder,
                    AccessClass::EnrollmentCodecEncoder,
                ][..]
            } else {
                &[AccessClass::ColdTextEmbedding][..]
            };
            let expected = reader.prefix_len_omitting(omitted);
            match expected {
                Some(len) if len == staged_bytes => {}
                Some(len) => {
                    return Err(js_error(
                        "hot-prefix length does not match the artifact layout (expected/staged)",
                        format!("{len}/{staged_bytes}"),
                    ));
                }
                None => {
                    return Err(js_error(
                        "artifact layout does not permit eliding its deferred sections",
                        "a retained section starts after a deferred section; reconvert codec-first bundles",
                    ));
                }
            }
        }
        // Whole-buffer callers keep the original supplied-BF16 API, including
        // when they obtained their rows by a separate conversion.
        let provided_q8_groups = if cold_elided.is_some() {
            Self::provided_q8_groups(artifact.reader())?
        } else {
            None
        };

        let label = Path::new("browser://model.fttsq");
        let talker = TalkerCheckpoint::load_fttsq_mapped(
            Arc::clone(&artifact),
            label,
            ftts_model_qwen::generate::hot_elision_from_environment(),
        )
        .map_err(|error| js_error("talker hydration failed", error))?;

        // ── everything the artifact is still needed for, done here, once ────────────────────
        //
        // Both readers of the artifact's hot bytes run now so the bytes can be released: the fused
        // W8A8 tables (~0.46 GB of Q8, previously rebuilt on EVERY synthesize call and stacked on
        // top of a heap wasm cannot shrink) and the speaker encoder (~18 MB, previously lazy on
        // first enrollment — cheap enough to pay always, and paying it is what lets voice cloning
        // keep working after the release).
        let mut talker = talker;
        let int8 = {
            let talker_layers = talker.talker_layer_weights();
            let micro_layers = talker.microdecoder_layer_weights();
            let residual_source = talker.residual_embedding_source();
            let heads = talker.microdecoder_head_slices();
            ftts_model_qwen::generate::prepare_int8_route(
                &TalkerConfig::default(),
                &talker.talker_weights(&talker_layers),
                &MicrodecoderConfig::default(),
                &talker.microdecoder_weights(&micro_layers, residual_source, &heads),
                Some(&artifact),
            )
            .map(Arc::new)
        };
        let speaker_encoder = SpeakerEncoder::load_fttsq_mapped(&artifact, label).ok();

        // Drop this scope's handle first, then the checkpoint's, so the payload actually goes.
        // `release_artifact` reports whether it was the last one; a handle left outstanding would
        // look exactly like the saving working, right up until the device ran out anyway.
        drop(artifact);
        let released = talker.release_artifact();
        console_error(&format!(
            "ftts-wasm hydrate: artifact released={released}, int8 route {}, encoder {}",
            if int8.is_some() { "built" } else { "absent" },
            if speaker_encoder.is_some() {
                "built"
            } else {
                "absent"
            },
        ));

        Ok(Self {
            talker: Some(talker),
            int8,
            speaker_encoder,
            provided_q8_groups,
        })
    }

    fn provided_q8_groups(
        reader: &ftts_artifacts::fttsq::FttsqReader,
    ) -> Result<Option<usize>, JsValue> {
        use ftts_artifacts::fttsq::{AccessClass, StoredDtype};
        use ftts_model_qwen::checkpoint::{TEXT_EMBED_WIDTH, TEXT_VOCAB};

        let invalid = |detail| js_error("invalid staged cold embedding", detail);
        let cold = reader
            .tensor("talker.model.text_embedding.weight")
            .ok_or_else(|| invalid("missing text weight"))?;
        let shape = [TEXT_VOCAB as u64, TEXT_EMBED_WIDTH as u64];
        if cold.shape != shape
            || !reader
                .section(&cold.section)
                .is_some_and(|s| s.access_class == AccessClass::ColdTextEmbedding)
        {
            return Err(invalid("invalid shape or section"));
        }
        match cold.dtype {
            StoredDtype::Bf16 => Ok(None),
            StoredDtype::Q8 => {
                let scales = cold
                    .scales
                    .as_deref()
                    .and_then(|name| reader.tensor(name))
                    .ok_or_else(|| invalid("missing Q8 scale table"))?;
                if scales.dtype != StoredDtype::F32 || scales.section != cold.section {
                    return Err(invalid("Q8 scales must be f32 and share the cold section"));
                }
                let groups = match scales.shape.as_slice() {
                    [rows] if *rows == shape[0] => 1,
                    [rows, groups]
                        if *rows == shape[0] && *groups > 0 && shape[1].is_multiple_of(*groups) =>
                    {
                        *groups as usize
                    }
                    _ => return Err(invalid("invalid Q8 scale table shape")),
                };
                Ok(Some(groups))
            }
            _ => Err(invalid(
                "only BF16 and Q8 cold embeddings can be supplied row-wise",
            )),
        }
    }
}

// `#[wasm_bindgen]` is not decoration here: without it every method below stops being exported to
// JS while still compiling perfectly. Splitting the original impl block to make room for the
// artifact phase silently dropped `text_row_ids` and `synthesize_with_text_rows` from the glue,
// and the only symptom was "engine.text_row_ids is not a function" at the first press.
#[wasm_bindgen]
#[cfg(not(unix))]
impl WasmEngine {
    /// The unix stub: byte-based construction is the wasm path; native hosts use the CLI.
    ///
    /// # Errors
    ///
    /// Always throws — it exists so the crate compiles in native workspace gates.
    #[wasm_bindgen(constructor)]
    #[allow(clippy::needless_pass_by_value)]
    #[cfg(unix)]
    pub fn new(
        fttsq: Vec<u8>,
        codec: Vec<u8>,
        vocab_json: String,
        merges_txt: String,
        tokenizer_config_json: String,
    ) -> Result<WasmEngine, JsValue> {
        let _ = (fttsq, codec, vocab_json, merges_txt, tokenizer_config_json);
        Err(js_error(
            "unsupported host",
            "byte-based engine construction is the wasm path; native hosts use the CLI",
        ))
    }

    /// Synthesize `text` with a 1,024-float speaker vector; returns mono 24 kHz PCM in
    /// `[-1, 1]`.
    ///
    /// The production sampling stack (seeded, deterministic per build+seed) drives both the
    /// talker and the subtalker, exactly as the CLI's `say`. `max_frames` bounds runaway
    /// generation; 0 selects the CLI's text-proportional backstop and default frame cap.
    /// The native context ceiling and modeled allocation budget apply to every request.
    /// `language` accepts a canonical name or two-letter ISO alias. Omission preserves
    /// English; `auto` selects the model's automatic-language prompt. It conditions the
    /// target text independently of the speaker vector's reference language.
    ///
    /// # Errors
    ///
    /// Throws on an unsupported language, ill-shaped speaker vector, text preparation
    /// failure, an admission rejection, a decode error, or a frame limit reached before
    /// end-of-speech.
    /// Partial audio is never returned as success. Language validation precedes model work.
    pub fn synthesize(
        &self,
        text: &str,
        speaker: &[f32],
        seed: u64,
        max_frames: u32,
        language: Option<String>,
    ) -> Result<Vec<f32>, JsValue> {
        let options = SynthesisOptions::new(seed, max_frames, 0, language.as_deref())
            .map_err(|error| js_error("synthesis request rejected", error))?;
        self.synthesize_inner(text, SynthesisVoice::xvector(speaker), None, options)
    }

    /// Enables the DISC-006 cross-target seam taps (frankentts-p16p): one `console.error` line
    /// per generated frame carrying hashes of the tensors that cross engine seams. Off by
    /// default — a normal visitor's console never sees them.
    pub fn set_debug_taps(&self, enabled: bool) {
        ftts_model_qwen::generate::set_taps_enabled(enabled);
    }

    /// Enables canonical cross-target RMSNorm arithmetic (frankentts-p16p / DISC-006): the
    /// norm scale computes through f64 so arm64 FMA contraction cannot shift bits relative
    /// to wasm. Off by default — default-route numerics are untouched.
    pub fn set_canonical_norm(&self, enabled: bool) {
        ftts_kernels::f32ref::set_canonical_norm_enabled(enabled);
    }

    /// Install a synchronous cancellation probe for the next synthesis call.
    ///
    /// The probe must return a boolean: `true` interrupts preparation, prefill, or
    /// generation at the next checkpoint. A thrown exception or non-boolean result
    /// also stops synthesis. Individual kernels are not preempted.
    ///
    /// A browser can read a request-owned `SharedArrayBuffer` flag here even while
    /// the worker's event loop is occupied by Wasm. The flag is separate from the
    /// engine's linear memory, so the serial engine can keep its unshared memory.
    /// Install immediately before synthesis and clear with `undefined` after its
    /// Promise settles. The probe must not call back into the borrowed engine.
    pub fn set_cancellation_probe(&mut self, should_cancel: Option<js_sys::Function>) {
        self.cancellation_probe = should_cancel;
    }

    fn cancellation_checkpoint(&self) -> Result<(), ftts_core::EngineError> {
        let Some(probe) = &self.cancellation_probe else {
            return Ok(());
        };
        let result = probe.call0(&JsValue::UNDEFINED).map_err(|error| {
            ftts_core::EngineError::Generation(ftts_core::GenerationError::new(format!(
                "cancellation probe failed: {error:?}"
            )))
        })?;
        match result.as_bool() {
            Some(false) => Ok(()),
            Some(true) => Err(ftts_core::EngineError::Cancelled),
            None => Err(ftts_core::EngineError::Generation(
                ftts_core::GenerationError::new("cancellation probe must return a boolean"),
            )),
        }
    }

    /// The cold-text-embedding ids this exact text will need, in the order the rows must arrive.
    ///
    /// The caller reads these rows out of the artifact itself (in the browser: out of OPFS) and
    /// hands them to [`WasmEngine::synthesize_with_text_rows`]. Ids come from the engine rather
    /// than from the caller's own tokenization on purpose — the two must agree exactly, and the
    /// only way to guarantee that is to ask the tokenizer that will actually run.
    ///
    /// # Errors
    ///
    /// Throws when text preparation fails or the prepared text exceeds the utterance limit.
    pub fn text_row_ids(&self, text: &str) -> Result<Vec<u32>, JsValue> {
        let prepared_raw = self
            .tokenizer
            .prepare(text, &NormalizationOptions::default())
            .map_err(|error| js_error("text preparation failed", error))?;
        let wrapped = checked_target_ids(&prepared_raw.token_ids)
            .map_err(|error| js_error("synthesis request rejected", error))?;
        let mut ids = TalkerCheckpoint::utterance_text_ids(&wrapped);
        // Ascending-and-distinct is the wire contract: the caller reads rows in this order and
        // `from_provided_rows` rebuilds the same order independently. Sorting here means the
        // caller never has to know that rule, only to preserve the order it was given.
        ids.sort_unstable();
        ids.dedup();
        Ok(ids)
    }

    /// Cold rows for the target and an imported voice's exact reference transcript.
    ///
    /// The same wrapper/tokenizer and context geometry are used by voice synthesis.
    /// Rows are sorted and distinct, matching [`Self::text_row_ids`]. The optional
    /// language selects the exact prompt-header size; omitted language is English.
    /// Pass the same `max_frames` cap to synthesis so memory admission is identical;
    /// omitting it or passing zero uses the shared default and text heuristic.
    ///
    /// # Errors
    ///
    /// Throws for invalid language, text, or an ICL prompt exceeding the model context.
    pub fn text_row_ids_for_voice(
        &self,
        text: &str,
        voice: &WasmVoice,
        language: Option<String>,
        max_frames: Option<u32>,
    ) -> Result<Vec<u32>, JsValue> {
        let options =
            SynthesisOptions::new(0, max_frames.unwrap_or_default(), 0, language.as_deref())
                .map_err(|error| js_error("synthesis request rejected", error))?;
        let (text, _) = VoiceText::prepare_admitted(
            &self.tokenizer,
            text,
            SynthesisVoice::imported(voice),
            &options,
        )
        .map_err(|error| js_error("voice text rejected", error))?;
        Ok(text.row_ids)
    }

    /// [`WasmEngine::synthesize`] for an engine whose artifact omits the cold text embedding.
    ///
    /// Supply the distinct rows returned by [`WasmEngine::text_row_ids`], in order.
    /// A BF16 artifact uses concatenated two-byte elements. An elided Q8 artifact
    /// uses concatenated signed-byte rows followed by the corresponding f32 scale rows.
    ///
    /// # Errors
    ///
    /// As [`WasmEngine::synthesize`], plus a refusal when the rows do not match the ids or
    /// `packet_frames` exceeds the shared native/browser codec packet ceiling.
    // The flat JS boundary retains its existing arguments, with one optional language.
    // Internally the controls travel together as SynthesisOptions.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_with_text_rows(
        &self,
        text: &str,
        speaker: &[f32],
        seed: u64,
        max_frames: u32,
        text_rows: &[u8],
        packet_frames: u32,
        language: Option<String>,
    ) -> Result<Vec<f32>, JsValue> {
        let options = SynthesisOptions::new(seed, max_frames, packet_frames, language.as_deref())
            .map_err(|error| js_error("synthesis request rejected", error))?;
        self.synthesize_inner(
            text,
            SynthesisVoice::xvector(speaker),
            Some(text_rows),
            options,
        )
    }

    /// Buffered synthesis with all conditioning from an imported `.ftvoice` or `.spk`.
    ///
    /// A transcript-backed voice uses the native streaming ICL prompt and primes the codec
    /// with its reference codes. Reference audio is discarded, never included in the result.
    /// `text_rows` must match [`Self::text_row_ids_for_voice`] for this text and voice.
    ///
    /// # Errors
    ///
    /// Uses the same request, admission, and completion checks as vector synthesis.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_voice_with_text_rows(
        &self,
        text: &str,
        voice: &WasmVoice,
        seed: u64,
        max_frames: u32,
        text_rows: &[u8],
        packet_frames: u32,
        language: Option<String>,
    ) -> Result<Vec<f32>, JsValue> {
        let options = SynthesisOptions::new(seed, max_frames, packet_frames, language.as_deref())
            .map_err(|error| js_error("synthesis request rejected", error))?;
        self.synthesize_inner(
            text,
            SynthesisVoice::imported(voice),
            Some(text_rows),
            options,
        )
    }

    /// Stream mono 24 kHz PCM while retaining the loaded engine for later calls.
    ///
    /// `on_frame` runs before preparation and after each generated frame. Its
    /// `Float32Array` is empty until a codec packet is ready. Awaiting its Promise lets a worker
    /// process cancellation and apply playback backpressure on serial builds too.
    /// Reject the Promise to stop generation. Each nonempty array is an owned
    /// copy that JavaScript may transfer without retaining Wasm memory.
    /// The final partial packet is delivered before this Promise resolves.
    /// The engine stays exclusively borrowed until the Promise settles. Call
    /// other engine methods after that point; callbacks use the supplied samples
    /// and external JavaScript state while generation is active.
    ///
    /// # Errors
    ///
    /// Uses the same admission, language, frame-limit and codec checks as
    /// [`WasmEngine::synthesize_with_text_rows`]. A callback rejection or engine
    /// error rejects the utterance, even when earlier packets were delivered.
    #[allow(clippy::too_many_arguments)]
    pub async fn synthesize_stream(
        &mut self,
        text: String,
        speaker: Vec<f32>,
        seed: u64,
        max_frames: u32,
        text_rows: Vec<u8>,
        packet_frames: u32,
        language: Option<String>,
        on_frame: js_sys::Function,
    ) -> Result<(), JsValue> {
        let options = SynthesisOptions::new(seed, max_frames, packet_frames, language.as_deref())
            .map_err(|error| js_error("synthesis request rejected", error))?;
        self.synthesize_into(
            &text,
            SynthesisVoice::xvector(&speaker),
            Some(&text_rows),
            options,
            |samples| {
                let result =
                    on_frame.call1(&JsValue::UNDEFINED, &js_sys::Float32Array::from(samples));
                async move {
                    let result = result?;
                    wasm_bindgen_futures::JsFuture::from(js_sys::Promise::resolve(&result)).await?;
                    Ok(())
                }
            },
        )
        .await
    }

    /// Stream speech with an imported voice while retaining its full ICL conditioning.
    ///
    /// The callback contract is identical to [`Self::synthesize_stream`]. An empty callback
    /// before and after each reference frame keeps priming cancellable on serial browsers;
    /// only newly generated PCM is delivered. Keep `voice` alive until the Promise settles.
    ///
    /// # Errors
    ///
    /// Uses the same checks as [`Self::synthesize_voice_with_text_rows`]. Callback rejection
    /// drops the utterance's private generator and codec state, leaving the engine reusable.
    #[allow(clippy::too_many_arguments)]
    pub async fn synthesize_voice_stream(
        &mut self,
        text: String,
        voice: &WasmVoice,
        seed: u64,
        max_frames: u32,
        text_rows: Vec<u8>,
        packet_frames: u32,
        language: Option<String>,
        on_frame: js_sys::Function,
    ) -> Result<(), JsValue> {
        let options = SynthesisOptions::new(seed, max_frames, packet_frames, language.as_deref())
            .map_err(|error| js_error("synthesis request rejected", error))?;
        self.synthesize_into(
            &text,
            SynthesisVoice::imported(voice),
            Some(&text_rows),
            options,
            |samples| {
                let result =
                    on_frame.call1(&JsValue::UNDEFINED, &js_sys::Float32Array::from(samples));
                async move {
                    let result = result?;
                    wasm_bindgen_futures::JsFuture::from(js_sys::Promise::resolve(&result)).await?;
                    Ok(())
                }
            },
        )
        .await
    }

    fn synthesize_inner(
        &self,
        text: &str,
        voice: SynthesisVoice<'_>,
        provided_rows: Option<&[u8]>,
        options: SynthesisOptions,
    ) -> Result<Vec<f32>, JsValue> {
        let mut pcm = Vec::new();
        {
            // This sink is always ready, so the shared generator finishes in one
            // poll. The existing buffered API remains synchronous and never
            // needs an executor or an event loop.
            let synthesis = self.synthesize_into(text, voice, provided_rows, options, |packet| {
                pcm.extend_from_slice(packet);
                std::future::ready(Ok(()))
            });
            let mut synthesis = std::pin::pin!(synthesis);
            let mut context = std::task::Context::from_waker(std::task::Waker::noop());
            match std::future::Future::poll(synthesis.as_mut(), &mut context) {
                std::task::Poll::Ready(result) => result?,
                std::task::Poll::Pending => {
                    return Err(js_error(
                        "buffered synthesis paused",
                        "its sink must be synchronous",
                    ));
                }
            }
        }
        Ok(pcm)
    }

    async fn synthesize_into<F, R>(
        &self,
        text: &str,
        voice: SynthesisVoice<'_>,
        provided_rows: Option<&[u8]>,
        options: SynthesisOptions,
        mut on_frame: F,
    ) -> Result<(), JsValue>
    where
        F: FnMut(&[f32]) -> R,
        R: std::future::Future<Output = Result<(), JsValue>>,
    {
        let checkpoint = || self.cancellation_checkpoint();
        let check = || checkpoint().map_err(|error| js_error("synthesis interrupted", error));
        check()?;
        // Validate the packet dial before tokenization, cold-row expansion, or model work.
        let packet_target = options
            .packet_target()
            .map_err(|error| js_error("synthesis request rejected", error))?;
        // Give message-based cancellation a task turn before synchronous preparation;
        // the probe also observes a shared flag throughout the model work that follows.
        on_frame(&[]).await?;
        check()?;
        let mem_at_entry = linear_memory_bytes();
        // Include the reference's true prompt positions before materializing its projected
        // codec/text embeddings, cold rows, or KV. Target text still controls the EOS backstop.
        let (voice_text, admission) =
            VoiceText::prepare_admitted(&self.tokenizer, text, voice, &options)
                .map_err(|error| js_error("voice text rejected", error))?;
        check()?;
        let VoiceText {
            prepared,
            wrapped_reference,
            row_ids,
            prompt_mode,
            ..
        } = voice_text;
        let cap = usize::try_from(admission.predicted_max_frames)
            .map_err(|error| js_error("admitted frame limit is too large", error))?;
        let packet_code_capacity = options
            .packet_code_capacity(cap)
            .map_err(|error| js_error("synthesis request rejected", error))?;
        // Directly comparable to the CLI's `prepared_token_count`. If these disagree the two are
        // conditioning on different text, and every audio comparison downstream is meaningless.
        console_error(&format!(
            "ftts-wasm tokens: prepared {} wrapped {} distinct_rows {}",
            prepared.token_ids.len() - TalkerCheckpoint::wrap_target_ids(&[]).len(),
            prepared.token_ids.len(),
            row_ids.len(),
        ));
        let table = match provided_rows {
            Some(rows) => match self.provided_q8_groups {
                Some(groups) => TextEmbeddingTable::from_provided_q8_rows(&row_ids, rows, groups),
                None => TextEmbeddingTable::from_provided_rows(&row_ids, rows),
            }
            .map_err(|error| js_error("provided text rows rejected", error))?,
            None => self
                .talker
                .gather_text_rows(&row_ids)
                .map_err(|error| js_error("text embedding gather failed", error))?,
        };
        check()?;
        // The native and browser paths share the exact header and reference builders.
        // ICL keeps the full wrapped transcript; the model slices its asymmetric wrapper.
        let (header, reference) = if let Some(reference) = voice.reference {
            let header = self
                .talker
                .icl_header(&table, voice.speaker, options.language)
                .map_err(|error| js_error("ICL header derivation failed", error))?;
            check()?;
            let codec = self
                .talker
                .icl_reference_codec_frames(&reference.codec_codes)
                .map_err(|error| js_error("ICL reference embedding failed", error))?;
            (
                header,
                Some(ReferencePrompt {
                    wrapped_ids: wrapped_reference.expect("ICL transcript was prepared above"),
                    codec,
                }),
            )
        } else {
            (
                self.talker
                    .xvector_header(&table, voice.speaker, options.language)
                    .map_err(|error| js_error("prompt header derivation failed", error))?,
                None,
            )
        };
        check()?;
        let tts_eos = self.talker.tts_eos(&table);

        let talker_layers = self.talker.talker_layer_weights();
        let micro_layers = self.talker.microdecoder_layer_weights();
        let residual_source = self.talker.residual_embedding_source();
        let heads = self.talker.microdecoder_head_slices();

        let mut generator = QwenGenerator::new_with_prepared_int8(
            QwenGeneratorConfig {
                talker_config: TalkerConfig::default(),
                talker_weights: self.talker.talker_weights(&talker_layers),
                text: self.talker.text_weights(&table),
                cold_rows: None,
                feedback: self.talker.feedback_tables(),
                microdecoder_config: MicrodecoderConfig::default(),
                microdecoder_weights: self.talker.microdecoder_weights(
                    &micro_layers,
                    residual_source,
                    &heads,
                ),
                prompt_mode,
                header,
                tts_eos,
                reference,
                sampling_mode: SamplingMode::Production,
                seed: options.seed,
            },
            self.int8.clone(),
        );

        let clock = js_sys::Date::now;
        let mem_after_generator = linear_memory_bytes();
        let prefill_started = clock();
        generator
            .begin_utterance_with_checkpoint(&prepared, UtteranceStart::Fresh, &checkpoint)
            .map_err(|error| js_error("prefill failed", error))?;
        check()?;
        let prefill_ms = clock() - prefill_started;
        let mem_after_prefill = linear_memory_bytes();
        let mut frames_ms = 0.0f64;
        let mut codec_ms = 0.0f64;

        // How many frames the codec decodes per call. Bigger packets mean a larger `m` in every
        // codec GEMM, which is the regime blocking pays off in; the cost is that a packet's
        // activations scale with it. Output does not change either way — the streaming==batch
        // gate holds under every packet schedule — so this is purely a speed/memory dial, and
        // `0` keeps the long-standing default rather than silently moving it.
        let mut state = self.codec.stream_state();
        if let Some(reference) = voice.reference {
            prime_reference_frames(
                reference,
                |codes, frames_remaining, pcm| {
                    check()?;
                    let started = clock();
                    let result = self
                        .codec
                        .stream_prime_reference_frame(&mut state, codes, frames_remaining, pcm)
                        .map_err(|error| js_error("ICL codec priming failed", error));
                    codec_ms += clock() - started;
                    check().and(result)
                },
                &mut on_frame,
            )
            .await?;
        }
        let mut packet_pcm: Vec<f32> = Vec::new();
        let mut packet: Vec<i32> = Vec::with_capacity(packet_code_capacity);
        let mut emitted_in_packet = 0usize;
        let mut samples_emitted = 0usize;
        let mut flush = |state: &mut _,
                         packet: &mut Vec<i32>,
                         frames: &mut usize,
                         pcm: &mut Vec<f32>|
         -> Result<(), JsValue> {
            check()?;
            if *frames == 0 {
                return Ok(());
            }
            let codec_started = js_sys::Date::now();
            let decoded = self
                .codec
                .stream_push(state, packet, *frames, pcm)
                .map_err(|error| js_error("codec decode failed", error));
            check()?;
            decoded?;
            validate_codec_packet(pcm, *frames)
                .map_err(|error| js_error("codec decode failed", error))?;
            codec_ms += js_sys::Date::now() - codec_started;
            samples_emitted += pcm.len();
            packet.clear();
            *frames = 0;
            Ok(())
        };

        let mut emitted = 0usize;
        loop {
            let frame_started = clock();
            let step = next_bounded_frame(&mut generator, emitted, cap, &checkpoint)
                .map_err(|error| js_error("generation failed", error))?;
            frames_ms += clock() - frame_started;
            match step {
                FrameStep::Frame(frame) => {
                    // The first frames' codes, for cross-target comparison. Audio can only say
                    // THAT two builds diverge; codes say whether the divergence is upstream of the
                    // codec (token generation) or inside it, which is the difference between
                    // hunting the talker and hunting the vocoder.
                    if emitted < 3 {
                        console_error(&format!("ftts-wasm codes[{emitted}]: {:?}", frame.codes));
                    }
                    emitted += 1;
                    for code in &frame.codes {
                        packet.push(i32::try_from(*code).map_err(|error| {
                            js_error("generated code does not fit the codec's i32", error)
                        })?);
                    }
                    emitted_in_packet += 1;
                    if emitted_in_packet == packet_target {
                        flush(
                            &mut state,
                            &mut packet,
                            &mut emitted_in_packet,
                            &mut packet_pcm,
                        )?;
                        on_frame(&packet_pcm).await?;
                    } else {
                        // An event-loop turn at every frame keeps cancellation
                        // responsive even when callers choose larger packets.
                        on_frame(&[]).await?;
                    }
                    check()?;
                }
                FrameStep::Finished => break,
                // `AwaitingText` is legal only for continuation utterances, and this path always
                // starts `Fresh` with no append_text/finish_text calls — reaching it here would
                // mean a contract break upstream. Fail loudly rather than silently truncating
                // the utterance's tail.
                FrameStep::AwaitingText => {
                    return Err(js_error(
                        "generation stalled awaiting text",
                        "a fresh utterance must never await text",
                    ));
                }
            }
        }
        if emitted_in_packet != 0 {
            flush(
                &mut state,
                &mut packet,
                &mut emitted_in_packet,
                &mut packet_pcm,
            )?;
            on_frame(&packet_pcm).await?;
        }
        check()?;
        // Stage split to the console: the number that says WHERE wasm time goes.
        console_error(&format!(
            "ftts-wasm timing: prefill {prefill_ms:.0}ms, talker+micro {frames_ms:.0}ms, codec {codec_ms:.0}ms, {} samples",
            samples_emitted
        ));
        // Where synthesis's memory actually goes, measured inside the call that spends it.
        console_error(&format!(
            "ftts-wasm memory: entry {:.2} GB, after generator {:.2} GB, after prefill {:.2} GB, end {:.2} GB",
            mem_at_entry / 1e9,
            mem_after_generator / 1e9,
            mem_after_prefill / 1e9,
            linear_memory_bytes() / 1e9,
        ));
        Ok(())
    }

    /// Enroll a voice from mono 24 kHz PCM in `[-1, 1]`; returns the 1,024-float x-vector.
    ///
    /// The reference is denoised first with the embedded FastEnhancer-S port — the same
    /// automatic cleanup the CLI applies — so a laptop-mic recording enrolls without its
    /// room hiss. Use [`WasmEngine::enroll_raw`] to skip cleanup.
    ///
    /// The speaker encoder hydrates lazily from the artifact on first use and is cached,
    /// as is the denoiser.
    ///
    /// # Errors
    ///
    /// Throws before cleanup if PCM is too short, exceeds sixty seconds at 24 kHz,
    /// or contains a non-finite sample; also propagates hydration failures.
    pub fn enroll(&mut self, pcm: &[f32]) -> Result<Vec<f32>, JsValue> {
        // Embedders can call the Wasm API without the playground's JS validation.
        // Refuse malformed references before hydrating or running the denoiser.
        ftts_model_qwen::speaker::validate_reference_pcm(pcm)
            .map_err(|error| js_error("enrollment refused", error))?;
        // The in-memory safetensors backing only exists off-unix (`SafetensorsFile::from_bytes`),
        // like every other browser-only path in this crate. The unix compilation exists to keep
        // the workspace gate honest, not to serve users — there `enroll` is the raw path.
        #[cfg(not(unix))]
        {
            if self.denoiser.is_none() {
                let file = ftts_artifacts::safetensors::SafetensorsFile::from_bytes(
                    DENOISER_SAFETENSORS.to_vec(),
                )
                .map_err(|error| {
                    js_error(
                        "embedded denoiser weights are malformed",
                        format!("{error:?}"),
                    )
                })?;
                let enhancer = ftts_artifacts::enhance_loader::enhancer_from_safetensors(&file)
                    .map_err(|error| js_error("embedded denoiser weights are malformed", error))?;
                self.denoiser = Some(enhancer);
            }
            let cleaned = self
                .denoiser
                .as_ref()
                .expect("cached just above")
                .enhance_24k(pcm);
            self.enroll_raw(&cleaned)
        }
        #[cfg(unix)]
        self.enroll_raw(pcm)
    }

    /// Enroll exactly the PCM given, with no noise cleanup.
    ///
    /// # Errors
    ///
    /// Throws before encoder work if PCM is too short, exceeds sixty seconds at
    /// 24 kHz, or contains a non-finite sample; also propagates hydration failures.
    pub fn enroll_raw(&mut self, pcm: &[f32]) -> Result<Vec<f32>, JsValue> {
        ftts_model_qwen::speaker::validate_reference_pcm(pcm)
            .map_err(|error| js_error("enrollment refused", error))?;
        if self.speaker_encoder.is_none() {
            // Hydration builds this eagerly precisely so the artifact can be released; reaching
            // here means it did not, and the bytes it would need are gone.
            return Err(js_error(
                "speaker encoder unavailable",
                "the artifact was released before the encoder was built",
            ));
        }
        let mel = log_mel_from_24khz_pcm(pcm)
            .map_err(|error| js_error("cannot extract speaker features", error))?;
        let encoder = self.speaker_encoder.as_ref().expect("cached just above");
        let vector = encoder.encode(&mel.values, mel.frames);
        if vector.iter().all(|value| value.is_finite()) {
            Ok(vector)
        } else {
            Err(js_error(
                "enrollment refused",
                "speaker encoder produced a non-finite x-vector",
            ))
        }
    }
}

/// Times the per-frame kernel schedule at the model's real shapes; returns a JSON report.
///
/// This is the Spike-B RTF proxy: one talker step (28 layers x fused qkv/o/gate_up/down at
/// m=1) plus fifteen sequential microdecoder steps (5 layers each), all through the same
/// `linear_q8` the armed route dispatches. Codec cost is excluded (its dense fall-through is
/// BLAS-on-macOS, scalar here) — the report says so rather than pretending.
#[wasm_bindgen]
#[must_use]
#[allow(clippy::missing_panics_doc)]
pub fn bench_frame_kernels(rounds: u32) -> String {
    use ftts_kernels::int8::{Int8Tier, QuantizedMatrix, linear_q8};

    // (n, k, calls_per_frame): talker fused shapes x28, micro fused shapes x(15*5).
    let schedule: &[(usize, usize, usize)] = &[
        (4096, 1024, 28), // talker qkv (2048 q + 2x1024 kv)
        (1024, 2048, 28), // talker o_proj
        (6144, 1024, 28), // talker gate||up
        (1024, 3072, 28), // talker down
        (4096, 1024, 75), // micro qkv x 15 depths x 5 layers
        (1024, 2048, 75), // micro o
        (6144, 1024, 75), // micro gate||up
        (1024, 3072, 75), // micro down
    ];
    let mut matrices: Vec<(QuantizedMatrix, usize)> = Vec::new();
    for &(n, k, calls) in schedule {
        let data: Vec<i8> = (0..n * k)
            .map(|index| (((index * 37 + 11) % 255) as i32 - 127) as i8)
            .collect();
        let scales = vec![0.01f32; n];
        matrices.push((QuantizedMatrix { data, scales, n, k }, calls));
    }
    let x: Vec<i8> = (0..8192)
        .map(|i| (((i * 29 + 5) % 255) - 127) as i8)
        .collect();
    let mut out = vec![0.0f32; 8192];

    let now = || js_sys::Date::now();
    let mut per_frame_ms = f64::MAX;
    for _ in 0..rounds.max(1) {
        let started = now();
        for (matrix, calls) in &matrices {
            for _ in 0..*calls {
                linear_q8(
                    &x[..matrix.k],
                    &[0.02],
                    matrix,
                    None,
                    1,
                    &mut out[..matrix.n],
                    Int8Tier::Scalar,
                );
            }
        }
        per_frame_ms = per_frame_ms.min(now() - started);
    }
    let frame_budget_ms = 80.0;
    serde_json::json!({
        "per_frame_talker_micro_ms": per_frame_ms,
        "frame_budget_ms": frame_budget_ms,
        "rtf_estimate_talker_micro_only": frame_budget_ms / per_frame_ms,
        "excluded": "codec + attention + norms + sampling; codec dense runs scalar on wasm",
        "tier": "scalar (LLVM autovec; build with +simd128 for WASM SIMD)",
        "rounds": rounds,
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn imported_pack(quality: bool) -> ftts_artifacts::voice::VoicePack {
        use ftts_artifacts::voice::{ConsentAttestation, ConsentMethod, VoicePack, VoiceProfile};
        VoicePack {
            profile: VoiceProfile::Private,
            consent: ConsentAttestation {
                attested: true,
                method: ConsentMethod::Flag,
            },
            language: Some("en".to_owned()),
            transcript: quality.then(|| "b\nab".to_owned()),
            speech_regions: Vec::new(),
            diagnostics: None,
            preprocessing: None,
            provenance: Default::default(),
            embedding: vec![0.25; ftts_artifacts::voice::SPEAKER_EMBEDDING_LEN],
            codec_codes: quality.then(|| (0..32).collect()),
            reference_audio: None,
            mean_members: Vec::new(),
            section_digests: Default::default(),
        }
    }

    fn voice_tokenizer() -> QwenTokenizer {
        use ftts_model_qwen::tokenizer::{TokenizerFiles, TokenizerRegex};
        // Synthetic payload vocabulary with the exact pinned assistant-wrapper IDs.
        // This runs the real BPE/added-token/normalization implementation without model files.
        QwenTokenizer::from_files(
            TokenizerFiles {
                vocab_json: r#"{"a":1,"b":2,"c":3,"Ġ":220,"Ċ":198,"assistant":77091}"#,
                merges_txt: "#version: 0.2\n",
                tokenizer_config_json: r#"{"added_tokens_decoder":{"151644":{"content":"<|im_start|>"},"151645":{"content":"<|im_end|>"},"77091":{"content":"assistant"}}}"#,
            },
            TokenizerRegex::Official,
        )
        .expect("synthetic tokenizer with pinned wrapper IDs")
    }

    fn ready_result<F: std::future::Future>(future: F) -> F::Output {
        let mut future = std::pin::pin!(future);
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        match std::future::Future::poll(future.as_mut(), &mut context) {
            std::task::Poll::Ready(result) => result,
            std::task::Poll::Pending => panic!("fixture callbacks are synchronous"),
        }
    }

    #[test]
    fn browser_voice_import_owns_complete_icl_conditioning_and_copies_visualization() {
        let pack = imported_pack(true);
        let mut bytes = ftts_artifacts::voice::serialize_voice_pack(&pack).unwrap();
        let voice = WasmVoice::parse(&bytes).unwrap();
        bytes.fill(0);
        assert!(voice.uses_reference());
        assert_eq!(voice.embedding, pack.embedding);
        let reference = voice.reference.as_ref().unwrap();
        assert_eq!(reference.transcript, "b\nab");
        assert_eq!(reference.codec_codes, (0..32).collect::<Vec<u16>>());
        let mut copy = voice.speaker_vector();
        copy[0] = -1.0;
        assert_eq!(voice.speaker_vector()[0], 0.25);

        for quality in [false, true] {
            let pack = imported_pack(quality);
            let bytes = ftts_artifacts::voice::serialize_voice_pack(&pack).unwrap();
            assert_eq!(WasmVoice::parse(&bytes).unwrap().uses_reference(), quality);
        }
        let raw = pack
            .embedding
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let quick = WasmVoice::parse(&raw).unwrap();
        assert!(!quick.uses_reference());
        assert_eq!(quick.embedding, pack.embedding);
    }

    #[test]
    fn browser_voice_import_preserves_quick_conditioning_with_transcript_metadata() {
        let mut pack = imported_pack(false);
        for transcript in [
            "A QUICK enrollment may keep its transcript as metadata.".to_owned(),
            "é".repeat(MAX_VOICE_TRANSCRIPT_BYTES / 2 + 1),
        ] {
            pack.transcript = Some(transcript);
            let bytes = ftts_artifacts::voice::serialize_voice_pack(&pack).unwrap();
            let voice = WasmVoice::parse(&bytes).unwrap();
            assert!(!voice.uses_reference());
            assert_eq!(voice.speaker_vector(), pack.embedding);
        }
    }

    #[test]
    fn browser_voice_import_refuses_incomplete_identity_instead_of_downgrading_it() {
        let mut invalid = Vec::new();
        let mut no_transcript = imported_pack(true);
        no_transcript.transcript = None;
        invalid.push((no_transcript, "both its transcript and codec codes"));
        let mut blank = imported_pack(true);
        blank.transcript = Some(" \n\t".to_owned());
        invalid.push((blank, "nonempty transcript"));
        for code_count in [0, 1, 15, 17, 31] {
            let mut partial = imported_pack(true);
            partial.codec_codes = Some(vec![0; code_count]);
            invalid.push((partial, "complete, nonempty 16-code frames"));
        }
        for (pack, expected) in invalid {
            let bytes = ftts_artifacts::voice::serialize_voice_pack(&pack).unwrap();
            assert!(
                WasmVoice::parse(&bytes).unwrap_err().contains(expected),
                "{expected}"
            );
        }
    }

    #[test]
    fn browser_voice_import_bounds_utf8_transcript_bytes_before_tokenization() {
        let mut pack = imported_pack(true);
        pack.transcript = Some("é".repeat(MAX_VOICE_TRANSCRIPT_BYTES / 2));
        let bytes = ftts_artifacts::voice::serialize_voice_pack(&pack).unwrap();
        let voice = WasmVoice::parse(&bytes).unwrap();
        assert_eq!(
            voice.reference.as_ref().unwrap().transcript.len(),
            MAX_VOICE_TRANSCRIPT_BYTES
        );
        pack.transcript.as_mut().unwrap().push('é');
        let bytes = ftts_artifacts::voice::serialize_voice_pack(&pack).unwrap();
        assert!(
            WasmVoice::parse(&bytes)
                .unwrap_err()
                .contains("transcript exceeds the 1048576-byte browser limit")
        );
    }

    #[test]
    fn browser_voice_import_rejects_bad_digests_versions_vectors_and_contexts() {
        let bytes = ftts_artifacts::voice::serialize_voice_pack(&imported_pack(true)).unwrap();
        let mut corrupt = bytes.clone();
        *corrupt.last_mut().unwrap() ^= 1;
        assert!(WasmVoice::parse(&corrupt).unwrap_err().contains("corrupt"));
        let mut future = bytes;
        future[8..12].copy_from_slice(&2_u32.to_le_bytes());
        assert!(WasmVoice::parse(&future).unwrap_err().contains("version"));
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut raw = vec![0_u8; ftts_artifacts::voice::EMBEDDING_BYTES];
            raw[28..32].copy_from_slice(&value.to_le_bytes());
            assert!(WasmVoice::parse(&raw).unwrap_err().contains("index 7"));
        }
        for len in [0, 1, 4095, 4097] {
            assert!(WasmVoice::parse(&vec![0; len]).is_err());
        }
        let mut excessive = imported_pack(true);
        excessive.codec_codes = Some(vec![0; MAX_CONTEXT_TOKENS as usize * 16]);
        let excessive = ftts_artifacts::voice::serialize_voice_pack(&excessive).unwrap();
        assert!(
            WasmVoice::parse(&excessive)
                .unwrap_err()
                .contains("context limit")
        );
    }

    #[test]
    fn browser_icl_rows_and_prompt_geometry_match_native_reference_wrappers() {
        let tokenizer = voice_tokenizer();
        let pack = imported_pack(true);
        let voice =
            WasmVoice::parse(&ftts_artifacts::voice::serialize_voice_pack(&pack).unwrap()).unwrap();
        for language in SynthesisLanguage::ALL {
            let text =
                VoiceText::prepare(&tokenizer, "ac", SynthesisVoice::imported(&voice), language)
                    .unwrap();
            let expected_reference = [151_644, 77_091, 198, 2, 198, 1, 2, 151_645, 198];
            assert_eq!(
                text.wrapped_reference.as_deref(),
                Some(expected_reference.as_slice())
            );
            let target = TalkerCheckpoint::wrap_target_ids(&[1, 3]);
            assert_eq!(text.prepared.token_ids, target);
            assert_eq!(text.prompt_mode.clone_mode, CloneMode::Icl);
            assert!(!text.prompt_mode.non_streaming_mode);
            assert_eq!(
                text.prompt_positions,
                ftts_model_qwen::checkpoint::clone_header_positions(language) + 2 + 1,
            );
            // This is the native synth.rs gather contract, including reference-only `b`.
            let inner = ftts_model_qwen::prompt::reference_text_ids(&expected_reference).unwrap();
            let mut expected_rows =
                TalkerCheckpoint::utterance_text_ids_with_reference(&target, inner);
            expected_rows.sort_unstable();
            expected_rows.dedup();
            assert_eq!(text.row_ids, expected_rows);
            assert!(text.row_ids.contains(&2));

            let quick = VoiceText::prepare(
                &tokenizer,
                "ac",
                SynthesisVoice::xvector(&voice.embedding),
                language,
            )
            .unwrap();
            assert_eq!(quick.prompt_mode.clone_mode, CloneMode::XVector);
            assert!(quick.wrapped_reference.is_none());
            assert!(!quick.row_ids.contains(&2));
            assert_eq!(
                quick.prompt_positions,
                ftts_model_qwen::checkpoint::clone_header_positions(language) + 1,
            );
        }
    }

    #[test]
    fn browser_icl_rejects_combined_text_and_reference_kv_budgets_before_model_work() {
        let tokenizer = voice_tokenizer();
        let mut pack = imported_pack(true);
        pack.transcript = Some("a".repeat(MAX_CONTEXT_TOKENS as usize - 16));
        let voice =
            WasmVoice::parse(&ftts_artifacts::voice::serialize_voice_pack(&pack).unwrap()).unwrap();
        let error = VoiceText::prepare(
            &tokenizer,
            "bbbbbbbbbbbbbbbb",
            SynthesisVoice::imported(&voice),
            SynthesisLanguage::English,
        )
        .err()
        .expect("combined reference and target must exceed context");
        assert!(error.contains("ICL transcript and target text"));

        let mut pack = imported_pack(true);
        pack.codec_codes = Some(vec![0; (MAX_CONTEXT_TOKENS as usize - 32) * 16]);
        let voice =
            WasmVoice::parse(&ftts_artifacts::voice::serialize_voice_pack(&pack).unwrap()).unwrap();
        let text = VoiceText::prepare(
            &tokenizer,
            "a",
            SynthesisVoice::imported(&voice),
            SynthesisLanguage::English,
        )
        .unwrap();
        let options = SynthesisOptions::new(0, 0, 0, None).unwrap();
        assert!(matches!(
            options.admit(
                text.prompt_positions as u64,
                text.prepared.token_ids.len() as u64
            ),
            Err(AdmissionRejection::BudgetExceeded { .. })
        ));
    }

    #[test]
    fn browser_icl_row_admission_uses_the_requested_generation_cap() {
        let tokenizer = voice_tokenizer();
        let request = |voice: &WasmVoice, max_frames| {
            let options = SynthesisOptions::new(0, max_frames, 0, None).unwrap();
            VoiceText::prepare_admitted(&tokenizer, "ac", SynthesisVoice::imported(voice), &options)
        };

        // This valid reference leaves enough memory for one new frame, but not
        // the default EOS backstop. Row discovery must honor the smaller cap.
        let mut long = imported_pack(true);
        long.codec_codes = Some(vec![0; 9_300 * 16]);
        let long =
            WasmVoice::parse(&ftts_artifacts::voice::serialize_voice_pack(&long).unwrap()).unwrap();
        let (limited, plan) = request(&long, 1).expect("explicit one-frame request fits");
        assert_eq!(plan.predicted_max_frames, 1);
        assert!(request(&long, 0).is_err());

        // Conversely, a short reference fits the default request, but an
        // explicit large cap must be refused before its cold rows are fetched.
        let short = WasmVoice::parse(
            &ftts_artifacts::voice::serialize_voice_pack(&imported_pack(true)).unwrap(),
        )
        .unwrap();
        let (default, _) = request(&short, 0).expect("default short request fits");
        assert_eq!(limited.row_ids, default.row_ids);
        assert!(request(&short, 10_000).is_err());
    }

    #[test]
    fn browser_icl_tokenization_errors_do_not_disclose_the_reference_transcript() {
        let tokenizer = voice_tokenizer();
        let mut pack = imported_pack(true);
        pack.transcript = Some("PRIVATE_REFERENCE_SECRET".to_owned());
        let voice =
            WasmVoice::parse(&ftts_artifacts::voice::serialize_voice_pack(&pack).unwrap()).unwrap();
        let error = VoiceText::prepare(
            &tokenizer,
            "ac",
            SynthesisVoice::imported(&voice),
            SynthesisLanguage::English,
        )
        .err()
        .expect("the fixture tokenizer cannot encode this private transcript");
        assert_eq!(
            error,
            "cannot tokenize voice transcript with this tokenizer"
        );
    }

    #[test]
    fn browser_icl_prime_discards_audio_and_checks_cancellation_at_each_boundary() {
        let reference = VoiceReference {
            transcript: "test".to_owned(),
            codec_codes: (0..64).collect(),
        };
        for cancel_at in 0..=5 {
            let checkpoints = std::cell::Cell::new(0);
            let decoded = std::cell::Cell::new(0);
            let result = ready_result(prime_reference_frames(
                &reference,
                |codes, frames_remaining, discarded| {
                    assert_eq!(codes.len(), 16);
                    assert_eq!(codes[0], decoded.get() * 16);
                    assert_eq!(frames_remaining, 4 - decoded.get() as usize);
                    assert!(discarded.is_empty());
                    discarded.resize(1_920, 0.75);
                    decoded.set(decoded.get() + 1);
                    Ok::<_, &str>(())
                },
                &mut |samples: &[f32]| {
                    assert!(samples.is_empty(), "reference PCM must not reach playback");
                    let index = checkpoints.get();
                    checkpoints.set(index + 1);
                    std::future::ready(if index == cancel_at {
                        Err("cancelled")
                    } else {
                        Ok(())
                    })
                },
            ));
            assert_eq!(decoded.get() as usize, cancel_at.min(4));
            assert_eq!(checkpoints.get(), (cancel_at + 1).min(5));
            if cancel_at < 5 {
                assert_eq!(result, Err("cancelled"));
            } else {
                assert_eq!(result, Ok(()));
            }
        }
    }

    #[test]
    fn browser_icl_prime_propagates_decode_failure_without_a_later_callback() {
        let reference = VoiceReference {
            transcript: "test".to_owned(),
            codec_codes: vec![0; 64],
        };
        let mut decoded = 0;
        let mut checkpoints = 0;
        let result = ready_result(prime_reference_frames(
            &reference,
            |_, _, _| {
                decoded += 1;
                if decoded == 2 {
                    Err("codec error")
                } else {
                    Ok(())
                }
            },
            &mut |_: &[f32]| {
                checkpoints += 1;
                std::future::ready(Ok(()))
            },
        ));
        assert_eq!(result, Err("codec error"));
        assert_eq!(decoded, 2);
        assert_eq!(checkpoints, 2);
    }

    struct FiniteGenerator {
        remaining: usize,
        calls: usize,
    }

    impl ftts_core::FrameGenerator for FiniteGenerator {
        fn begin_utterance(
            &mut self,
            _text: &ftts_core::PreparedText,
            _mode: ftts_core::UtteranceStart,
        ) -> Result<(), ftts_core::GenerationError> {
            Ok(())
        }

        fn append_text(
            &mut self,
            _text: &ftts_core::PreparedText,
        ) -> Result<(), ftts_core::GenerationError> {
            Err(ftts_core::GenerationError::new(
                "the fresh-utterance fixture does not accept appended text",
            ))
        }

        fn finish_text(&mut self) -> Result<(), ftts_core::GenerationError> {
            Err(ftts_core::GenerationError::new(
                "the fresh-utterance fixture has no open text stream",
            ))
        }

        fn next_frame(&mut self) -> Result<ftts_core::FrameStep, ftts_core::GenerationError> {
            self.calls += 1;
            if self.remaining == 0 {
                return Ok(ftts_core::FrameStep::Finished);
            }
            self.remaining -= 1;
            Ok(ftts_core::FrameStep::Frame(ftts_core::CodeFrame {
                codes: vec![0; 16],
            }))
        }
    }

    #[test]
    fn browser_generation_requires_eos_before_returning_complete_audio() {
        let mut generator = FiniteGenerator {
            remaining: 3,
            calls: 0,
        };
        for emitted in 0..3 {
            assert!(matches!(
                next_bounded_frame(&mut generator, emitted, 4, &|| Ok(())).unwrap(),
                ftts_core::FrameStep::Frame(_)
            ));
        }
        assert_eq!(
            next_bounded_frame(&mut generator, 3, 4, &|| Ok(())).unwrap(),
            ftts_core::FrameStep::Finished
        );
        assert_eq!(generator.calls, 4);
    }

    #[test]
    fn browser_frame_limit_refuses_truncation_without_running_an_extra_frame() {
        let mut generator = FiniteGenerator {
            remaining: 10,
            calls: 0,
        };
        for emitted in 0..3 {
            next_bounded_frame(&mut generator, emitted, 3, &|| Ok(())).unwrap();
        }
        let error = next_bounded_frame(&mut generator, 3, 3, &|| Ok(())).unwrap_err();
        assert!(error.to_string().contains("frame_cap_reached"));
        assert_eq!(generator.calls, 3);
        assert_eq!(generator.remaining, 7);
    }

    #[test]
    fn browser_cancelled_frame_and_frame_limit_do_not_advance_the_generator() {
        for emitted in [0, 3] {
            let mut generator = FiniteGenerator {
                remaining: 10,
                calls: 0,
            };
            assert_eq!(
                next_bounded_frame(&mut generator, emitted, 3, &|| {
                    Err(ftts_core::EngineError::Cancelled)
                }),
                Err(ftts_core::EngineError::Cancelled),
            );
            assert_eq!(generator.calls, 0);
            assert_eq!(generator.remaining, 10);
        }
    }

    #[test]
    fn browser_frame_generation_forwards_the_probe_between_model_stages() {
        use ftts_core::{EngineError, EngineStage, FrameGenerator, FrameStep, GenerationError};
        use std::cell::Cell;

        struct LayeredGenerator {
            inner: FiniteGenerator,
            stages: usize,
        }

        impl FrameGenerator for LayeredGenerator {
            fn begin_utterance(
                &mut self,
                prepared: &PreparedText,
                mode: ftts_core::UtteranceStart,
            ) -> Result<(), GenerationError> {
                self.inner.begin_utterance(prepared, mode)
            }

            fn append_text(&mut self, prepared: &PreparedText) -> Result<(), GenerationError> {
                self.inner.append_text(prepared)
            }

            fn finish_text(&mut self) -> Result<(), GenerationError> {
                self.inner.finish_text()
            }

            fn next_frame(&mut self) -> Result<FrameStep, GenerationError> {
                panic!("browser generation bypassed the guarded model entrypoint")
            }

            fn next_frame_with_checkpoint(
                &mut self,
                checkpoint: &dyn Fn() -> Result<(), EngineError>,
            ) -> Result<FrameStep, EngineError> {
                for _ in 0..4 {
                    checkpoint()?;
                    self.stages += 1;
                }
                checkpoint()?;
                self.inner.next_frame().map_err(EngineError::Generation)
            }
        }

        for reason in [
            EngineError::Cancelled,
            EngineError::BudgetExceeded(EngineStage::Synthesis),
            EngineError::Generation(GenerationError::new("probe failed")),
        ] {
            // One boundary check, four model stages, then the publication check.
            for stop_at in 0_usize..=5 {
                let mut generator = LayeredGenerator {
                    inner: FiniteGenerator {
                        remaining: 2,
                        calls: 0,
                    },
                    stages: 0,
                };
                let calls = Cell::new(0);
                let checkpoint = || {
                    let index = calls.replace(calls.get() + 1);
                    if index == stop_at {
                        Err(reason.clone())
                    } else {
                        Ok(())
                    }
                };
                assert_eq!(
                    next_bounded_frame(&mut generator, 0, 3, &checkpoint),
                    Err(reason.clone()),
                    "checkpoint {stop_at}",
                );
                assert_eq!(calls.get(), stop_at + 1);
                assert_eq!(generator.stages, stop_at.saturating_sub(1).min(4));
                assert_eq!(generator.inner.calls, 0, "no interrupted frame escapes");
                assert!(matches!(
                    next_bounded_frame(&mut generator, 0, 3, &|| Ok(())),
                    Ok(FrameStep::Frame(_)),
                ));
                assert_eq!(generator.inner.calls, 1);
            }
        }
    }

    #[test]
    fn browser_codec_packet_rejects_empty_short_and_long_pcm() {
        for frames in [1, 2, 4, 7] {
            let expected = frames * ftts_core::audio::SAMPLES_PER_FRAME;
            for actual in [0, expected - 1, expected + 1] {
                let pcm = vec![0.0; actual];
                assert_eq!(
                    validate_codec_packet(&pcm, frames).unwrap_err(),
                    format!(
                        "codec returned {actual} samples for {frames} frames; expected {expected}"
                    ),
                );
            }
        }
        assert_eq!(
            validate_codec_packet(&[], usize::MAX).unwrap_err(),
            "codec sample count overflow",
        );
    }

    #[test]
    fn browser_codec_packet_rejects_nan_and_infinities_including_the_tail() {
        for frames in [1, 3, 4] {
            let samples = frames * ftts_core::audio::SAMPLES_PER_FRAME;
            for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                for index in [0, samples / 2, samples - 1] {
                    let mut pcm = vec![0.25; samples];
                    pcm[index] = invalid;
                    assert_eq!(
                        validate_codec_packet(&pcm, frames).unwrap_err(),
                        format!("codec returned a non-finite sample at packet index {index}"),
                    );
                }
            }
        }
    }

    #[test]
    fn browser_codec_packet_preserves_finite_pcm_and_final_partial_packets() {
        let values = [
            -0.0,
            0.0,
            -1.0,
            1.0,
            -1.25,
            1.25,
            f32::MIN_POSITIVE,
            f32::MAX,
        ];
        // One, two, or three frames can be the final partial of a four-frame packet.
        for frames in [1, 2, 3, 4] {
            let pcm: Vec<f32> = values
                .iter()
                .copied()
                .cycle()
                .take(frames * ftts_core::audio::SAMPLES_PER_FRAME)
                .collect();
            let original_bits: Vec<u32> = pcm.iter().map(|sample| sample.to_bits()).collect();
            validate_codec_packet(&pcm, frames).unwrap();
            assert_eq!(
                pcm.iter()
                    .map(|sample| sample.to_bits())
                    .collect::<Vec<_>>(),
                original_bits,
            );
        }
    }

    #[test]
    fn browser_admission_preserves_short_text_defaults_and_bounds_long_utterances() {
        let options = SynthesisOptions::new(0, 0, 0, None).unwrap();
        assert_eq!(options.packet_target().unwrap(), 4);
        let short = options.admit(10, 20).unwrap();
        assert_eq!(short.predicted_max_frames, 20 * 4 + 64);
        assert_eq!(
            short.budget_bytes,
            ftts_core::admission::DEFAULT_BUDGET_BYTES
        );
        let long = options.admit(10, MAX_CONTEXT_TOKENS - 1).unwrap();
        assert_eq!(
            long.predicted_max_frames,
            ftts_core::admission::DEFAULT_MAX_NEW_TOKENS
        );
    }

    #[test]
    fn browser_explicit_cap_overrides_heuristic_but_not_memory_or_context() {
        let options = SynthesisOptions::new(0, 300, 0, None).unwrap();
        assert_eq!(options.admit(10, 20).unwrap().predicted_max_frames, 300);
        let extreme = SynthesisOptions::new(0, u32::MAX, 0, None).unwrap();
        let AdmissionRejection::BudgetExceeded { plan } = extreme.admit(10, 20).unwrap_err() else {
            panic!("the context-sized f32 KV must exceed the native default budget");
        };
        assert_eq!(plan.predicted_max_frames, MAX_CONTEXT_TOKENS - 10);
        assert!(matches!(
            options.admit(MAX_CONTEXT_TOKENS, 20),
            Err(AdmissionRejection::PromptExceedsContext { .. })
        ));
        let AdmissionRejection::BudgetExceeded { plan } =
            options.admit(MAX_CONTEXT_TOKENS - 8, 20).unwrap_err()
        else {
            panic!("a nearly full context must exceed the default memory budget");
        };
        assert_eq!(plan.predicted_max_frames, 8);
    }

    #[test]
    fn browser_text_guard_counts_wrappers_and_rejects_oversize_before_cold_rows() {
        let overhead = TalkerCheckpoint::wrap_target_ids(&[]).len();
        let last_admitted = vec![7; MAX_CONTEXT_TOKENS as usize - overhead - 1];
        assert_eq!(
            checked_target_ids(&last_admitted).unwrap().len() as u64,
            MAX_CONTEXT_TOKENS - 1
        );
        let first_rejected = vec![7; MAX_CONTEXT_TOKENS as usize - overhead];
        assert!(matches!(
            checked_target_ids(&first_rejected),
            Err(AdmissionRejection::TextExceedsLimit {
                text_tokens: MAX_CONTEXT_TOKENS,
                ..
            })
        ));
        assert!(matches!(
            validate_text_tokens(u64::MAX),
            Err(AdmissionRejection::TextExceedsLimit { .. })
        ));
        let options = SynthesisOptions::new(0, 0, 0, None).unwrap();
        assert!(matches!(
            options.admit(10, u64::MAX),
            Err(AdmissionRejection::TextExceedsLimit { .. })
        ));
    }

    #[test]
    fn browser_admission_uses_language_header_geometry_not_streaming_text_length() {
        use ftts_model_qwen::prompt::{CloneMode, PromptHeader, PromptMode, prefill_positions};

        let mode = PromptMode {
            clone_mode: CloneMode::XVector,
            non_streaming_mode: false,
        };
        for (language, codec_positions, expected_prefill) in [
            (ftts_core::SynthesisLanguage::Auto, 6, 9),
            (ftts_core::SynthesisLanguage::English, 7, 10),
        ] {
            let header = PromptHeader {
                language,
                role: vec![vec![0.0]; 3],
                codec_prefill: vec![vec![0.0]; codec_positions],
                tts_bos: vec![0.0],
                tts_pad: vec![0.0],
            };
            let positions = prefill_positions(mode, &header, 1_000, None, None, false).unwrap();
            assert_eq!(positions, expected_prefill);
            let options = SynthesisOptions::new(0, 0, 0, None).unwrap();
            let admitted = options.admit(positions as u64, 1_008).unwrap();
            assert_eq!(admitted.predicted_max_frames, 1_008 * 4 + 64);
            assert_eq!(
                admitted.kv_talker_bytes,
                ftts_core::admission::talker_kv_bytes(
                    expected_prefill as u64,
                    admitted.predicted_max_frames,
                    ftts_core::admission::KvDtype::F32,
                )
                .unwrap()
            );
        }
    }

    #[test]
    fn browser_codec_packets_are_bounded_before_allocation() {
        for (requested, expected) in [(0, 4), (1, 1), (2, 2), (4, 4), (7, 7), (1_024, 1_024)] {
            let options = SynthesisOptions::new(0, 0, requested, None).unwrap();
            assert_eq!(options.packet_target().unwrap(), expected);
            assert_eq!(options.packet_code_capacity(1).unwrap(), 16);
            assert_eq!(options.packet_code_capacity(8_192).unwrap(), expected * 16);
        }
        for requested in [MAX_CODEC_PACKET_FRAMES as u32 + 1, u32::MAX] {
            let options = SynthesisOptions::new(0, 0, requested, None).unwrap();
            assert!(options.packet_target().is_err());
            assert!(options.packet_code_capacity(usize::MAX).is_err());
        }
    }

    #[test]
    fn synthesis_language_is_per_request_and_omission_preserves_english() {
        let japanese = SynthesisOptions::new(7, 25, 2, Some(" JA ")).unwrap();
        assert_eq!(japanese.language, SynthesisLanguage::Japanese);
        assert_eq!(japanese.seed, 7);
        assert_eq!(japanese.max_frames, 25);
        assert_eq!(japanese.packet_frames, 2);
        let default_request = SynthesisOptions::new(0, 0, 0, None).unwrap();
        assert_eq!(default_request.language, SynthesisLanguage::English);
        assert_eq!(japanese.language, SynthesisLanguage::Japanese);
    }

    #[test]
    fn advertised_languages_are_accepted_including_the_distinct_auto_mode() {
        let languages: Vec<String> = serde_json::from_str(&synthesis_languages()).unwrap();
        assert_eq!(languages.len(), 11);
        for name in languages {
            let request = SynthesisOptions::new(0, 0, 0, Some(&name)).unwrap();
            assert_eq!(request.language.as_str(), name);
        }
        assert_eq!(
            SynthesisOptions::new(0, 0, 0, Some("Auto"))
                .unwrap()
                .language,
            SynthesisLanguage::Auto
        );
    }

    #[test]
    fn unsupported_language_never_silently_selects_english() {
        for invalid in ["", "dutch", "en-US", "unknown"] {
            let error = SynthesisOptions::new(0, 0, 0, Some(invalid)).unwrap_err();
            assert!(error.to_string().contains("unsupported synthesis language"));
        }
    }

    #[test]
    fn wasm_int4_gate_status_reports_doctrine_2_revert() {
        let status = wasm_int4_gate_status();
        let parsed: serde_json::Value = serde_json::from_str(&status).expect("valid json");
        assert_eq!(parsed["status"], "OFF");
        assert_eq!(parsed["gate_a_speed"], "FAILED_UNPACK_SLOWER");
        assert_eq!(parsed["gate_b_listening"], "SKIPPED_GATE_A_RED");
        assert_eq!(parsed["disposition"], "REVERT_TO_Q8");
    }

    #[test]
    fn int4_route_returns_valid_dispatched_tier() {
        let route = int4_route();
        assert!(!route.is_empty());
    }

    #[test]
    fn bench_int4_gemv_executes_deterministically() {
        let sum = bench_int4_gemv(64, 64, 2).expect("executes gemv");
        assert!(sum.is_finite());
    }
}

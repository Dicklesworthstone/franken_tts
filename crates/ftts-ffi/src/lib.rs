//! C ABI over the native engine, for the iOS app (see `docs/IOS_APP_PLAN.md`).
//!
//! One loading and synthesis implementation exists in this tree — the CLI's `synth`
//! module — and this crate is a thin translation of it into C calling conventions, the
//! same way `ftts-wasm` translates it for the browser. Nothing model-shaped lives here.
//!
//! # Contract
//!
//! - Functions returning `int` use 0 for success; any other value means failure and
//!   [`ftts_last_error_message`] describes it (thread-local, valid until the next
//!   failing call on the same thread).
//! - The engine handle is NOT thread-safe. The caller serializes access (the Swift app
//!   owns it inside an actor).
//! - PCM returned by [`ftts_synthesize`] is owned by the caller and must be released
//!   with [`ftts_pcm_free`], with the exact length that was returned.
//! - Panics do not unwind across the boundary: every entry point catches unwinds and
//!   converts them into error returns. (Release builds are `panic = "abort"` anyway;
//!   the catch keeps debug/test builds sound.)
//!
//! # Unsafe policy
//!
//! The workspace forbids `unsafe_code`; a C ABI cannot exist under that rule, so this
//! crate carries the same posture as `ftts-kernels`: `deny` by default with small,
//! audited `#[allow]` islands, each justifying itself with a SAFETY comment. Every
//! pointer that crosses the boundary is validated for null before use, and lengths are
//! trusted only as far as the header documents them (the caller owns that contract).

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_void};
use std::io::Read;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use ftts_cli::synth::{
    DENOISE_ARTIFACT_RELPATH, LoadedModel, ModelBundle, ReferenceCleanup, SynthesizedAudio,
    VoiceConditioning, denoise_pcm_24k, last_synthesis_profile,
    prepare_xvector_synthesis_with_policy, synthesize, synthesize_prepared_xvector,
};
use ftts_core::{CancellationToken, SynthesisLanguage, SynthesisRequest, TtsEngine};

mod live_text;
pub use live_text::{
    FTTS_TEXT_FEED_FULL, FTTS_TEXT_FEED_MAX_BYTES, FTTS_TEXT_FEED_MAX_PARTS, FttsTextFeed,
    ftts_synthesize_text_stream, ftts_synthesize_voice_text_stream, ftts_text_feed_append,
    ftts_text_feed_cancel, ftts_text_feed_finish, ftts_text_feed_free, ftts_text_feed_new,
};

/// Floats in a speaker x-vector; the fixed width of every `.spk` file and enroll output.
pub const SPEAKER_WIDTH: usize = 1024;

/// Stable ABI version for [`FttsProgressEvent`].
pub const FTTS_PROGRESS_ABI_VERSION: u32 = 1;
pub const FTTS_PROGRESS_FLAG_TOTAL_IS_UPPER_BOUND: u32 = 1;
pub const FTTS_PROGRESS_FLAG_INVALIDATES_OUTPUT: u32 = 2;

pub const FTTS_PROGRESS_KIND_STAGE_STARTED: u32 = 1;
pub const FTTS_PROGRESS_KIND_STAGE_FINISHED: u32 = 2;
pub const FTTS_PROGRESS_KIND_UNIT: u32 = 3;
pub const FTTS_PROGRESS_KIND_ADMISSION: u32 = 4;
pub const FTTS_PROGRESS_KIND_HEALTH: u32 = 5;

pub const FTTS_PROGRESS_STAGE_MODEL_BUNDLE: u32 = 1;
pub const FTTS_PROGRESS_STAGE_MODEL_WEIGHTS: u32 = 2;
pub const FTTS_PROGRESS_STAGE_RUNTIME: u32 = 3;
pub const FTTS_PROGRESS_STAGE_SYNTHESIS: u32 = 4;
pub const FTTS_PROGRESS_STAGE_TEXT: u32 = 5;
pub const FTTS_PROGRESS_STAGE_FRAMES: u32 = 6;
pub const FTTS_PROGRESS_STAGE_CODEC: u32 = 7;
pub const FTTS_PROGRESS_STAGE_RESOURCE_ADMISSION: u32 = 8;
pub const FTTS_PROGRESS_STAGE_HEALTH: u32 = 9;

/// Privacy-safe scalar lifecycle event shared with native Apple clients.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FttsProgressEvent {
    pub abi_version: u32,
    pub kind: u32,
    pub stage: u32,
    pub flags: u32,
    pub current: u64,
    pub total: u64,
    pub detail: u64,
    pub elapsed_ms: f64,
}

impl FttsProgressEvent {
    fn new(kind: u32, stage: u32) -> Self {
        Self {
            abi_version: FTTS_PROGRESS_ABI_VERSION,
            kind,
            stage,
            flags: 0,
            current: 0,
            total: 0,
            detail: 0,
            elapsed_ms: 0.0,
        }
    }
}

/// C callback for progress delivery. A nonzero verdict requests cancellation.
pub type FttsProgressFn =
    unsafe extern "C" fn(ctx: *mut c_void, event: *const FttsProgressEvent) -> i32;

/// Per-voice progress callback for one shared multi-voice run. A nonzero verdict
/// cooperatively cancels the active voice and prevents later voices from starting.
pub type FttsVoiceProgressFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    voice_index: usize,
    event: *const FttsProgressEvent,
) -> i32;

/// Receives one completed voice's borrowed PCM and profile JSON. Both pointers are
/// valid only for the synchronous callback; hosts copy what they retain. A nonzero
/// verdict ends the batch before another voice starts.
pub type FttsVoiceResultFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    voice_index: usize,
    pcm: *const f32,
    len: usize,
    profile_json: *const c_char,
) -> i32;

#[derive(Clone)]
struct ProgressEmitter {
    callback: Option<FttsProgressFn>,
    ctx: *mut c_void,
    cancellation: Option<CancellationToken>,
}

// SAFETY: the header explicitly requires the callback/context pair to be callable from
// engine threads. Rust never dereferences `ctx`; it only returns the pair to its owner.
#[allow(unsafe_code)]
unsafe impl Send for ProgressEmitter {}
// SAFETY: same callback contract as the Send implementation. Calls are synchronous;
// any callback-side synchronization is the caller's responsibility.
#[allow(unsafe_code)]
unsafe impl Sync for ProgressEmitter {}

impl ProgressEmitter {
    fn emit(&self, event: FttsProgressEvent) -> bool {
        let Some(callback) = self.callback else {
            return true;
        };
        // SAFETY: the function/context pair follows the contract documented in the C
        // header. `event` remains alive and immutable for the complete synchronous call.
        #[allow(unsafe_code)]
        let verdict = unsafe { callback(self.ctx, &event) };
        if verdict != 0 {
            if let Some(cancellation) = &self.cancellation {
                cancellation.cancel();
            }
            false
        } else {
            true
        }
    }
}

#[derive(Clone)]
struct VoiceProgressEmitter {
    callback: Option<FttsVoiceProgressFn>,
    ctx: *mut c_void,
    voice_index: usize,
    cancellation: CancellationToken,
}

// SAFETY: identical to ProgressEmitter, with an immutable scalar index added.
// The C header requires the callback/context pair to be callable from engine threads.
#[allow(unsafe_code)]
unsafe impl Send for VoiceProgressEmitter {}
// SAFETY: same callback contract as Send; Rust never dereferences the context.
#[allow(unsafe_code)]
unsafe impl Sync for VoiceProgressEmitter {}

impl VoiceProgressEmitter {
    fn emit(&self, event: FttsProgressEvent) {
        let Some(callback) = self.callback else {
            return;
        };
        // SAFETY: the callback/context pair follows the header contract and `event`
        // remains alive and immutable for the complete synchronous call.
        #[allow(unsafe_code)]
        let verdict = unsafe { callback(self.ctx, self.voice_index, &event) };
        if verdict != 0 {
            self.cancellation.cancel();
        }
    }
}

fn translate_synthesis_event(
    event: ftts_core::SynthesisEvent,
    predicted_max_frames: &AtomicU64,
    decoded_frames: &AtomicU64,
) -> Option<FttsProgressEvent> {
    use ftts_core::SynthesisEvent;

    match event {
        SynthesisEvent::Admission { accepted } => {
            let mut event =
                FttsProgressEvent::new(FTTS_PROGRESS_KIND_ADMISSION, FTTS_PROGRESS_STAGE_SYNTHESIS);
            event.current = u64::from(accepted);
            event.total = 1;
            Some(event)
        }
        SynthesisEvent::ResourceAdmission {
            admitted,
            predicted_max_frames: predicted,
            predicted_peak_bytes,
            budget_bytes,
        } => {
            predicted_max_frames.store(predicted, Ordering::Release);
            let mut event = FttsProgressEvent::new(
                FTTS_PROGRESS_KIND_ADMISSION,
                FTTS_PROGRESS_STAGE_RESOURCE_ADMISSION,
            );
            event.current = predicted_peak_bytes;
            event.total = budget_bytes;
            event.detail = predicted;
            if !admitted {
                event.flags |= FTTS_PROGRESS_FLAG_INVALIDATES_OUTPUT;
            }
            Some(event)
        }
        SynthesisEvent::StageStarted { .. } => Some(FttsProgressEvent::new(
            FTTS_PROGRESS_KIND_STAGE_STARTED,
            FTTS_PROGRESS_STAGE_SYNTHESIS,
        )),
        SynthesisEvent::StageFinished { elapsed, .. } => {
            let mut event = FttsProgressEvent::new(
                FTTS_PROGRESS_KIND_STAGE_FINISHED,
                FTTS_PROGRESS_STAGE_SYNTHESIS,
            );
            event.elapsed_ms = elapsed.as_secs_f64() * 1_000.0;
            Some(event)
        }
        SynthesisEvent::FrameProgress { frame } => {
            let mut event =
                FttsProgressEvent::new(FTTS_PROGRESS_KIND_UNIT, FTTS_PROGRESS_STAGE_FRAMES);
            event.current = frame.saturating_add(1);
            event.total = predicted_max_frames.load(Ordering::Acquire);
            event.flags |= FTTS_PROGRESS_FLAG_TOTAL_IS_UPPER_BOUND;
            Some(event)
        }
        SynthesisEvent::TextPrepared { token_count, .. } => {
            let mut event =
                FttsProgressEvent::new(FTTS_PROGRESS_KIND_UNIT, FTTS_PROGRESS_STAGE_TEXT);
            event.current = token_count as u64;
            Some(event)
        }
        SynthesisEvent::PacketEmitted {
            frame_count,
            sample_count,
        } => {
            let frame_count = u64::try_from(frame_count).unwrap_or(u64::MAX);
            let current = decoded_frames
                .fetch_add(frame_count, Ordering::AcqRel)
                .saturating_add(frame_count);
            let mut event =
                FttsProgressEvent::new(FTTS_PROGRESS_KIND_UNIT, FTTS_PROGRESS_STAGE_CODEC);
            event.current = current;
            event.total = predicted_max_frames.load(Ordering::Acquire);
            event.detail = sample_count as u64;
            event.flags |= FTTS_PROGRESS_FLAG_TOTAL_IS_UPPER_BOUND;
            Some(event)
        }
        SynthesisEvent::Health { event: health } => {
            let mut event =
                FttsProgressEvent::new(FTTS_PROGRESS_KIND_HEALTH, FTTS_PROGRESS_STAGE_HEALTH);
            if health.invalidates_output() {
                event.flags |= FTTS_PROGRESS_FLAG_INVALIDATES_OUTPUT;
            }
            Some(event)
        }
        SynthesisEvent::TextUnderrun { .. }
        | SynthesisEvent::TextStallEnded { .. }
        | SynthesisEvent::TextAppendAccepted { .. }
        | SynthesisEvent::TextAppendRejected { .. } => None,
    }
}

/// The built-in voices: the same preset files every other surface embeds.
const PRESET_VOICES: &[(&str, &str, &[u8])] = &[
    (
        "matt",
        "warm, easy, masculine; the out-of-box default",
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
        "aria's character, a few semitones deeper",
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

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(message: impl Into<String>) {
    let message = message.into();
    let owned = CString::new(message.replace('\0', "?"))
        .unwrap_or_else(|_| CString::new("error message unrepresentable").expect("static"));
    LAST_ERROR.with(|slot| *slot.borrow_mut() = owned);
}

/// The engine handle the header's `FttsEngine` opaques over.
pub struct FttsEngine {
    loaded: LoadedModel,
    engine: TtsEngine,
    language: SynthesisLanguage,
    last_profile_json: CString,
}

impl FttsEngine {
    fn reference_cleanup<'a>(
        &self,
        report: &'a mut Option<ftts_cli::synth::DenoiseReport>,
    ) -> ReferenceCleanup<'a> {
        let denoise = self
            .loaded
            .bundle()
            .root
            .join(DENOISE_ARTIFACT_RELPATH)
            .is_file();
        ReferenceCleanup {
            denoise: denoise.then_some(report),
            dereverb: None,
        }
    }
}

/// Largest accepted portable voice file or in-memory import (64 MiB).
pub const FTTS_MAX_VOICE_FILE_BYTES: usize = 64 * 1024 * 1024;

/// Immutable, model-independent synthesis conditioning owned by a C handle.
///
/// Concurrent reads are allowed, including use by independently serialized engines.
/// The caller must keep the handle alive until every call borrowing it has returned.
pub struct FttsVoice {
    conditioning: VoiceConditioning,
    // Imports keep their original artifact and attestation. Only a new native
    // enrollment knows the reference length and can originate a private pack.
    enrolled_samples: Option<u64>,
}

impl FttsVoice {
    fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > FTTS_MAX_VOICE_FILE_BYTES {
            return Err(format!(
                "voice file exceeds the {FTTS_MAX_VOICE_FILE_BYTES}-byte limit"
            ));
        }
        let conditioning = if bytes.starts_with(ftts_artifacts::voice::VOICE_MAGIC) {
            VoiceConditioning::from_voice_pack(bytes).map_err(|error| error.to_string())?
        } else {
            if bytes.len() != SPEAKER_WIDTH * 4 {
                return Err(format!(
                    "voice must be a .ftvoice pack or exactly {} bytes of .spk data",
                    SPEAKER_WIDTH * 4
                ));
            }
            let mut embedding = Vec::with_capacity(SPEAKER_WIDTH);
            for (index, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
                let value = f32::from_le_bytes(*chunk);
                if !value.is_finite() {
                    return Err(format!(
                        "speaker vector contains a non-finite value at index {index}"
                    ));
                }
                embedding.push(value);
            }
            VoiceConditioning::XVector(embedding)
        };
        Ok(Self {
            conditioning,
            enrolled_samples: None,
        })
    }

    fn open(path: &Path) -> Result<Self, String> {
        // Refuse directories and named pipes before open; the descriptor check
        // below also prevents reading a replacement that is not a regular file.
        let metadata = std::fs::metadata(path)
            .map_err(|error| format!("cannot inspect voice {}: {error}", path.display()))?;
        if !metadata.is_file() {
            return Err(format!("voice {} is not a regular file", path.display()));
        }
        let file = std::fs::File::open(path)
            .map_err(|error| format!("cannot open voice {}: {error}", path.display()))?;
        let metadata = file
            .metadata()
            .map_err(|error| format!("cannot inspect voice {}: {error}", path.display()))?;
        if !metadata.is_file() {
            return Err(format!("voice {} is not a regular file", path.display()));
        }
        if metadata.len() > FTTS_MAX_VOICE_FILE_BYTES as u64 {
            return Err(format!(
                "voice file exceeds the {FTTS_MAX_VOICE_FILE_BYTES}-byte limit"
            ));
        }
        // Limit the actual read too, so growth after metadata cannot allocate
        // unbounded memory. One extra byte distinguishes truncation from success.
        let mut bytes = Vec::new();
        file.take(FTTS_MAX_VOICE_FILE_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|error| format!("cannot read voice {}: {error}", path.display()))?;
        if path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("ftvoice"))
            && !bytes.starts_with(ftts_artifacts::voice::VOICE_MAGIC)
        {
            return Err("voice pack is missing its .ftvoice format signature".to_owned());
        }
        Self::from_bytes(&bytes)
    }
}

/// Opens a validated portable voice or raw speaker vector without loading a model.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// The path must be a live NUL-terminated UTF-8 string.
pub unsafe extern "C" fn ftts_voice_open(path: *const c_char) -> *mut FttsVoice {
    guarded(std::ptr::null_mut(), || {
        if path.is_null() {
            set_error("null path to ftts_voice_open");
            return std::ptr::null_mut();
        }
        // SAFETY: the caller supplies a live NUL-terminated string.
        let path = match unsafe { CStr::from_ptr(path) }.to_str() {
            Ok(path) => path,
            Err(_) => {
                set_error("voice path is not UTF-8");
                return std::ptr::null_mut();
            }
        };
        match FttsVoice::open(Path::new(path)) {
            Ok(voice) => Box::into_raw(Box::new(voice)),
            Err(error) => {
                set_error(error);
                std::ptr::null_mut()
            }
        }
    })
}

/// Copies validated conditioning from a bounded in-memory voice artifact.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// The input must point to len readable bytes for this synchronous call. The returned
/// voice owns all conditioning; the input can be released or changed after return.
pub unsafe extern "C" fn ftts_voice_from_bytes(bytes: *const u8, len: usize) -> *mut FttsVoice {
    guarded(std::ptr::null_mut(), || {
        if bytes.is_null() {
            set_error("null bytes to ftts_voice_from_bytes");
            return std::ptr::null_mut();
        }
        if len > FTTS_MAX_VOICE_FILE_BYTES {
            set_error(format!(
                "voice file exceeds the {FTTS_MAX_VOICE_FILE_BYTES}-byte limit"
            ));
            return std::ptr::null_mut();
        }
        // SAFETY: non-null and bounded above; the caller guarantees len readable bytes.
        let bytes = unsafe { std::slice::from_raw_parts(bytes, len) };
        match FttsVoice::from_bytes(bytes) {
            Ok(voice) => Box::into_raw(Box::new(voice)),
            Err(error) => {
                set_error(error);
                std::ptr::null_mut()
            }
        }
    })
}

/// Releases a voice. Null is a no-op.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// The voice must be null or an unfreed handle from a successful import or enrollment.
/// No call may still borrow it, and each successful handle must be closed once.
pub unsafe extern "C" fn ftts_voice_close(voice: *mut FttsVoice) {
    if !voice.is_null() {
        // SAFETY: one close consumes the unique allocation from Box::into_raw.
        drop(unsafe { Box::from_raw(voice) });
    }
}

/// Returns 1 for transcript-backed ICL, 0 for embedding-only, and -1 on failure.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// The voice must be null or a live handle that remains alive for this call.
pub unsafe extern "C" fn ftts_voice_is_icl(voice: *const FttsVoice) -> i32 {
    guarded(-1, || {
        // SAFETY: the caller keeps a non-null handle alive; null is checked here.
        let Some(voice) = (unsafe { voice.as_ref() }) else {
            set_error("null voice to ftts_voice_is_icl");
            return -1;
        };
        i32::from(!voice.conditioning.is_xvector())
    })
}

/// Copies the voice's original embedding for visualization or comparison.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// The voice must be a live handle; out must have room for SPEAKER_WIDTH floats
/// and must not overlap any input borrowed by another call.
pub unsafe extern "C" fn ftts_voice_vector(voice: *const FttsVoice, out: *mut f32) -> i32 {
    guarded(1, || {
        if voice.is_null() || out.is_null() {
            set_error("null pointer to ftts_voice_vector");
            return 1;
        }
        // SAFETY: the handle remains alive and the writable output has the documented width.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (*voice).conditioning.embedding().as_ptr(),
                out,
                SPEAKER_WIDTH,
            );
        }
        0
    })
}

fn update_synthesis_language(current: &mut SynthesisLanguage, value: &CStr) -> Result<(), String> {
    let value = value
        .to_str()
        .map_err(|_| "synthesis language is not UTF-8".to_owned())?;
    let language = value
        .parse::<SynthesisLanguage>()
        .map_err(|error| error.to_string())?;
    *current = language;
    Ok(())
}

fn synthesis_profile_json() -> CString {
    let profile = last_synthesis_profile();
    let millis = |duration: std::time::Duration| duration.as_secs_f64() * 1_000.0;
    let value = serde_json::json!({
        "total_ms": millis(profile.call),
        "generation_ms": millis(profile.generation),
        "prefill_ms": millis(profile.prefill),
        "microdecoder_ms": millis(profile.microdecoder),
        "feedback_ms": millis(profile.feedback),
        "talker_ms": millis(profile.talker),
        "codec_active_ms": millis(profile.codec_active),
        "codec_backpressure_ms": millis(profile.codec_backpressure),
        "codec_tail_ms": millis(profile.codec_tail),
        "codec_user_initiated_qos": profile.codec_user_initiated_qos,
        "frames": profile.frames,
        "team_partitions": profile.team_partitions,
    });
    CString::new(value.to_string()).expect("JSON serialization cannot contain NUL")
}

/// Runs a body, converting any panic into an error return value.
fn guarded<T>(fallback: T, body: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(value) => value,
        Err(payload) => {
            let message = payload
                .downcast_ref::<&str>()
                .map(ToString::to_string)
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "panic in ftts engine".to_owned());
            set_error(format!("internal panic: {message}"));
            fallback
        }
    }
}

/// Last failure on this thread, as UTF-8. Never null; empty before any failure.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
pub extern "C" fn ftts_last_error_message() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

/// JSON array of `{name, character}` for the built-in voices. Static lifetime.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
pub extern "C" fn ftts_presets_json() -> *const c_char {
    static JSON: OnceLock<CString> = OnceLock::new();
    JSON.get_or_init(|| {
        let entries: Vec<serde_json::Value> = PRESET_VOICES
            .iter()
            .map(|(name, character, _)| serde_json::json!({"name": name, "character": character}))
            .collect();
        CString::new(serde_json::Value::Array(entries).to_string()).expect("no NUL in JSON")
    })
    .as_ptr()
}

/// Copies the named preset's 1,024-float x-vector into `out`. 0 on success.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// `name` must be NUL-terminated UTF-8; `out` must have room for [`SPEAKER_WIDTH`] floats.
pub unsafe extern "C" fn ftts_preset_vector(name: *const c_char, out: *mut f32) -> i32 {
    guarded(1, || {
        if name.is_null() || out.is_null() {
            set_error("null pointer to ftts_preset_vector");
            return 1;
        }
        // SAFETY: `name` is non-null and the header requires a NUL-terminated UTF-8 string;
        // CStr::from_ptr reads up to that terminator and no further.
        #[allow(unsafe_code)]
        let name = match unsafe { CStr::from_ptr(name) }.to_str() {
            Ok(name) => name,
            Err(_) => {
                set_error("preset name is not UTF-8");
                return 1;
            }
        };
        let Some((_, _, bytes)) = PRESET_VOICES.iter().find(|(n, _, _)| *n == name) else {
            set_error(format!("unknown preset voice `{name}`"));
            return 1;
        };
        let (chunks, _remainder) = bytes.as_chunks::<4>();
        for (index, chunk) in chunks.iter().take(SPEAKER_WIDTH).enumerate() {
            // SAFETY: the caller provides aligned writable space for SPEAKER_WIDTH floats.
            // Raw writes initialize each element without reading the previous contents.
            unsafe { out.add(index).write(f32::from_le_bytes(*chunk)) };
        }
        0
    })
}

/// Opens the engine over a complete model directory. Null on failure.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// `model_dir` must be a NUL-terminated UTF-8 path.
pub unsafe extern "C" fn ftts_engine_open(model_dir: *const c_char) -> *mut FttsEngine {
    // SAFETY: this forwards the identical pointer contract with progress disabled.
    #[allow(unsafe_code)]
    unsafe {
        ftts_engine_open_with_progress(model_dir, None, std::ptr::null_mut())
    }
}

/// Opens the engine while emitting truthful coarse load-stage events.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// `model_dir` must be NUL-terminated UTF-8. When present, `on_progress` and `ctx`
/// follow the callback contract in `ftts_ffi.h` for the duration of this call.
pub unsafe extern "C" fn ftts_engine_open_with_progress(
    model_dir: *const c_char,
    on_progress: Option<FttsProgressFn>,
    ctx: *mut c_void,
) -> *mut FttsEngine {
    // SAFETY: this forwards the identical pointer and callback contracts with no
    // caller-owned cancellation handle. Callback cancellation remains supported.
    unsafe { ftts_engine_open_with_cancellation(model_dir, on_progress, ctx, std::ptr::null()) }
}

/// Opens the engine with cooperative cancellation during verification and hydration.
///
/// Progress callbacks run only on this calling thread. Worker checkpoints observe
/// the shared cancellation token without invoking foreign callbacks. Observed
/// cancellation publishes no handle and retains no partial model for later reuse.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// `model_dir`, `on_progress`, and `ctx` follow [`ftts_engine_open_with_progress`].
/// A non-null `handle` is live through return and may be signalled from another
/// thread. A pre-cancelled handle refuses before reading a non-null `model_dir`.
pub unsafe extern "C" fn ftts_engine_open_with_cancellation(
    model_dir: *const c_char,
    on_progress: Option<FttsProgressFn>,
    ctx: *mut c_void,
    handle: *const FttsCancellation,
) -> *mut FttsEngine {
    guarded(std::ptr::null_mut(), || {
        if model_dir.is_null() {
            set_error("null model_dir");
            return std::ptr::null_mut();
        }
        // SAFETY: the optional handle is live for the call; cloning shares only
        // its atomic cancellation state with model-loading workers.
        let cancellation = unsafe { handle.as_ref() }
            .map(|handle| handle.token.clone())
            .unwrap_or_default();
        if cancellation.is_cancelled() {
            set_error("engine open cancelled");
            return std::ptr::null_mut();
        }
        let progress = ProgressEmitter {
            callback: on_progress,
            ctx,
            cancellation: Some(cancellation.clone()),
        };
        let emit = |kind, stage| {
            !cancellation.is_cancelled()
                && progress.emit(FttsProgressEvent::new(kind, stage))
                && !cancellation.is_cancelled()
        };
        // SAFETY: non-null, and the header requires a NUL-terminated UTF-8 path.
        #[allow(unsafe_code)]
        let dir = match unsafe { CStr::from_ptr(model_dir) }.to_str() {
            Ok(dir) => dir,
            Err(_) => {
                set_error("model_dir is not UTF-8");
                return std::ptr::null_mut();
            }
        };
        if !emit(
            FTTS_PROGRESS_KIND_STAGE_STARTED,
            FTTS_PROGRESS_STAGE_MODEL_BUNDLE,
        ) {
            set_error("engine open cancelled");
            return std::ptr::null_mut();
        }
        let bundle = match ModelBundle::resolve(Path::new(dir)) {
            Ok(bundle) => bundle,
            Err(error) => {
                set_error(if cancellation.is_cancelled() {
                    "engine open cancelled".to_owned()
                } else {
                    error.to_string()
                });
                return std::ptr::null_mut();
            }
        };
        if !emit(
            FTTS_PROGRESS_KIND_STAGE_FINISHED,
            FTTS_PROGRESS_STAGE_MODEL_BUNDLE,
        ) {
            set_error("engine open cancelled");
            return std::ptr::null_mut();
        }
        if !emit(
            FTTS_PROGRESS_KIND_STAGE_STARTED,
            FTTS_PROGRESS_STAGE_MODEL_WEIGHTS,
        ) {
            set_error("engine open cancelled");
            return std::ptr::null_mut();
        }
        let loaded = match LoadedModel::load_with_checkpoint(&bundle, &|| cancellation.checkpoint())
        {
            Ok(loaded) => loaded,
            Err(error) => {
                set_error(if cancellation.is_cancelled() {
                    "engine open cancelled".to_owned()
                } else {
                    error.to_string()
                });
                return std::ptr::null_mut();
            }
        };
        if !emit(
            FTTS_PROGRESS_KIND_STAGE_FINISHED,
            FTTS_PROGRESS_STAGE_MODEL_WEIGHTS,
        ) {
            set_error("engine open cancelled");
            return std::ptr::null_mut();
        }
        if !emit(
            FTTS_PROGRESS_KIND_STAGE_STARTED,
            FTTS_PROGRESS_STAGE_RUNTIME,
        ) {
            set_error("engine open cancelled");
            return std::ptr::null_mut();
        }
        let engine = match TtsEngine::from_process_environment() {
            Ok(engine) => engine,
            Err(error) => {
                set_error(if cancellation.is_cancelled() {
                    "engine open cancelled".to_owned()
                } else {
                    format!("cannot start the engine: {error}")
                });
                return std::ptr::null_mut();
            }
        };
        if !emit(
            FTTS_PROGRESS_KIND_STAGE_FINISHED,
            FTTS_PROGRESS_STAGE_RUNTIME,
        ) {
            set_error("engine open cancelled");
            return std::ptr::null_mut();
        }
        Box::into_raw(Box::new(FttsEngine {
            loaded,
            engine,
            language: SynthesisLanguage::default(),
            last_profile_json: CString::new("{}").expect("static JSON"),
        }))
    })
}

/// Releases an engine returned by [`ftts_engine_open`]. Null is a no-op.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// `engine` must be null or a pointer from [`ftts_engine_open`], passed exactly once.
pub unsafe extern "C" fn ftts_engine_close(engine: *mut FttsEngine) {
    if engine.is_null() {
        return;
    }
    // SAFETY: the header requires this pointer to come from ftts_engine_open exactly once;
    // reconstituting the Box drops the engine and its model.
    #[allow(unsafe_code)]
    drop(unsafe { Box::from_raw(engine) });
}

/// Selects target-language conditioning for subsequent synthesis calls on this engine.
///
/// A new engine uses English. All synthesis entrypoints, including streaming and
/// multi-voice comparison, use this setting until it is changed. Enrollment is
/// unaffected. Accepts the canonical language names or two-letter ISO aliases from
/// [`SynthesisLanguage`]; `auto` uses the model's automatic-language prompt.
/// Invalid UTF-8 or an unsupported name returns an error and preserves the setting.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// `engine` is from [`ftts_engine_open`] and access is serialized by the caller.
/// `language` is a NUL-terminated string, valid for this synchronous call.
pub unsafe extern "C" fn ftts_engine_set_language(
    engine: *mut FttsEngine,
    language: *const c_char,
) -> i32 {
    guarded(1, || {
        if engine.is_null() || language.is_null() {
            set_error("null pointer to ftts_engine_set_language");
            return 1;
        }
        // SAFETY: the caller serializes the live engine and supplies a readable
        // NUL-terminated string; both pointers were checked non-null above.
        #[allow(unsafe_code)]
        let (engine, language) = unsafe { (&mut *engine, CStr::from_ptr(language)) };
        match update_synthesis_language(&mut engine.language, language) {
            Ok(()) => 0,
            Err(error) => {
                set_error(error);
                1
            }
        }
    })
}

/// Synthesizes `text` with the given speaker vector. 0 on success, with `out_pcm`/`out_len`
/// set to a mono 24 kHz f32 buffer the caller must release via [`ftts_pcm_free`].
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// `engine` from [`ftts_engine_open`] with access serialized by the caller; `text`
/// NUL-terminated UTF-8; `speaker` valid for `speaker_len` floats; `out_pcm`/`out_len`
/// valid for one write each.
pub unsafe extern "C" fn ftts_synthesize(
    engine: *mut FttsEngine,
    text: *const c_char,
    speaker: *const f32,
    speaker_len: usize,
    seed: u64,
    out_pcm: *mut *mut f32,
    out_len: *mut usize,
) -> i32 {
    // SAFETY: forwards the identical pointer contract with progress disabled.
    #[allow(unsafe_code)]
    unsafe {
        ftts_synthesize_with_progress(
            engine,
            text,
            speaker,
            speaker_len,
            seed,
            None,
            std::ptr::null_mut(),
            out_pcm,
            out_len,
        )
    }
}

/// Synthesizes with the same ownership contract as [`ftts_synthesize`] while forwarding
/// the engine's real privacy-safe lifecycle events to `on_progress`.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// As [`ftts_synthesize`]. When present, `on_progress` and `ctx` follow the callback
/// contract in `ftts_ffi.h` for the complete synchronous call.
pub unsafe extern "C" fn ftts_synthesize_with_progress(
    engine: *mut FttsEngine,
    text: *const c_char,
    speaker: *const f32,
    speaker_len: usize,
    seed: u64,
    on_progress: Option<FttsProgressFn>,
    ctx: *mut c_void,
    out_pcm: *mut *mut f32,
    out_len: *mut usize,
) -> i32 {
    guarded(1, || {
        if out_pcm.is_null() || out_len.is_null() {
            set_error("null pointer to ftts_synthesize");
            return 1;
        }
        // A failed call never leaves caller-owned sentinel values looking like a
        // successful allocation. This also makes retry/error paths safe for C hosts
        // that unconditionally inspect the output pair after the status code.
        // SAFETY: both output pointers were checked non-null immediately above.
        #[allow(unsafe_code)]
        unsafe {
            *out_pcm = std::ptr::null_mut();
            *out_len = 0;
        }
        if engine.is_null() || text.is_null() || speaker.is_null() {
            set_error("null pointer to ftts_synthesize");
            return 1;
        }
        if speaker_len != SPEAKER_WIDTH {
            set_error(format!(
                "speaker vector must be {SPEAKER_WIDTH} floats, got {speaker_len}"
            ));
            return 1;
        }
        // SAFETY: engine comes from ftts_engine_open and the caller serializes access, so a
        // unique borrow for the duration of this call is sound. text is a NUL-terminated
        // string; speaker points at speaker_len floats — both per the header contract.
        #[allow(unsafe_code)]
        let (engine, text, speaker) = unsafe {
            (
                &mut *engine,
                CStr::from_ptr(text),
                std::slice::from_raw_parts(speaker, speaker_len),
            )
        };
        let Ok(text) = text.to_str() else {
            set_error("text is not UTF-8");
            return 1;
        };
        if let Some((index, _)) = speaker
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            set_error(format!(
                "speaker vector contains a non-finite value at index {index}"
            ));
            return 1;
        }
        let voice = VoiceConditioning::XVector(speaker.to_vec());
        // SAFETY: the output slots were checked above; all borrowed inputs remain live.
        unsafe {
            synthesize_voice_with_progress_inner(
                engine,
                text,
                &voice,
                seed,
                on_progress,
                ctx,
                out_pcm,
                out_len,
            )
        }
    })
}

/// Synthesizes with all conditioning from a validated voice, including ICL references.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// The engine is a live, externally serialized handle. The text is NUL-terminated
/// UTF-8. The immutable voice and callback context remain live until return. Output
/// slots are writable, distinct, and disjoint from every borrowed input.
pub unsafe extern "C" fn ftts_synthesize_voice_with_progress(
    engine: *mut FttsEngine,
    text: *const c_char,
    voice: *const FttsVoice,
    seed: u64,
    on_progress: Option<FttsProgressFn>,
    ctx: *mut c_void,
    out_pcm: *mut *mut f32,
    out_len: *mut usize,
) -> i32 {
    guarded(1, || {
        if out_pcm.is_null() || out_len.is_null() {
            set_error("null output pointer to ftts_synthesize_voice_with_progress");
            return 1;
        }
        // SAFETY: the caller provides writable output slots, checked non-null above.
        unsafe {
            *out_pcm = std::ptr::null_mut();
            *out_len = 0;
        }
        if engine.is_null() || text.is_null() || voice.is_null() {
            set_error("null pointer to ftts_synthesize_voice_with_progress");
            return 1;
        }
        // SAFETY: live inputs under the header's engine serialization/voice lifetime contract.
        let (engine, text, voice) = unsafe { (&mut *engine, CStr::from_ptr(text), &*voice) };
        let Ok(text) = text.to_str() else {
            set_error("text is not UTF-8");
            return 1;
        };
        // SAFETY: the output slots are valid and every borrowed input remains live.
        unsafe {
            synthesize_voice_with_progress_inner(
                engine,
                text,
                &voice.conditioning,
                seed,
                on_progress,
                ctx,
                out_pcm,
                out_len,
            )
        }
    })
}

// Both ABI surfaces share progress, cancellation, completion checks, and caches.
// SAFETY: callers validate writable output slots before entering this helper.
#[allow(unsafe_code)]
#[allow(clippy::too_many_arguments)] // mirrors both public ABI entry points
unsafe fn synthesize_voice_with_progress_inner(
    engine: &mut FttsEngine,
    text: &str,
    voice: &VoiceConditioning,
    seed: u64,
    on_progress: Option<FttsProgressFn>,
    ctx: *mut c_void,
    out_pcm: *mut *mut f32,
    out_len: *mut usize,
) -> i32 {
    let request = SynthesisRequest::new(text.to_owned()).with_language(engine.language);
    let cancellation = CancellationToken::new();
    let progress = ProgressEmitter {
        callback: on_progress,
        ctx,
        cancellation: Some(cancellation.clone()),
    };
    let predicted_max_frames = Arc::new(AtomicU64::new(0));
    let decoded_frames = Arc::new(AtomicU64::new(0));
    let observer_progress = progress.clone();
    let observer_predicted = Arc::clone(&predicted_max_frames);
    let observer_decoded = Arc::clone(&decoded_frames);
    let observer = move |event: ftts_core::SynthesisEvent| {
        let translated = translate_synthesis_event(event, &observer_predicted, &observer_decoded);
        if let Some(event) = translated {
            observer_progress.emit(event);
        }
    };
    match synthesize(
        &engine.loaded,
        &engine.engine,
        &request,
        voice,
        seed,
        &cancellation,
        &observer,
        // Whole-buffer ABI: packet size is unobservable to callers until the
        // streaming FFI (chunk callback) exposes it; 4 is the historical cadence.
        4,
        None,
        None,
    )
    .and_then(SynthesizedAudio::into_complete)
    {
        Ok(audio) => {
            if cancellation.is_cancelled() {
                return FTTS_SYNTH_CANCELLED;
            }
            engine.last_profile_json = synthesis_profile_json();
            let mut pcm = audio.pcm.into_boxed_slice();
            let len = pcm.len();
            let pointer = pcm.as_mut_ptr();
            std::mem::forget(pcm);
            // SAFETY: out_pcm/out_len are non-null per the check above; each is written once.
            #[allow(unsafe_code)]
            unsafe {
                *out_pcm = pointer;
                *out_len = len;
            }
            0
        }
        Err(_) if cancellation.is_cancelled() => FTTS_SYNTH_CANCELLED,
        Err(ftts_cli::FttsError::Cancelled(_)) => FTTS_SYNTH_CANCELLED,
        Err(error) => {
            set_error(error.to_string());
            1
        }
    }
}

/// Synthesizes one text with every supplied x-vector while sharing its tokenizer,
/// sparse cold-row preparation, projected text rows, constant prompt rows, and the
/// causal talker prefix before the speaker slot. Voices run serially through one warm
/// engine; each completed PCM buffer is borrowed by `on_voice` only for that callback.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// `engine` and `text` follow [`ftts_synthesize`]. `speakers` must address exactly
/// `speaker_len` floats, where `speaker_len == voice_count * SPEAKER_WIDTH`.
/// Callback/context pairs follow the header contract and must not unwind or re-enter
/// this engine. `on_voice` is required and must copy any PCM/profile bytes it retains.
pub unsafe extern "C" fn ftts_synthesize_many_with_progress(
    engine: *mut FttsEngine,
    text: *const c_char,
    speakers: *const f32,
    speaker_len: usize,
    voice_count: usize,
    seed: u64,
    on_progress: Option<FttsVoiceProgressFn>,
    on_voice: Option<FttsVoiceResultFn>,
    ctx: *mut c_void,
) -> i32 {
    guarded(1, || {
        if engine.is_null() || text.is_null() || speakers.is_null() {
            set_error("null pointer to ftts_synthesize_many_with_progress");
            return 1;
        }
        let Some(on_voice) = on_voice else {
            set_error("null result callback to ftts_synthesize_many_with_progress");
            return 1;
        };
        if voice_count == 0 {
            set_error("multi-voice synthesis requires at least one voice");
            return 1;
        }
        let Some(expected_len) = voice_count.checked_mul(SPEAKER_WIDTH) else {
            set_error("multi-voice speaker matrix length overflows usize");
            return 1;
        };
        if speaker_len != expected_len {
            set_error(format!(
                "speaker matrix must contain {voice_count} × {SPEAKER_WIDTH} = {expected_len} \
                 floats, got {speaker_len}"
            ));
            return 1;
        }

        // SAFETY: all pointers are non-null and the header requires a NUL-terminated
        // text plus exactly `speaker_len` readable floats. The caller serializes this
        // engine handle for the full synchronous batch.
        #[allow(unsafe_code)]
        let (engine, text, speakers) = unsafe {
            (
                &mut *engine,
                CStr::from_ptr(text),
                std::slice::from_raw_parts(speakers, speaker_len),
            )
        };
        let Ok(text) = text.to_str() else {
            set_error("text is not UTF-8");
            return 1;
        };
        if let Some((index, _)) = speakers
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            set_error(format!(
                "speaker matrix contains a non-finite value at flat index {index}"
            ));
            return 1;
        }

        let request = SynthesisRequest::new(text.to_owned()).with_language(engine.language);
        let plan = match prepare_xvector_synthesis_with_policy(
            &engine.loaded,
            &request,
            engine.engine.admission_policy(),
        ) {
            Ok(plan) => plan,
            Err(error) => {
                set_error(error.to_string());
                return 1;
            }
        };
        let cancellation = CancellationToken::new();

        let (speaker_rows, remainder) = speakers.as_chunks::<SPEAKER_WIDTH>();
        debug_assert!(remainder.is_empty(), "exact matrix length checked above");
        for (voice_index, speaker) in speaker_rows.iter().enumerate() {
            if cancellation.is_cancelled() {
                return FTTS_SYNTH_CANCELLED;
            }
            let predicted_max_frames = Arc::new(AtomicU64::new(0));
            let decoded_frames = Arc::new(AtomicU64::new(0));
            let progress = VoiceProgressEmitter {
                callback: on_progress,
                ctx,
                voice_index,
                cancellation: cancellation.clone(),
            };
            let observer_progress = progress.clone();
            let observer_predicted = Arc::clone(&predicted_max_frames);
            let observer_decoded = Arc::clone(&decoded_frames);
            let observer = move |event: ftts_core::SynthesisEvent| {
                if let Some(event) =
                    translate_synthesis_event(event, &observer_predicted, &observer_decoded)
                {
                    observer_progress.emit(event);
                }
            };

            let audio = match synthesize_prepared_xvector(
                &engine.loaded,
                &engine.engine,
                &plan,
                speaker,
                seed,
                &cancellation,
                &observer,
                4,
                None,
            )
            .and_then(SynthesizedAudio::into_complete)
            {
                Ok(audio) => {
                    if cancellation.is_cancelled() {
                        return FTTS_SYNTH_CANCELLED;
                    }
                    audio
                }
                Err(ftts_cli::FttsError::Cancelled(_)) => return FTTS_SYNTH_CANCELLED,
                Err(error) => {
                    if cancellation.is_cancelled() {
                        return FTTS_SYNTH_CANCELLED;
                    }
                    set_error(format!(
                        "voice {} of {voice_count} failed: {error}",
                        voice_index + 1
                    ));
                    return 1;
                }
            };

            engine.last_profile_json = synthesis_profile_json();
            // SAFETY: the required function/context pair follows the header contract.
            // PCM and JSON storage both outlive this synchronous callback and are never
            // mutated during it.
            #[allow(unsafe_code)]
            let verdict = unsafe {
                on_voice(
                    ctx,
                    voice_index,
                    audio.pcm.as_ptr(),
                    audio.pcm.len(),
                    engine.last_profile_json.as_ptr(),
                )
            };
            if verdict != 0 {
                cancellation.cancel();
                return FTTS_SYNTH_CANCELLED;
            }
        }
        0
    })
}

/// Maximum number of independent voices admitted by one native comparison cohort.
pub const FTTS_MAX_VOICE_BATCH_SIZE: usize = 6;
/// Maximum number of voices in one batched comparison call.
pub const FTTS_MAX_COMPARISON_VOICES: usize = 64;
/// Retained PCM sample-payload ceiling for a cohort, divided equally between voices.
/// Allocator overhead is excluded; the engine separately admits model and KV state.
pub const FTTS_VOICE_BATCH_PCM_BYTES: usize = 128 * 1024 * 1024;

/// Reports one failed voice while healthy cohort members remain deliverable.
/// The message is borrowed for this call. A nonzero verdict cancels the comparison.
pub type FttsVoiceFailureFn =
    unsafe extern "C" fn(ctx: *mut c_void, voice_index: usize, message: *const c_char) -> i32;

#[derive(Default)]
struct VoiceBatchRecording {
    samples: Vec<f32>,
    frames: u64,
}

impl VoiceBatchRecording {
    fn append(
        &mut self,
        samples: &[f32],
        frames: usize,
        sample_limit: usize,
    ) -> Result<(), ftts_core::GenerationError> {
        let error = ftts_core::GenerationError::new;
        if frames == 0
            || frames.checked_mul(ftts_core::audio::SAMPLES_PER_FRAME) != Some(samples.len())
            || samples.iter().any(|sample| !sample.is_finite())
        {
            return Err(error("invalid PCM packet in voice comparison"));
        }
        let count = self
            .samples
            .len()
            .checked_add(samples.len())
            .filter(|count| *count <= sample_limit)
            .ok_or_else(|| error("voice comparison exceeds its retained PCM limit; shorten the text or reduce the batch size"))?;
        self.samples
            .try_reserve_exact(count - self.samples.len())
            .map_err(|_| error("cannot reserve voice comparison PCM"))?;
        self.frames = self
            .frames
            .checked_add(frames as u64)
            .ok_or_else(|| error("voice comparison frame count overflow"))?;
        self.samples.extend_from_slice(samples);
        Ok(())
    }

    fn complete<E: std::fmt::Display>(
        self,
        outcome: Result<ftts_core::PcmSynthesisResult, E>,
    ) -> Result<(Vec<f32>, u64), String> {
        use ftts_core::admission::StopReason;

        let result = outcome.map_err(|error| error.to_string())?;
        if result.synthesis.stop_reason != StopReason::EndOfSpeech {
            return Err(format!(
                "{} after {} frames (limit {}); split the text into shorter excerpts",
                result.synthesis.stop_reason,
                result.synthesis.generated_frames,
                result.synthesis.frame_limit,
            ));
        }
        if self.samples.is_empty() || self.frames == 0 {
            return Err("the talker stopped before emitting audio".to_owned());
        }
        if result.sample_count != self.samples.len() as u64
            || result.synthesis.generated_frames != self.frames
        {
            return Err("voice comparison PCM does not match its completion receipt".to_owned());
        }
        Ok((self.samples, self.frames))
    }
}

struct VoiceBatchCallbacks {
    progress: Option<FttsVoiceProgressFn>,
    voice: FttsVoiceResultFn,
    failure: FttsVoiceFailureFn,
    ctx: *mut c_void,
    cancellation: CancellationToken,
}

impl VoiceBatchCallbacks {
    fn progress(&self, index: usize, event: FttsProgressEvent) {
        VoiceProgressEmitter {
            callback: self.progress,
            ctx: self.ctx,
            voice_index: index,
            cancellation: self.cancellation.clone(),
        }
        .emit(event);
    }

    fn check_cancelled(&self) -> Result<(), ftts_cli::FttsError> {
        if self.cancellation.is_cancelled() {
            Err(ftts_cli::FttsError::Cancelled(
                "voice comparison cancelled".to_owned(),
            ))
        } else {
            Ok(())
        }
    }

    fn verdict(&self, verdict: i32) -> Result<(), ftts_cli::FttsError> {
        if verdict != 0 {
            self.cancellation.cancel();
        }
        self.check_cancelled()
    }
}

/// Settle every row independently. Failed or truncated rows never reach on_voice;
/// healthy peers remain usable, with their original indices and exact samples.
fn deliver_voice_cohort<E: std::fmt::Display>(
    first_index: usize,
    recordings: Vec<VoiceBatchRecording>,
    outcomes: Vec<Result<ftts_core::PcmSynthesisResult, E>>,
    elapsed: std::time::Duration,
    callbacks: &VoiceBatchCallbacks,
    last_profile: &mut CString,
) -> Result<Option<String>, ftts_cli::FttsError> {
    if recordings.len() != outcomes.len() {
        return Err(ftts_cli::FttsError::Generic(
            "voice comparison returned the wrong number of outcomes".to_owned(),
        ));
    }
    let cohort_size = recordings.len();
    let mut first_error = None;
    for (offset, (recording, outcome)) in recordings.into_iter().zip(outcomes).enumerate() {
        callbacks.check_cancelled()?;
        let index = first_index + offset;
        let mut finished = FttsProgressEvent::new(
            FTTS_PROGRESS_KIND_STAGE_FINISHED,
            FTTS_PROGRESS_STAGE_SYNTHESIS,
        );
        finished.elapsed_ms = elapsed.as_secs_f64() * 1_000.0;
        match recording.complete(outcome) {
            Ok((pcm, frames)) => {
                finished.current = frames;
                callbacks.progress(index, finished);
                callbacks.check_cancelled()?;
                // Shared work cannot honestly be attributed to individual voices.
                // Never copy the last singleton profile, which may be from another run.
                *last_profile = CString::new(
                    serde_json::json!({
                        "event": "voice_cohort_profile",
                        "scope": "shared_cohort",
                        "cohort_first_voice": first_index,
                        "cohort_voice_count": cohort_size,
                        "cohort_wall_ms": elapsed.as_secs_f64() * 1_000.0,
                        "frames": frames,
                        "sample_count": pcm.len(),
                    })
                    .to_string(),
                )
                .expect("JSON serialization cannot contain NUL");
                // SAFETY: the caller guarantees the live callback/context pair. PCM
                // and JSON stay immutable and alive until this synchronous call ends.
                #[allow(unsafe_code)]
                let verdict = unsafe {
                    (callbacks.voice)(
                        callbacks.ctx,
                        index,
                        pcm.as_ptr(),
                        pcm.len(),
                        last_profile.as_ptr(),
                    )
                };
                callbacks.verdict(verdict)?;
            }
            Err(message) => {
                finished.flags |= FTTS_PROGRESS_FLAG_INVALIDATES_OUTPUT;
                callbacks.progress(index, finished);
                callbacks.check_cancelled()?;
                let message = format!("voice {} failed: {message}", index + 1);
                first_error.get_or_insert_with(|| message.clone());
                let message =
                    CString::new(message.replace('\0', "\\0")).expect("embedded NULs replaced");
                // SAFETY: the callback/context follow the header contract; the
                // error string is borrowed only for this synchronous callback.
                #[allow(unsafe_code)]
                let verdict =
                    unsafe { (callbacks.failure)(callbacks.ctx, index, message.as_ptr()) };
                callbacks.verdict(verdict)?;
            }
        }
    }
    Ok(first_error)
}

type VoiceCohortPcm<'a> =
    dyn FnMut(usize, &[f32], usize) -> Result<(), ftts_core::GenerationError> + 'a;
type VoiceCohortOutcomes<E> =
    Result<Vec<Result<ftts_core::PcmSynthesisResult, E>>, ftts_cli::FttsError>;

/// Keep borrowed inputs intact while bounded cohorts own only their PCM.
/// Both native input forms share delivery, cancellation and per-row failure rules.
fn compare_voice_cohorts<T, E: std::fmt::Display>(
    voices: &[T],
    batch_size: usize,
    callbacks: &VoiceBatchCallbacks,
    last_profile: &mut CString,
    mut render: impl FnMut(&[T], &mut VoiceCohortPcm<'_>) -> VoiceCohortOutcomes<E>,
) -> Result<(), ftts_cli::FttsError> {
    let mut first_error = None;
    for (cohort_index, cohort) in voices.chunks(batch_size).enumerate() {
        callbacks.check_cancelled()?;
        let first_index = cohort_index * batch_size;
        let sample_limit = FTTS_VOICE_BATCH_PCM_BYTES / size_of::<f32>() / cohort.len();
        let mut recordings = (0..cohort.len())
            .map(|_| VoiceBatchRecording::default())
            .collect::<Vec<_>>();
        let started = std::time::Instant::now();
        for offset in 0..cohort.len() {
            callbacks.progress(
                first_index + offset,
                FttsProgressEvent::new(
                    FTTS_PROGRESS_KIND_STAGE_STARTED,
                    FTTS_PROGRESS_STAGE_SYNTHESIS,
                ),
            );
            callbacks.check_cancelled()?;
        }
        let outcomes = render(cohort, &mut |row, samples, frames| {
            if callbacks.cancellation.is_cancelled() {
                return Err(ftts_core::GenerationError::new(
                    "voice comparison cancelled",
                ));
            }
            let recording = recordings.get_mut(row).ok_or_else(|| {
                ftts_core::GenerationError::new("voice comparison returned an invalid row index")
            })?;
            recording.append(samples, frames, sample_limit)?;
            let mut event =
                FttsProgressEvent::new(FTTS_PROGRESS_KIND_UNIT, FTTS_PROGRESS_STAGE_CODEC);
            event.current = recording.frames;
            event.detail = samples.len() as u64;
            event.elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
            callbacks.progress(first_index + row, event);
            if callbacks.cancellation.is_cancelled() {
                return Err(ftts_core::GenerationError::new(
                    "voice comparison cancelled",
                ));
            }
            Ok(())
        });
        callbacks.check_cancelled()?;
        if let Some(error) = deliver_voice_cohort(
            first_index,
            recordings,
            outcomes?,
            started.elapsed(),
            callbacks,
            last_profile,
        )? {
            first_error.get_or_insert(error);
        }
    }
    callbacks.check_cancelled()?;
    first_error.map_or(Ok(()), |error| Err(ftts_cli::FttsError::Generic(error)))
}

/// Compare portable QUICK and QUALITY voices through shared native cohorts.
///
/// Each voice retains its own embedding, transcript and reference codec sequence.
/// Limits, callbacks, PCM ownership and cancellation match
/// [`ftts_synthesize_many_batched_with_progress`]. Repeated handles are permitted.
/// Null handles are rejected before any engine work; preparation or synthesis
/// failures for a valid handle settle that row without discarding healthy peers.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// The engine is live and exclusively borrowed. Text is NUL-terminated UTF-8.
/// `voices` addresses `voice_count` initialized pointers to live immutable voices.
/// The array and all handles remain alive and unchanged until this call returns;
/// callbacks must not close a borrowed voice, unwind, or re-enter this engine.
/// Callback contexts and the optional cancellation handle also remain live.
/// PCM, profile and failure-message pointers are borrowed only during callbacks.
pub unsafe extern "C" fn ftts_synthesize_voices_batched_with_progress(
    engine: *mut FttsEngine,
    text: *const c_char,
    voices: *const *const FttsVoice,
    voice_count: usize,
    seed: u64,
    batch_size: usize,
    on_progress: Option<FttsVoiceProgressFn>,
    on_voice: Option<FttsVoiceResultFn>,
    on_failure: Option<FttsVoiceFailureFn>,
    ctx: *mut c_void,
    handle: *const FttsCancellation,
) -> i32 {
    guarded(1, || {
        let (Some(on_voice), Some(on_failure)) = (on_voice, on_failure) else {
            set_error("batched comparison requires result and failure callbacks");
            return 1;
        };
        if !(1..=FTTS_MAX_VOICE_BATCH_SIZE).contains(&batch_size) {
            set_error(format!(
                "batch_size must be between 1 and {FTTS_MAX_VOICE_BATCH_SIZE}"
            ));
            return 1;
        }
        if !(1..=FTTS_MAX_COMPARISON_VOICES).contains(&voice_count) {
            set_error(format!(
                "comparison needs 1–{FTTS_MAX_COMPARISON_VOICES} voices"
            ));
            return 1;
        }
        if engine.is_null() || text.is_null() || voices.is_null() {
            set_error("null pointer to ftts_synthesize_voices_batched_with_progress");
            return 1;
        }
        // SAFETY: the caller keeps the optional handle alive until return.
        let cancellation = unsafe { handle.as_ref() }
            .map(|handle| handle.token.clone())
            .unwrap_or_default();
        if cancellation.is_cancelled() {
            return FTTS_SYNTH_CANCELLED;
        }
        // SAFETY: the array is non-null, bounded to 64 initialized pointers, and
        // borrowed immutably for the documented synchronous call.
        let voices = unsafe { std::slice::from_raw_parts(voices, voice_count) };
        if let Some(index) = voices.iter().position(|voice| voice.is_null()) {
            set_error(format!("voice {} has a null handle", index + 1));
            return 1;
        }
        // SAFETY: all handles were checked non-null and the caller keeps each
        // immutable allocation alive; repeated handles create only shared borrows.
        let voices = voices
            .iter()
            .map(|voice| unsafe { &(**voice).conditioning })
            .collect::<Vec<_>>();
        // SAFETY: non-null live inputs per the header contract; no voice handle
        // aliases the exclusively borrowed engine or its mutable profile storage.
        let (engine, text) = unsafe { (&mut *engine, CStr::from_ptr(text)) };
        let Ok(text) = text.to_str() else {
            set_error("text is not UTF-8");
            return 1;
        };
        let request = SynthesisRequest::new(text).with_language(engine.language);
        let callbacks = VoiceBatchCallbacks {
            progress: on_progress,
            voice: on_voice,
            failure: on_failure,
            ctx,
            cancellation,
        };
        let result = compare_voice_cohorts(
            &voices,
            batch_size,
            &callbacks,
            &mut engine.last_profile_json,
            |cohort, consume| {
                let rows = cohort
                    .iter()
                    .map(|voice| ftts_cli::synth::BatchSynthesisRequest {
                        request: &request,
                        voice,
                        seed,
                        cancellation: callbacks.cancellation.clone(),
                        packet_frames: 4,
                    })
                    .collect::<Vec<_>>();
                ftts_cli::synth::synthesize_batch_to(
                    &engine.loaded,
                    &engine.engine,
                    &rows,
                    ftts_core::batching::BatchSchedulerConfig {
                        max_admitted_streams: batch_size,
                        policy: ftts_core::batching::BatchingPolicy::Throughput {
                            max_batch_size: batch_size,
                            queue_delay: std::time::Duration::ZERO,
                        },
                        ..ftts_core::batching::BatchSchedulerConfig::default()
                    },
                    consume,
                )
            },
        );
        match result {
            _ if callbacks.cancellation.is_cancelled() => FTTS_SYNTH_CANCELLED,
            Ok(()) => 0,
            Err(ftts_cli::FttsError::Cancelled(_)) => FTTS_SYNTH_CANCELLED,
            Err(error) => {
                set_error(error.to_string());
                1
            }
        }
    })
}

/// Opt-in native comparison using bounded, shared generator and codec cohorts.
///
/// Batch size 1–6 is explicit; the serial comparison entrypoint remains unchanged.
/// Each row receives either on_voice or on_failure, in input order within its cohort.
/// A failed voice does not discard successful peers or prevent later cohorts. An
/// overall validation/admission failure may return before every row is settled.
/// Returns 0 if all voices completed, 1 on any failure, or FTTS_SYNTH_CANCELLED.
///
/// PCM is the original mono 24 kHz f32 codec output, with no extra DSP. A cohort
/// divides a 128 MiB retained sample-payload budget equally among its voices;
/// exceeding that row's share fails only that row. Allocator overhead is excluded.
/// Engine admission separately bounds its
/// modeled generation/codec state. Profile JSON identifies shared-cohort wall time
/// and does not claim per-voice stage attribution. This is not a speed guarantee.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// The engine is live and externally serialized; text is NUL-terminated UTF-8.
/// The speakers pointer addresses exactly speaker_len readable floats, containing
/// voice_count complete x-vectors. Callbacks must not unwind or re-enter this engine.
/// Their context and the optional cancellation handle stay live until return.
/// PCM, profile and failure-message pointers are borrowed only during callbacks.
pub unsafe extern "C" fn ftts_synthesize_many_batched_with_progress(
    engine: *mut FttsEngine,
    text: *const c_char,
    speakers: *const f32,
    speaker_len: usize,
    voice_count: usize,
    seed: u64,
    batch_size: usize,
    on_progress: Option<FttsVoiceProgressFn>,
    on_voice: Option<FttsVoiceResultFn>,
    on_failure: Option<FttsVoiceFailureFn>,
    ctx: *mut c_void,
    handle: *const FttsCancellation,
) -> i32 {
    guarded(1, || {
        let (Some(on_voice), Some(on_failure)) = (on_voice, on_failure) else {
            set_error("batched comparison requires result and failure callbacks");
            return 1;
        };
        if !(1..=FTTS_MAX_VOICE_BATCH_SIZE).contains(&batch_size) {
            set_error(format!(
                "batch_size must be between 1 and {FTTS_MAX_VOICE_BATCH_SIZE}"
            ));
            return 1;
        }
        if !(1..=FTTS_MAX_COMPARISON_VOICES).contains(&voice_count)
            || voice_count.checked_mul(SPEAKER_WIDTH) != Some(speaker_len)
        {
            set_error(format!(
                "comparison needs 1–{FTTS_MAX_COMPARISON_VOICES} voices and exactly voice_count * {SPEAKER_WIDTH} floats",
            ));
            return 1;
        }
        if engine.is_null() || text.is_null() || speakers.is_null() {
            set_error("null pointer to ftts_synthesize_many_batched_with_progress");
            return 1;
        }
        // SAFETY: the caller keeps the optional handle live through the call.
        let cancellation = unsafe { handle.as_ref() }
            .map(|handle| handle.token.clone())
            .unwrap_or_default();
        if cancellation.is_cancelled() {
            return FTTS_SYNTH_CANCELLED;
        }
        // SAFETY: non-null and dimensions checked above; the header requires live
        // engine, text and matrix allocations and exclusive access to this engine.
        let (engine, text, speakers) = unsafe {
            (
                &mut *engine,
                CStr::from_ptr(text),
                std::slice::from_raw_parts(speakers, speaker_len),
            )
        };
        let Ok(text) = text.to_str() else {
            set_error("text is not UTF-8");
            return 1;
        };
        let request = SynthesisRequest::new(text).with_language(engine.language);
        let prepared = prepare_xvector_synthesis_with_policy(
            &engine.loaded,
            &request,
            engine.engine.admission_policy(),
        );
        if cancellation.is_cancelled() {
            return FTTS_SYNTH_CANCELLED;
        }
        let plan = match prepared {
            Ok(plan) => plan,
            Err(error) => {
                set_error(error.to_string());
                return 1;
            }
        };
        let callbacks = VoiceBatchCallbacks {
            progress: on_progress,
            voice: on_voice,
            failure: on_failure,
            ctx,
            cancellation,
        };
        let rows = speakers
            .as_chunks::<SPEAKER_WIDTH>()
            .0
            .iter()
            .map(|row| row.as_slice())
            .collect::<Vec<_>>();
        let result = compare_voice_cohorts(
            &rows,
            batch_size,
            &callbacks,
            &mut engine.last_profile_json,
            |cohort, consume| {
                ftts_cli::synth::synthesize_prepared_xvectors_to(
                    &engine.loaded,
                    &engine.engine,
                    &plan,
                    cohort,
                    seed,
                    &callbacks.cancellation,
                    4,
                    consume,
                )
            },
        );
        match result {
            _ if callbacks.cancellation.is_cancelled() => FTTS_SYNTH_CANCELLED,
            Ok(()) => 0,
            Err(ftts_cli::FttsError::Cancelled(_)) => FTTS_SYNTH_CANCELLED,
            Err(error) => {
                set_error(error.to_string());
                1
            }
        }
    })
}

/// Opaque, thread-safe cancellation state for one engine load, synthesis, or enrollment.
pub struct FttsCancellation {
    token: CancellationToken,
}

/// Creates a fresh cancellation handle owned by the caller.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
pub extern "C" fn ftts_cancellation_new() -> *mut FttsCancellation {
    guarded(std::ptr::null_mut(), || {
        Box::into_raw(Box::new(FttsCancellation {
            token: CancellationToken::new(),
        }))
    })
}

/// Requests cooperative cancellation, including model loading before any synthesis.
///
/// # Safety
/// A non-null handle must be live until this call returns. Concurrent requests are safe.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_cancellation_request(handle: *const FttsCancellation) {
    // SAFETY: the caller keeps the allocation live; all access to its state is atomic.
    if let Some(handle) = unsafe { handle.as_ref() } {
        handle.token.cancel();
    }
}

/// Releases a handle after all engine and cancellation calls using it have returned.
///
/// # Safety
/// A non-null handle must have been returned by `ftts_cancellation_new` and be freed once.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_cancellation_free(handle: *mut FttsCancellation) {
    if !handle.is_null() {
        // SAFETY: the caller transfers sole ownership after concurrent uses have ended.
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// One decoded packet callback, C-shaped. See the header's contract comment.
pub type FttsPacketFn = unsafe extern "C" fn(
    ctx: *mut std::ffi::c_void,
    samples: *const f32,
    len: usize,
    frame_index: u64,
) -> i32;

/// The distinct status for a callback-requested cancellation (mirrors the CLI's
/// exit-code-6 semantics).
pub const FTTS_SYNTH_CANCELLED: i32 = 6;

/// Bridges the engine's packet sink onto the C callback: f32 end to end (the engine's
/// native output and AVAudioEngine's native input — an s16 ABI would force a pointless
/// f32->s16->f32 round trip on the phone; s16 is the CLI raw-stdout pipe contract, a
/// different reader). A nonzero callback return cancels via the token, so the engine
/// stops at its next frame checkpoint and the run reports Cancelled rather than error.
struct CallbackSink {
    on_packet: FttsPacketFn,
    ctx: *mut std::ffi::c_void,
    cancellation: CancellationToken,
    frames_delivered: u64,
}

// SAFETY: the sink crosses onto the engine's decode thread — exactly what the header
// contract promises the caller ("on_packet receives each packet ON THE ENGINE'S DECODE
// THREAD"): `on_packet` and `ctx` must therefore be safe to invoke from that thread,
// which is the caller's obligation, stated in the header. The struct's own fields
// carry no Rust-side aliasing: the pointers are only passed back to C.
// SAFETY: summary of the full note above — caller-owned thread contract, no Rust-side aliasing.
#[allow(unsafe_code)]
unsafe impl Send for CallbackSink {}

impl ftts_cli::synth::PcmPacketSink for CallbackSink {
    fn retain_pcm(&self) -> bool {
        false
    }

    fn deliver(&mut self, samples: &[f32], frames: usize) -> Result<(), ftts_cli::FttsError> {
        if self.cancellation.is_cancelled() {
            return Err(ftts_cli::FttsError::Cancelled(
                "streaming delivery cancelled".to_owned(),
            ));
        }
        // SAFETY: `on_packet` and `ctx` are the caller's pair per the header contract;
        // the samples pointer/len describe this packet's slice, valid for the call.
        #[allow(unsafe_code)]
        let verdict = unsafe {
            (self.on_packet)(
                self.ctx,
                samples.as_ptr(),
                samples.len(),
                self.frames_delivered,
            )
        };
        self.frames_delivered += frames as u64;
        if verdict != 0 {
            self.cancellation.cancel();
            // Stop this worker immediately so a bounded generator queue cannot produce
            // another callback after the caller has revoked delivery. The shared token
            // ensures the outer ABI reports the documented cancellation status.
            return Err(ftts_cli::FttsError::Cancelled(
                "packet callback requested cancellation".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Streaming synthesis: each decoded packet reaches `on_packet` the moment it exists.
/// 0 on success; [`FTTS_SYNTH_CANCELLED`] when the callback cancelled; other nonzero on
/// failure with [`ftts_last_error_message`] set.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// As [`ftts_synthesize`], plus: `on_packet` must be a valid function pointer following
/// the header's contract (prompt return, no unwinding, samples copied out), and `ctx`
/// must be whatever that callback expects. `None` is accepted at the raw ABI boundary
/// only so a null C function pointer can be rejected as an ordinary error.
pub unsafe extern "C" fn ftts_synthesize_streaming(
    engine: *mut FttsEngine,
    text: *const c_char,
    speaker: *const f32,
    speaker_len: usize,
    seed: u64,
    packet_frames: usize,
    on_packet: Option<FttsPacketFn>,
    ctx: *mut std::ffi::c_void,
) -> i32 {
    // SAFETY: the arguments follow this entrypoint's identical caller contract.
    unsafe {
        ftts_synthesize_streaming_with_cancellation(
            engine,
            text,
            speaker,
            speaker_len,
            seed,
            packet_frames,
            on_packet,
            ctx,
            std::ptr::null(),
        )
    }
}

/// Streams PCM with an optional caller-owned, thread-safe cancellation handle.
///
/// # Safety
/// As [`ftts_synthesize_streaming`]. A non-null cancellation handle must remain live
/// until synthesis and every concurrent cancellation request have returned.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_synthesize_streaming_with_cancellation(
    engine: *mut FttsEngine,
    text: *const c_char,
    speaker: *const f32,
    speaker_len: usize,
    seed: u64,
    packet_frames: usize,
    on_packet: Option<FttsPacketFn>,
    ctx: *mut std::ffi::c_void,
    handle: *const FttsCancellation,
) -> i32 {
    guarded(1, || {
        let Some(on_packet) = on_packet else {
            set_error("null packet callback to ftts_synthesize_streaming");
            return 1;
        };
        if engine.is_null() || text.is_null() || speaker.is_null() {
            set_error("null pointer to ftts_synthesize_streaming");
            return 1;
        }
        if speaker_len != SPEAKER_WIDTH {
            set_error(format!(
                "speaker vector must be {SPEAKER_WIDTH} floats, got {speaker_len}"
            ));
            return 1;
        }
        if packet_frames == 0 {
            set_error("packet_frames must be at least 1");
            return 1;
        }
        // SAFETY: as ftts_synthesize — unique engine borrow under the caller's
        // serialization; NUL-terminated text; speaker_len floats behind speaker.
        #[allow(unsafe_code)]
        let (engine, text, speaker) = unsafe {
            (
                &mut *engine,
                CStr::from_ptr(text),
                std::slice::from_raw_parts(speaker, speaker_len),
            )
        };
        let Ok(text) = text.to_str() else {
            set_error("text is not UTF-8");
            return 1;
        };
        if let Some((index, _)) = speaker
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            set_error(format!(
                "speaker vector contains a non-finite value at index {index}"
            ));
            return 1;
        }
        let voice = VoiceConditioning::XVector(speaker.to_vec());
        // SAFETY: the optional caller-owned handle remains live for this call.
        let cancellation = unsafe { handle.as_ref() }
            .map(|handle| handle.token.clone())
            .unwrap_or_default();
        synthesize_voice_streaming_inner(
            engine,
            text,
            &voice,
            seed,
            packet_frames,
            on_packet,
            ctx,
            cancellation,
        )
    })
}

/// Streams speech with full portable-voice conditioning and cooperative cancellation.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// The engine is live and externally serialized; text is NUL-terminated UTF-8.
/// The voice, optional cancellation handle, and callback/context remain live for
/// this synchronous call. Callback PCM is borrowed only until the callback returns.
pub unsafe extern "C" fn ftts_synthesize_voice_streaming(
    engine: *mut FttsEngine,
    text: *const c_char,
    voice: *const FttsVoice,
    seed: u64,
    packet_frames: usize,
    on_packet: Option<FttsPacketFn>,
    ctx: *mut c_void,
    handle: *const FttsCancellation,
) -> i32 {
    guarded(1, || {
        let Some(on_packet) = on_packet else {
            set_error("null packet callback to ftts_synthesize_voice_streaming");
            return 1;
        };
        if engine.is_null() || text.is_null() || voice.is_null() {
            set_error("null pointer to ftts_synthesize_voice_streaming");
            return 1;
        }
        if packet_frames == 0 {
            set_error("packet_frames must be at least 1");
            return 1;
        }
        // SAFETY: live inputs under the header's engine serialization/voice lifetime contract.
        let (engine, text, voice) = unsafe { (&mut *engine, CStr::from_ptr(text), &*voice) };
        let Ok(text) = text.to_str() else {
            set_error("text is not UTF-8");
            return 1;
        };
        // SAFETY: the optional caller-owned handle remains live for this call.
        let cancellation = unsafe { handle.as_ref() }
            .map(|handle| handle.token.clone())
            .unwrap_or_default();
        synthesize_voice_streaming_inner(
            engine,
            text,
            &voice.conditioning,
            seed,
            packet_frames,
            on_packet,
            ctx,
            cancellation,
        )
    })
}

// Keep packet delivery and cancellation identical for raw vectors and full voice packs.
#[allow(clippy::too_many_arguments)] // mirrors both public ABI entry points
fn synthesize_voice_streaming_inner(
    engine: &mut FttsEngine,
    text: &str,
    voice: &VoiceConditioning,
    seed: u64,
    packet_frames: usize,
    on_packet: FttsPacketFn,
    ctx: *mut c_void,
    cancellation: CancellationToken,
) -> i32 {
    let request = SynthesisRequest::new(text.to_owned()).with_language(engine.language);
    if cancellation.is_cancelled() {
        return FTTS_SYNTH_CANCELLED;
    }
    let observer = |_event: ftts_core::SynthesisEvent| {};
    let mut sink = CallbackSink {
        on_packet,
        ctx,
        cancellation: cancellation.clone(),
        frames_delivered: 0,
    };
    let result = synthesize(
        &engine.loaded,
        &engine.engine,
        &request,
        voice,
        seed,
        &cancellation,
        &observer,
        packet_frames,
        None,
        Some(&mut sink),
    );
    match result.and_then(SynthesizedAudio::into_complete) {
        // A callback request owns the outcome even if it arrived on the final
        // packet and the generator had no later checkpoint at which to turn its
        // otherwise-successful return into a cancellation error.
        _ if cancellation.is_cancelled() => FTTS_SYNTH_CANCELLED,
        Err(ftts_cli::FttsError::Cancelled(_)) => FTTS_SYNTH_CANCELLED,
        Ok(_) => {
            engine.last_profile_json = synthesis_profile_json();
            0
        }
        Err(error) => {
            set_error(error.to_string());
            1
        }
    }
}

/// JSON attribution for the most recent successful synthesis on this engine.
///
/// The pointer remains valid until the next successful synthesis or engine close. A null engine
/// returns an empty JSON object so diagnostics never need to manufacture a sentinel allocation.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// `engine` must be null or a live pointer from [`ftts_engine_open`]. The caller serializes access.
pub unsafe extern "C" fn ftts_last_synthesis_profile_json(
    engine: *const FttsEngine,
) -> *const c_char {
    if engine.is_null() {
        return c"{}".as_ptr();
    }
    // SAFETY: the header requires a live engine and serialized access; this immutable borrow lasts
    // only long enough to obtain the CString's stable pointer.
    #[allow(unsafe_code)]
    unsafe {
        (&*engine).last_profile_json.as_ptr()
    }
}

/// Releases a PCM buffer from [`ftts_synthesize`]. `len` must be the returned length.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// `(pcm, len)` must be exactly one pair returned by [`ftts_synthesize`].
pub unsafe extern "C" fn ftts_pcm_free(pcm: *mut f32, len: usize) {
    if pcm.is_null() {
        return;
    }
    // SAFETY: the header requires (pcm, len) to be exactly one pair returned by
    // ftts_synthesize, which produced it from Box<[f32]> of that length.
    #[allow(unsafe_code)]
    drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(pcm, len)) });
}

/// 1 when the neural denoiser artifact is present in the engine's model directory,
/// 0 when it is not. This is the same check the enrollment pipeline makes, asked of
/// the engine itself so the host UI can report the truth instead of guessing.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// `engine` from [`ftts_engine_open`] with serialized access.
pub unsafe extern "C" fn ftts_denoise_available(engine: *const FttsEngine) -> i32 {
    guarded(0, || {
        if engine.is_null() {
            return 0;
        }
        // SAFETY: engine from ftts_engine_open with serialized access; shared read only.
        #[allow(unsafe_code)]
        let engine = unsafe { &*engine };
        i32::from(
            engine
                .loaded
                .bundle()
                .root
                .join(DENOISE_ARTIFACT_RELPATH)
                .is_file(),
        )
    })
}

fn validate_denoise_length(samples: usize) -> Result<(), &'static str> {
    if samples == 0 {
        return Err("denoising requires nonempty mono 24 kHz PCM");
    }
    if samples
        .checked_mul(size_of::<f32>())
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err("denoising PCM byte length exceeds addressable memory");
    }
    Ok(())
}

/// Denoises finite, nonempty mono 24 kHz f32 PCM through the neural denoiser.
/// Synthesized output is supported, including signals shorter or longer than an
/// enrollment reference. The length must fit a Rust slice. Writes an owned buffer of
/// the same length to `out_pcm` (release with [`ftts_pcm_free`]). Returns 0 on success;
/// nonzero when the denoiser is absent or fails (the caller keeps its original audio).
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// `engine` from [`ftts_engine_open`] with serialized access; `pcm` valid for `len`
/// floats; `out_pcm` non-null.
pub unsafe extern "C" fn ftts_denoise(
    engine: *const FttsEngine,
    pcm: *const f32,
    len: usize,
    out_pcm: *mut *mut f32,
) -> i32 {
    guarded(1, || {
        if out_pcm.is_null() {
            set_error("null pointer to ftts_denoise");
            return 1;
        }
        // SAFETY: the output slot was checked non-null immediately above.
        #[allow(unsafe_code)]
        unsafe {
            *out_pcm = std::ptr::null_mut();
        }
        if engine.is_null() || pcm.is_null() {
            set_error("null pointer to ftts_denoise");
            return 1;
        }
        if let Err(error) = validate_denoise_length(len) {
            set_error(error);
            return 1;
        }
        // SAFETY: the non-null buffer is readable for the validated, addressable
        // length by the caller contract. No engine is borrowed before PCM validation.
        #[allow(unsafe_code)]
        let pcm = unsafe { std::slice::from_raw_parts(pcm, len) };
        if let Some(index) = pcm.iter().position(|sample| !sample.is_finite()) {
            set_error(format!(
                "denoising PCM contains a non-finite sample at index {index}"
            ));
            return 1;
        }
        // SAFETY: the caller provides a live, externally serialized engine.
        #[allow(unsafe_code)]
        let engine = unsafe { &*engine };
        match denoise_pcm_24k(engine.loaded.bundle(), pcm) {
            Ok(Some(cleaned)) => {
                let mut cleaned = cleaned.into_boxed_slice();
                let pointer = cleaned.as_mut_ptr();
                let cleaned_len = cleaned.len();
                if cleaned_len != len {
                    set_error("denoiser changed the sample count");
                    return 1;
                }
                std::mem::forget(cleaned);
                // SAFETY: out_pcm is non-null per the check above; written once.
                #[allow(unsafe_code)]
                unsafe {
                    *out_pcm = pointer;
                }
                0
            }
            Ok(None) => {
                set_error("the neural denoiser is not in the model directory");
                1
            }
            Err(error) => {
                set_error(error.to_string());
                1
            }
        }
    })
}

/// Selects the CLI's highest-ranked reference excerpt before enrollment. The
/// selector prefers six seconds and can recover a clean three-second interval
/// from a clipped short take. Clean short takes retain the full sample range.
///
/// # Safety
/// `pcm` must be readable for `len` mono 24 kHz f32 samples; the two output slots
/// must be writable, distinct, and disjoint from the input.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_select_reference_segment(
    pcm: *const f32,
    len: usize,
    out_start: *mut usize,
    out_end: *mut usize,
) -> i32 {
    guarded(1, || {
        if pcm.is_null() || out_start.is_null() || out_end.is_null() {
            set_error("null pointer to ftts_select_reference_segment");
            return 1;
        }
        if len == 0 || len > isize::MAX as usize / size_of::<f32>() {
            set_error("invalid reference recording length");
            return 1;
        }
        // SAFETY: pcm is non-null, the byte length fits isize, and the caller
        // guarantees that the complete input remains readable for this call.
        let samples = unsafe { std::slice::from_raw_parts(pcm, len) };
        let candidates = ftts_cli::rank_reference_segments(samples);
        let (start, end) = candidates.first().map_or((0, len), |segment| {
            // Both coordinates were derived from indices into this exact slice.
            (segment.start_sample as usize, segment.end_sample as usize)
        });
        // SAFETY: the checked output slots are writable and disjoint by contract.
        unsafe {
            *out_start = start;
            *out_end = end;
        }
        0
    })
}

/// Enrolls a voice from 385..=1,440,000 finite mono 24 kHz f32 samples, writing the
/// x-vector into `out`. The sixty-second bound and finiteness are checked before
/// copying audio, denoising or loading encoder weights. 0 on success.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
/// # Safety
/// `engine` from [`ftts_engine_open`] with serialized access; `pcm` valid for `len`
/// floats; `out` must have room for [`SPEAKER_WIDTH`] floats.
pub unsafe extern "C" fn ftts_enroll(
    engine: *mut FttsEngine,
    pcm: *const f32,
    len: usize,
    out: *mut f32,
) -> i32 {
    // SAFETY: forwards the existing buffer/engine contract with cancellation disabled.
    unsafe { ftts_enroll_with_cancellation(engine, pcm, len, out, std::ptr::null()) }
}

/// QUICK enrollment with an optional, caller-owned cancellation handle.
/// Returns [`FTTS_SYNTH_CANCELLED`] when cancelled, leaving `out` unchanged.
/// Cancellation is checked before reading PCM, between encoder stages and before
/// publishing the vector. A running kernel or cleanup operation finishes first.
///
/// # Safety
/// As [`ftts_enroll`]. A non-null `handle` remains live until this call and every
/// concurrent cancellation request have returned. Engine access stays serialized.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_enroll_with_cancellation(
    engine: *mut FttsEngine,
    pcm: *const f32,
    len: usize,
    out: *mut f32,
    handle: *const FttsCancellation,
) -> i32 {
    guarded(1, || {
        if engine.is_null() || pcm.is_null() || out.is_null() {
            set_error("null pointer to ftts_enroll");
            return 1;
        }
        if let Err(error) = ftts_model_qwen::speaker::validate_reference_length(len) {
            set_error(error.to_string());
            return 1;
        }
        // SAFETY: the optional handle is borrowed for this complete synchronous call.
        let cancellation = unsafe { handle.as_ref() }
            .map(|handle| handle.token.clone())
            .unwrap_or_default();
        if cancellation.is_cancelled() {
            set_error("voice enrollment cancelled");
            return FTTS_SYNTH_CANCELLED;
        }
        // SAFETY: the caller supplies a readable buffer for this validated length;
        // its byte count fits isize. The engine and output remain untouched.
        #[allow(unsafe_code)]
        let pcm = unsafe { std::slice::from_raw_parts(pcm, len) };
        if let Err(error) = ftts_model_qwen::speaker::validate_reference_pcm(pcm) {
            set_error(error.to_string());
            return 1;
        }
        // SAFETY: engine comes from ftts_engine_open and the caller serializes access.
        #[allow(unsafe_code)]
        let engine = unsafe { &mut *engine };
        // Exactly the CLI's enrollment pipeline, cleanup included. Denoising engages
        // automatically when the FastEnhancer weights are in the model directory - the
        // same default `ftts enroll` applies - and inside the pipeline the neural route
        // is preferred with spectral subtraction as its fallback.
        let mut denoise_report = None;
        let cleanup = engine.reference_cleanup(&mut denoise_report);
        // SAFETY: the caller supplies writable output storage disjoint from the
        // reference and engine. The helper publishes only a complete accepted vector.
        unsafe {
            publish_quick_enrollment(out, &cancellation, || {
                engine.loaded.speaker_from_reference_pcm_with_checkpoint(
                    pcm.to_vec(),
                    cleanup,
                    &|| cancellation.checkpoint(),
                )
            })
        }
    })
}

/// Keep encoding and output publication separate: late cancellation outranks
/// success and backend failure, and no partial vector reaches the C caller.
///
/// # Safety
/// `out` is writable for `SPEAKER_WIDTH` floats and disjoint from the encoder's inputs.
#[allow(unsafe_code)] // one checked vector copy; shared by the ABI and publication regressions
// SAFETY: the caller supplies a complete writable output buffer; the only raw
// access copies a validated, separately owned vector after the final checkpoint.
unsafe fn publish_quick_enrollment(
    out: *mut f32,
    cancellation: &CancellationToken,
    encode: impl FnOnce() -> Result<Vec<f32>, ftts_cli::FttsError>,
) -> i32 {
    if cancellation.is_cancelled() {
        set_error("voice enrollment cancelled");
        return FTTS_SYNTH_CANCELLED;
    }
    let result = encode();
    if cancellation.is_cancelled() {
        set_error("voice enrollment cancelled");
        return FTTS_SYNTH_CANCELLED;
    }
    let vector = match result {
        Ok(vector) => vector,
        Err(ftts_cli::FttsError::Cancelled(message)) => {
            set_error(message);
            return FTTS_SYNTH_CANCELLED;
        }
        Err(error) => {
            set_error(error.to_string());
            return 1;
        }
    };
    if vector.len() != SPEAKER_WIDTH {
        set_error("speaker encoder produced an unexpected vector width");
        return 1;
    }
    if cancellation.is_cancelled() {
        set_error("voice enrollment cancelled");
        return FTTS_SYNTH_CANCELLED;
    }
    // SAFETY: out is aligned and writable for SPEAKER_WIDTH floats; vector is a
    // separate complete allocation. This initializes caller storage without reading it.
    unsafe { std::ptr::copy_nonoverlapping(vector.as_ptr(), out, SPEAKER_WIDTH) };
    0
}

/// Enroll a reusable QUICK voice and its original private `.ftvoice` together.
///
/// `consent_attested` records the host's interactive confirmation (0 or 1). The
/// recipe identifies the supplied finite mono 24 kHz PCM by its little-endian f32
/// SHA-256 before cleanup; it contains no recording, transcript or codec codes.
/// On success the caller owns both the voice and the independently allocated bytes.
/// Cancellation is cooperative and prevents publication of either result.
///
/// # Safety
/// `engine` is live and externally serialized; `pcm` is readable for `len` floats.
/// A non-null cancellation handle remains live through return. All three output
/// slots are writable and disjoint from each other and the inputs. Valid slots are
/// cleared on every failure. Close the successful voice with [`ftts_voice_close`]
/// and free the successful bytes with [`ftts_voice_bytes_free`].
#[allow(unsafe_code)] // audited C entry point: bounded input and all-or-nothing ownership transfer
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_enroll_quick_voice(
    engine: *mut FttsEngine,
    pcm: *const f32,
    len: usize,
    consent_attested: i32,
    handle: *const FttsCancellation,
    out_voice: *mut *mut FttsVoice,
    out_bytes: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    guarded(1, || {
        // SAFETY: the optional cancellation handle is live for the entire call.
        let cancellation = unsafe { handle.as_ref() }
            .map(|handle| handle.token.clone())
            .unwrap_or_default();
        // SAFETY: the caller supplies writable, disjoint output slots. All input
        // reads stay inside the builder, after its pre-cancellation checkpoint.
        unsafe {
            publish_quick_voice(out_voice, out_bytes, out_len, &cancellation, || {
                if engine.is_null() || pcm.is_null() {
                    return Err(ftts_cli::FttsError::Input(
                        "null input to ftts_enroll_quick_voice".to_owned(),
                    ));
                }
                if !matches!(consent_attested, 0 | 1) {
                    return Err(ftts_cli::FttsError::Input(
                        "consent_attested must be 0 or 1".to_owned(),
                    ));
                }
                ftts_model_qwen::speaker::validate_reference_length(len)
                    .map_err(|error| ftts_cli::FttsError::Input(error.to_string()))?;
                // SAFETY: the checked length fits isize and the caller keeps
                // this non-null input readable until the synchronous call ends.
                let pcm = std::slice::from_raw_parts(pcm, len);
                ftts_model_qwen::speaker::validate_reference_pcm(pcm)
                    .map_err(|error| ftts_cli::FttsError::Input(error.to_string()))?;
                let source_hash = quick_reference_digest(pcm, &cancellation)?;
                // SAFETY: only validated inputs reach the caller-owned engine;
                // its handle is externally serialized for this complete call.
                let engine = &mut *engine;
                let mut denoise_report = None;
                let cleanup = engine.reference_cleanup(&mut denoise_report);
                let vector = engine.loaded.speaker_from_reference_pcm_with_checkpoint(
                    pcm.to_vec(),
                    cleanup,
                    &|| cancellation.checkpoint(),
                )?;
                quick_voice_artifact(&vector, &source_hash, len as u64, consent_attested == 1)
            })
        }
    })
}

fn quick_reference_digest(
    pcm: &[f32],
    cancellation: &CancellationToken,
) -> Result<String, ftts_cli::FttsError> {
    let mut digest = ftts_artifacts::sha256::Sha256::new();
    let mut bytes = [0_u8; 4 * 1_024];
    for samples in pcm.chunks(1_024) {
        if cancellation.is_cancelled() {
            return Err(ftts_cli::FttsError::Cancelled(
                "voice enrollment cancelled".to_owned(),
            ));
        }
        for (sample, target) in samples.iter().zip(bytes.as_chunks_mut::<4>().0) {
            target.copy_from_slice(&sample.to_le_bytes());
        }
        digest.update(&bytes[..samples.len() * 4]);
    }
    Ok(ftts_artifacts::sha256::to_hex(&digest.finish()))
}

fn quick_voice_artifact(
    vector: &[f32],
    source_hash: &str,
    source_frames: u64,
    consent_attested: bool,
) -> Result<(FttsVoice, Vec<u8>), ftts_cli::FttsError> {
    use ftts_artifacts::voice::{
        ConsentAttestation, ConsentMethod, VoicePack, serialize_voice_pack,
    };

    let pack = VoicePack::from_quick_enrollment(
        vector,
        source_hash,
        source_frames,
        ConsentAttestation {
            attested: consent_attested,
            method: ConsentMethod::Interactive,
        },
        concat!("ftts ", env!("CARGO_PKG_VERSION"), " native QUICK"),
    )
    .map_err(|error| ftts_cli::FttsError::ArtifactFormat(error.to_string()))?;
    let bytes = serialize_voice_pack(&pack)
        .map_err(|error| ftts_cli::FttsError::ArtifactFormat(error.to_string()))?;
    let voice = FttsVoice::from_bytes(&bytes).map_err(ftts_cli::FttsError::Input)?;
    Ok((voice, bytes))
}

/// Clear every result slot before work, then publish the voice and its recipe at
/// the same cancellation boundary. A late error never outranks a requested Stop.
///
/// # Safety
/// Every non-null output slot is writable and all slots are disjoint. The builder
/// returns independently owned, validated conditioning and its serialized recipe.
// SAFETY: the caller supplies writable, disjoint slots; only complete, independently
// owned allocations are published after validation and the final cancellation check.
#[allow(unsafe_code)] // checked, final ownership transfer only
unsafe fn publish_quick_voice(
    out_voice: *mut *mut FttsVoice,
    out_bytes: *mut *mut u8,
    out_len: *mut usize,
    cancellation: &CancellationToken,
    build: impl FnOnce() -> Result<(FttsVoice, Vec<u8>), ftts_cli::FttsError>,
) -> i32 {
    // SAFETY: the contract permits initializing every provided slot without
    // reading its previous value; no result has been published yet.
    unsafe {
        if !out_voice.is_null() {
            out_voice.write(std::ptr::null_mut());
        }
        if !out_bytes.is_null() {
            out_bytes.write(std::ptr::null_mut());
        }
        if !out_len.is_null() {
            out_len.write(0);
        }
    }
    if out_voice.is_null() || out_bytes.is_null() || out_len.is_null() {
        set_error("null QUICK voice output slot");
        return 1;
    }
    if cancellation.is_cancelled() {
        set_error("voice enrollment cancelled");
        return FTTS_SYNTH_CANCELLED;
    }
    let result = build();
    if cancellation.is_cancelled() {
        set_error("voice enrollment cancelled");
        return FTTS_SYNTH_CANCELLED;
    }
    let (voice, bytes) = match result {
        Ok(result) => result,
        Err(ftts_cli::FttsError::Cancelled(message)) => {
            set_error(message);
            return FTTS_SYNTH_CANCELLED;
        }
        Err(error) => {
            set_error(error.to_string());
            return 1;
        }
    };
    if bytes.is_empty() || bytes.len() > FTTS_MAX_VOICE_FILE_BYTES {
        set_error("invalid QUICK voice artifact length");
        return 1;
    }
    let voice = Box::new(voice);
    let bytes = bytes.into_boxed_slice();
    if cancellation.is_cancelled() {
        set_error("voice enrollment cancelled");
        return FTTS_SYNTH_CANCELLED;
    }
    // SAFETY: both allocations are complete and independently owned. No fallible
    // operation follows the final checkpoint before the disjoint outputs are set.
    unsafe {
        out_len.write(bytes.len());
        out_bytes.write(Box::into_raw(bytes).cast::<u8>());
        out_voice.write(Box::into_raw(voice));
    }
    0
}

/// Privacy profiles accepted by [`ftts_voice_export_profile`].
pub const FTTS_VOICE_PROFILE_PRIVATE: i32 = 1;
pub const FTTS_VOICE_PROFILE_MINIMAL: i32 = 2;

/// Publish one owned artifact buffer. On every error each supplied output slot is cleared.
///
/// # Safety
/// Each non-null output slot must be aligned, writable and disjoint from the inputs
/// and other slot. Output slots need not be initialized.
// SAFETY: callers provide writable disjoint slots; raw writes initialize them
// before publication without borrowing or reading their previous contents.
#[allow(unsafe_code)]
unsafe fn export_voice_bytes(
    out_bytes: *mut *mut u8,
    out_len: *mut usize,
    build: impl FnOnce() -> Result<Vec<u8>, String>,
) -> i32 {
    guarded(1, || {
        if !out_bytes.is_null() {
            // SAFETY: this aligned slot is writable by contract, even if uninitialized.
            unsafe { out_bytes.write(std::ptr::null_mut()) };
        }
        if !out_len.is_null() {
            // SAFETY: this aligned slot is writable by contract, even if uninitialized.
            unsafe { out_len.write(0) };
        }
        if out_bytes.is_null() || out_len.is_null() {
            set_error("null voice export output slot");
            return 1;
        }
        match build() {
            Ok(bytes) if bytes.len() <= FTTS_MAX_VOICE_FILE_BYTES => {
                let bytes = bytes.into_boxed_slice();
                // SAFETY: both checked slots are writable and disjoint. Transfer
                // this boxed slice exactly once with its matching allocation length.
                unsafe {
                    out_len.write(bytes.len());
                    out_bytes.write(Box::into_raw(bytes).cast::<u8>());
                }
                0
            }
            Ok(_) => {
                set_error("exported voice exceeds the 64 MiB voice file limit");
                1
            }
            Err(error) => {
                set_error(error);
                1
            }
        }
    })
}

/// Convert a complete, verified .ftvoice into a private or minimal pack without a model.
/// This preserves its original consent and provenance, including retained mean members.
///
/// # Safety
/// The input must be readable for `len` bytes. Output slots must be writable and
/// disjoint from each other and the input. Free successful output with [`ftts_voice_bytes_free`].
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_voice_export_profile(
    input: *const u8,
    len: usize,
    profile: i32,
    out_bytes: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    use ftts_artifacts::voice::{VoiceProfile, parse_voice_pack, serialize_voice_pack};

    let convert = || {
        let profile = match profile {
            FTTS_VOICE_PROFILE_PRIVATE => VoiceProfile::Private,
            FTTS_VOICE_PROFILE_MINIMAL => VoiceProfile::Minimal,
            _ => return Err("unknown voice export profile".to_owned()),
        };
        if input.is_null() || !(1..=FTTS_MAX_VOICE_FILE_BYTES).contains(&len) {
            return Err("voice export requires a .ftvoice file of up to 64 MiB".to_owned());
        }
        // SAFETY: non-null and bounded; the caller guarantees len readable bytes.
        let bytes = unsafe { std::slice::from_raw_parts(input, len) };
        let pack = parse_voice_pack(bytes)
            .and_then(|pack| pack.into_profile(profile))
            .map_err(|error| error.to_string())?;
        serialize_voice_pack(&pack).map_err(|error| error.to_string())
    };
    // SAFETY: the caller supplied writable disjoint output slots.
    unsafe { export_voice_bytes(out_bytes, out_len, convert) }
}

/// Serialize a fresh enrollment as a private voice pack. Re-importing an artifact
/// cannot replace its original provenance or consent record through this function.
///
/// # Safety
/// `voice` must be live and both output slots writable and disjoint. Successful
/// bytes are owned by the caller and freed with [`ftts_voice_bytes_free`].
#[allow(unsafe_code)] // audited C entry point
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_voice_export_enrolled_private(
    voice: *const FttsVoice,
    consent_attested: i32,
    out_bytes: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    use ftts_artifacts::voice::{
        ConsentAttestation, ConsentMethod, Provenance, VoicePack, VoiceProfile,
        serialize_voice_pack,
    };

    let serialize = || {
        if voice.is_null() {
            return Err("null voice to ftts_voice_export_enrolled_private".to_owned());
        }
        if !matches!(consent_attested, 0 | 1) {
            return Err("consent_attested must be 0 or 1".to_owned());
        }
        // SAFETY: voice is live, immutable and borrowed only for this call.
        let voice = unsafe { &*voice };
        let (
            Some(source_samples),
            VoiceConditioning::Icl {
                transcript,
                codec_codes,
                embedding,
            },
        ) = (voice.enrolled_samples, &voice.conditioning)
        else {
            return Err(
                "private export requires a freshly enrolled ICL voice; retain the original file for imported voices"
                    .to_owned(),
            );
        };
        // No source container or reference-language label was supplied to the
        // native PCM API. Preserve that distinction in the provenance record.
        let pack = VoicePack {
            profile: VoiceProfile::Private,
            consent: ConsentAttestation {
                attested: consent_attested == 1,
                method: ConsentMethod::Flag,
            },
            language: None,
            transcript: Some(transcript.clone()),
            speech_regions: Vec::new(),
            diagnostics: None,
            preprocessing: None,
            provenance: Provenance {
                engine: concat!("ftts ", env!("CARGO_PKG_VERSION")).to_owned(),
                source_audio_sha256: None,
                source_frames: Some(source_samples),
            },
            embedding: embedding.clone(),
            codec_codes: Some(codec_codes.iter().map(|&code| u32::from(code)).collect()),
            reference_audio: None,
            mean_members: Vec::new(),
            section_digests: Default::default(),
        };
        serialize_voice_pack(&pack).map_err(|error| error.to_string())
    };
    // SAFETY: the caller supplied writable disjoint output slots.
    unsafe { export_voice_bytes(out_bytes, out_len, serialize) }
}

/// Free an owned artifact returned by a voice export function.
///
/// # Safety
/// `(bytes, len)` must be the exact returned pair, freed once. NULL is a no-op.
#[allow(unsafe_code)] // audited C entry point
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_voice_bytes_free(bytes: *mut u8, len: usize) {
    if !bytes.is_null() {
        // SAFETY: the caller returns the boxed slice with its exact original length.
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(bytes, len)) });
    }
}

/// Enroll an immutable transcript-backed ICL voice from one selected mono 24 kHz clip.
/// The transcript is length-delimited UTF-8. Matching the words to the recording
/// and obtaining consent are the host's responsibility.
///
/// # Safety
/// The engine must be live and externally serialized. The PCM and transcript
/// buffers must be readable for their declared lengths. A non-null cancellation
/// handle stays live until return. `out_voice` is a writable, disjoint pointer slot.
#[allow(unsafe_code)] // audited C entry point: all slices have bounded lengths
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_enroll_icl_voice(
    engine: *mut FttsEngine,
    pcm: *const f32,
    len: usize,
    transcript: *const u8,
    transcript_len: usize,
    handle: *const FttsCancellation,
    out_voice: *mut *mut FttsVoice,
) -> i32 {
    guarded(1, || {
        if out_voice.is_null() {
            set_error("null voice output slot");
            return 1;
        }
        // SAFETY: the header requires a writable output slot, independent of inputs.
        unsafe { *out_voice = std::ptr::null_mut() };
        if engine.is_null() || pcm.is_null() || transcript.is_null() {
            set_error("null input to ftts_enroll_icl_voice");
            return 1;
        }
        let limits = ftts_model_qwen::enrollment::limits(true);
        if len == 0 || len > limits.max_samples {
            set_error("ICL reference must contain at most 30 seconds of mono 24 kHz audio");
            return 1;
        }
        if !(1..=ftts_core::transcript::MAX_TRANSCRIPT_BYTES).contains(&transcript_len) {
            set_error("ICL transcript must contain 1 to 65536 UTF-8 bytes");
            return 1;
        }
        // SAFETY: if supplied, the host owns this handle for the whole call.
        let cancellation = unsafe { handle.as_ref() }
            .map(|handle| handle.token.clone())
            .unwrap_or_default();
        if cancellation.is_cancelled() {
            set_error("voice enrollment cancelled");
            return FTTS_SYNTH_CANCELLED;
        }
        // SAFETY: bounded, non-null buffers are readable for the checked lengths.
        let (pcm, transcript) = unsafe {
            (
                std::slice::from_raw_parts(pcm, len),
                std::slice::from_raw_parts(transcript, transcript_len),
            )
        };
        let Ok(transcript) = std::str::from_utf8(transcript) else {
            set_error("ICL transcript is not UTF-8");
            return 1;
        };
        // SAFETY: the caller keeps a live, serialized engine for this call.
        let engine = unsafe { &*engine };
        let mut denoise_report = None;
        let cleanup = engine.reference_cleanup(&mut denoise_report);
        match engine.loaded.icl_voice_from_reference_pcm(
            pcm.to_vec(),
            transcript,
            cleanup,
            &cancellation,
        ) {
            Ok(conditioning) if !cancellation.is_cancelled() => {
                // SAFETY: this transfers one owned voice into the checked output slot.
                let voice = FttsVoice {
                    conditioning,
                    enrolled_samples: Some(len as u64),
                };
                unsafe { *out_voice = Box::into_raw(Box::new(voice)) };
                0
            }
            Ok(_) | Err(ftts_cli::FttsError::Cancelled(_)) => {
                set_error("voice enrollment cancelled");
                FTTS_SYNTH_CANCELLED
            }
            Err(error) => {
                set_error(error.to_string());
                1
            }
        }
    })
}

// ------------------------------------------------------------------------ share video

/// The branded share-video frame renderer, host-encoded (AVAssetWriter on iOS).
pub struct FttsVideoRenderer {
    inner: ftts_video::WindowedFrameRenderer,
    samples: Option<Vec<f32>>,
}

/// Frame width in pixels. Matches the CLI's `ftts make-video` output exactly.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
pub extern "C" fn ftts_video_width() -> u32 {
    ftts_video::WIDTH as u32
}

#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
pub extern "C" fn ftts_video_height() -> u32 {
    ftts_video::HEIGHT as u32
}

#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
pub extern "C" fn ftts_video_fps() -> u32 {
    ftts_video::FPS
}

/// Opens a renderer over finished speech PCM. Null on failure (see the error message).
///
/// # Safety
/// `pcm` must be valid for `len` floats; `voice_label` NUL-terminated UTF-8.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_video_open(
    pcm: *const f32,
    len: usize,
    sample_rate: u32,
    voice_label: *const c_char,
) -> *mut FttsVideoRenderer {
    guarded(std::ptr::null_mut(), || {
        if pcm.is_null() || voice_label.is_null() {
            set_error("null pointer to ftts_video_open");
            return std::ptr::null_mut();
        }
        if len > isize::MAX as usize / size_of::<f32>() {
            set_error("video PCM length exceeds the addressable range");
            return std::ptr::null_mut();
        }
        // SAFETY: caller supplies a readable label and len valid floats.
        let (label, samples) = unsafe {
            (
                CStr::from_ptr(voice_label),
                std::slice::from_raw_parts(pcm, len),
            )
        };
        open_video(len, sample_rate, label, Some(samples))
    })
}

fn open_video(
    len: usize,
    rate: u32,
    label: &CStr,
    samples: Option<&[f32]>,
) -> *mut FttsVideoRenderer {
    let Ok(label) = label.to_str() else {
        set_error("voice label is not UTF-8");
        return std::ptr::null_mut();
    };
    match ftts_video::WindowedFrameRenderer::new(len, rate, label) {
        Ok(inner) => Box::into_raw(Box::new(FttsVideoRenderer {
            inner,
            samples: samples.map(<[f32]>::to_vec),
        })),
        Err(error) => {
            set_error(error);
            std::ptr::null_mut()
        }
    }
}

/// Open a renderer that borrows one frame's PCM only while that frame renders.
///
/// # Safety
/// `voice_label` must be NUL-terminated UTF-8.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_video_open_windowed(
    sample_count: usize,
    sample_rate: u32,
    voice_label: *const c_char,
) -> *mut FttsVideoRenderer {
    guarded(std::ptr::null_mut(), || {
        if voice_label.is_null() {
            set_error("null video voice label");
            return std::ptr::null_mut();
        }
        // SAFETY: caller supplies a NUL-terminated label, borrowed only here.
        open_video(
            sample_count,
            sample_rate,
            unsafe { CStr::from_ptr(voice_label) },
            None,
        )
    })
}

/// Query the absolute mono sample offset and length including interpolation lookahead.
///
/// # Safety
/// `renderer` must be live; `offset` and `count` must point to distinct writable
/// usize values. Close must be serialized against all queries and renders.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_video_frame_window(
    renderer: *const FttsVideoRenderer,
    frame: usize,
    offset: *mut usize,
    count: *mut usize,
) -> i32 {
    guarded(1, || {
        if renderer.is_null() || offset.is_null() || count.is_null() || offset == count {
            set_error("invalid pointers for video frame window");
            return 1;
        }
        // SAFETY: live immutable renderer and caller-owned outputs, per the contract.
        match unsafe { &*renderer }.inner.frame_window(frame) {
            Ok(range) => {
                unsafe {
                    offset.write(range.start);
                    count.write(range.len());
                }
                0
            }
            Err(error) => {
                set_error(error);
                1
            }
        }
    })
}

/// Total frames the clip renders to.
///
/// # Safety
/// `renderer` must come from either video constructor and not yet be closed.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_video_frame_count(renderer: *const FttsVideoRenderer) -> usize {
    if renderer.is_null() {
        return 0;
    }
    // SAFETY: valid per the contract above; shared read only.
    #[allow(unsafe_code)]
    unsafe { &*renderer }.inner.total_frames()
}

/// Renders one frame as RGB24 into `out`, which must hold width*height*3 bytes.
///
/// Concurrent calls over one renderer are sound: rendering reads immutable state
/// (`FrameRenderer` is `Sync` by construction, asserted in `ftts-video`), and the iOS
/// exporter leans on this to render chunks of frames in parallel.
///
/// # Safety
/// `renderer` from [`ftts_video_open`]; `out` valid for `ftts_video_width() *
/// ftts_video_height() * 3` bytes; open/close serialized against in-flight renders.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_video_render_frame(
    renderer: *const FttsVideoRenderer,
    frame: usize,
    out: *mut u8,
) -> i32 {
    guarded(1, || {
        if renderer.is_null() || out.is_null() {
            set_error("null pointer to ftts_video_render_frame");
            return 1;
        }
        // SAFETY: the caller keeps this immutable renderer live for the call.
        let renderer = unsafe { &*renderer };
        video_status(owned_video_window(renderer, frame).and_then(|samples| {
            let rgb = render_video_rgb(renderer, frame, samples)?;
            // SAFETY: out has room for exactly this frame and is disjoint from
            // our owned source. Raw copying permits uninitialized caller storage.
            unsafe { std::ptr::copy_nonoverlapping(rgb.as_ptr(), out, rgb.len()) };
            Ok(())
        }))
    })
}

/// Renders one frame as BGRA32 with the given row stride (bytes), the layout
/// CoreVideo pixel buffers use. Same concurrency contract as
/// [`ftts_video_render_frame`].
///
/// # Safety
/// `renderer` from [`ftts_video_open`]; `out` valid for `stride * ftts_video_height()`
/// bytes with `stride >= ftts_video_width() * 4`; open/close serialized against
/// in-flight renders.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_video_render_frame_bgra(
    renderer: *const FttsVideoRenderer,
    frame: usize,
    out: *mut u8,
    stride: usize,
) -> i32 {
    guarded(1, || {
        if renderer.is_null() || out.is_null() {
            set_error("null pointer to ftts_video_render_frame_bgra");
            return 1;
        }
        if bgra_len(stride).is_none() {
            return 1;
        }
        // SAFETY: the caller keeps this immutable renderer live for the call.
        let renderer = unsafe { &*renderer };
        video_status(owned_video_window(renderer, frame).and_then(|samples| {
            let rgb = render_video_rgb(renderer, frame, samples)?;
            // SAFETY: validated stride and caller-owned storage cover every row.
            // Only pixels are written; uninitialized padding is never borrowed.
            unsafe { write_bgra_pixels(&rgb, out, stride) };
            Ok(())
        }))
    })
}

fn owned_video_window(renderer: &FttsVideoRenderer, frame: usize) -> Result<&[f32], String> {
    let range = renderer.inner.frame_window(frame)?;
    renderer
        .samples
        .as_ref()
        .map(|samples| &samples[range])
        .ok_or_else(|| "video frame requires a caller-supplied PCM window".into())
}

fn render_video_rgb(
    renderer: &FttsVideoRenderer,
    frame: usize,
    samples: &[f32],
) -> Result<Vec<u8>, String> {
    let mut rgb = vec![0; ftts_video::WIDTH * ftts_video::HEIGHT * 3];
    renderer.inner.render_window(frame, samples, &mut rgb)?;
    Ok(rgb)
}

/// Publish one RGB24 frame as BGRA32 without reading caller storage or row padding.
///
/// # Safety
/// `out` must be exclusively writable for `stride * HEIGHT` bytes and disjoint
/// from `rgb`. The stride must have passed `bgra_len`; output may be uninitialized.
// SAFETY: callers validate geometry and exclusive output storage. Every raw write
// is one pixel within that allocation; no reference to caller memory is constructed.
#[allow(unsafe_code)]
unsafe fn write_bgra_pixels(rgb: &[u8], out: *mut u8, stride: usize) {
    assert_eq!(rgb.len(), ftts_video::WIDTH * ftts_video::HEIGHT * 3);
    for (row, source) in rgb
        .as_chunks::<{ ftts_video::WIDTH * 3 }>()
        .0
        .iter()
        .enumerate()
    {
        for (column, pixel) in source.as_chunks::<3>().0.iter().enumerate() {
            let offset = row * stride + column * 4;
            // SAFETY: the checked stride bounds this four-byte pixel within the
            // caller allocation. [u8; 4] has byte alignment and write reads no old data.
            unsafe {
                out.add(offset)
                    .cast::<[u8; 4]>()
                    .write([pixel[2], pixel[1], pixel[0], 255]);
            }
        }
    }
}

fn video_status(result: Result<(), String>) -> i32 {
    match result {
        Ok(()) => 0,
        Err(error) => {
            set_error(error);
            1
        }
    }
}

fn bgra_len(stride: usize) -> Option<usize> {
    if stride < ftts_video::WIDTH * 4 {
        set_error("stride narrower than a BGRA row");
        return None;
    }
    let len = stride
        .checked_mul(ftts_video::HEIGHT)
        .filter(|&len| len <= isize::MAX as usize);
    if len.is_none() {
        set_error("BGRA buffer size overflow");
    }
    len
}

/// Render from exactly the range returned by [`ftts_video_frame_window`].
///
/// # Safety
/// `renderer` must be live. `pcm` must be readable for `len` floats (null is
/// permitted for an empty window). `out` must be exclusively writable for
/// `stride * height` bytes, disjoint from the input, throughout this call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_video_render_window_bgra(
    renderer: *const FttsVideoRenderer,
    frame: usize,
    pcm: *const f32,
    len: usize,
    out: *mut u8,
    stride: usize,
) -> i32 {
    guarded(1, || {
        if renderer.is_null() || (len != 0 && pcm.is_null()) || out.is_null() {
            set_error("invalid pointers for windowed video rendering");
            return 1;
        }
        if bgra_len(stride).is_none() {
            return 1;
        }
        // SAFETY: live immutable renderer per the contract.
        let renderer = unsafe { &*renderer };
        let required = match renderer.inner.frame_window(frame) {
            Ok(range) => range.len(),
            Err(error) => {
                set_error(error);
                return 1;
            }
        };
        if len != required || len > isize::MAX as usize / size_of::<f32>() {
            set_error("incorrect PCM window length for video frame");
            return 1;
        }
        // SAFETY: validated lengths; caller owns disjoint, correctly sized buffers.
        let samples = if len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(pcm, len) }
        };
        video_status(render_video_rgb(renderer, frame, samples).map(|rgb| {
            // SAFETY: validated stride and caller-owned disjoint output cover
            // every pixel. Raw writes preserve row padding without borrowing it.
            unsafe { write_bgra_pixels(&rgb, out, stride) };
        }))
    })
}

/// Releases a renderer. Null is a no-op.
///
/// # Safety
/// `renderer` must be null or from either video constructor, passed exactly once.
#[allow(unsafe_code)] // audited export, part of the C ABI surface
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_video_close(renderer: *mut FttsVideoRenderer) {
    if renderer.is_null() {
        return;
    }
    // SAFETY: exactly-once ownership transfer per the contract above.
    #[allow(unsafe_code)]
    drop(unsafe { Box::from_raw(renderer) });
}

#[cfg(test)]
#[allow(unsafe_code)] // tests exercise the C ABI exactly as a caller would
mod tests {
    use super::*;

    mod engine_loading {
        use super::*;

        struct BundleFixture(std::path::PathBuf);

        impl BundleFixture {
            fn new() -> Self {
                static NEXT: AtomicU64 = AtomicU64::new(0);
                let directory = std::env::temp_dir().join(format!(
                    "ftts-ffi-open-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::Relaxed)
                ));
                std::fs::create_dir_all(directory.join("speech_tokenizer")).unwrap();
                for file in [
                    "model.safetensors",
                    "speech_tokenizer/model.safetensors",
                    "vocab.json",
                    "merges.txt",
                    "tokenizer_config.json",
                ] {
                    // Bundle discovery needs these files, but cancellation must
                    // refuse before attempting to interpret the invalid weights.
                    std::fs::write(directory.join(file), b"not a model").unwrap();
                }
                Self(directory)
            }

            fn path(&self) -> CString {
                CString::new(self.0.to_str().unwrap()).unwrap()
            }
        }

        impl Drop for BundleFixture {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        struct Receipt {
            events: Vec<(u32, u32)>,
            cancel_at: (u32, u32),
            handle: *const FttsCancellation,
            owner: std::thread::ThreadId,
            wrong_thread: bool,
        }

        unsafe extern "C" fn progress(ctx: *mut c_void, event: *const FttsProgressEvent) -> i32 {
            // SAFETY: each test retains its unique receipt and the ABI lends the
            // event for this synchronous callback on the engine-open caller.
            let (receipt, event) = unsafe { (&mut *ctx.cast::<Receipt>(), &*event) };
            receipt.wrong_thread |= std::thread::current().id() != receipt.owner;
            receipt.events.push((event.kind, event.stage));
            if (event.kind, event.stage) != receipt.cancel_at {
                return 0;
            }
            if receipt.handle.is_null() {
                return 1;
            }
            // SAFETY: the test keeps this handle live until open and every
            // cancellation request return. Only its atomic state crosses threads.
            let handle = unsafe { &*receipt.handle };
            std::thread::scope(|scope| {
                scope
                    .spawn(move || {
                        // SAFETY: the enclosing scope keeps the handle live.
                        unsafe { ftts_cancellation_request(handle) };
                    })
                    .join()
                    .unwrap();
            });
            // The callback itself consents to continuing. Only the out-of-band
            // token must prevent model hydration and engine publication.
            0
        }

        #[test]
        fn pre_cancelled_open_never_reads_the_path_or_emits_progress() {
            let handle = ftts_cancellation_new();
            assert!(!handle.is_null());
            let mut events = Vec::<FttsProgressEvent>::new();
            // SAFETY: the live token is cancelled first, so the documented fast
            // path refuses without dereferencing the intentionally invalid path.
            let opened = unsafe {
                ftts_cancellation_request(handle);
                let opened = ftts_engine_open_with_cancellation(
                    std::ptr::dangling(),
                    Some(record_and_cancel_progress),
                    std::ptr::from_mut(&mut events).cast(),
                    handle,
                );
                ftts_cancellation_free(handle);
                opened
            };
            assert!(opened.is_null());
            assert!(events.is_empty());
            assert_eq!(last_error(), "engine open cancelled");
        }

        #[test]
        fn legacy_progress_open_cancels_before_each_load_stage_without_publishing_an_engine() {
            let fixture = BundleFixture::new();
            let path = fixture.path();
            let stages = [
                (
                    FTTS_PROGRESS_KIND_STAGE_STARTED,
                    FTTS_PROGRESS_STAGE_MODEL_BUNDLE,
                ),
                (
                    FTTS_PROGRESS_KIND_STAGE_FINISHED,
                    FTTS_PROGRESS_STAGE_MODEL_BUNDLE,
                ),
                (
                    FTTS_PROGRESS_KIND_STAGE_STARTED,
                    FTTS_PROGRESS_STAGE_MODEL_WEIGHTS,
                ),
            ];
            for (index, cancel_at) in stages.iter().copied().enumerate() {
                let mut receipt = Receipt {
                    events: Vec::new(),
                    cancel_at,
                    handle: std::ptr::null(),
                    owner: std::thread::current().id(),
                    wrong_thread: false,
                };
                // SAFETY: path and callback context remain live for the call.
                let opened = unsafe {
                    ftts_engine_open_with_progress(
                        path.as_ptr(),
                        Some(progress),
                        std::ptr::from_mut(&mut receipt).cast(),
                    )
                };
                assert!(opened.is_null());
                assert_eq!(last_error(), "engine open cancelled");
                assert_eq!(receipt.events, stages[..=index]);
                assert!(!receipt.wrong_thread);
            }
        }

        #[test]
        fn another_thread_can_cancel_open_independently_of_callback_verdict() {
            let fixture = BundleFixture::new();
            let path = fixture.path();
            let handle = ftts_cancellation_new();
            assert!(!handle.is_null());
            let mut receipt = Receipt {
                events: Vec::new(),
                cancel_at: (
                    FTTS_PROGRESS_KIND_STAGE_STARTED,
                    FTTS_PROGRESS_STAGE_MODEL_WEIGHTS,
                ),
                handle,
                owner: std::thread::current().id(),
                wrong_thread: false,
            };
            // SAFETY: the handle, path, and receipt outlive the synchronous open;
            // the callback joins its signalling thread before returning.
            let opened = unsafe {
                let opened = ftts_engine_open_with_cancellation(
                    path.as_ptr(),
                    Some(progress),
                    std::ptr::from_mut(&mut receipt).cast(),
                    handle,
                );
                ftts_cancellation_free(handle);
                opened
            };
            assert!(opened.is_null());
            assert_eq!(last_error(), "engine open cancelled");
            assert_eq!(receipt.events.len(), 3);
            assert_eq!(receipt.events.last(), Some(&receipt.cancel_at));
            assert!(!receipt.wrong_thread);

            // A later operation owns a fresh token. It reaches the malformed
            // fixture's ordinary load error instead of inheriting the old stop.
            let next = ftts_cancellation_new();
            assert!(!next.is_null());
            // SAFETY: all inputs are live; no callback context is borrowed.
            let opened = unsafe {
                let opened = ftts_engine_open_with_cancellation(
                    path.as_ptr(),
                    None,
                    std::ptr::null_mut(),
                    next,
                );
                ftts_cancellation_free(next);
                opened
            };
            assert!(opened.is_null());
            assert!(!last_error().contains("cancelled"));
        }
    }

    mod batched_comparison {
        use super::*;
        use ftts_core::{EngineError, PcmSynthesisResult, SynthesisResult, admission::StopReason};
        use std::sync::Mutex;

        #[derive(Default)]
        struct Receipt {
            outputs: Mutex<Vec<(usize, Vec<f32>, String)>>,
            failures: Mutex<Vec<(usize, String)>>,
            cancel_on_output: bool,
            cancel_on_progress: Option<(u32, u32)>,
        }

        unsafe extern "C" fn progress(
            ctx: *mut c_void,
            _index: usize,
            event: *const FttsProgressEvent,
        ) -> i32 {
            // SAFETY: the test keeps its receipt and the callback event live.
            let (receipt, event) = unsafe { (&*ctx.cast::<Receipt>(), &*event) };
            i32::from(receipt.cancel_on_progress == Some((event.kind, event.stage)))
        }

        unsafe extern "C" fn output(
            ctx: *mut c_void,
            index: usize,
            samples: *const f32,
            len: usize,
            profile: *const c_char,
        ) -> i32 {
            // SAFETY: each test retains its receipt and the production helper lends
            // valid PCM/profile storage for this synchronous callback.
            let (receipt, samples, profile) = unsafe {
                (
                    &*ctx.cast::<Receipt>(),
                    std::slice::from_raw_parts(samples, len),
                    CStr::from_ptr(profile),
                )
            };
            receipt.outputs.lock().unwrap().push((
                index,
                samples.to_vec(),
                profile.to_string_lossy().into_owned(),
            ));
            i32::from(receipt.cancel_on_output)
        }

        unsafe extern "C" fn failure(
            ctx: *mut c_void,
            index: usize,
            message: *const c_char,
        ) -> i32 {
            // SAFETY: the test receipt and borrowed error string outlive the call.
            let (receipt, message) = unsafe { (&*ctx.cast::<Receipt>(), CStr::from_ptr(message)) };
            receipt
                .failures
                .lock()
                .unwrap()
                .push((index, message.to_string_lossy().into_owned()));
            0
        }

        fn callbacks(receipt: &Receipt, cancellation: CancellationToken) -> VoiceBatchCallbacks {
            VoiceBatchCallbacks {
                progress: None,
                voice: output,
                failure,
                ctx: std::ptr::from_ref(receipt).cast_mut().cast(),
                cancellation,
            }
        }

        fn recording(value: f32) -> VoiceBatchRecording {
            let mut recording = VoiceBatchRecording::default();
            recording.append(&vec![value; 1920], 1, 1920).unwrap();
            recording
        }

        fn outcome(reason: StopReason) -> Result<PcmSynthesisResult, EngineError> {
            Ok(PcmSynthesisResult {
                synthesis: SynthesisResult {
                    stop_reason: reason,
                    frame_limit: 8,
                    utterance_start: ftts_core::UtteranceStart::Fresh,
                    normalization: ftts_core::NormalizationTraceSummary {
                        mode: ftts_core::NormalizationMode::Verbatim,
                        unicode_version: String::new(),
                        rules: Vec::new(),
                        change_count: 0,
                    },
                    generated_frames: 1,
                    code_frames: Vec::new(),
                    prepared_token_count: 4,
                },
                packet_count: 1,
                sample_count: 1920,
            })
        }

        #[test]
        fn failed_and_truncated_voices_preserve_healthy_pcm_and_original_indices() {
            let receipt = Receipt::default();
            let callbacks = callbacks(&receipt, CancellationToken::new());
            let mut profile = CString::new("stale singleton profile").unwrap();
            let first_failure = deliver_voice_cohort(
                11,
                vec![
                    recording(0.1),
                    recording(0.2),
                    recording(0.3),
                    recording(0.4),
                ],
                vec![
                    outcome(StopReason::EndOfSpeech),
                    Err(EngineError::Generation(ftts_core::GenerationError::new(
                        "bad voice",
                    ))),
                    outcome(StopReason::FrameCapReached),
                    outcome(StopReason::EndOfSpeech),
                ],
                std::time::Duration::from_millis(42),
                &callbacks,
                &mut profile,
            )
            .unwrap()
            .unwrap();
            assert!(first_failure.contains("voice 13 failed:"));
            let outputs = receipt.outputs.lock().unwrap();
            assert_eq!(
                outputs.iter().map(|row| row.0).collect::<Vec<_>>(),
                [11, 14]
            );
            assert_eq!(outputs[0].1, vec![0.1; 1920]);
            assert_eq!(outputs[1].1, vec![0.4; 1920]);
            for (_, _, profile) in outputs.iter() {
                let profile: serde_json::Value = serde_json::from_str(profile).unwrap();
                assert_eq!(profile["scope"], "shared_cohort");
                assert_eq!(profile["cohort_voice_count"], 4);
                assert_eq!(profile["cohort_first_voice"], 11);
                assert_eq!(profile["cohort_wall_ms"], 42.0);
                assert!(profile.get("prefill_ms").is_none());
            }
            let failures = receipt.failures.lock().unwrap();
            assert_eq!(
                failures.iter().map(|row| row.0).collect::<Vec<_>>(),
                [12, 13]
            );
            assert!(failures[1].1.contains("frame_cap_reached"));
        }

        #[test]
        fn callback_cancellation_keeps_delivered_voice_and_stops_later_callbacks() {
            let receipt = Receipt {
                cancel_on_output: true,
                ..Receipt::default()
            };
            let token = CancellationToken::new();
            let callbacks = callbacks(&receipt, token.clone());
            let mut profile = CString::new("{}").unwrap();
            let result = deliver_voice_cohort(
                0,
                vec![recording(0.1), recording(0.2)],
                vec![
                    outcome(StopReason::EndOfSpeech),
                    outcome(StopReason::EndOfSpeech),
                ],
                std::time::Duration::ZERO,
                &callbacks,
                &mut profile,
            );
            assert!(matches!(result, Err(ftts_cli::FttsError::Cancelled(_))));
            assert!(token.is_cancelled());
            assert_eq!(receipt.outputs.lock().unwrap().len(), 1);
            assert!(receipt.failures.lock().unwrap().is_empty());
        }

        #[test]
        fn pre_cancelled_delivery_publishes_nothing() {
            let receipt = Receipt::default();
            let token = CancellationToken::new();
            token.cancel();
            let callbacks = callbacks(&receipt, token);
            let mut profile = CString::new("{}").unwrap();
            assert!(
                deliver_voice_cohort(
                    0,
                    vec![recording(0.1)],
                    vec![outcome(StopReason::EndOfSpeech)],
                    std::time::Duration::ZERO,
                    &callbacks,
                    &mut profile,
                )
                .is_err()
            );
            assert!(receipt.outputs.lock().unwrap().is_empty());
            assert!(receipt.failures.lock().unwrap().is_empty());
            assert_eq!(profile.to_bytes(), b"{}");
        }

        #[test]
        fn output_limit_and_bad_packets_fail_before_retained_state_grows() {
            let mut recording = recording(0.25);
            let before = recording.samples.clone();
            assert!(recording.append(&vec![0.5; 1920], 1, 3839).is_err());
            assert!(recording.append(&[0.5], 1, 3840).is_err());
            assert!(recording.append(&vec![f32::NAN; 1920], 1, 3840).is_err());
            assert_eq!(recording.samples, before);
            assert_eq!(recording.frames, 1);
            recording.append(&vec![0.5; 1920], 1, 3840).unwrap();
            assert_eq!(recording.samples.len(), 3840);
            assert_eq!(recording.frames, 2);
            assert!(
                recording
                    .complete(outcome(StopReason::EndOfSpeech))
                    .is_err()
            );
            assert!(
                VoiceBatchRecording::default()
                    .complete(outcome(StopReason::EndOfSpeech))
                    .is_err()
            );
        }

        #[test]
        fn portable_cohorts_preserve_icl_repeated_handles_and_errors_across_groups() {
            let open = |quality| {
                let bytes =
                    ftts_artifacts::voice::serialize_voice_pack(&portable_voice_fixture(quality))
                        .unwrap();
                FttsVoice::from_bytes(&bytes).unwrap()
            };
            let quick = open(false);
            let quality = open(true);
            let voices = [
                &quick.conditioning,
                &quality.conditioning,
                &quick.conditioning,
                &quality.conditioning,
                &quick.conditioning,
            ];
            let receipt = Receipt::default();
            let callbacks = callbacks(&receipt, CancellationToken::new());
            let mut profile = CString::new("{}").unwrap();
            let mut groups = 0;
            let result =
                compare_voice_cohorts(&voices, 3, &callbacks, &mut profile, |cohort, consume| {
                    let first = groups * 3;
                    groups += 1;
                    assert_eq!(cohort.len(), if first == 0 { 3 } else { 2 });
                    let mut outcomes = Vec::new();
                    for (offset, voice) in cohort.iter().enumerate() {
                        let index = first + offset;
                        assert!(std::ptr::eq(*voice, voices[index]));
                        if index == 1 || index == 3 {
                            let VoiceConditioning::Icl {
                                transcript,
                                codec_codes,
                                embedding,
                            } = voice
                            else {
                                panic!("QUALITY conditioning was reduced to its embedding");
                            };
                            assert_eq!(transcript, "  A reference — exactly as spoken.\n");
                            assert_eq!(codec_codes.len(), 32);
                            assert_eq!(codec_codes[1], 67);
                            assert_eq!(embedding.len(), SPEAKER_WIDTH);
                        } else {
                            assert!(voice.is_xvector());
                        }
                        consume(offset, &vec![index as f32 / 10.0; 1920], 1).unwrap();
                        outcomes.push(if index == 1 {
                            Err(ftts_cli::FttsError::Input("reference refused".into()))
                        } else {
                            outcome(if index == 3 {
                                StopReason::FrameCapReached
                            } else {
                                StopReason::EndOfSpeech
                            })
                            .map_err(|error| ftts_cli::FttsError::Generic(error.to_string()))
                        });
                    }
                    Ok(outcomes)
                });
            assert!(result.unwrap_err().to_string().contains("voice 2 failed"));
            assert_eq!(groups, 2, "a failed voice cannot prevent the next cohort");
            let outputs = receipt.outputs.lock().unwrap();
            assert_eq!(
                outputs.iter().map(|row| row.0).collect::<Vec<_>>(),
                [0, 2, 4]
            );
            for (index, pcm, _) in outputs.iter() {
                assert_eq!(pcm, &vec![*index as f32 / 10.0; 1920]);
            }
            let failures = receipt.failures.lock().unwrap();
            assert_eq!(failures.iter().map(|row| row.0).collect::<Vec<_>>(), [1, 3]);
            assert!(failures[0].1.contains("reference refused"));
            assert!(failures[1].1.contains("frame_cap_reached"));
            let profile: serde_json::Value = serde_json::from_slice(profile.to_bytes()).unwrap();
            assert_eq!(profile["cohort_first_voice"], 3);
            assert_eq!(profile["cohort_voice_count"], 2);
            assert!(matches!(
                quality.conditioning,
                VoiceConditioning::Icl { .. }
            ));
        }

        #[test]
        fn portable_cohort_cancellation_stops_preparation_packets_and_later_groups() {
            let voice = VoiceConditioning::XVector(vec![0.25; SPEAKER_WIDTH]);
            let voices = [&voice, &voice, &voice];
            for stage in [
                Some((
                    FTTS_PROGRESS_KIND_STAGE_STARTED,
                    FTTS_PROGRESS_STAGE_SYNTHESIS,
                )),
                Some((FTTS_PROGRESS_KIND_UNIT, FTTS_PROGRESS_STAGE_CODEC)),
                None,
            ] {
                let receipt = Receipt {
                    cancel_on_progress: stage,
                    cancel_on_output: stage.is_none(),
                    ..Receipt::default()
                };
                let token = CancellationToken::new();
                let mut callbacks = callbacks(&receipt, token.clone());
                callbacks.progress = Some(progress);
                let mut profile = CString::new("{}").unwrap();
                let mut calls = 0;
                let result = compare_voice_cohorts(
                    &voices,
                    2,
                    &callbacks,
                    &mut profile,
                    |cohort, consume| {
                        calls += 1;
                        let mut outcomes = Vec::new();
                        for offset in 0..cohort.len() {
                            consume(offset, &vec![0.25; 1920], 1)
                                .map_err(|error| ftts_cli::FttsError::Generic(error.to_string()))?;
                            outcomes.push(
                                outcome(StopReason::EndOfSpeech).map_err(|error| {
                                    ftts_cli::FttsError::Generic(error.to_string())
                                }),
                            );
                        }
                        Ok(outcomes)
                    },
                );
                assert!(matches!(result, Err(ftts_cli::FttsError::Cancelled(_))));
                assert!(token.is_cancelled());
                assert_eq!(
                    calls,
                    usize::from(
                        stage.map(|value| value.0) != Some(FTTS_PROGRESS_KIND_STAGE_STARTED)
                    )
                );
                assert_eq!(
                    receipt.outputs.lock().unwrap().len(),
                    usize::from(stage.is_none())
                );
                assert!(receipt.failures.lock().unwrap().is_empty());
            }
        }

        #[test]
        fn portable_cohort_global_refusal_does_not_publish_results_or_start_later_groups() {
            let voice = VoiceConditioning::XVector(vec![0.25; SPEAKER_WIDTH]);
            let receipt = Receipt::default();
            let callbacks = callbacks(&receipt, CancellationToken::new());
            let mut profile = CString::new("previous successful profile").unwrap();
            let mut calls = 0;
            let result = compare_voice_cohorts(
                &[&voice, &voice, &voice],
                2,
                &callbacks,
                &mut profile,
                |_, _| -> VoiceCohortOutcomes<ftts_cli::FttsError> {
                    calls += 1;
                    Err(ftts_cli::FttsError::BudgetTimeout(
                        "cohort exceeds memory budget".into(),
                    ))
                },
            );
            assert!(matches!(result, Err(ftts_cli::FttsError::BudgetTimeout(_))));
            assert_eq!(calls, 1);
            assert!(receipt.outputs.lock().unwrap().is_empty());
            assert!(receipt.failures.lock().unwrap().is_empty());
            assert_eq!(profile.to_bytes(), b"previous successful profile");
        }

        #[test]
        fn portable_batch_validates_counts_null_slots_and_cancellation_before_engine_access() {
            for (voices, batch) in [
                (0, 1),
                (FTTS_MAX_COMPARISON_VOICES + 1, 1),
                (1, 0),
                (1, FTTS_MAX_VOICE_BATCH_SIZE + 1),
            ] {
                // SAFETY: invalid scalar bounds must return before dereferencing
                // any input or invoking callbacks; the dangling pointers prove it.
                assert_eq!(
                    unsafe {
                        ftts_synthesize_voices_batched_with_progress(
                            std::ptr::dangling_mut(),
                            std::ptr::dangling(),
                            std::ptr::dangling(),
                            voices,
                            0,
                            batch,
                            None,
                            Some(output),
                            Some(failure),
                            std::ptr::null_mut(),
                            std::ptr::null(),
                        )
                    },
                    1
                );
            }
            for (on_voice, on_failure) in [
                (None, Some(failure as FttsVoiceFailureFn)),
                (Some(output as FttsVoiceResultFn), None),
            ] {
                // SAFETY: missing mandatory callbacks reject before inputs are read.
                assert_eq!(
                    unsafe {
                        ftts_synthesize_voices_batched_with_progress(
                            std::ptr::dangling_mut(),
                            std::ptr::dangling(),
                            std::ptr::dangling(),
                            1,
                            0,
                            1,
                            None,
                            on_voice,
                            on_failure,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                        )
                    },
                    1
                );
            }
            let voices = [std::ptr::dangling::<FttsVoice>(), std::ptr::null()];
            // SAFETY: the initialized array is live; its null second slot rejects
            // the complete call before even the first handle or engine is borrowed.
            assert_eq!(
                unsafe {
                    ftts_synthesize_voices_batched_with_progress(
                        std::ptr::dangling_mut(),
                        std::ptr::dangling(),
                        voices.as_ptr(),
                        voices.len(),
                        0,
                        2,
                        None,
                        Some(output),
                        Some(failure),
                        std::ptr::null_mut(),
                        std::ptr::null(),
                    )
                },
                1
            );
            assert!(last_error().contains("voice 2 has a null handle"));
            let token = FttsCancellation {
                token: CancellationToken::new(),
            };
            token.token.cancel();
            // SAFETY: the cancelled token is real and live; cancellation must
            // precede reading the pointer array, text, handles or engine.
            assert_eq!(
                unsafe {
                    ftts_synthesize_voices_batched_with_progress(
                        std::ptr::dangling_mut(),
                        std::ptr::dangling(),
                        std::ptr::dangling(),
                        1,
                        0,
                        1,
                        None,
                        Some(output),
                        Some(failure),
                        std::ptr::null_mut(),
                        &token,
                    )
                },
                FTTS_SYNTH_CANCELLED
            );
        }

        #[cfg(feature = "ultra-tests")]
        #[test]
        fn portable_native_cohorts_match_singletons_for_mixed_and_repeated_voices() {
            let dir = std::env::var_os("FTTS_MODEL_DIR")
                .map(std::path::PathBuf::from)
                .or_else(|| {
                    #[allow(deprecated)]
                    std::env::home_dir().map(|home| home.join(".cache/franken_tts/model"))
                });
            let Some(dir) = dir.filter(|dir| dir.join("vocab.json").is_file()) else {
                eprintln!(
                    "receipt: {{\"test\":\"ffi_portable_voice_cohorts\",\"outcome\":\"skipped\",\"reason\":\"model directory unavailable\"}}"
                );
                return;
            };
            let configured = std::env::var_os("FTTS_BATCH_ICL_VOICE");
            let path = configured
                .as_ref()
                .map_or_else(|| dir.join("default.ftvoice"), std::path::PathBuf::from);
            if configured.is_none() && !path.is_file() {
                eprintln!(
                    "receipt: {{\"test\":\"ffi_portable_voice_cohorts\",\"outcome\":\"skipped\",\"reason\":\"set FTTS_BATCH_ICL_VOICE to a QUALITY voice\"}}"
                );
                return;
            }
            let quality = FttsVoice::open(&path).unwrap();
            if quality.conditioning.is_xvector() {
                assert!(configured.is_none(), "FTTS_BATCH_ICL_VOICE must be QUALITY");
                eprintln!(
                    "receipt: {{\"test\":\"ffi_portable_voice_cohorts\",\"outcome\":\"skipped\",\"reason\":\"default.ftvoice has no ICL reference\"}}"
                );
                return;
            }
            let directory = CString::new(dir.to_str().unwrap()).unwrap();
            // SAFETY: the model path is live; this test serializes every engine call.
            let engine = unsafe { ftts_engine_open(directory.as_ptr()) };
            assert!(!engine.is_null(), "{}", last_error());
            let mut speaker = vec![0.0_f32; SPEAKER_WIDTH];
            // SAFETY: the preset name and exact-width output remain live.
            assert_eq!(
                unsafe { ftts_preset_vector(c"matt".as_ptr(), speaker.as_mut_ptr()) },
                0
            );
            let quick = FttsVoice::from_bytes(
                &speaker
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            // An imported, structurally valid pack can exceed the model's ICL
            // reference bound. That row must fail without dropping its peers.
            let mut rejected = portable_voice_fixture(true);
            let reference_frames = ftts_model_qwen::streaming::MAX_REFERENCE_FRAMES + 1;
            rejected.codec_codes = Some(vec![0; reference_frames * 16]);
            rejected.provenance.source_frames = Some(reference_frames as u64 * 1920);
            rejected.speech_regions = vec![(0, reference_frames as u64 * 1920)];
            let rejected = FttsVoice::from_bytes(
                &ftts_artifacts::voice::serialize_voice_pack(&rejected).unwrap(),
            )
            .unwrap();
            let run = |voices: &[*const FttsVoice], batch_size| {
                let receipt = Receipt::default();
                // SAFETY: the engine is exclusive; the pointer array and all
                // immutable handles outlive the call. Callbacks copy borrowed data.
                let status = unsafe {
                    ftts_synthesize_voices_batched_with_progress(
                        engine,
                        c"Hello.".as_ptr(),
                        voices.as_ptr(),
                        voices.len(),
                        42,
                        batch_size,
                        None,
                        Some(output),
                        Some(failure),
                        std::ptr::from_ref(&receipt).cast_mut().cast(),
                        std::ptr::null(),
                    )
                };
                (status, receipt)
            };
            let mut expected = Vec::new();
            for voice in [&quick, &quality] {
                let mut pcm = std::ptr::null_mut();
                let mut len = 0;
                // SAFETY: the engine and voice are live, and these disjoint
                // output slots remain writable through the existing singleton ABI.
                let status = unsafe {
                    ftts_synthesize_voice_with_progress(
                        engine,
                        c"Hello.".as_ptr(),
                        voice,
                        42,
                        None,
                        std::ptr::null_mut(),
                        &raw mut pcm,
                        &raw mut len,
                    )
                };
                assert_eq!(status, 0, "{}", last_error());
                // SAFETY: success transferred exactly this initialized buffer;
                // copy its samples before returning the allocation once.
                expected.push(unsafe { std::slice::from_raw_parts(pcm, len) }.to_vec());
                unsafe { ftts_pcm_free(pcm, len) };
            }
            let voices = [&quick, &rejected, &quality, &quick, &quality].map(std::ptr::from_ref);
            let (status, receipt) = run(&voices, 3);
            assert_eq!(status, 1, "one oversized reference is a partial failure");
            let actual = receipt.outputs.lock().unwrap();
            assert_eq!(
                actual.iter().map(|row| row.0).collect::<Vec<_>>(),
                [0, 2, 3, 4]
            );
            for (index, pcm, _) in actual.iter() {
                let expected = &expected[usize::from(*index == 2 || *index == 4)];
                assert_eq!(pcm.len(), expected.len(), "voice {index}: sample count");
                assert_eq!(
                    pcm.iter()
                        .zip(expected)
                        .position(|(a, b)| a.to_bits() != b.to_bits()),
                    None,
                    "voice {index}: first divergent sample",
                );
            }
            let failures = receipt.failures.lock().unwrap();
            assert_eq!(failures.len(), 1);
            assert_eq!(failures[0].0, 1);
            assert!(failures[0].1.contains("ICL reference"));
            // SAFETY: synthesis and callbacks have returned; only the engine is
            // released here. The caller still owns all three reusable voice values.
            unsafe { ftts_engine_close(engine) };
        }

        #[cfg(feature = "ultra-tests")]
        #[test]
        fn shared_native_cohort_matches_solo_pcm_and_isolates_an_invalid_voice() {
            let dir = std::env::var_os("FTTS_MODEL_DIR")
                .map(std::path::PathBuf::from)
                .or_else(|| {
                    #[allow(deprecated)]
                    std::env::home_dir().map(|home| home.join(".cache/franken_tts/model"))
                });
            let Some(dir) = dir.filter(|dir| dir.join("vocab.json").is_file()) else {
                eprintln!(
                    "receipt: {{\"test\":\"ffi_voice_cohort_parity\",\"outcome\":\"skipped\",\"reason\":\"model directory unavailable\"}}"
                );
                return;
            };
            let directory = CString::new(dir.to_str().unwrap()).unwrap();
            // SAFETY: the path is a live string; subsequent calls serialize the handle.
            let engine = unsafe { ftts_engine_open(directory.as_ptr()) };
            assert!(!engine.is_null(), "{}", last_error());
            let mut speakers = Vec::new();
            let mut expected = Vec::new();
            for name in [c"matt", c"judy"] {
                let mut speaker = vec![0.0; SPEAKER_WIDTH];
                // SAFETY: the fixed preset name and exact-width output remain live.
                assert_eq!(
                    unsafe { ftts_preset_vector(name.as_ptr(), speaker.as_mut_ptr()) },
                    0,
                );
                let mut pcm = std::ptr::null_mut();
                let mut len = 0;
                // SAFETY: inputs and writable output slots remain live through the call.
                assert_eq!(
                    unsafe {
                        ftts_synthesize(
                            engine,
                            c"Hello.".as_ptr(),
                            speaker.as_ptr(),
                            speaker.len(),
                            42,
                            &raw mut pcm,
                            &raw mut len,
                        )
                    },
                    0,
                    "{}",
                    last_error(),
                );
                // SAFETY: the successful call returned this allocation; copy then free once.
                expected.push(unsafe { std::slice::from_raw_parts(pcm, len) }.to_vec());
                unsafe { ftts_pcm_free(pcm, len) };
                speakers.push(speaker);
            }
            let mut flat = speakers[0].clone();
            flat.extend_from_slice(&vec![f32::NAN; SPEAKER_WIDTH]);
            flat.extend_from_slice(&speakers[1]);
            let receipt = Receipt::default();
            // SAFETY: the three matrix rows, callbacks, context and engine are live;
            // callbacks copy borrowed samples and messages synchronously.
            let status = unsafe {
                ftts_synthesize_many_batched_with_progress(
                    engine,
                    c"Hello.".as_ptr(),
                    flat.as_ptr(),
                    flat.len(),
                    3,
                    42,
                    3,
                    None,
                    Some(output),
                    Some(failure),
                    std::ptr::from_ref(&receipt).cast_mut().cast(),
                    std::ptr::null(),
                )
            };
            assert_eq!(
                status, 1,
                "the invalid middle voice must report partial failure"
            );
            let actual = receipt.outputs.lock().unwrap();
            assert_eq!(actual.iter().map(|row| row.0).collect::<Vec<_>>(), [0, 2]);
            for ((index, pcm, _), expected) in actual.iter().zip(&expected) {
                assert_eq!(pcm.len(), expected.len(), "voice {index}: sample count");
                assert_eq!(
                    pcm.iter()
                        .zip(expected)
                        .position(|(a, b)| a.to_bits() != b.to_bits()),
                    None,
                    "voice {index}: first divergent sample",
                );
            }
            let failures = receipt.failures.lock().unwrap();
            assert_eq!(failures.len(), 1);
            assert_eq!(failures[0].0, 1);
            drop(failures);
            drop(actual);
            // SAFETY: callbacks have returned and the handle is released exactly once.
            unsafe { ftts_engine_close(engine) };
        }

        #[test]
        fn scalar_contract_and_pre_cancellation_are_checked_before_input_dereference() {
            for (voices, len, batch) in [
                (1, SPEAKER_WIDTH, 0),
                (1, SPEAKER_WIDTH, FTTS_MAX_VOICE_BATCH_SIZE + 1),
                (0, 0, 1),
                (FTTS_MAX_COMPARISON_VOICES + 1, 0, 1),
                (1, SPEAKER_WIDTH - 1, 1),
            ] {
                // SAFETY: invalid scalar arguments must return before any pointed-to
                // input or callback is used. Dangling values prove that ordering.
                let status = unsafe {
                    ftts_synthesize_many_batched_with_progress(
                        std::ptr::dangling_mut(),
                        std::ptr::dangling(),
                        std::ptr::dangling(),
                        len,
                        voices,
                        0,
                        batch,
                        None,
                        Some(output),
                        Some(failure),
                        std::ptr::null_mut(),
                        std::ptr::null(),
                    )
                };
                assert_eq!(status, 1);
            }
            let handle = FttsCancellation {
                token: CancellationToken::new(),
            };
            handle.token.cancel();
            // SAFETY: the real, cancelled handle is kept alive. No model/text/matrix
            // access or callback is permitted after the cancellation check.
            assert_eq!(
                unsafe {
                    ftts_synthesize_many_batched_with_progress(
                        std::ptr::dangling_mut(),
                        std::ptr::dangling(),
                        std::ptr::dangling(),
                        SPEAKER_WIDTH,
                        1,
                        0,
                        1,
                        None,
                        Some(output),
                        Some(failure),
                        std::ptr::null_mut(),
                        &handle,
                    )
                },
                FTTS_SYNTH_CANCELLED,
            );
        }
    }

    #[test]
    fn invalid_reference_lengths_never_read_inputs_or_replace_voice_outputs() {
        let maximum = ftts_model_qwen::speaker::MAX_QUICK_REFERENCE_SAMPLES;
        let minimum = ftts_model_qwen::enrollment::limits(false).min_samples;
        for len in [0, minimum - 1, maximum + 1, usize::MAX] {
            let mut vector = [0.125; SPEAKER_WIDTH];
            // SAFETY: enrollment must reject these scalar lengths before
            // dereferencing either input. The writable output buffer is real.
            unsafe {
                assert_ne!(
                    ftts_enroll(
                        std::ptr::dangling_mut(),
                        std::ptr::dangling(),
                        len,
                        vector.as_mut_ptr(),
                    ),
                    0
                );
                assert_eq!(vector, [0.125; SPEAKER_WIDTH]);
            }
            assert!(last_error().contains("reference has"));
        }
    }

    #[test]
    fn quick_enrollment_pre_cancel_keeps_output_and_never_reads_model_or_pcm() {
        let handle = FttsCancellation {
            token: CancellationToken::new(),
        };
        handle.token.cancel();
        let mut vector = [0.125; SPEAKER_WIDTH];
        // SAFETY: the real cancelled handle and output remain live. The valid
        // scalar length must reach cancellation before either dangling input is read.
        let status = unsafe {
            ftts_enroll_with_cancellation(
                std::ptr::dangling_mut(),
                std::ptr::dangling(),
                1_920,
                vector.as_mut_ptr(),
                &handle,
            )
        };
        assert_eq!(status, FTTS_SYNTH_CANCELLED);
        assert_eq!(vector, [0.125; SPEAKER_WIDTH]);
        assert!(last_error().contains("enrollment cancelled"));
        // SAFETY: the output remains a live, complete buffer. Pre-cancellation
        // must not invoke the closure or write any output.
        assert_eq!(
            unsafe {
                publish_quick_enrollment(vector.as_mut_ptr(), &handle.token, || {
                    panic!("cancelled work must not start")
                })
            },
            FTTS_SYNTH_CANCELLED,
        );
        assert_eq!(vector, [0.125; SPEAKER_WIDTH]);
    }

    #[test]
    fn quick_enrollment_rejects_success_and_errors_arriving_after_stop() {
        use std::sync::mpsc;
        use std::time::Duration;

        for outcome in [
            Ok(vec![0.25; SPEAKER_WIDTH]),
            Ok(vec![0.25; SPEAKER_WIDTH - 1]),
            Err(ftts_cli::FttsError::Generic(
                "encoder also failed".to_owned(),
            )),
        ] {
            let cancellation = CancellationToken::new();
            let worker_cancellation = cancellation.clone();
            let (entered, started) = mpsc::sync_channel(1);
            let (release, finish) = mpsc::sync_channel(1);
            let (status, vector) = std::thread::scope(|scope| {
                let worker = scope.spawn(move || {
                    let mut vector = [0.125; SPEAKER_WIDTH];
                    // SAFETY: this worker owns writable output storage for the
                    // entire production publication helper, including cancellation.
                    let status = unsafe {
                        publish_quick_enrollment(vector.as_mut_ptr(), &worker_cancellation, || {
                            entered.send(()).unwrap();
                            finish.recv_timeout(Duration::from_secs(2)).unwrap();
                            outcome
                        })
                    };
                    (status, vector)
                });
                started.recv_timeout(Duration::from_secs(2)).unwrap();
                cancellation.cancel();
                release.send(()).unwrap();
                worker.join().unwrap()
            });
            assert_eq!(status, FTTS_SYNTH_CANCELLED);
            assert_eq!(vector, [0.125; SPEAKER_WIDTH]);
        }
    }

    #[test]
    fn quick_voice_enrollment_rejects_invalid_inputs_before_model_access() {
        let oversized = ftts_model_qwen::speaker::MAX_QUICK_REFERENCE_SAMPLES + 1;
        for (len, consent) in [
            (0, 1),
            (384, 1),
            (oversized, 1),
            (usize::MAX, 1),
            (1_920, 2),
        ] {
            let mut voice = std::ptr::dangling_mut::<FttsVoice>();
            let mut bytes = std::ptr::dangling_mut::<u8>();
            let mut count = 999;
            // SAFETY: the output slots are real. These invalid scalar inputs
            // must be rejected before either deliberately dangling input is read.
            let status = unsafe {
                ftts_enroll_quick_voice(
                    std::ptr::dangling_mut(),
                    std::ptr::dangling(),
                    len,
                    consent,
                    std::ptr::null(),
                    &raw mut voice,
                    &raw mut bytes,
                    &raw mut count,
                )
            };
            assert_ne!(status, 0);
            assert!(voice.is_null());
            assert!(bytes.is_null());
            assert_eq!(count, 0);
        }
        for sample in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut pcm = vec![0.25; 1_920];
            pcm[19] = sample;
            let mut voice = std::ptr::dangling_mut::<FttsVoice>();
            let mut bytes = std::ptr::dangling_mut::<u8>();
            let mut count = 999;
            // SAFETY: audio and outputs are readable/writable. The non-finite
            // sample must be refused before borrowing the unusable engine.
            let status = unsafe {
                ftts_enroll_quick_voice(
                    std::ptr::dangling_mut(),
                    pcm.as_ptr(),
                    pcm.len(),
                    1,
                    std::ptr::null(),
                    &raw mut voice,
                    &raw mut bytes,
                    &raw mut count,
                )
            };
            assert_ne!(status, 0);
            assert!(last_error().contains("non-finite sample at index 19"));
            assert!(voice.is_null() && bytes.is_null());
            assert_eq!(count, 0);
            assert_eq!(pcm[19].to_bits(), sample.to_bits());
        }
    }

    #[test]
    fn quick_voice_enrollment_clears_each_output_when_another_slot_is_missing() {
        for missing in 0..3 {
            let mut voice = std::ptr::dangling_mut::<FttsVoice>();
            let mut bytes = std::ptr::dangling_mut::<u8>();
            let mut count = 999;
            // SAFETY: every provided slot is valid. Output validation precedes
            // all reads of these deliberately unusable engine/PCM pointers.
            let status = unsafe {
                ftts_enroll_quick_voice(
                    std::ptr::dangling_mut(),
                    std::ptr::dangling(),
                    1_920,
                    1,
                    std::ptr::null(),
                    if missing == 0 {
                        std::ptr::null_mut()
                    } else {
                        &raw mut voice
                    },
                    if missing == 1 {
                        std::ptr::null_mut()
                    } else {
                        &raw mut bytes
                    },
                    if missing == 2 {
                        std::ptr::null_mut()
                    } else {
                        &raw mut count
                    },
                )
            };
            assert_ne!(status, 0);
            if missing != 0 {
                assert!(voice.is_null());
            }
            if missing != 1 {
                assert!(bytes.is_null());
            }
            if missing != 2 {
                assert_eq!(count, 0);
            }
        }
    }

    #[test]
    fn quick_voice_pre_cancel_never_reads_inputs_and_late_stop_publishes_neither_result() {
        let token = FttsCancellation {
            token: CancellationToken::new(),
        };
        token.token.cancel();
        let mut voice = std::ptr::dangling_mut::<FttsVoice>();
        let mut bytes = std::ptr::dangling_mut::<u8>();
        let mut count = 999;
        // SAFETY: valid output slots and cancelled handle; the input pointers
        // must remain untouched because pre-cancellation wins before model work.
        assert_eq!(
            unsafe {
                ftts_enroll_quick_voice(
                    std::ptr::dangling_mut(),
                    std::ptr::dangling(),
                    1_920,
                    1,
                    &token,
                    &raw mut voice,
                    &raw mut bytes,
                    &raw mut count,
                )
            },
            FTTS_SYNTH_CANCELLED
        );
        assert!(voice.is_null() && bytes.is_null());
        assert_eq!(count, 0);

        for failed in [false, true] {
            let cancellation = CancellationToken::new();
            voice = std::ptr::dangling_mut();
            bytes = std::ptr::dangling_mut();
            count = 999;
            // SAFETY: publication owns these independent output slots; Stop
            // occurs while its builder is still producing a result or error.
            let status = unsafe {
                publish_quick_voice(
                    &raw mut voice,
                    &raw mut bytes,
                    &raw mut count,
                    &cancellation,
                    || {
                        cancellation.cancel();
                        if failed {
                            Err(ftts_cli::FttsError::Generic(
                                "late encoder error".to_owned(),
                            ))
                        } else {
                            quick_voice_artifact(
                                &vec![0.25; SPEAKER_WIDTH],
                                &"a".repeat(64),
                                1_920,
                                true,
                            )
                        }
                    },
                )
            };
            assert_eq!(status, FTTS_SYNTH_CANCELLED);
            assert!(voice.is_null() && bytes.is_null());
            assert_eq!(count, 0);
        }
    }

    #[test]
    fn quick_voice_artifact_preserves_pcm_identity_and_independent_output_ownership() {
        use ftts_artifacts::voice::{ConsentMethod, VoiceProfile, parse_voice_pack};

        let pcm: Vec<f32> = (0..2_051)
            .map(|i| [0.0, -0.0, 0.25, -0.75][i % 4])
            .collect();
        let canonical: Vec<u8> = pcm.iter().flat_map(|sample| sample.to_le_bytes()).collect();
        let digest = quick_reference_digest(&pcm, &CancellationToken::new()).unwrap();
        assert_eq!(digest, ftts_artifacts::sha256::hex_digest(&canonical));
        let vector = vec![0.125; SPEAKER_WIDTH];
        for consent in [false, true] {
            let mut voice = std::ptr::null_mut();
            let mut bytes = std::ptr::null_mut();
            let mut count = 0;
            // SAFETY: all output slots are live and disjoint; the successful
            // handles are retained until their independent ownership checks finish.
            unsafe {
                assert_eq!(
                    publish_quick_voice(
                        &raw mut voice,
                        &raw mut bytes,
                        &raw mut count,
                        &CancellationToken::new(),
                        || quick_voice_artifact(&vector, &digest, pcm.len() as u64, consent),
                    ),
                    0
                );
                assert!(!voice.is_null() && !bytes.is_null());
                let original = std::slice::from_raw_parts(bytes, count).to_vec();
                let pack = parse_voice_pack(&original).unwrap();
                assert_eq!(pack.profile, VoiceProfile::Private);
                assert_eq!(pack.consent.attested, consent);
                assert_eq!(pack.consent.method, ConsentMethod::Interactive);
                assert_eq!(
                    pack.provenance.source_audio_sha256.as_deref(),
                    Some(digest.as_str())
                );
                assert_eq!(pack.provenance.source_frames, Some(pcm.len() as u64));
                assert!(
                    pack.provenance
                        .engine
                        .contains("source=pcm-f32le-mono-24000")
                );
                assert_eq!(pack.embedding, vector);
                assert!(pack.reference_audio.is_none());
                assert!(pack.transcript.is_none() && pack.codec_codes.is_none());
                assert_eq!(ftts_voice_is_icl(voice), 0);
                ftts_voice_bytes_free(bytes, count);
                let mut copied = [0.0; SPEAKER_WIDTH];
                assert_eq!(ftts_voice_vector(voice, copied.as_mut_ptr()), 0);
                assert_eq!(copied.as_slice(), vector);
                ftts_voice_close(voice);

                let imported = FttsVoice::from_bytes(&original).unwrap();
                assert_eq!(imported.conditioning.embedding(), vector);
                // Import cannot originate another consent record. Retain the
                // complete artifact or convert its profile instead.
                bytes = std::ptr::dangling_mut();
                count = 999;
                assert_ne!(
                    ftts_voice_export_enrolled_private(
                        &imported,
                        1,
                        &raw mut bytes,
                        &raw mut count,
                    ),
                    0
                );
                assert!(bytes.is_null());
                assert_eq!(count, 0);
                assert_eq!(
                    ftts_voice_export_profile(
                        original.as_ptr(),
                        original.len(),
                        FTTS_VOICE_PROFILE_MINIMAL,
                        &raw mut bytes,
                        &raw mut count,
                    ),
                    0
                );
                let minimal = parse_voice_pack(std::slice::from_raw_parts(bytes, count)).unwrap();
                assert_eq!(minimal.provenance, pack.provenance);
                assert_eq!(minimal.consent, pack.consent);
                assert_eq!(minimal.embedding, vector);
                ftts_voice_bytes_free(bytes, count);
            }
        }
    }

    #[test]
    fn denoising_accepts_short_and_long_output_without_enrollment_duration_limits() {
        let addressable_samples = isize::MAX as usize / size_of::<f32>();
        // Check scalar counts only: the policy must accept long generated output
        // without allocating one of these potentially enormous buffers in a test.
        for len in [
            1,
            8,
            ftts_model_qwen::enrollment::limits(false).min_samples - 1,
            ftts_model_qwen::speaker::MAX_QUICK_REFERENCE_SAMPLES + 1,
            addressable_samples,
        ] {
            validate_denoise_length(len).unwrap();
        }
    }

    #[test]
    fn invalid_denoising_lengths_never_read_inputs_and_clear_output() {
        let addressable_samples = isize::MAX as usize / size_of::<f32>();
        for len in [0, addressable_samples + 1, usize::MAX] {
            let mut output_pcm = std::ptr::dangling_mut::<f32>();
            // SAFETY: denoising must reject these scalar lengths before reading
            // either input. The output pointer slot is writable and disjoint.
            assert_ne!(
                unsafe {
                    ftts_denoise(
                        std::ptr::dangling(),
                        std::ptr::dangling(),
                        len,
                        &raw mut output_pcm,
                    )
                },
                0
            );
            assert!(output_pcm.is_null());
            assert!(last_error().contains("denoising"));
        }
    }

    #[test]
    fn nonfinite_reference_pcm_is_refused_before_model_access_or_cleanup() {
        for sample in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut pcm = vec![0.25; 1920];
            pcm[19] = sample;
            let mut vector = [0.125; SPEAKER_WIDTH];
            let mut output_pcm = std::ptr::dangling_mut::<f32>();
            // SAFETY: PCM and output storage are valid. Input validation must
            // return before borrowing the deliberately unusable engine pointer.
            unsafe {
                assert_ne!(
                    ftts_enroll(
                        std::ptr::dangling_mut(),
                        pcm.as_ptr(),
                        pcm.len(),
                        vector.as_mut_ptr(),
                    ),
                    0
                );
                assert_eq!(vector, [0.125; SPEAKER_WIDTH]);
                assert!(last_error().contains("non-finite sample at index 19"));
                assert_ne!(
                    ftts_denoise(
                        std::ptr::dangling(),
                        pcm.as_ptr(),
                        pcm.len(),
                        &raw mut output_pcm,
                    ),
                    0
                );
                assert!(output_pcm.is_null());
                assert!(last_error().contains("non-finite sample at index 19"));
            }
            assert_eq!(pcm[19].to_bits(), sample.to_bits());
        }
    }

    #[test]
    fn invalid_icl_enrollment_clears_the_output_handle() {
        let mut voice = std::ptr::dangling_mut::<FttsVoice>();
        // SAFETY: the output slot is writable. Null inputs must be rejected before use.
        #[allow(unsafe_code)]
        let status = unsafe {
            ftts_enroll_icl_voice(
                std::ptr::null_mut(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                &raw mut voice,
            )
        };
        assert_ne!(status, 0);
        assert!(voice.is_null());
    }

    fn portable_voice_fixture(quality: bool) -> ftts_artifacts::voice::VoicePack {
        use ftts_artifacts::voice::{ConsentAttestation, ConsentMethod, Provenance, VoiceProfile};
        ftts_artifacts::voice::VoicePack {
            profile: if quality {
                VoiceProfile::Private
            } else {
                VoiceProfile::Minimal
            },
            consent: ConsentAttestation {
                attested: true,
                method: ConsentMethod::Flag,
            },
            language: Some("en".to_owned()),
            transcript: quality.then(|| "  A reference — exactly as spoken.\n".to_owned()),
            speech_regions: vec![(0, 3840)],
            diagnostics: None,
            preprocessing: None,
            provenance: Provenance {
                engine: "ffi-test".to_owned(),
                source_audio_sha256: None,
                source_frames: Some(3840),
            },
            embedding: (0..SPEAKER_WIDTH)
                .map(|index| (index as f32 - 512.0) / 1024.0)
                .collect(),
            codec_codes: quality.then(|| (0..32).map(|index| index * 67 % 2048).collect()),
            reference_audio: None,
            mean_members: Vec::new(),
            section_digests: std::collections::BTreeMap::new(),
        }
    }

    #[test]
    fn fresh_private_export_roundtrips_identity_and_refuses_to_relabel_an_import() {
        let fixture = portable_voice_fixture(true);
        let voice = FttsVoice {
            conditioning: VoiceConditioning::Icl {
                transcript: fixture.transcript.clone().unwrap(),
                codec_codes: fixture
                    .codec_codes
                    .as_ref()
                    .unwrap()
                    .iter()
                    .map(|&v| v as u16)
                    .collect(),
                embedding: fixture.embedding.clone(),
            },
            enrolled_samples: Some(3840),
        };
        for consent in [0, 1] {
            let mut bytes = std::ptr::null_mut();
            let mut len = 0;
            // SAFETY: slots and voice are live, we parse before freeing the returned bytes.
            #[allow(unsafe_code)]
            unsafe {
                assert_eq!(
                    ftts_voice_export_enrolled_private(
                        &voice,
                        consent,
                        &raw mut bytes,
                        &raw mut len
                    ),
                    0
                );
                let data = std::slice::from_raw_parts(bytes, len);
                let pack = ftts_artifacts::voice::parse_voice_pack(data).unwrap();
                assert_eq!(pack.profile, ftts_artifacts::voice::VoiceProfile::Private);
                assert_eq!(pack.consent.attested, consent == 1);
                assert_eq!(pack.provenance.source_frames, Some(3840));
                assert!(pack.reference_audio.is_none());
                assert_eq!(pack.embedding, fixture.embedding);
                assert_eq!(pack.transcript, fixture.transcript);
                assert_eq!(pack.codec_codes, fixture.codec_codes);
                let imported = FttsVoice::from_bytes(data).unwrap();
                ftts_voice_bytes_free(bytes, len);
                assert_ne!(
                    ftts_voice_export_enrolled_private(&imported, 1, &raw mut bytes, &raw mut len),
                    0
                );
                assert!(bytes.is_null());
                assert_eq!(len, 0);
            }
        }
    }

    #[test]
    fn native_profile_exports_preserve_conditioning_and_strip_recordings_from_every_member() {
        use ftts_artifacts::voice::{
            VoicePack, VoiceProfile, parse_voice_pack, serialize_voice_pack,
        };

        let mut quality = portable_voice_fixture(true);
        quality.profile = VoiceProfile::Portable;
        quality.reference_audio = Some(vec![1, 2, 3]);
        let mut first = portable_voice_fixture(false);
        first.profile = VoiceProfile::Portable;
        first.reference_audio = Some(vec![4, 5]);
        first.provenance.source_audio_sha256 = Some("a".repeat(64));
        let mut second = first.clone();
        second.provenance.source_audio_sha256 = Some("b".repeat(64));
        second.embedding[0] += 0.2;
        let mean = VoicePack::from_mean_members(vec![first, second]).unwrap();
        for original in [quality, mean] {
            let input = serialize_voice_pack(&original).unwrap();
            for (flag, profile) in [
                (FTTS_VOICE_PROFILE_PRIVATE, VoiceProfile::Private),
                (FTTS_VOICE_PROFILE_MINIMAL, VoiceProfile::Minimal),
            ] {
                let mut bytes = std::ptr::null_mut();
                let mut len = 0;
                // SAFETY: input and both output slots are live and disjoint. We release
                // the output only after taking an owned, validated copy of the pack.
                let exported = unsafe {
                    assert_eq!(
                        ftts_voice_export_profile(
                            input.as_ptr(),
                            input.len(),
                            flag,
                            &raw mut bytes,
                            &raw mut len
                        ),
                        0,
                        "{}",
                        last_error()
                    );
                    let exported =
                        parse_voice_pack(std::slice::from_raw_parts(bytes, len)).unwrap();
                    ftts_voice_bytes_free(bytes, len);
                    exported
                };
                assert_eq!(exported.profile, profile);
                assert_eq!(exported.embedding, original.embedding);
                assert_eq!(exported.consent, original.consent);
                assert_eq!(exported.provenance, original.provenance);
                assert!(exported.reference_audio.is_none());
                if profile == VoiceProfile::Private {
                    assert_eq!(exported.transcript, original.transcript);
                    assert_eq!(exported.codec_codes, original.codec_codes);
                } else {
                    assert!(exported.transcript.is_none() && exported.codec_codes.is_none());
                }
                assert_eq!(exported.mean_members.len(), original.mean_members.len());
                for (member, source) in exported.mean_members.iter().zip(&original.mean_members) {
                    assert_eq!(member.profile, profile);
                    assert!(member.reference_audio.is_none());
                    assert_eq!(member.provenance, source.provenance);
                    assert_eq!(member.embedding, source.embedding);
                }
            }
        }
    }

    #[test]
    fn voice_export_initializes_uninitialized_slots_and_transfers_owned_bytes() {
        use std::mem::MaybeUninit;

        for expected in [Vec::new(), vec![3_u8, 1, 4, 1, 5]] {
            let mut bytes = MaybeUninit::<*mut u8>::uninit();
            let mut len = MaybeUninit::<usize>::uninit();
            // SAFETY: both slots are aligned, writable and disjoint. The helper
            // initializes them before return, including for an empty owned buffer.
            let (status, bytes, len) = unsafe {
                let status = export_voice_bytes(bytes.as_mut_ptr(), len.as_mut_ptr(), || {
                    Ok(expected.clone())
                });
                (status, bytes.assume_init(), len.assume_init())
            };
            assert_eq!(status, 0);
            assert!(!bytes.is_null());
            assert_eq!(len, expected.len());
            // SAFETY: success transferred one initialized boxed slice; read it
            // before releasing that same pointer/length pair exactly once.
            unsafe {
                assert_eq!(std::slice::from_raw_parts(bytes, len), expected.as_slice());
                ftts_voice_bytes_free(bytes, len);
            }
        }
    }

    #[test]
    fn voice_export_initializes_error_outputs_even_when_build_panics() {
        use std::mem::MaybeUninit;

        for should_panic in [false, true] {
            let mut bytes = MaybeUninit::<*mut u8>::uninit();
            let mut len = MaybeUninit::<usize>::uninit();
            // SAFETY: aligned disjoint slots remain writable through the call,
            // which initializes them even when artifact construction fails.
            let (status, bytes, len) = unsafe {
                let status = export_voice_bytes(bytes.as_mut_ptr(), len.as_mut_ptr(), || {
                    assert!(!should_panic, "injected voice export panic");
                    Err("injected voice export failure".to_owned())
                });
                (status, bytes.assume_init(), len.assume_init())
            };
            assert_ne!(status, 0);
            assert!(bytes.is_null());
            assert_eq!(len, 0);
        }
    }

    #[test]
    fn voice_export_clears_present_output_before_rejecting_null_peer() {
        use std::cell::Cell;
        use std::mem::MaybeUninit;

        let calls = Cell::new(0);
        let build = || {
            calls.set(calls.get() + 1);
            Ok(vec![7_u8])
        };
        let mut bytes = MaybeUninit::<*mut u8>::uninit();
        // SAFETY: the non-null slot is writable and the missing peer is rejected
        // after initializing this slot, without evaluating the artifact builder.
        unsafe {
            assert_ne!(
                export_voice_bytes(bytes.as_mut_ptr(), std::ptr::null_mut(), build),
                0
            );
            assert!(bytes.assume_init().is_null());
        }
        let mut len = MaybeUninit::<usize>::uninit();
        // SAFETY: the length slot is writable; the missing pointer slot is rejected.
        unsafe {
            assert_ne!(
                export_voice_bytes(std::ptr::null_mut(), len.as_mut_ptr(), build),
                0
            );
            assert_eq!(len.assume_init(), 0);
        }
        assert_eq!(calls.get(), 0);
    }

    #[test]
    fn native_profile_export_refuses_corrupt_input_and_clears_output_on_all_errors() {
        let mut input =
            ftts_artifacts::voice::serialize_voice_pack(&portable_voice_fixture(true)).unwrap();
        *input.last_mut().unwrap() ^= 1;
        for (len, flag) in [
            (input.len(), FTTS_VOICE_PROFILE_PRIVATE),
            (input.len(), 42),
            (0, FTTS_VOICE_PROFILE_MINIMAL),
            (FTTS_MAX_VOICE_FILE_BYTES + 1, FTTS_VOICE_PROFILE_MINIMAL),
        ] {
            let mut bytes = std::ptr::dangling_mut();
            let mut count = 123;
            // SAFETY: the oversized length is rejected before input is accessed.
            unsafe {
                assert_ne!(
                    ftts_voice_export_profile(
                        input.as_ptr(),
                        len,
                        flag,
                        &raw mut bytes,
                        &raw mut count
                    ),
                    0
                );
            }
            assert!(bytes.is_null());
            assert_eq!(count, 0);
        }
    }

    #[test]
    fn native_voice_open_enforces_reference_integrity_before_any_model_is_loaded() {
        use ftts_artifacts::voice::serialize_voice_pack;

        let mut pack = portable_voice_fixture(true);
        for (transcript, code_count, expected) in [
            (None, 16, "nonempty reference transcript"),
            (Some("  \n"), 16, "nonempty reference transcript"),
            (Some("Reference"), 0, "complete, nonempty"),
            (Some("Reference"), 17, "complete, nonempty"),
            (
                Some("Reference"),
                16 * ftts_core::admission::MAX_CONTEXT_TOKENS as usize,
                "model context limit",
            ),
        ] {
            pack.transcript = transcript.map(str::to_owned);
            pack.codec_codes = Some(vec![7; code_count]);
            let bytes = serialize_voice_pack(&pack).unwrap();
            // SAFETY: the complete buffer stays live throughout the model-free import.
            assert!(unsafe { ftts_voice_from_bytes(bytes.as_ptr(), bytes.len()) }.is_null());
            assert!(last_error().contains(expected), "{}", last_error());
        }
        pack.codec_codes = None;
        let bytes = serialize_voice_pack(&pack).unwrap();
        assert!(
            FttsVoice::from_bytes(&bytes)
                .unwrap()
                .conditioning
                .is_xvector()
        );
    }

    #[test]
    fn portable_voice_import_preserves_icl_and_owns_conditioning_without_a_model() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<FttsVoice>();
        let pack = portable_voice_fixture(true);
        let mut bytes = ftts_artifacts::voice::serialize_voice_pack(&pack).unwrap();
        // SAFETY: a live byte buffer is borrowed for the duration of import only.
        let voice = unsafe { ftts_voice_from_bytes(bytes.as_ptr(), bytes.len()) };
        assert!(!voice.is_null(), "{}", last_error());
        bytes.fill(0); // The handle must not retain a view into caller-owned storage.
        // SAFETY: live immutable voice and correctly sized, disjoint output storage.
        unsafe {
            assert_eq!(ftts_voice_is_icl(voice), 1);
            let mut vector = vec![f32::NAN; SPEAKER_WIDTH];
            assert_eq!(ftts_voice_vector(voice, vector.as_mut_ptr()), 0);
            assert_eq!(vector, pack.embedding);
            let VoiceConditioning::Icl {
                transcript,
                codec_codes,
                embedding,
            } = &(*voice).conditioning
            else {
                panic!("quality import silently lost its ICL identity");
            };
            assert_eq!(Some(transcript), pack.transcript.as_ref());
            assert_eq!(
                codec_codes
                    .iter()
                    .map(|&code| u32::from(code))
                    .collect::<Vec<_>>(),
                *pack.codec_codes.as_ref().unwrap()
            );
            assert_eq!(embedding, &pack.embedding);
            ftts_voice_close(voice);
        }
    }

    #[test]
    fn minimal_packs_and_legacy_vectors_keep_the_same_speaker_embedding() {
        let pack = portable_voice_fixture(false);
        let minimal = ftts_artifacts::voice::serialize_voice_pack(&pack).unwrap();
        let raw: Vec<u8> = pack
            .embedding
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        for bytes in [minimal, raw] {
            // SAFETY: input and output buffers remain live and have their declared sizes.
            unsafe {
                let voice = ftts_voice_from_bytes(bytes.as_ptr(), bytes.len());
                assert!(!voice.is_null(), "{}", last_error());
                assert_eq!(ftts_voice_is_icl(voice), 0);
                let mut vector = vec![0.0; SPEAKER_WIDTH];
                assert_eq!(ftts_voice_vector(voice, vector.as_mut_ptr()), 0);
                assert_eq!(vector, pack.embedding);
                ftts_voice_close(voice);
            }
        }
    }

    #[test]
    fn portable_voice_import_rejects_corruption_and_oversize_before_borrowing() {
        let mut corrupt =
            ftts_artifacts::voice::serialize_voice_pack(&portable_voice_fixture(true)).unwrap();
        *corrupt.last_mut().unwrap() ^= 1;
        let mut nonfinite = vec![0_u8; SPEAKER_WIDTH * 4];
        nonfinite[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
        for bytes in [corrupt, nonfinite, vec![0_u8; SPEAKER_WIDTH * 4 - 1]] {
            // SAFETY: all supplied buffers remain live for their declared lengths.
            assert!(unsafe { ftts_voice_from_bytes(bytes.as_ptr(), bytes.len()) }.is_null());
            assert!(!last_error().is_empty());
        }
        let byte = 0_u8;
        // SAFETY: the oversize length is refused before a slice is formed, so the
        // deliberately short pointer is not read. Null handles exercise refusal paths.
        unsafe {
            assert!(ftts_voice_from_bytes(&byte, FTTS_MAX_VOICE_FILE_BYTES + 1).is_null());
            assert!(last_error().contains("limit"));
            assert!(ftts_voice_from_bytes(std::ptr::null(), 0).is_null());
            assert!(ftts_voice_open(std::ptr::null()).is_null());
            assert_eq!(ftts_voice_is_icl(std::ptr::null()), -1);
            ftts_voice_close(std::ptr::null_mut());
        }
    }

    #[test]
    fn portable_voice_file_import_is_model_independent_and_bounded() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory =
            std::env::temp_dir().join(format!("ftts-ffi-voice-{}-{unique}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("reference.ftvoice");
        std::fs::write(
            &path,
            ftts_artifacts::voice::serialize_voice_pack(&portable_voice_fixture(true)).unwrap(),
        )
        .unwrap();
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        // SAFETY: a live path string and one close for the successfully imported voice.
        unsafe {
            let voice = ftts_voice_open(c_path.as_ptr());
            assert!(!voice.is_null(), "{}", last_error());
            assert_eq!(ftts_voice_is_icl(voice), 1);
            ftts_voice_close(voice);
        }
        let oversized = directory.join("oversize.ftvoice");
        std::fs::File::create(&oversized)
            .unwrap()
            .set_len(FTTS_MAX_VOICE_FILE_BYTES as u64 + 1)
            .unwrap();
        let oversized = CString::new(oversized.to_str().unwrap()).unwrap();
        // SAFETY: live path; the sparse file exceeds the cap before it is read.
        assert!(unsafe { ftts_voice_open(oversized.as_ptr()) }.is_null());
        assert!(last_error().contains("limit"));

        // Extension is authoritative for file import: malformed packs are never raw .spk.
        let invalid = directory.join("invalid.ftvoice");
        std::fs::write(&invalid, vec![0_u8; SPEAKER_WIDTH * 4]).unwrap();
        let invalid = CString::new(invalid.to_str().unwrap()).unwrap();
        // SAFETY: the path string remains live for the synchronous call.
        assert!(unsafe { ftts_voice_open(invalid.as_ptr()) }.is_null());
        assert!(last_error().contains("signature"));
    }

    #[test]
    fn portable_voice_synthesis_validation_clears_outputs_and_checks_callback_first() {
        let mut pcm = std::ptr::dangling_mut::<f32>();
        let mut len = usize::MAX;
        // SAFETY: output slots are valid; null inputs take the checked refusal path.
        unsafe {
            assert_eq!(
                ftts_synthesize_voice_with_progress(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    None,
                    std::ptr::null_mut(),
                    &mut pcm,
                    &mut len,
                ),
                1
            );
            assert!(pcm.is_null());
            assert_eq!(len, 0);
            assert_eq!(
                ftts_synthesize_voice_streaming(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    1,
                    None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                ),
                1
            );
            assert!(last_error().contains("null packet callback"));
        }
    }

    #[test]
    fn reference_selection_returns_original_sample_coordinates_and_whole_take_fallback() {
        let window = 6 * 24_000;
        let mut pcm = vec![1.0; window * 2];
        for (i, sample) in pcm[window..].iter_mut().enumerate() {
            *sample = if i % 24_000 < 16_000 {
                (i as f32 * 0.04).sin() * 0.3
            } else {
                0.0
            };
        }
        let mut start = usize::MAX;
        let mut end = usize::MAX;
        // SAFETY: valid slices and two disjoint output slots.
        unsafe {
            assert_eq!(
                ftts_select_reference_segment(pcm.as_ptr(), pcm.len(), &mut start, &mut end),
                0
            );
            assert_eq!((start, end), (window, pcm.len()));
            for len in [1, window, pcm.len()] {
                pcm.fill(0.0);
                assert_eq!(
                    ftts_select_reference_segment(pcm.as_ptr(), len, &mut start, &mut end),
                    0
                );
                assert_eq!((start, end), (0, len));
            }
            assert_ne!(
                ftts_select_reference_segment(pcm.as_ptr(), 0, &mut start, &mut end),
                0
            );
        }
    }

    #[test]
    fn language_selection_accepts_all_model_choices_and_iso_aliases() {
        let mut selected = SynthesisLanguage::default();
        assert_eq!(selected, SynthesisLanguage::English);
        for language in SynthesisLanguage::ALL {
            let value = CString::new(language.as_str()).unwrap();
            update_synthesis_language(&mut selected, &value).unwrap();
            assert_eq!(selected, language);
        }
        for (alias, expected) in [
            (" ZH ", SynthesisLanguage::Chinese),
            ("EN", SynthesisLanguage::English),
            ("de", SynthesisLanguage::German),
            ("it", SynthesisLanguage::Italian),
            ("pt", SynthesisLanguage::Portuguese),
            ("es", SynthesisLanguage::Spanish),
            ("ja", SynthesisLanguage::Japanese),
            ("ko", SynthesisLanguage::Korean),
            ("fr", SynthesisLanguage::French),
            ("ru", SynthesisLanguage::Russian),
        ] {
            let value = CString::new(alias).unwrap();
            update_synthesis_language(&mut selected, &value).unwrap();
            assert_eq!(selected, expected);
        }
    }

    #[test]
    fn invalid_language_never_replaces_the_selected_conditioning() {
        let mut selected = SynthesisLanguage::Japanese;
        for invalid in ["", "dutch", "en-US", "自动"] {
            let value = CString::new(invalid).unwrap();
            let error = update_synthesis_language(&mut selected, &value).unwrap_err();
            assert!(error.contains("unsupported synthesis language"));
            assert_eq!(selected, SynthesisLanguage::Japanese);
        }
        let invalid_utf8 = CString::new([0xff]).unwrap();
        let error = update_synthesis_language(&mut selected, &invalid_utf8).unwrap_err();
        assert!(error.contains("not UTF-8"));
        assert_eq!(selected, SynthesisLanguage::Japanese);
    }

    #[test]
    fn language_setter_refuses_null_inputs_before_dereferencing() {
        // SAFETY: null input pointers exercise the documented checked-error path;
        // no input is dereferenced, and no model is loaded for a rejected call.
        let status = unsafe { ftts_engine_set_language(std::ptr::null_mut(), std::ptr::null()) };
        assert_eq!(status, 1);
        assert!(last_error().contains("null pointer to ftts_engine_set_language"));
    }

    #[cfg(feature = "ultra-tests")]
    #[derive(Default)]
    struct BatchReceipt {
        progress: std::sync::Mutex<Vec<(usize, FttsProgressEvent)>>,
        outputs: std::sync::Mutex<Vec<(usize, Vec<f32>, String)>>,
    }

    unsafe extern "C" fn record_and_cancel_progress(
        ctx: *mut c_void,
        event: *const FttsProgressEvent,
    ) -> i32 {
        // SAFETY: the test passes a unique pointer to a live Vec and a pointer to a
        // stack event that remains valid for this synchronous callback.
        #[allow(unsafe_code)]
        let (events, event) = unsafe { (&mut *ctx.cast::<Vec<FttsProgressEvent>>(), *event) };
        events.push(event);
        1
    }

    #[cfg(feature = "ultra-tests")]
    unsafe extern "C" fn record_progress(ctx: *mut c_void, event: *const FttsProgressEvent) -> i32 {
        // SAFETY: the test passes a live Mutex for the complete synchronous ABI call,
        // and the event pointer is valid for this callback invocation. The mutex is
        // required because generation and codec events may arrive from different threads.
        #[allow(unsafe_code)]
        let (events, event) = unsafe {
            (
                &*ctx.cast::<std::sync::Mutex<Vec<FttsProgressEvent>>>(),
                *event,
            )
        };
        events.lock().unwrap().push(event);
        0
    }

    #[cfg(feature = "ultra-tests")]
    unsafe extern "C" fn record_voice_progress(
        ctx: *mut c_void,
        voice_index: usize,
        event: *const FttsProgressEvent,
    ) -> i32 {
        // SAFETY: the synchronous batch call keeps `BatchReceipt` and the event alive;
        // callbacks may arrive on two engine threads, so storage is mutex-protected.
        #[allow(unsafe_code)]
        let (receipt, event) = unsafe { (&*ctx.cast::<BatchReceipt>(), *event) };
        receipt.progress.lock().unwrap().push((voice_index, event));
        0
    }

    #[cfg(feature = "ultra-tests")]
    unsafe extern "C" fn record_voice_result(
        ctx: *mut c_void,
        voice_index: usize,
        pcm: *const f32,
        len: usize,
        profile_json: *const c_char,
    ) -> i32 {
        // SAFETY: the batch ABI keeps all borrowed pointers live for this callback;
        // the test copies both payloads before returning.
        #[allow(unsafe_code)]
        let (receipt, pcm, profile) = unsafe {
            (
                &*ctx.cast::<BatchReceipt>(),
                std::slice::from_raw_parts(pcm, len).to_vec(),
                CStr::from_ptr(profile_json).to_string_lossy().into_owned(),
            )
        };
        receipt
            .outputs
            .lock()
            .unwrap()
            .push((voice_index, pcm, profile));
        0
    }

    #[test]
    fn progress_event_is_versioned_and_callback_can_cancel() {
        let cancellation = CancellationToken::new();
        let mut events: Vec<FttsProgressEvent> = Vec::new();
        let emitter = ProgressEmitter {
            callback: Some(record_and_cancel_progress),
            ctx: (&raw mut events).cast(),
            cancellation: Some(cancellation.clone()),
        };
        let mut event = FttsProgressEvent::new(FTTS_PROGRESS_KIND_UNIT, FTTS_PROGRESS_STAGE_FRAMES);
        event.current = 7;
        event.total = 12;
        event.flags = FTTS_PROGRESS_FLAG_TOTAL_IS_UPPER_BOUND;

        assert!(!emitter.emit(event));
        assert!(cancellation.is_cancelled());
        assert_eq!(events, vec![event]);
        assert_eq!(events[0].abi_version, FTTS_PROGRESS_ABI_VERSION);
    }
    #[test]
    fn null_callbacks_are_silent_no_ops() {
        // The plain (non-`_with_progress`) ABI surface is built on exactly this
        // emitter configuration: a NULL callback must neither panic nor request
        // cancellation, and synthesis must proceed.
        let emitter = ProgressEmitter {
            callback: None,
            ctx: std::ptr::null_mut(),
            cancellation: Some(CancellationToken::new()),
        };
        assert!(emitter.emit(FttsProgressEvent::new(
            FTTS_PROGRESS_KIND_UNIT,
            FTTS_PROGRESS_STAGE_FRAMES,
        )));
        let batch_emitter = VoiceProgressEmitter {
            callback: None,
            ctx: std::ptr::null_mut(),
            voice_index: 0,
            cancellation: CancellationToken::new(),
        };
        batch_emitter.emit(FttsProgressEvent::new(
            FTTS_PROGRESS_KIND_STAGE_FINISHED,
            FTTS_PROGRESS_STAGE_SYNTHESIS,
        ));
    }

    #[test]
    fn streaming_refuses_a_null_packet_callback_before_touching_inputs() {
        // SAFETY: this deliberately supplies nulls to exercise the ABI's checked
        // refusal path; the function rejects the optional callback before reading any
        // of the other pointers.
        let status = unsafe {
            ftts_synthesize_streaming(
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                0,
                1,
                None,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(status, 1);
        assert!(last_error().contains("null packet callback"));
    }

    #[test]
    fn packet_callback_cancellation_stops_the_sink_immediately() {
        unsafe extern "C" fn cancel(
            ctx: *mut std::ffi::c_void,
            _samples: *const f32,
            _len: usize,
            frame_index: u64,
        ) -> i32 {
            // SAFETY: the test passes a live, uniquely borrowed `u64` for this
            // synchronous invocation.
            #[allow(unsafe_code)]
            unsafe {
                *ctx.cast::<u64>() = frame_index;
            }
            1
        }

        let cancellation = CancellationToken::new();
        let mut observed_frame = u64::MAX;
        let mut sink = CallbackSink {
            on_packet: cancel,
            ctx: std::ptr::from_mut(&mut observed_frame).cast(),
            cancellation: cancellation.clone(),
            frames_delivered: 7,
        };

        let error = ftts_cli::synth::PcmPacketSink::deliver(&mut sink, &[0.0; 16], 2)
            .expect_err("a callback cancellation must end delivery");
        assert!(matches!(error, ftts_cli::FttsError::Cancelled(_)));
        assert_eq!(observed_frame, 7);
        assert_eq!(sink.frames_delivered, 9);
        assert!(cancellation.is_cancelled());
    }

    #[test]
    fn native_cancel_stops_the_next_packet_without_invoking_the_callback() {
        unsafe extern "C" fn count(
            ctx: *mut c_void,
            _samples: *const f32,
            _len: usize,
            _frame: u64,
        ) -> i32 {
            // SAFETY: the synchronous callback receives a uniquely borrowed counter.
            unsafe { *ctx.cast::<usize>() += 1 };
            0
        }

        let handle = ftts_cancellation_new();
        assert!(!handle.is_null());
        // SAFETY: the allocation remains live until the scoped thread has joined.
        let shared = unsafe { &*handle };
        let mut calls = 0_usize;
        let mut sink = CallbackSink {
            on_packet: count,
            ctx: std::ptr::from_mut(&mut calls).cast(),
            cancellation: shared.token.clone(),
            frames_delivered: 0,
        };
        std::thread::scope(|scope| {
            scope.spawn(|| {
                // SAFETY: the shared handle outlives this call and cancellation is atomic.
                unsafe { ftts_cancellation_request(shared) };
            });
        });
        let error = ftts_cli::synth::PcmPacketSink::deliver(&mut sink, &[0.0], 1)
            .expect_err("an external cancellation must stop pending audio delivery");
        assert!(matches!(error, ftts_cli::FttsError::Cancelled(_)));
        assert_eq!(calls, 0);
        assert_eq!(sink.frames_delivered, 0);
        // SAFETY: all users have returned, and the handle is freed exactly once.
        unsafe { ftts_cancellation_free(handle) };
    }

    #[test]
    fn every_preset_is_exactly_one_speaker_vector() {
        for (name, _, bytes) in PRESET_VOICES {
            assert_eq!(bytes.len(), SPEAKER_WIDTH * 4, "{name}");
        }
    }

    #[test]
    fn presets_json_is_valid_and_complete() {
        // SAFETY-free: call through the public ABI surface on this thread.
        let raw = ftts_presets_json();
        assert!(!raw.is_null());
        // SAFETY: the pointer is the static CString this crate just built.
        #[allow(unsafe_code)]
        let json = unsafe { CStr::from_ptr(raw) }.to_str().unwrap();
        let parsed: serde_json::Value = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.as_array().unwrap().len(), PRESET_VOICES.len());
    }

    #[test]
    fn preset_vector_round_trips_and_rejects_unknown_names() {
        let name = CString::new("matt").unwrap();
        let mut out = vec![0.0_f32; SPEAKER_WIDTH];
        // SAFETY: `name` is a live NUL-terminated CString, and `out` is a live buffer of exactly
        // SPEAKER_WIDTH floats — the width this entry point contracts to fill.
        assert_eq!(
            unsafe { ftts_preset_vector(name.as_ptr(), out.as_mut_ptr()) },
            0
        );
        assert!(
            out.iter().any(|v| *v != 0.0),
            "vector should be non-trivial"
        );

        let missing = CString::new("nobody").unwrap();
        // SAFETY: as above; an unknown name is a value error, not a pointer error, so the same
        // liveness argument holds on the failing path.
        assert_eq!(
            unsafe { ftts_preset_vector(missing.as_ptr(), out.as_mut_ptr()) },
            1
        );
        // SAFETY: reading the thread-local error string this crate owns.
        #[allow(unsafe_code)]
        let message = unsafe { CStr::from_ptr(ftts_last_error_message()) }
            .to_str()
            .unwrap();
        assert!(message.contains("nobody"), "{message}");
    }

    #[test]
    fn failing_buffer_abis_clear_their_output_slots() {
        let text = CString::new("hello").unwrap();
        let speaker = [0.0_f32; SPEAKER_WIDTH];
        let input = [0.0_f32; 8];
        let mut pcm = std::ptr::dangling_mut::<f32>();
        let mut len = usize::MAX;

        // SAFETY: the input and output pointers are live for each call. A null engine is
        // deliberately supplied to exercise the value-error path before any model access.
        let synth_code = unsafe {
            ftts_synthesize(
                std::ptr::null_mut(),
                text.as_ptr(),
                speaker.as_ptr(),
                speaker.len(),
                0,
                &raw mut pcm,
                &raw mut len,
            )
        };
        assert_eq!(synth_code, 1);
        assert!(pcm.is_null());
        assert_eq!(len, 0);

        pcm = std::ptr::dangling_mut::<f32>();
        // SAFETY: as above; `input` is a live slice and the output slot is writable.
        let denoise_code =
            unsafe { ftts_denoise(std::ptr::null(), input.as_ptr(), input.len(), &raw mut pcm) };
        assert_eq!(denoise_code, 1);
        assert!(pcm.is_null());
    }

    #[test]
    fn open_refuses_a_missing_model_directory_with_a_message() {
        let dir = CString::new("/nonexistent/franken-model").unwrap();
        // SAFETY: `dir` is a live NUL-terminated CString for the whole call.
        let engine = unsafe { ftts_engine_open(dir.as_ptr()) };
        assert!(engine.is_null());
        // SAFETY: reading the thread-local error string this crate owns and keeps alive.
        #[allow(unsafe_code)]
        let message = unsafe { CStr::from_ptr(ftts_last_error_message()) }
            .to_str()
            .unwrap();
        assert!(!message.is_empty());
        // SAFETY: closing a null handle is explicitly a no-op, which is what is being asserted.
        unsafe { ftts_engine_close(engine) };
    }

    /// Every ABI route must use the explicit language, including Auto's shorter
    /// header and a later return to English on the same resident engine.
    #[cfg(feature = "ultra-tests")]
    #[test]
    fn language_conditioning_matches_direct_synthesis_across_all_abi_routes() {
        let dir = std::env::var_os("FTTS_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                #[allow(deprecated)]
                std::env::home_dir().map(|home| home.join(".cache/franken_tts/model"))
            });
        let Some(dir) = dir.filter(|dir| dir.join("vocab.json").is_file()) else {
            eprintln!(
                "receipt: {{\"test\":\"ffi_language_routes\",\"outcome\":\"skipped\",\"reason\":\"model directory unavailable\"}}"
            );
            return;
        };
        let c_dir = CString::new(dir.to_str().unwrap()).unwrap();
        // SAFETY: the model directory is a live NUL-terminated string.
        let engine = unsafe { ftts_engine_open(c_dir.as_ptr()) };
        assert!(!engine.is_null(), "open failed: {}", last_error());
        let mut speaker = vec![0.0; SPEAKER_WIDTH];
        // SAFETY: the preset name is static and the output has the required width.
        assert_eq!(
            unsafe { ftts_preset_vector(c"matt".as_ptr(), speaker.as_mut_ptr()) },
            0
        );
        let text = c"Bonjour.";
        const SEED: u64 = 4711;

        unsafe extern "C" fn record_packet(
            ctx: *mut c_void,
            samples: *const f32,
            len: usize,
            _frame_index: u64,
        ) -> i32 {
            // SAFETY: the caller keeps the mutex alive for this synchronous call;
            // the packet slice is borrowed only for the callback's duration.
            let (output, samples) = unsafe {
                (
                    &*ctx.cast::<std::sync::Mutex<Vec<f32>>>(),
                    std::slice::from_raw_parts(samples, len),
                )
            };
            output.lock().unwrap().extend_from_slice(samples);
            0
        }

        fn assert_pcm_equal(actual: &[f32], expected: &[f32], route: &str) {
            assert_eq!(actual.len(), expected.len(), "{route}: sample count");
            let mismatch = actual
                .iter()
                .zip(expected)
                .position(|(a, b)| a.to_bits() != b.to_bits());
            assert_eq!(mismatch, None, "{route}: first divergent sample");
        }

        for language in [
            SynthesisLanguage::English,
            SynthesisLanguage::Auto,
            SynthesisLanguage::French,
            SynthesisLanguage::English,
        ] {
            let language_name = CString::new(language.as_str()).unwrap();
            // SAFETY: both pointers are live, and every engine call is serialized.
            assert_eq!(
                unsafe { ftts_engine_set_language(engine, language_name.as_ptr()) },
                0
            );
            let expected = {
                // SAFETY: no ABI call mutates the engine while this shared borrow lives.
                let native = unsafe { &*engine };
                let request = SynthesisRequest::new("Bonjour.").with_language(language);
                synthesize(
                    &native.loaded,
                    &native.engine,
                    &request,
                    &VoiceConditioning::XVector(speaker.clone()),
                    SEED,
                    &CancellationToken::new(),
                    &|_event: ftts_core::SynthesisEvent| {},
                    4,
                    None,
                    None,
                )
                .and_then(SynthesizedAudio::into_complete)
                .unwrap()
                .pcm
            };
            assert!(!expected.is_empty(), "{language}: no direct-synthesis PCM");

            let mut pcm = std::ptr::null_mut();
            let mut len = 0;
            // SAFETY: the text/speaker/output slots remain live throughout the call.
            assert_eq!(
                unsafe {
                    ftts_synthesize(
                        engine,
                        text.as_ptr(),
                        speaker.as_ptr(),
                        speaker.len(),
                        SEED,
                        &raw mut pcm,
                        &raw mut len,
                    )
                },
                0,
                "{language}: {}",
                last_error()
            );
            // SAFETY: the successful call owns exactly this output buffer.
            let whole = unsafe { std::slice::from_raw_parts(pcm, len) };
            assert_pcm_equal(whole, &expected, "whole buffer");
            // SAFETY: release the returned pair exactly once.
            unsafe { ftts_pcm_free(pcm, len) };

            let streamed = std::sync::Mutex::new(Vec::<f32>::new());
            // SAFETY: the callback/context pair and inputs remain live for the call.
            assert_eq!(
                unsafe {
                    ftts_synthesize_streaming(
                        engine,
                        text.as_ptr(),
                        speaker.as_ptr(),
                        speaker.len(),
                        SEED,
                        4,
                        Some(record_packet),
                        (&raw const streamed).cast_mut().cast(),
                    )
                },
                0,
                "{language}: {}",
                last_error()
            );
            assert_pcm_equal(&streamed.lock().unwrap(), &expected, "streaming");

            let batch = BatchReceipt::default();
            // SAFETY: one live speaker row and the existing synchronous batch callback.
            assert_eq!(
                unsafe {
                    ftts_synthesize_many_with_progress(
                        engine,
                        text.as_ptr(),
                        speaker.as_ptr(),
                        speaker.len(),
                        1,
                        SEED,
                        None,
                        Some(record_voice_result),
                        (&raw const batch).cast_mut().cast(),
                    )
                },
                0,
                "{language}: {}",
                last_error()
            );
            let outputs = batch.outputs.lock().unwrap();
            assert_eq!(outputs.len(), 1);
            assert_pcm_equal(&outputs[0].1, &expected, "multi-voice");
        }
        // SAFETY: the live engine has no outstanding callbacks and is closed once.
        unsafe { ftts_engine_close(engine) };
    }

    /// Model-gated end-to-end smoke: open, synthesize a word, free, close.
    #[cfg(feature = "ultra-tests")]
    #[test]
    fn synthesizes_through_the_c_abi_when_the_model_is_present() {
        #[allow(deprecated)]
        let Some(dir) = std::env::home_dir().map(|home| home.join(".cache/franken_tts/model"))
        else {
            eprintln!("SKIP-AS-SUCCESS: no home dir");
            return;
        };
        if !dir.join("vocab.json").is_file() {
            eprintln!("SKIP-AS-SUCCESS: model not present; FFI e2e needs the real model");
            return;
        }
        let c_dir = CString::new(dir.to_str().unwrap()).unwrap();
        // SAFETY: `c_dir` is a live NUL-terminated CString naming a directory that exists.
        let events = std::sync::Mutex::new(Vec::<FttsProgressEvent>::new());
        let context = (&raw const events).cast_mut().cast();
        let engine = unsafe {
            ftts_engine_open_with_progress(c_dir.as_ptr(), Some(record_progress), context)
        };
        assert!(!engine.is_null(), "open failed: {}", last_error());
        {
            let observed = events.lock().unwrap();
            for stage in [
                FTTS_PROGRESS_STAGE_MODEL_BUNDLE,
                FTTS_PROGRESS_STAGE_MODEL_WEIGHTS,
                FTTS_PROGRESS_STAGE_RUNTIME,
            ] {
                assert!(
                    observed.iter().any(|event| {
                        event.kind == FTTS_PROGRESS_KIND_STAGE_FINISHED && event.stage == stage
                    }),
                    "missing completed load stage {stage}: {observed:?}"
                );
            }
        }
        events.lock().unwrap().clear();
        let mut speaker = vec![0.0_f32; SPEAKER_WIDTH];
        let matt = CString::new("matt").unwrap();
        // SAFETY: live CString name, and `speaker` holds exactly SPEAKER_WIDTH floats.
        assert_eq!(
            unsafe { ftts_preset_vector(matt.as_ptr(), speaker.as_mut_ptr()) },
            0
        );
        let text = CString::new("Hi.").unwrap();
        let mut pcm: *mut f32 = std::ptr::null_mut();
        let mut len = 0_usize;
        // SAFETY: `engine` is a non-null handle from a successful open; `text` is a live CString;
        // `speaker` holds SPEAKER_WIDTH floats and its length is passed alongside; `pcm` and `len`
        // are live out-parameters this call writes and the caller frees below.
        let code = unsafe {
            ftts_synthesize_with_progress(
                engine,
                text.as_ptr(),
                speaker.as_ptr(),
                SPEAKER_WIDTH,
                0,
                Some(record_progress),
                context,
                &raw mut pcm,
                &raw mut len,
            )
        };
        assert_eq!(code, 0, "synthesize failed: {}", last_error());
        assert!(len > 0 && !pcm.is_null());
        // SAFETY: `pcm` is the successful owned result and remains live until the
        // matching free below. Retain a reference copy to prove the shared-plan batch
        // is not merely self-consistent but bit-identical to the ordinary ABI path.
        #[allow(unsafe_code)]
        let single_pcm = unsafe { std::slice::from_raw_parts(pcm, len).to_vec() };
        let observed = events.lock().unwrap();
        assert!(
            observed.iter().any(|event| {
                event.kind == FTTS_PROGRESS_KIND_UNIT
                    && event.stage == FTTS_PROGRESS_STAGE_FRAMES
                    && event.current > 0
            }),
            "missing frame progress: {observed:?}"
        );
        assert!(
            observed.iter().any(|event| {
                event.kind == FTTS_PROGRESS_KIND_UNIT
                    && event.stage == FTTS_PROGRESS_STAGE_CODEC
                    && event.current > 0
                    && event.detail > 0
            }),
            "missing codec packet progress: {observed:?}"
        );
        // pbrj.2: the single-voice stream is ordered and terminates exactly once.
        // The codec worker drains concurrently, so packets MAY follow the terminal
        // event, but nothing else may; generation events all precede it.
        assert_eq!(
            observed
                .iter()
                .filter(|event| {
                    event.kind == FTTS_PROGRESS_KIND_STAGE_FINISHED
                        && event.stage == FTTS_PROGRESS_STAGE_SYNTHESIS
                })
                .count(),
            1,
            "exactly one terminal event expected: {observed:?}"
        );
        let terminal_pos = observed
            .iter()
            .position(|event| {
                event.kind == FTTS_PROGRESS_KIND_STAGE_FINISHED
                    && event.stage == FTTS_PROGRESS_STAGE_SYNTHESIS
            })
            .expect("terminal asserted above");
        assert!(
            observed[..terminal_pos]
                .iter()
                .any(|event| event.kind == FTTS_PROGRESS_KIND_ADMISSION),
            "admission must precede the terminal: {observed:?}"
        );
        let started_pos = observed
            .iter()
            .position(|event| {
                event.kind == FTTS_PROGRESS_KIND_STAGE_STARTED
                    && event.stage == FTTS_PROGRESS_STAGE_SYNTHESIS
            })
            .expect("synthesis stage must start: {observed:?}");
        let first_frame_pos = observed
            .iter()
            .position(|event| event.stage == FTTS_PROGRESS_STAGE_FRAMES)
            .expect("frame progress asserted above");
        assert!(
            started_pos < first_frame_pos && first_frame_pos < terminal_pos,
            "stage start < frame work < terminal required: {observed:?}"
        );
        assert!(
            observed[terminal_pos + 1..]
                .iter()
                .all(|event| event.stage == FTTS_PROGRESS_STAGE_CODEC),
            "only codec drain may follow the terminal: {:?}",
            &observed[terminal_pos + 1..]
        );
        let ascending = |stage: u32, label: &str| {
            let currents: Vec<u64> = observed
                .iter()
                .filter(|event| event.kind == FTTS_PROGRESS_KIND_UNIT && event.stage == stage)
                .map(|event| event.current)
                .collect();
            assert!(
                currents.windows(2).all(|pair| pair[0] < pair[1]),
                "{label} currents must strictly ascend: {currents:?}"
            );
        };
        ascending(FTTS_PROGRESS_STAGE_FRAMES, "frame");
        ascending(FTTS_PROGRESS_STAGE_CODEC, "codec");
        drop(observed);
        // SAFETY: `pcm`/`len` are exactly the buffer this crate allocated in the call above, freed
        // once; `engine` is the handle from the matching open, closed once.
        unsafe { ftts_pcm_free(pcm, len) };

        let receipt = BatchReceipt::default();
        let mut speakers = speaker.clone();
        speakers.extend_from_slice(&speaker);
        let batch_context = (&raw const receipt).cast_mut().cast();
        let batch_started = std::time::Instant::now();
        // SAFETY: the engine and text remain live; the flat matrix has exactly two
        // complete speaker rows; both callbacks copy borrowed data synchronously.
        let batch_code = unsafe {
            ftts_synthesize_many_with_progress(
                engine,
                text.as_ptr(),
                speakers.as_ptr(),
                speakers.len(),
                2,
                0,
                Some(record_voice_progress),
                Some(record_voice_result),
                batch_context,
            )
        };
        let batch_elapsed = batch_started.elapsed();
        assert_eq!(
            batch_code,
            0,
            "multi-voice synthesis failed: {}",
            last_error()
        );
        let mut outputs = receipt.outputs.lock().unwrap();
        outputs.sort_by_key(|(index, _, _)| *index);
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0].0, 0);
        assert_eq!(outputs[1].0, 1);
        assert_eq!(
            outputs[0].1, single_pcm,
            "prepared and ordinary paths differ"
        );
        assert_eq!(outputs[0].1, outputs[1].1, "same voice and seed must match");
        for (_, pcm, profile) in outputs.iter() {
            assert!(!pcm.is_empty());
            assert!(serde_json::from_str::<serde_json::Value>(profile).is_ok());
        }
        eprintln!(
            "VOICE-LAB-RECEIPT shared_prefix_env={:?} voices=2 elapsed_ms={:.3} profiles={}",
            std::env::var("FTTS_VOICE_LAB_SHARED_PREFIX").ok(),
            batch_elapsed.as_secs_f64() * 1_000.0,
            serde_json::to_string(
                &outputs
                    .iter()
                    .map(|(index, _, profile)| (index, profile))
                    .collect::<Vec<_>>()
            )
            .expect("receipt JSON")
        );
        drop(outputs);
        let progress = receipt.progress.lock().unwrap();
        for voice_index in 0..2 {
            assert!(progress.iter().any(|(index, event)| {
                *index == voice_index
                    && event.kind == FTTS_PROGRESS_KIND_UNIT
                    && event.stage == FTTS_PROGRESS_STAGE_FRAMES
                    && event.current > 0
            }));
        }
        drop(progress);
        // pbrj.2 callback lifetime: callbacks are synchronous inside ABI calls, so
        // after close returns, no further event may ever be recorded.
        let events_before_close = events.lock().unwrap().len();
        // SAFETY: as above — one close for one successful open.
        unsafe { ftts_engine_close(engine) };
        assert_eq!(
            events.lock().unwrap().len(),
            events_before_close,
            "no callback may fire after the engine is closed"
        );
    }

    #[test]
    fn preset_vector_initializes_output_and_preserves_tail_and_failed_calls() {
        use std::mem::MaybeUninit;

        const TAIL: usize = 3;
        let sentinel = 12345.25_f32;
        for &(name, _, bytes) in PRESET_VOICES {
            let name = CString::new(name).unwrap();
            let mut output = vec![MaybeUninit::<f32>::uninit(); SPEAKER_WIDTH + TAIL];
            for slot in &mut output[SPEAKER_WIDTH..] {
                slot.write(sentinel);
            }
            // SAFETY: the name is live and the aligned, disjoint output has the
            // required writable width. Its prefix intentionally starts uninitialized.
            assert_eq!(
                unsafe { ftts_preset_vector(name.as_ptr(), output.as_mut_ptr().cast::<f32>()) },
                0,
                "{name:?}"
            );
            let mut expected: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| u32::from_le_bytes(*chunk))
                .collect();
            expected.extend(std::iter::repeat_n(sentinel.to_bits(), TAIL));
            // SAFETY: successful export initialized the complete prefix; each
            // tail cell was initialized before the call and must remain untouched.
            let actual: Vec<u32> = output
                .iter()
                .map(|slot| unsafe { slot.assume_init() }.to_bits())
                .collect();
            assert_eq!(actual, expected, "{name:?}");

            // SAFETY: the same initialized allocation is writable; an unknown
            // name is rejected before the function writes any output element.
            assert_eq!(
                unsafe {
                    ftts_preset_vector(c"not-a-preset".as_ptr(), output.as_mut_ptr().cast::<f32>())
                },
                1
            );
            // SAFETY: every cell was already initialized by the successful call
            // or its canary setup; failure must preserve those exact contents.
            let after_error: Vec<u32> = output
                .iter()
                .map(|slot| unsafe { slot.assume_init() }.to_bits())
                .collect();
            assert_eq!(
                after_error, expected,
                "failed call changed output for {name:?}"
            );
        }
    }

    #[test]
    fn video_rgb_output_initializes_only_frame_bytes() {
        use std::mem::MaybeUninit;

        let pcm = vec![0.0_f32; 801];
        let label = CString::new("output").unwrap();
        let reference = ftts_video::FrameRenderer::new(pcm.clone(), 24_000, "output").unwrap();
        let bytes = ftts_video::WIDTH * ftts_video::HEIGHT * 3;
        let mut expected = vec![0; bytes];
        reference.render_into(0, &mut expected);
        let mut output = vec![MaybeUninit::<u8>::uninit(); bytes + 9];
        for byte in &mut output[bytes..] {
            byte.write(0xa7);
        }
        // SAFETY: inputs and output storage stay live. The prefix is read only
        // after successful initialization, and the handle is closed exactly once.
        unsafe {
            let renderer = ftts_video_open(pcm.as_ptr(), pcm.len(), 24_000, label.as_ptr());
            assert!(!renderer.is_null(), "{}", last_error());
            let out = output.as_mut_ptr().cast::<u8>();
            assert_eq!(ftts_video_render_frame(renderer, 0, out), 0);
            let actual = std::slice::from_raw_parts(out, output.len());
            assert_eq!(&actual[..bytes], expected.as_slice());
            assert_eq!(&actual[bytes..], &[0xa7; 9]);
            let before_error = actual.to_vec();
            assert_eq!(ftts_video_render_frame(renderer, usize::MAX, out), 1);
            assert_eq!(std::slice::from_raw_parts(out, output.len()), before_error);
            ftts_video_close(renderer);
        }
    }

    #[test]
    fn video_bgra_outputs_initialize_pixels_and_preserve_padding_and_tails() {
        use std::mem::MaybeUninit;

        let pcm = vec![0.0_f32; 801];
        let label = CString::new("output").unwrap();
        let reference = ftts_video::FrameRenderer::new(pcm.clone(), 24_000, "output").unwrap();
        let row_bytes = ftts_video::WIDTH * 4;
        let stride = row_bytes + 13;
        let bytes = stride * ftts_video::HEIGHT;
        let mut expected = vec![0x6d; bytes + 11];
        reference.render_into_bgra(0, &mut expected[..bytes], stride);

        for windowed in [false, true] {
            let mut output = vec![MaybeUninit::<u8>::uninit(); bytes + 11];
            for row in 0..ftts_video::HEIGHT {
                for byte in &mut output[row * stride + row_bytes..(row + 1) * stride] {
                    byte.write(0x6d);
                }
            }
            for byte in &mut output[bytes..] {
                byte.write(0x6d);
            }
            // SAFETY: inputs and writable output remain disjoint and live. Only
            // padding/tail begin initialized; successful rendering fills the pixels.
            unsafe {
                let renderer = if windowed {
                    ftts_video_open_windowed(pcm.len(), 24_000, label.as_ptr())
                } else {
                    ftts_video_open(pcm.as_ptr(), pcm.len(), 24_000, label.as_ptr())
                };
                assert!(!renderer.is_null(), "{}", last_error());
                let (mut offset, mut count) = (0, 0);
                assert_eq!(
                    ftts_video_frame_window(renderer, 0, &raw mut offset, &raw mut count),
                    0
                );
                let window = &pcm[offset..offset + count];
                let out = output.as_mut_ptr().cast::<u8>();
                let render = |frame, row_stride| {
                    if windowed {
                        ftts_video_render_window_bgra(
                            renderer,
                            frame,
                            window.as_ptr(),
                            count,
                            out,
                            row_stride,
                        )
                    } else {
                        ftts_video_render_frame_bgra(renderer, frame, out, row_stride)
                    }
                };
                assert_eq!(render(0, stride), 0);
                assert_eq!(std::slice::from_raw_parts(out, output.len()), expected);
                // Invalid frame/stride values are rejected before output access,
                // including a stride whose advertised buffer size cannot exist.
                for (frame, bad_stride) in
                    [(usize::MAX, stride), (0, row_bytes - 1), (0, usize::MAX)]
                {
                    assert_eq!(render(frame, bad_stride), 1);
                    assert_eq!(std::slice::from_raw_parts(out, output.len()), expected);
                }
                ftts_video_close(renderer);
            }
        }
    }

    #[test]
    fn windowed_video_abi_matches_owned_frames_and_refuses_short_windows() {
        let pcm: Vec<f32> = (0..1601)
            .map(|i| ((i * 5 % 19) - 9) as f32 / 16.0)
            .collect();
        let label = CString::new("window").unwrap();
        let stride = ftts_video::WIDTH * 4 + 8;
        let owned = ftts_video::FrameRenderer::new(pcm.clone(), 24_000, "window").unwrap();
        // SAFETY: valid label and caller-owned buffers. The handle stays live through all calls.
        unsafe {
            let handle = ftts_video_open_windowed(pcm.len(), 24_000, label.as_ptr());
            assert!(!handle.is_null(), "{}", last_error());
            assert_eq!(ftts_video_frame_count(handle), 3);
            let mut expected = vec![0x6d; stride * ftts_video::HEIGHT];
            let mut actual = expected.clone();
            for frame in [1, 2] {
                let (mut offset, mut count) = (0, 0);
                assert_eq!(
                    ftts_video_frame_window(handle, frame, &raw mut offset, &raw mut count),
                    0
                );
                let window = &pcm[offset..offset + count];
                assert_eq!(count, if frame == 1 { 801 } else { 1 });
                assert_eq!(
                    ftts_video_render_window_bgra(
                        handle,
                        frame,
                        window.as_ptr(),
                        count - 1,
                        actual.as_mut_ptr(),
                        stride
                    ),
                    1
                );
                assert!(
                    actual == expected,
                    "a short window must not touch the target"
                );
                owned.render_into_bgra(frame, &mut expected, stride);
                assert_eq!(
                    ftts_video_render_window_bgra(
                        handle,
                        frame,
                        window.as_ptr(),
                        count,
                        actual.as_mut_ptr(),
                        stride
                    ),
                    0
                );
                assert!(
                    actual == expected,
                    "owned and windowed BGRA (including padding) must match"
                );
            }
            let (mut offset, mut count) = (7, 11);
            assert_eq!(
                ftts_video_frame_window(handle, 3, &raw mut offset, &raw mut count),
                1
            );
            assert_eq!((offset, count), (7, 11));
            assert_eq!(
                ftts_video_render_frame_bgra(handle, 1, actual.as_mut_ptr(), stride),
                1
            );
            ftts_video_close(handle);
        }
    }

    #[test]
    fn video_renderer_round_trips_through_the_abi() {
        let pcm: Vec<f32> = (0..24_000).map(|i| (i as f32 * 0.01).sin() * 0.4).collect();
        let label = CString::new("matt").unwrap();
        // SAFETY: `pcm` is a live Vec whose length is passed alongside it, and `label` is a live
        // NUL-terminated CString; both outlive the call.
        let renderer = unsafe { ftts_video_open(pcm.as_ptr(), pcm.len(), 24_000, label.as_ptr()) };
        assert!(!renderer.is_null(), "{}", last_error());
        // SAFETY: `renderer` is a non-null handle from the open above.
        let frames = unsafe { ftts_video_frame_count(renderer) };
        assert_eq!(frames, 30, "one second at 30 fps");
        // Sized in RGB24, matching `ftts_video_render_frame`'s contract. The BGRA32 entry point is
        // a separate function with its own stride parameter; do not conflate the two here.
        let mut rgb = vec![0u8; (ftts_video_width() * ftts_video_height() * 3) as usize];
        // SAFETY: live renderer, and `rgb` is exactly width * height * 3 bytes as contracted.
        assert_eq!(
            unsafe { ftts_video_render_frame(renderer, 0, rgb.as_mut_ptr()) },
            0
        );
        assert!(rgb.iter().any(|&b| b != 0), "frame should not be black");
        // SAFETY: a past-the-end index is a value error the callee rejects before it
        // touches `out`, so the buffer contract is unchanged.
        assert_eq!(
            unsafe { ftts_video_render_frame(renderer, frames, rgb.as_mut_ptr()) },
            1,
            "past-the-end frame must refuse"
        );
        let mut one_byte = 0_u8;
        // SAFETY: the hostile stride is rejected before the callee constructs a slice or
        // touches the one-byte output. The live renderer/frame satisfy the other preconditions.
        assert_eq!(
            unsafe { ftts_video_render_frame_bgra(renderer, 0, &raw mut one_byte, usize::MAX,) },
            1,
            "overflowing BGRA geometry must be rejected"
        );
        // SAFETY: one close for one successful open, with no render in flight.
        unsafe { ftts_video_close(renderer) };
    }

    fn last_error() -> String {
        // SAFETY: reading the thread-local error string this crate owns; it is always a valid
        // NUL-terminated buffer, empty before any failure, and never freed while borrowed here.
        #[allow(unsafe_code)]
        unsafe { CStr::from_ptr(ftts_last_error_message()) }
            .to_string_lossy()
            .into_owned()
    }
}

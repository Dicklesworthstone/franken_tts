//! Bounded, single-utterance text input for the native streaming ABI.
//!
//! The feed owns only UTF-8 input and cancellation. A blocking synthesis call owns
//! the model session on its stack; no engine, voice or borrowed callback outlives
//! that call. Inbox locks never cover tokenization, model work or PCM callbacks.

use std::collections::VecDeque;
use std::ffi::{CString, c_void};
use std::sync::{Condvar, Mutex, TryLockError};
use std::time::{Duration, Instant};

use ftts_cli::FttsError;
use ftts_cli::synth::{
    BatchSynthesisRequest, MAX_LIVE_TEXT_CHUNK_BYTES, PcmPacketSink, QwenLiveContext,
    QwenLiveSession, VoiceConditioning,
};
use ftts_core::admission::StopReason;
use ftts_core::batching::{BatchSchedulerConfig, StreamId, StreamStatus};
use ftts_core::{CancellationToken, GenerationError, SynthesisLanguage, SynthesisRequest};
use ftts_model_qwen::tokenizer::QwenTokenizer;

use super::{
    CallbackSink, FTTS_SYNTH_CANCELLED, FttsEngine, FttsPacketFn, FttsVoice, SPEAKER_WIDTH,
    guarded, set_error,
};

/// Retry the entire append after the consumer makes space. No bytes were accepted.
pub const FTTS_TEXT_FEED_FULL: i32 = 2;
/// Maximum bytes queued in one native feed, and separately in its withheld suffix.
pub const FTTS_TEXT_FEED_MAX_BYTES: usize = MAX_LIVE_TEXT_CHUNK_BYTES;
/// Maximum number of queued fragments; empty appends consume no slots.
pub const FTTS_TEXT_FEED_MAX_PARTS: usize = 256;
const INPUT_POLL: Duration = Duration::from_millis(10);
const PARTS_PER_STEP: usize = 16;

#[derive(Default)]
struct FeedState {
    parts: VecDeque<String>,
    bytes: usize,
    finished: bool,
    claimed: bool,
    closed: bool,
}

/// Thread-safe, bounded input for exactly one blocking text-stream synthesis call.
pub struct FttsTextFeed {
    state: Mutex<FeedState>,
    changed: Condvar,
    cancellation: CancellationToken,
    max_bytes: usize,
    max_parts: usize,
}

#[derive(Debug, PartialEq, Eq)]
enum FeedError {
    Full,
    Cancelled,
    Invalid(&'static str),
}

impl FeedError {
    fn status(self) -> i32 {
        let (status, message) = match self {
            Self::Full => (
                FTTS_TEXT_FEED_FULL,
                "text feed is full or busy; retry the entire append",
            ),
            Self::Cancelled => (FTTS_SYNTH_CANCELLED, "text feed was cancelled"),
            Self::Invalid(message) => (1, message),
        };
        set_error(message);
        status
    }
}

enum Input {
    Part(String),
    Finished,
    Pending,
}

impl FttsTextFeed {
    fn new(max_bytes: usize, max_parts: usize) -> Result<Self, FeedError> {
        if !(1..=FTTS_TEXT_FEED_MAX_BYTES).contains(&max_bytes)
            || !(1..=FTTS_TEXT_FEED_MAX_PARTS).contains(&max_parts)
        {
            return Err(FeedError::Invalid(
                "text feed capacity is outside the documented bounds",
            ));
        }
        Ok(Self {
            state: Mutex::new(FeedState::default()),
            changed: Condvar::new(),
            cancellation: CancellationToken::new(),
            max_bytes,
            max_parts,
        })
    }

    fn append(&self, text: &str) -> Result<(), FeedError> {
        if text.len() > self.max_bytes {
            return Err(FeedError::Invalid(
                "fragment exceeds this text feed's byte capacity",
            ));
        }
        if text.contains('\0') {
            return Err(FeedError::Invalid("text fragments must not contain NUL"));
        }
        // Admission never waits for another producer or the consumer. A contended
        // short critical section has exactly the same retry contract as a full inbox.
        let mut state = match self.state.try_lock() {
            Ok(state) => state,
            Err(TryLockError::WouldBlock) => return Err(FeedError::Full),
            Err(TryLockError::Poisoned(_)) => {
                return Err(FeedError::Invalid("text feed lock was poisoned"));
            }
        };
        if self.cancellation.is_cancelled() {
            return Err(FeedError::Cancelled);
        }
        if state.finished || state.closed {
            return Err(FeedError::Invalid("text feed is finished or closed"));
        }
        if text.is_empty() {
            return Ok(());
        }
        if state.parts.len() >= self.max_parts || text.len() > self.max_bytes - state.bytes {
            return Err(FeedError::Full);
        }
        state.parts.push_back(text.to_owned());
        state.bytes += text.len();
        drop(state);
        self.changed.notify_one();
        Ok(())
    }

    fn finish(&self) -> Result<(), FeedError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| FeedError::Invalid("text feed lock was poisoned"))?;
        if self.cancellation.is_cancelled() {
            return Err(FeedError::Cancelled);
        }
        if state.finished || state.closed {
            return Err(FeedError::Invalid(
                "text feed was already finished or closed",
            ));
        }
        // Finish has no queue slot: even a full feed can always be closed, and
        // the consumer observes this flag only after every accepted part.
        state.finished = true;
        drop(state);
        self.changed.notify_all();
        Ok(())
    }

    fn cancel(&self) {
        self.cancellation.cancel();
        self.changed.notify_all();
    }

    fn claim(&self) -> Result<FeedOwner<'_>, FttsError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| input_error("text feed lock was poisoned"))?;
        if state.claimed || state.closed {
            return Err(input_error("a text feed can be consumed only once"));
        }
        state.claimed = true;
        Ok(FeedOwner { feed: self })
    }

    fn next(&self) -> Result<Input, FttsError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| input_error("text feed lock was poisoned"))?;
        if let Some(part) = state.parts.pop_front() {
            state.bytes -= part.len();
            return Ok(Input::Part(part));
        }
        Ok(if state.finished {
            Input::Finished
        } else {
            Input::Pending
        })
    }

    fn wait(&self) -> Result<(), FttsError> {
        let state = self
            .state
            .lock()
            .map_err(|_| input_error("text feed lock was poisoned"))?;
        if state.parts.is_empty() && !state.finished && !self.cancellation.is_cancelled() {
            drop(
                self.changed
                    .wait_timeout(state, INPUT_POLL)
                    .map_err(|_| input_error("text feed lock was poisoned"))?,
            );
        }
        Ok(())
    }
}

struct FeedOwner<'a> {
    feed: &'a FttsTextFeed,
}

impl FeedOwner<'_> {
    /// Close admission atomically with the terminal input check. An append racing
    /// EOS is either refused or makes this result incomplete; it cannot be silently
    /// acknowledged and discarded by a successful synthesis.
    fn seal(&self, all_text_submitted: bool) -> bool {
        let mut state = self
            .feed
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let complete = all_text_submitted && state.finished && state.parts.is_empty();
        state.closed = true;
        state.parts.clear();
        state.bytes = 0;
        drop(state);
        self.feed.changed.notify_all();
        complete
    }
}

impl Drop for FeedOwner<'_> {
    fn drop(&mut self) {
        self.seal(false);
    }
}

fn input_error(message: impl Into<String>) -> FttsError {
    FttsError::Input(message.into())
}

fn check_cancelled(feed: &FttsTextFeed) -> Result<(), FttsError> {
    if feed.cancellation.is_cancelled() {
        Err(FttsError::Cancelled(
            "text-stream synthesis cancelled".to_owned(),
        ))
    } else {
        Ok(())
    }
}

/// The suffix is bounded independently of the inbox, including before ICL startup.
#[derive(Default)]
struct TextCoalescer {
    pending: String,
}

impl TextCoalescer {
    fn push(&mut self, part: &str) -> Result<(), FttsError> {
        if part.len() > FTTS_TEXT_FEED_MAX_BYTES - self.pending.len() {
            return Err(input_error(
                "unfinished text exceeds 65536 bytes; supply shorter complete clauses",
            ));
        }
        self.pending.push_str(part);
        Ok(())
    }

    fn ready_end(&self, tokenizer: &QwenTokenizer, finished: bool) -> usize {
        if finished {
            self.pending.len()
        } else {
            tokenizer.split_stable_prefix(&self.pending).0.len()
        }
    }

    fn consume(&mut self, end: usize) {
        self.pending.drain(..end);
    }
}

#[derive(Debug)]
struct CompletedSpeech {
    stop_reason: StopReason,
    frames: u64,
    samples: u64,
}

/// Keeps lifecycle tests independent of model weights while exercising the exact
/// production owner loop, including input ordering and the final acceptance fence.
trait TextSession {
    fn start(&mut self, text: &str, fresh: bool) -> Result<(), FttsError>;
    fn append(&mut self, text: &str) -> Result<(), FttsError>;
    fn finish(&mut self) -> Result<(), FttsError>;
    fn step(&mut self) -> Result<Option<CompletedSpeech>, FttsError>;
    fn awaiting_text(&self) -> bool;
}

fn run_feed(
    owner: &FeedOwner<'_>,
    tokenizer: &QwenTokenizer,
    minimum_initial_tokens: usize,
    session: &mut impl TextSession,
    initial_idle_limit: Duration,
) -> Result<CompletedSpeech, FttsError> {
    let feed = owner.feed;
    let mut text = TextCoalescer::default();
    let mut started = false;
    let mut input_finished = false;
    let mut finish_sent = false;
    let mut last_input = Instant::now();
    loop {
        check_cancelled(feed)?;
        // A continuously refilled inbox must not starve generation or cancellation.
        for _ in 0..PARTS_PER_STEP {
            match feed.next()? {
                Input::Part(part) => {
                    text.push(&part)?;
                    last_input = Instant::now();
                }
                Input::Finished => {
                    input_finished = true;
                    break;
                }
                Input::Pending => break,
            }
        }
        let end = text.ready_end(tokenizer, input_finished);
        if !started && end != 0 && !text.pending[..end].trim().is_empty() {
            let target_tokens = tokenizer
                .encode(&text.pending[..end])
                .map_err(|error| input_error(format!("text preparation failed: {error}")))?
                .len();
            if target_tokens >= minimum_initial_tokens || input_finished {
                // Short ICL input needs its terminal EOS/padding during reference
                // prefill. It is valid once the complete input is known.
                let fresh = input_finished && target_tokens < minimum_initial_tokens;
                session.start(&text.pending[..end], fresh)?;
                text.consume(end);
                started = true;
                finish_sent = fresh;
            }
        } else if started && end != 0 {
            session.append(&text.pending[..end])?;
            text.consume(end);
        }
        if input_finished && !started {
            return Err(input_error(
                "text feed finished without nonempty speech text",
            ));
        }
        if started && input_finished && !finish_sent {
            session.finish()?;
            finish_sent = true;
        }
        if started {
            if let Some(completed) = session.step()? {
                check_cancelled(feed)?;
                let complete_input = owner.seal(finish_sent && text.pending.is_empty());
                if !complete_input {
                    return Err(input_error(
                        "speech ended before all accepted text was submitted to the model and input finished",
                    ));
                }
                if completed.stop_reason != StopReason::EndOfSpeech {
                    return Err(input_error(
                        "speech reached its frame limit before end of speech",
                    ));
                }
                if completed.samples == 0 {
                    return Err(input_error("text-stream synthesis produced no audio"));
                }
                return Ok(completed);
            }
        } else if last_input.elapsed() >= initial_idle_limit {
            return Err(input_error(
                "text feed timed out waiting for a complete initial prefix",
            ));
        }
        if !started || session.awaiting_text() {
            feed.wait()?;
        }
    }
}

struct NativeTextSession<'context, 'model, 'voice, 'sink> {
    session: QwenLiveSession<'context, 'model>,
    voice: &'voice VoiceConditioning,
    sink: &'sink mut CallbackSink,
    language: SynthesisLanguage,
    seed: u64,
    packet_frames: usize,
    cancellation: CancellationToken,
    stream: Option<StreamId>,
}

impl TextSession for NativeTextSession<'_, '_, '_, '_> {
    fn start(&mut self, text: &str, fresh: bool) -> Result<(), FttsError> {
        let request = SynthesisRequest::new(text.to_owned()).with_language(self.language);
        let row = BatchSynthesisRequest {
            request: &request,
            voice: self.voice,
            seed: self.seed,
            cancellation: self.cancellation.clone(),
            packet_frames: self.packet_frames,
        };
        self.stream = Some(if fresh {
            self.session.admit(&row)?
        } else {
            self.session.admit_continuation(&row)?
        });
        Ok(())
    }

    fn append(&mut self, text: &str) -> Result<(), FttsError> {
        self.session
            .append_text(self.stream.expect("started stream"), text)
    }

    fn finish(&mut self) -> Result<(), FttsError> {
        self.session
            .finish_text(self.stream.expect("started stream"))
    }

    fn step(&mut self) -> Result<Option<CompletedSpeech>, FttsError> {
        let sink = &mut self.sink;
        let completions = self.session.step(|_, samples, frames| {
            sink.deliver(samples, frames)
                .map_err(|error| GenerationError::new(error.to_string()))
        })?;
        completions
            .into_iter()
            .next()
            .map(|completion| {
                let result = completion
                    .result
                    .map_err(|error| FttsError::Generic(error.to_string()))?;
                Ok(CompletedSpeech {
                    stop_reason: result.synthesis.stop_reason,
                    frames: result.synthesis.generated_frames,
                    samples: result.sample_count,
                })
            })
            .transpose()
    }

    fn awaiting_text(&self) -> bool {
        self.stream
            .is_some_and(|id| self.session.stream_status(id) == Some(StreamStatus::AwaitingText))
    }
}

fn initial_token_minimum(
    voice: &VoiceConditioning,
    tokenizer: &QwenTokenizer,
) -> Result<usize, FttsError> {
    let VoiceConditioning::Icl {
        transcript,
        codec_codes,
        ..
    } = voice
    else {
        return Ok(1);
    };
    let groups = ftts_model_qwen::codec::CODEC_GROUPS;
    if transcript.len() > ftts_core::transcript::MAX_TRANSCRIPT_BYTES
        || codec_codes.is_empty()
        || !codec_codes.len().is_multiple_of(groups)
        || (codec_codes.len() / groups) as u64 >= ftts_core::admission::MAX_CONTEXT_TOKENS
    {
        return Err(input_error("ICL reference exceeds the text-stream limits"));
    }
    let wrapped = ftts_model_qwen::prompt::wrap_reference_transcript(transcript);
    let ids = tokenizer
        .encode(&wrapped)
        .map_err(|error| input_error(format!("cannot tokenize reference transcript: {error}")))?;
    let reference = ftts_model_qwen::prompt::reference_text_ids(&ids)
        .map_err(|error| input_error(error.to_string()))?;
    ftts_model_qwen::prompt::icl_continuation_min_target_tokens(
        reference.len(),
        codec_codes.len() / groups,
    )
    .map(|minimum| minimum.max(1))
    .map_err(|error| input_error(error.to_string()))
}

#[allow(clippy::too_many_arguments)]
fn synthesize_feed(
    engine: &mut FttsEngine,
    feed: &FttsTextFeed,
    voice: &VoiceConditioning,
    seed: u64,
    packet_frames: usize,
    on_packet: FttsPacketFn,
    ctx: *mut c_void,
) -> i32 {
    let result = (|| {
        let owner = feed.claim()?;
        check_cancelled(feed)?;
        let tokenizer = engine.loaded.shared_tokenizer();
        let minimum = initial_token_minimum(voice, tokenizer)?;
        let context = QwenLiveContext::new(&engine.loaded);
        let session = context.session(
            &engine.engine,
            BatchSchedulerConfig {
                max_admitted_streams: 1,
                ..BatchSchedulerConfig::default()
            },
        )?;
        let mut sink = CallbackSink {
            on_packet,
            ctx,
            cancellation: feed.cancellation.clone(),
            frames_delivered: 0,
        };
        let mut native = NativeTextSession {
            session,
            voice,
            sink: &mut sink,
            language: engine.language,
            seed,
            packet_frames,
            cancellation: feed.cancellation.clone(),
            stream: None,
        };
        let began = Instant::now();
        let completed = run_feed(
            &owner,
            tokenizer,
            minimum,
            &mut native,
            ftts_core::DEFAULT_TEXT_STALL_TIMEOUT,
        )?;
        // The live session does not populate the one-shot facade's thread-local
        // timing profile. Publish measured values, never a previous utterance's data.
        let profile = serde_json::json!({
            "mode": "live_text",
            "total_ms": began.elapsed().as_secs_f64() * 1000.0,
            "frames": completed.frames,
            "samples": completed.samples,
        });
        Ok::<_, FttsError>(CString::new(profile.to_string()).expect("JSON has no NUL"))
    })();
    match result {
        _ if feed.cancellation.is_cancelled() => FTTS_SYNTH_CANCELLED,
        Ok(profile) => {
            engine.last_profile_json = profile;
            0
        }
        Err(FttsError::Cancelled(_)) => FTTS_SYNTH_CANCELLED,
        Err(error) => {
            set_error(error.to_string());
            1
        }
    }
}

/// Create a single-use feed with bounded queued bytes and fragments.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn ftts_text_feed_new(max_bytes: usize, max_parts: usize) -> *mut FttsTextFeed {
    guarded(std::ptr::null_mut(), || {
        match FttsTextFeed::new(max_bytes, max_parts) {
            Ok(feed) => Box::into_raw(Box::new(feed)),
            Err(error) => {
                error.status();
                std::ptr::null_mut()
            }
        }
    })
}

/// Try to append an entire UTF-8 fragment without waiting for queue capacity.
/// # Safety
/// The live feed and `len` readable bytes remain valid for this call. A null byte
/// pointer is allowed only for zero length. Concurrent append/finish/cancel is safe.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_text_feed_append(
    feed: *const FttsTextFeed,
    bytes: *const u8,
    len: usize,
) -> i32 {
    guarded(1, || {
        // SAFETY: the caller keeps this immutable, internally synchronized handle live.
        let Some(feed) = (unsafe { feed.as_ref() }) else {
            set_error("null text feed");
            return 1;
        };
        if len > feed.max_bytes || (bytes.is_null() && len != 0) {
            set_error("invalid text fragment pointer or length");
            return 1;
        }
        let bytes = if len == 0 {
            &[]
        } else {
            // SAFETY: bounded length and caller-provided readable buffer.
            unsafe { std::slice::from_raw_parts(bytes, len) }
        };
        let Ok(text) = std::str::from_utf8(bytes) else {
            set_error("text fragment is not UTF-8");
            return 1;
        };
        feed.append(text).map_or_else(FeedError::status, |()| 0)
    })
}

/// Finish input exactly once, after all previously accepted appends.
/// # Safety
/// `feed` is null or a live feed that remains valid until this call returns.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_text_feed_finish(feed: *const FttsTextFeed) -> i32 {
    guarded(1, || {
        // SAFETY: the caller keeps this internally synchronized handle live.
        match unsafe { feed.as_ref() } {
            Some(feed) => feed.finish().map_or_else(FeedError::status, |()| 0),
            None => {
                set_error("null text feed");
                1
            }
        }
    })
}

/// Cooperatively cancel a feed, before or during synthesis.
/// # Safety
/// `feed` is null or live until this call returns. Concurrent requests are safe.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_text_feed_cancel(feed: *const FttsTextFeed) {
    // SAFETY: cancellation is atomic; no allocation or caller callback is invoked.
    if let Some(feed) = unsafe { feed.as_ref() } {
        feed.cancel();
    }
}

/// Release a feed after every append/finish/cancel/synthesis call has returned.
/// # Safety
/// A non-null pointer came from `ftts_text_feed_new` and is freed exactly once.
/// Free is not an input-finish or cancellation operation.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_text_feed_free(feed: *mut FttsTextFeed) {
    if !feed.is_null() {
        // SAFETY: caller transfers sole ownership after all borrowers have returned.
        drop(unsafe { Box::from_raw(feed) });
    }
}

/// Block while text arrives and decoded PCM is delivered on this calling thread.
/// # Safety
/// Engine access is externally serialized. Feed, speaker, callback and context
/// remain valid throughout the call; callback PCM is borrowed only until return.
/// Callbacks must not reenter the engine, unwind or retain the sample pointer.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_synthesize_text_stream(
    engine: *mut FttsEngine,
    feed: *const FttsTextFeed,
    speaker: *const f32,
    speaker_len: usize,
    seed: u64,
    packet_frames: usize,
    on_packet: Option<FttsPacketFn>,
    ctx: *mut c_void,
) -> i32 {
    guarded(1, || {
        if engine.is_null()
            || feed.is_null()
            || speaker.is_null()
            || speaker_len != SPEAKER_WIDTH
            || !(1..=1024).contains(&packet_frames)
        {
            set_error("invalid engine, feed, speaker or packet size for text-stream synthesis");
            return 1;
        }
        let Some(on_packet) = on_packet else {
            set_error("null packet callback");
            return 1;
        };
        // SAFETY: all pointers are checked; allocation validity and engine exclusivity
        // for this synchronous call are the caller's documented obligations.
        let (engine, feed, speaker) = unsafe {
            (
                &mut *engine,
                &*feed,
                std::slice::from_raw_parts(speaker, speaker_len),
            )
        };
        if speaker.iter().any(|value| !value.is_finite()) {
            set_error("speaker vector contains a non-finite value");
            return 1;
        }
        let voice = VoiceConditioning::XVector(speaker.to_vec());
        synthesize_feed(engine, feed, &voice, seed, packet_frames, on_packet, ctx)
    })
}

/// The full-voice counterpart, retaining transcript-backed ICL conditioning.
/// # Safety
/// Same contract as `ftts_synthesize_text_stream`; `voice` also remains live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ftts_synthesize_voice_text_stream(
    engine: *mut FttsEngine,
    feed: *const FttsTextFeed,
    voice: *const FttsVoice,
    seed: u64,
    packet_frames: usize,
    on_packet: Option<FttsPacketFn>,
    ctx: *mut c_void,
) -> i32 {
    guarded(1, || {
        if engine.is_null()
            || feed.is_null()
            || voice.is_null()
            || !(1..=1024).contains(&packet_frames)
        {
            set_error("invalid engine, feed, voice or packet size for text-stream synthesis");
            return 1;
        }
        let Some(on_packet) = on_packet else {
            set_error("null packet callback");
            return 1;
        };
        // SAFETY: live handles are borrowed for this call with exclusive engine access.
        let (engine, feed, voice) = unsafe { (&mut *engine, &*feed, &*voice) };
        synthesize_feed(
            engine,
            feed,
            &voice.conditioning,
            seed,
            packet_frames,
            on_packet,
            ctx,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ftts_model_qwen::tokenizer::{TokenizerFiles, TokenizerRegex};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    fn tokenizer(mode: TokenizerRegex, added: &str) -> QwenTokenizer {
        let mut vocab: serde_json::Map<String, serde_json::Value> = (0..512)
            .filter_map(|value| char::from_u32(value).map(|character| (character, value)))
            .map(|(character, value)| (character.to_string(), serde_json::json!(value)))
            .collect();
        let mut merges = String::from("#version: 0.2\n");
        for (index, (left, right)) in [
            ("Ġ", "N"),
            ("ĠN", "Y"),
            ("t", "o"),
            ("to", "n"),
            ("ton", "y"),
            ("Ġ", "Ġ"),
            ("a", "b"),
            ("ab", "c"),
            ("g", "o"),
            ("ã", "Ģ"),
            ("ãĢ", "Ĥ"),
            ("æ", "Ĺ"),
            ("æĹ", "¥"),
            ("ãĢĤ", "æĹ¥"),
            ("ĠĠ", "Ġ"),
            ("!", "!"),
            ("!!", "Ċ"),
            ("ãĢĤ", "ä"),
        ]
        .into_iter()
        .enumerate()
        {
            vocab.insert(format!("{left}{right}"), serde_json::json!(512 + index));
            merges.push_str(&format!("{left} {right}\n"));
        }
        QwenTokenizer::from_files(
            TokenizerFiles {
                vocab_json: &serde_json::Value::Object(vocab).to_string(),
                merges_txt: &merges,
                tokenizer_config_json: added,
            },
            mode,
        )
        .unwrap()
    }

    fn plain_tokenizer() -> QwenTokenizer {
        tokenizer(TokenizerRegex::Official, r#"{"added_tokens_decoder":{}}"#)
    }

    #[derive(Default)]
    struct FakeSession {
        chunks: Vec<String>,
        fresh: bool,
        finished: bool,
        finish_count: usize,
        steps: usize,
        early_eos: bool,
        cap: bool,
        on_step: Option<Box<dyn FnMut()>>,
    }

    impl TextSession for FakeSession {
        fn start(&mut self, text: &str, fresh: bool) -> Result<(), FttsError> {
            assert!(self.chunks.is_empty());
            self.chunks.push(text.to_owned());
            self.fresh = fresh;
            self.finished = fresh;
            Ok(())
        }
        fn append(&mut self, text: &str) -> Result<(), FttsError> {
            assert!(!self.finished);
            self.chunks.push(text.to_owned());
            Ok(())
        }
        fn finish(&mut self) -> Result<(), FttsError> {
            assert!(!self.finished);
            self.finish_count += 1;
            self.finished = true;
            Ok(())
        }
        fn step(&mut self) -> Result<Option<CompletedSpeech>, FttsError> {
            self.steps += 1;
            if let Some(callback) = &mut self.on_step {
                callback();
            }
            Ok(
                (self.finished || self.early_eos || self.cap).then_some(CompletedSpeech {
                    stop_reason: if self.cap {
                        StopReason::FrameCapReached
                    } else {
                        StopReason::EndOfSpeech
                    },
                    frames: 1,
                    samples: 1920,
                }),
            )
        }
        fn awaiting_text(&self) -> bool {
            !self.finished
        }
    }

    fn run(
        feed: &FttsTextFeed,
        minimum: usize,
        session: &mut FakeSession,
    ) -> Result<CompletedSpeech, FttsError> {
        let owner = feed.claim()?;
        run_feed(
            &owner,
            &plain_tokenizer(),
            minimum,
            session,
            Duration::from_secs(1),
        )
    }

    #[test]
    fn queued_bytes_and_parts_are_independently_bounded_and_retry_is_atomic() {
        let feed = FttsTextFeed::new(5, 2).unwrap();
        feed.append("ab").unwrap();
        feed.append("cd").unwrap();
        assert_eq!(feed.append("e"), Err(FeedError::Full));
        assert_eq!(feed.state.lock().unwrap().bytes, 4);
        assert!(matches!(feed.next().unwrap(), Input::Part(part) if part == "ab"));
        feed.append("efg").unwrap();
        assert_eq!(feed.state.lock().unwrap().bytes, 5);
        assert_eq!(feed.append("h"), Err(FeedError::Full));
        assert!(matches!(feed.next().unwrap(), Input::Part(part) if part == "cd"));
        assert!(matches!(feed.next().unwrap(), Input::Part(part) if part == "efg"));
        assert_eq!(feed.state.lock().unwrap().bytes, 0);
    }

    #[test]
    fn contended_append_returns_full_without_waiting_or_accepting_bytes() {
        let feed = FttsTextFeed::new(10, 2).unwrap();
        let lock = feed.state.lock().unwrap();
        assert_eq!(feed.append("hello"), Err(FeedError::Full));
        assert_eq!(lock.bytes, 0);
    }

    #[test]
    fn finish_needs_no_slot_drains_earlier_parts_and_is_once_only() {
        let feed = FttsTextFeed::new(4, 1).unwrap();
        feed.append("full").unwrap();
        feed.finish().unwrap();
        assert!(matches!(feed.finish(), Err(FeedError::Invalid(_))));
        assert!(matches!(feed.append(""), Err(FeedError::Invalid(_))));
        assert!(matches!(feed.next().unwrap(), Input::Part(part) if part == "full"));
        assert!(matches!(feed.next().unwrap(), Input::Finished));
    }

    #[test]
    fn rejected_consumer_does_not_close_the_active_consumer() {
        let feed = FttsTextFeed::new(16, 2).unwrap();
        let owner = feed.claim().unwrap();
        assert!(feed.claim().is_err());
        feed.append("still active").unwrap();
        assert!(matches!(feed.next().unwrap(), Input::Part(part) if part == "still active"));
        drop(owner);
        assert!(feed.append("closed").is_err());
        assert!(feed.claim().is_err());
    }

    #[test]
    fn owner_unwind_discards_input_and_permanently_closes_feed() {
        let feed = FttsTextFeed::new(16, 2).unwrap();
        feed.append("queued").unwrap();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _owner = feed.claim().unwrap();
            panic!("test native owner unwind");
        }));
        assert!(result.is_err());
        assert!(feed.state.lock().unwrap().parts.is_empty());
        assert!(feed.append("later").is_err());
        assert!(feed.claim().is_err());
    }

    #[test]
    fn default_coalescing_matches_whole_text_at_every_unicode_split() {
        for mode in [TokenizerRegex::Official, TokenizerRegex::Native] {
            for added in [
                r#"{"added_tokens_decoder":{}}"#,
                r#"{"added_tokens_decoder":{"900":{"content":"New York"}}}"#,
            ] {
                let tokenizer = tokenizer(mode, added);
                for whole in [
                    "Hello   world!!\nNext\r\nline",
                    "go。中。你好，世界！真的？",
                    "日本語です。次の文章、そして最後です。",
                    "한글。다음 문장",
                    "Cafe\u{301}  au\t \nlait.  🇫🇷",
                    "What's new?\r\nGPU  42",
                    "tony in New York says abc",
                ] {
                    let expected = tokenizer.encode(whole).unwrap();
                    let assert_parts = |parts: Vec<&str>| {
                        let mut coalescer = TextCoalescer::default();
                        let mut ids = Vec::new();
                        for part in parts {
                            coalescer.push(part).unwrap();
                            let end = coalescer.ready_end(&tokenizer, false);
                            ids.extend(tokenizer.encode(&coalescer.pending[..end]).unwrap());
                            coalescer.consume(end);
                        }
                        ids.extend(tokenizer.encode(&coalescer.pending).unwrap());
                        assert_eq!(ids, expected, "{mode}: {whole:?}");
                    };
                    assert_parts(
                        whole
                            .char_indices()
                            .map(|(at, character)| &whole[at..at + character.len_utf8()])
                            .collect(),
                    );
                    for (at, _) in whole.char_indices() {
                        assert_parts(vec![&whole[..at], &whole[at..]]);
                    }
                }
            }
        }
    }

    #[test]
    fn unfinished_suffix_refuses_before_growth_beyond_its_independent_bound() {
        let mut text = TextCoalescer::default();
        text.push(&"x".repeat(FTTS_TEXT_FEED_MAX_BYTES)).unwrap();
        assert_eq!(text.ready_end(&plain_tokenizer(), false), 0);
        assert!(text.push("y").is_err());
        assert_eq!(text.pending.len(), FTTS_TEXT_FEED_MAX_BYTES);
    }

    #[test]
    fn owner_drains_full_queue_in_order_then_finishes_exactly_once() {
        let feed = FttsTextFeed::new(2048, 64).unwrap();
        let whole = (0..48)
            .map(|index| format!("word{index} "))
            .collect::<String>();
        for index in 0..48 {
            feed.append(&format!("word{index} ")).unwrap();
        }
        feed.finish().unwrap();
        let mut session = FakeSession::default();
        run(&feed, 1, &mut session).unwrap();
        assert_eq!(session.chunks.concat(), whole);
        assert_eq!(session.finish_count, 1);
        assert!(session.steps >= 3);
        assert!(feed.append("late").is_err());
    }

    #[test]
    fn live_callback_can_supply_more_text_and_finish_without_lock_reentry() {
        let feed = Arc::new(FttsTextFeed::new(1024, 8).unwrap());
        feed.append("Hello ").unwrap();
        let producer = Arc::clone(&feed);
        let mut sent = false;
        let mut session = FakeSession {
            on_step: Some(Box::new(move || {
                if !sent {
                    producer.append("world!").unwrap();
                    producer.finish().unwrap();
                    sent = true;
                }
            })),
            ..FakeSession::default()
        };
        run(&feed, 1, &mut session).unwrap();
        assert_eq!(session.chunks, ["Hello", " world!"]);
        assert_eq!(session.finish_count, 1);
    }

    #[test]
    fn premature_eos_cannot_drop_an_append_accepted_during_the_last_step() {
        let feed = Arc::new(FttsTextFeed::new(1024, 8).unwrap());
        feed.append("Start ").unwrap();
        let producer = Arc::clone(&feed);
        let accepted = Arc::new(AtomicBool::new(false));
        let evidence = Arc::clone(&accepted);
        let mut session = FakeSession {
            early_eos: true,
            on_step: Some(Box::new(move || {
                producer.append("accepted while speaking").unwrap();
                evidence.store(true, Ordering::Release);
                producer.finish().unwrap();
            })),
            ..FakeSession::default()
        };
        let error = run(&feed, 1, &mut session).unwrap_err().to_string();
        assert!(accepted.load(Ordering::Acquire));
        assert!(error.contains("before all accepted text"), "{error}");
        assert!(feed.state.lock().unwrap().parts.is_empty());
        assert!(feed.append("late").is_err());
    }

    #[test]
    fn unfinished_input_and_frame_caps_are_never_success() {
        let feed = FttsTextFeed::new(1024, 8).unwrap();
        feed.append("Ready ").unwrap();
        let mut session = FakeSession {
            early_eos: true,
            ..FakeSession::default()
        };
        assert!(run(&feed, 1, &mut session).is_err());
        let feed = FttsTextFeed::new(1024, 8).unwrap();
        feed.append("Completed text.").unwrap();
        feed.finish().unwrap();
        let mut session = FakeSession {
            cap: true,
            ..FakeSession::default()
        };
        let error = run(&feed, 1, &mut session).unwrap_err().to_string();
        assert!(error.contains("frame limit"), "{error}");
    }

    #[test]
    fn short_finished_icl_prefix_uses_fresh_mode_without_losing_text() {
        let feed = FttsTextFeed::new(1024, 8).unwrap();
        feed.append("A ").unwrap();
        feed.append("short reply.").unwrap();
        feed.finish().unwrap();
        let mut session = FakeSession::default();
        run(&feed, 100, &mut session).unwrap();
        assert!(session.fresh);
        assert_eq!(session.finish_count, 0);
        assert_eq!(session.chunks, ["A short reply."]);
    }

    #[test]
    fn cancellation_wins_even_on_the_successful_final_step() {
        let feed = Arc::new(FttsTextFeed::new(1024, 8).unwrap());
        feed.append("Finished input.").unwrap();
        feed.finish().unwrap();
        let cancellation = Arc::clone(&feed);
        let mut session = FakeSession {
            on_step: Some(Box::new(move || cancellation.cancel())),
            ..FakeSession::default()
        };
        assert!(matches!(
            run(&feed, 1, &mut session),
            Err(FttsError::Cancelled(_))
        ));
    }

    #[test]
    fn cancellation_wakes_pre_admission_wait_and_is_sticky_before_start() {
        let feed = Arc::new(FttsTextFeed::new(1024, 8).unwrap());
        let worker_feed = Arc::clone(&feed);
        let (started, ready) = std::sync::mpsc::channel();
        let (done, completion) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let owner = worker_feed.claim().unwrap();
            started.send(()).unwrap();
            let result = run_feed(
                &owner,
                &plain_tokenizer(),
                1,
                &mut FakeSession::default(),
                Duration::from_secs(5),
            );
            done.send(matches!(result, Err(FttsError::Cancelled(_))))
                .unwrap();
        });
        ready.recv_timeout(Duration::from_secs(2)).unwrap();
        feed.cancel();
        assert!(completion.recv_timeout(Duration::from_secs(2)).unwrap());
        worker.join().unwrap();
        assert_eq!(feed.append("late"), Err(FeedError::Cancelled));
        let feed = FttsTextFeed::new(8, 1).unwrap();
        feed.cancel();
        assert!(matches!(
            run(&feed, 1, &mut FakeSession::default()),
            Err(FttsError::Cancelled(_))
        ));
    }

    #[test]
    fn missing_initial_input_times_out_and_empty_finish_is_refused() {
        let feed = FttsTextFeed::new(16, 2).unwrap();
        let owner = feed.claim().unwrap();
        let error = run_feed(
            &owner,
            &plain_tokenizer(),
            1,
            &mut FakeSession::default(),
            Duration::ZERO,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("timed out"), "{error}");
        drop(owner);
        let feed = FttsTextFeed::new(16, 2).unwrap();
        feed.append("   ").unwrap();
        feed.finish().unwrap();
        assert!(run(&feed, 1, &mut FakeSession::default()).is_err());
    }

    #[test]
    #[allow(unsafe_code)]
    fn c_entries_validate_bounds_utf8_nulls_and_single_finish_without_a_model() {
        assert!(ftts_text_feed_new(0, 1).is_null());
        assert!(ftts_text_feed_new(1, FTTS_TEXT_FEED_MAX_PARTS + 1).is_null());
        let feed = ftts_text_feed_new(16, 1);
        assert!(!feed.is_null());
        // SAFETY: the feed is live, every non-null byte pointer names the stated
        // allocation, and deliberately invalid lengths are rejected before access.
        unsafe {
            assert_eq!(ftts_text_feed_append(feed, std::ptr::null(), usize::MAX), 1);
            assert_eq!(ftts_text_feed_append(feed, std::ptr::null(), 1), 1);
            assert_eq!(ftts_text_feed_append(feed, [0xff].as_ptr(), 1), 1);
            assert_eq!(ftts_text_feed_append(feed, [0].as_ptr(), 1), 1);
            assert_eq!(ftts_text_feed_append(feed, std::ptr::null(), 0), 0);
            assert_eq!(ftts_text_feed_append(feed, b"hello".as_ptr(), 5), 0);
            assert_eq!(
                ftts_text_feed_append(feed, b"again".as_ptr(), 5),
                FTTS_TEXT_FEED_FULL
            );
            assert_eq!(ftts_text_feed_finish(feed), 0);
            assert_eq!(ftts_text_feed_finish(feed), 1);
            assert_eq!(ftts_text_feed_append(feed, b"x".as_ptr(), 1), 1);
            assert_eq!(
                ftts_synthesize_text_stream(
                    std::ptr::null_mut(),
                    feed,
                    std::ptr::null(),
                    0,
                    0,
                    1,
                    None,
                    std::ptr::null_mut(),
                ),
                1
            );
            assert_eq!(
                ftts_synthesize_voice_text_stream(
                    std::ptr::null_mut(),
                    feed,
                    std::ptr::null(),
                    0,
                    1,
                    None,
                    std::ptr::null_mut(),
                ),
                1
            );
            ftts_text_feed_cancel(feed);
            assert_eq!(ftts_text_feed_finish(feed), FTTS_SYNTH_CANCELLED);
            ftts_text_feed_free(feed);
            ftts_text_feed_free(std::ptr::null_mut());
            ftts_text_feed_cancel(std::ptr::null());
            assert_eq!(ftts_text_feed_finish(std::ptr::null()), 1);
        }
    }
}

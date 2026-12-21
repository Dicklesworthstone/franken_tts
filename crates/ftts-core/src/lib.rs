#![forbid(unsafe_code)]

//! Safe, blocking public engine primitives.
//!
//! `TtsEngine` runs synthesis on the calling thread, with admission, cancellation,
//! budgets, observers, and bounded streaming. The default `engine-runtime` feature
//! additionally owns the async runtime and blocking pool used by enrollment stages.
//! Consumers that drive model frames directly, including the browser bindings, can
//! disable default features without pulling an unused executor into their build.

pub mod admission;
pub mod audio;
pub mod batching;
pub mod document;
pub mod health;
pub mod language;
pub mod live_pcm;
pub mod numa;
pub mod pcm;
pub mod ragged;
pub mod server_admission;
pub mod telephony;
pub mod transcript;
mod work;

pub use batching::PreparedBatchRequest;
pub use language::SynthesisLanguage;
pub use live_pcm::{
    LivePcmCompletion, LivePcmDeliveryOutcome, LivePcmRequest, LivePcmSession,
    LivePcmStreamTelemetry, LivePcmTelemetryCompletion,
};
pub use pcm::{
    CodecDecoder, CodecPacket, PcmSynthesisResult, PreparedCodecBatchRequest,
    PreparedPcmBatchRequest,
};
pub use work::{WorkCheckpoint, WorkScope};

use std::{
    cell::Cell,
    env, fmt,
    ops::Range,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError},
    },
    thread,
    time::{Duration, Instant},
};

#[cfg(feature = "engine-runtime")]
use asupersync::runtime::{Runtime, RuntimeBuilder};

/// Identifies this crate's scaffold revision.
pub const SCAFFOLD_REVISION: u8 = 2;

const DEFAULT_QUEUE_CAPACITY: usize = 8;
const DEFAULT_SYNTHESIS_BUDGET: Duration = Duration::from_secs(30);
const DEFAULT_ENROLL_BUDGET: Duration = Duration::from_secs(30);
const BACKPRESSURE_POLL: Duration = Duration::from_millis(1);

/// Wall time allowed per generated frame, on top of the stage's startup allowance.
///
/// A flat whole-stage deadline cannot tell "the model is hung" from "the caller asked for more
/// speech", and it answers both with the same refusal. That is what made a twelve-word utterance
/// fail while a two-word one passed: nothing was wrong, the request was simply longer. Bounding the
/// *rate* instead is length-independent, which is the property a budget actually wants.
///
/// The number is measured, not guessed. On the machine this was calibrated on, release synthesis
/// runs ~1.05 s/frame (20 frames in 20.9 s), so 8 s/frame leaves ~7.6x headroom for a colder or
/// busier host while still catching a genuine stall within one frame. This is deliberately loose:
/// the codebase is pre-optimization (the whole project exists to move this number), so a tight
/// budget here would encode today's slowness as tomorrow's contract.
const DEFAULT_SYNTHESIS_FRAME_BUDGET: Duration = Duration::from_secs(8);

/// How much slower an unoptimized build is, applied to both synthesis budgets.
///
/// Measured on the same machine and the same utterance as the frame budget above: a debug build
/// spent 26.8 s loading where release spent 2.2 s (12x), and had not finished the same 20 frames
/// after 20 minutes where release took 20.9 s — so >57x on the decode loop, or >60 s/frame.
///
/// That measurement is a lower bound, not a clean one: the run shared the machine with concurrent
/// cargo builds, so some of the 57x is contention rather than the profile. 32x is chosen to sit
/// above the honest part of that range with room to spare — at 32x the per-frame allowance is 256 s
/// against >60 s observed, roughly 4x headroom, matching the release tier's intent rather than
/// leaving debug on a knife edge. The cost of being too generous is only that a genuinely hung
/// debug run takes a few minutes to be caught; the cost of being too tight is refusing correct
/// work, which is the failure this whole mechanism exists to stop.
///
/// This exists because a developer running `cargo test` or `cargo run` without `--release` is doing
/// something legitimate, and being told their correct request "exceeded its budget" teaches them
/// the engine is broken when it is only slow.
const DEBUG_BUILD_SLOWDOWN: u32 = 32;

/// Process-wide engine defaults read once from `FTTS_STAGE_BUDGET_*_MS`.
///
/// The initial budget names are `FTTS_STAGE_BUDGET_SYNTHESIS_MS` and
/// `FTTS_STAGE_BUDGET_ENROLL_MS`. Invalid or zero values retain their documented
/// defaults; configuration errors should never silently create an unbounded stage.
pub fn process_engine_config() -> EngineConfig {
    static CONFIG: OnceLock<EngineConfig> = OnceLock::new();
    CONFIG.get_or_init(EngineConfig::from_environment).clone()
}

/// Fixed limits for one engine instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineConfig {
    /// Capacity for each independent PCM and event queue.
    pub stream_queue_capacity: usize,
    /// Wall time allowed for one synthesis stage *before* the per-frame allowance is added.
    ///
    /// This is the startup grace: prefill, cache warmup, and the first frame. It is not the whole
    /// stage's ceiling — see [`Self::synthesis_frame_budget`], which extends the deadline as frames
    /// are actually produced. Before the first completed frame, checkpoints enforce this allowance.
    /// Enforcement is cooperative: synchronous work is checked when it returns.
    pub synthesis_stage_budget: Duration,
    /// Time added to the aggregate synthesis allowance for each completed frame.
    ///
    /// Single-request synthesis also bounds active time between completed frames
    /// by this value, including consumers and observers. The first frame uses
    /// [`Self::synthesis_stage_budget`]; later frames cannot bank unused time from a
    /// fast prefix. A PCM operation receives this allowance for each frame in its
    /// actual packet; that allowance never extends generator work. Waiting for
    /// continuation text is excluded. Checks are cooperative: synchronous kernels
    /// and callbacks are checked when they return, not forcibly interrupted.
    /// Finite and live batches retain their aggregate wall-time allowance.
    /// Zero is rejected by [`Self::validate`].
    pub synthesis_frame_budget: Duration,
    /// Maximum wall time for one enrollment CPU stage.
    pub enroll_stage_budget: Duration,
    /// Predicted-peak-memory policy applied to every synthesis request.
    pub admission: admission::AdmissionPolicy,
    /// Maximum time a continuation utterance may stall in [`FrameStep::AwaitingText`]
    /// before the engine finishes its text stream for it.
    ///
    /// A stall is a caller that has not yet supplied more text — a slow LLM, not a wedged
    /// generator — so it is excluded from the synthesis budget. This cap bounds the wait:
    /// on expiry the engine calls `finish_text` and lets the utterance end through the
    /// model's own EOS, so a conversation whose text source died degrades to a completed
    /// sentence, never a hung process. Fixed timeout = the deterministic fallback the
    /// Alien-Artifact contract requires of any adaptive-ish behavior.
    pub text_stall_timeout: Duration,
}

impl Default for EngineConfig {
    fn default() -> Self {
        // Synthesis has a measured build-profile allowance. Enrollment keeps an explicit
        // fixed per-reference budget; embedders can raise it for larger or slower encoders.
        let slowdown = build_profile_slowdown();
        Self {
            stream_queue_capacity: DEFAULT_QUEUE_CAPACITY,
            synthesis_stage_budget: DEFAULT_SYNTHESIS_BUDGET * slowdown,
            synthesis_frame_budget: DEFAULT_SYNTHESIS_FRAME_BUDGET * slowdown,
            enroll_stage_budget: DEFAULT_ENROLL_BUDGET,
            admission: admission::AdmissionPolicy::default(),
            text_stall_timeout: DEFAULT_TEXT_STALL_TIMEOUT,
        }
    }
}

/// Default cap on one continuous [`FrameStep::AwaitingText`] stall (see
/// [`EngineConfig::text_stall_timeout`]). Generous on purpose: a conversation can pause
/// while its LLM thinks, and the cost of waiting is silence, not resources — the frame
/// loop is parked, not spinning.
pub const DEFAULT_TEXT_STALL_TIMEOUT: Duration = Duration::from_secs(60);

/// How often a stalled frame loop wakes to check cancellation and the stall cap while
/// waiting for text. 10 ms keeps cancel latency well inside one frame without busy-spin.
const TEXT_STALL_POLL: Duration = Duration::from_millis(10);

/// Bound text preparation at each frame boundary even when a producer continuously
/// replenishes its queue. This is a scheduling quantum, not a queue-size or text limit:
/// later controls remain queued for the next boundary (or the next text stall).
const TEXT_CONTROLS_PER_FRAME: usize = 16;

/// The multiplier applied to the synthesis budgets for the current build profile.
///
/// `debug_assertions` is the available proxy for "unoptimized". It is not exact — a release build
/// with `debug-assertions = true` is charged the debug multiplier — but erring toward the larger
/// budget only costs a hung run some extra seconds before it is caught, while erring the other way
/// refuses correct work, which is the failure this whole mechanism exists to stop.
const fn build_profile_slowdown() -> u32 {
    if cfg!(debug_assertions) {
        DEBUG_BUILD_SLOWDOWN
    } else {
        1
    }
}

impl EngineConfig {
    fn from_environment() -> Self {
        let mut config = Self::default();
        config.synthesis_stage_budget = stage_budget_from_environment(
            "FTTS_STAGE_BUDGET_SYNTHESIS_MS",
            config.synthesis_stage_budget,
        );
        config.synthesis_frame_budget = stage_budget_from_environment(
            "FTTS_STAGE_BUDGET_FRAME_MS",
            config.synthesis_frame_budget,
        );
        config.enroll_stage_budget = stage_budget_from_environment(
            "FTTS_STAGE_BUDGET_ENROLL_MS",
            config.enroll_stage_budget,
        );
        // An unparseable or zero value keeps the documented default rather than creating an
        // unbounded budget, matching the stage-budget policy above: a configuration mistake must
        // never silently remove a limit.
        config.admission.budget_bytes = positive_u64_from_environment("FTTS_MEMORY_BUDGET_MB")
            .and_then(|megabytes| megabytes.checked_mul(1024 * 1024))
            .unwrap_or(config.admission.budget_bytes);
        if let Some(max_frames) = positive_u64_from_environment("FTTS_MAX_FRAMES") {
            // An explicit cap is obeyed exactly: it both replaces the policy default and
            // disables the text-derived EOS backstop that otherwise bounds a bare `ftts say`.
            config.admission.max_new_tokens = max_frames;
            config.admission.heuristic_eos_backstop = false;
        }
        config
    }

    fn validate(&self) -> Result<(), EngineError> {
        if self.stream_queue_capacity == 0 {
            return Err(EngineError::InvalidConfiguration(
                "stream queue capacity must be greater than zero",
            ));
        }
        if self.synthesis_stage_budget.is_zero()
            || self.synthesis_frame_budget.is_zero()
            || self.enroll_stage_budget.is_zero()
        {
            return Err(EngineError::InvalidConfiguration(
                "stage budgets must be greater than zero",
            ));
        }
        Ok(())
    }
}

/// Active-time accounting for single-request synthesis.
///
/// Callers supply elapsed time with only continuation-input waiting removed.
/// Checking before recording progress prevents a late frame from extending its
/// own deadline. Keeping the timestamp separate from the frame count preserves
/// each caller's existing delivery accounting and observer semantics.
#[derive(Default)]
struct SynthesisBudget {
    last_progress_active: Cell<Option<Duration>>,
}

impl SynthesisBudget {
    #[cfg(test)]
    fn check(
        &self,
        completed_frames: u64,
        active_elapsed: Duration,
        config: &EngineConfig,
    ) -> Result<(), EngineError> {
        self.check_work(completed_frames, active_elapsed, 1, config)
    }

    fn check_work(
        &self,
        completed_frames: u64,
        active_elapsed: Duration,
        work_frames: usize,
        config: &EngineConfig,
    ) -> Result<(), EngineError> {
        let aggregate = config
            .synthesis_frame_budget
            .checked_mul(u32::try_from(completed_frames).unwrap_or(u32::MAX))
            .and_then(|earned| earned.checked_add(config.synthesis_stage_budget))
            .unwrap_or(Duration::MAX);
        let frame_interval = config
            .synthesis_frame_budget
            .checked_mul(u32::try_from(work_frames.max(1)).unwrap_or(u32::MAX))
            .unwrap_or(Duration::MAX);
        let (last_progress, interval) = self
            .last_progress_active
            .get()
            .map_or((Duration::ZERO, config.synthesis_stage_budget), |last| {
                (last, frame_interval)
            });
        if active_elapsed > aggregate || active_elapsed.saturating_sub(last_progress) > interval {
            return Err(EngineError::BudgetExceeded(EngineStage::Synthesis));
        }
        Ok(())
    }

    fn record_progress(
        &self,
        completed_frames: u64,
        active_elapsed: Duration,
        work_frames: usize,
        config: &EngineConfig,
    ) -> Result<(), EngineError> {
        self.check_work(completed_frames, active_elapsed, work_frames, config)?;
        self.last_progress_active.set(Some(active_elapsed));
        Ok(())
    }
}

/// Reads a strictly positive `u64` from the environment, or `None` when unset or unusable.
fn positive_u64_from_environment(name: &str) -> Option<u64> {
    env::var(name)
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|value| *value > 0)
}

fn stage_budget_from_environment(name: &str, fallback: Duration) -> Duration {
    env::var(name)
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|milliseconds| *milliseconds > 0)
        .map(Duration::from_millis)
        .unwrap_or(fallback)
}

/// A caller-owned cancellation signal for one request.
///
/// Cloning this token is cheap and preserves a single cancellation state. The
/// token is passed into CPU-stage closures; those closures must checkpoint at
/// every talker-frame boundary once model execution is connected.
#[derive(Clone, Debug, Default)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl CancellationToken {
    /// Creates an active cancellation token.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Requests cooperative cancellation.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Returns whether cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Returns `Cancelled` when a stage must stop cooperatively.
    pub fn checkpoint(&self) -> Result<(), EngineError> {
        if self.is_cancelled() {
            Err(EngineError::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// The kind of a bounded stream queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamKind {
    /// PCM packets only.
    Pcm,
    /// Structured lifecycle events only.
    Events,
    /// Incremental text controls feeding a continuation utterance.
    Text,
}

/// A PCM packet emitted by the codec path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PcmPacket {
    /// Number of 80 ms codec frames represented by this packet.
    pub frame_count: u8,
    /// Interleaved signed 16-bit PCM samples.
    pub samples: Vec<i16>,
}

/// A streaming endpoint pair with independent bounded PCM and event queues.
///
/// The queue separation makes an event consumer stall unable to block PCM
/// delivery (and vice versa). Producers park under backpressure and observe
/// request cancellation while waiting; no unbounded buffering is available.
pub struct StreamQueues {
    /// PCM producer endpoint.
    pub pcm: BoundedSender<PcmPacket>,
    /// PCM consumer endpoint.
    pub pcm_receiver: BoundedReceiver<PcmPacket>,
    /// Event producer endpoint.
    pub events: BoundedSender<SynthesisEvent>,
    /// Event consumer endpoint.
    pub event_receiver: BoundedReceiver<SynthesisEvent>,
}

impl StreamQueues {
    /// Creates distinct bounded queues for PCM and lifecycle events.
    pub fn new(capacity: usize) -> Result<Self, EngineError> {
        if capacity == 0 {
            return Err(EngineError::InvalidConfiguration(
                "stream queue capacity must be greater than zero",
            ));
        }
        let (pcm, pcm_receiver) = bounded_queue(capacity, StreamKind::Pcm);
        let (events, event_receiver) = bounded_queue(capacity, StreamKind::Events);
        Ok(Self {
            pcm,
            pcm_receiver,
            events,
            event_receiver,
        })
    }
}

/// A bounded queue producer that cooperates with cancellation while stalled.
#[derive(Clone)]
pub struct BoundedSender<T> {
    kind: StreamKind,
    sender: SyncSender<T>,
}

impl<T> BoundedSender<T> {
    /// Attempts one enqueue without parking the caller.
    ///
    /// Control routers use this to remain responsive to cancellation while a consumer is busy.
    /// Both errors retain the unsent item: `Full` permits a later retry; `Disconnected` means
    /// the receiver has closed. This immediate operation does not inspect a cancellation token;
    /// callers own that check, or can use [`Self::send`] when waiting is appropriate.
    pub fn try_send(&self, item: T) -> Result<(), mpsc::TrySendError<T>> {
        self.sender.try_send(item)
    }

    /// Sends one item, parking while the bounded queue is full.
    pub fn send(&self, mut item: T, cancellation: &CancellationToken) -> Result<(), EngineError> {
        loop {
            cancellation.checkpoint()?;
            match self.try_send(item) {
                Ok(()) => return Ok(()),
                Err(TrySendError::Full(returned)) => {
                    item = returned;
                    thread::sleep(BACKPRESSURE_POLL);
                }
                Err(TrySendError::Disconnected(_)) => {
                    return Err(EngineError::StreamDisconnected(self.kind));
                }
            }
        }
    }
}

/// A bounded queue consumer.
pub struct BoundedReceiver<T> {
    kind: StreamKind,
    receiver: Receiver<T>,
}

impl<T> BoundedReceiver<T> {
    /// Takes one item without blocking; `Ok(None)` when the queue is momentarily empty.
    ///
    /// # Errors
    ///
    /// [`EngineError::StreamDisconnected`] once every sender is gone (after the queue
    /// drains) — for a text-control feed the caller treats that as end-of-text, not a
    /// failure.
    pub fn try_next(&self) -> Result<Option<T>, EngineError> {
        match self.receiver.try_recv() {
            Ok(item) => Ok(Some(item)),
            Err(mpsc::TryRecvError::Empty) => Ok(None),
            Err(mpsc::TryRecvError::Disconnected) => {
                Err(EngineError::StreamDisconnected(self.kind))
            }
        }
    }

    /// Receives one item, timing out when no item arrives in `timeout`.
    pub fn recv_timeout(&self, timeout: Duration) -> Result<T, EngineError> {
        match self.receiver.recv_timeout(timeout) {
            Ok(item) => Ok(item),
            Err(RecvTimeoutError::Timeout) => Err(EngineError::QueueTimeout),
            Err(RecvTimeoutError::Disconnected) => Err(EngineError::StreamDisconnected(self.kind)),
        }
    }
}

fn bounded_queue<T>(capacity: usize, kind: StreamKind) -> (BoundedSender<T>, BoundedReceiver<T>) {
    let (sender, receiver) = mpsc::sync_channel(capacity);
    (
        BoundedSender { kind, sender },
        BoundedReceiver { kind, receiver },
    )
}

/// One incremental text instruction for a continuation utterance.
///
/// Produced by a session/caller thread, consumed by the synthesis thread between frames
/// (the engine applies it to the generator, which owns tokenizer-independent projection).
/// Chunk-boundary hygiene (withholding a trailing partial word so BPE cannot merge across
/// a chunk seam) is the PRODUCER's responsibility — the engine applies chunks verbatim.
#[derive(Clone, Debug)]
pub enum TextControl {
    /// Extend the open utterance with an already-prepared text chunk.
    Append(PreparedText),
    /// No more text will arrive; the terminal EOS becomes reachable.
    Finish,
}

/// Creates the bounded feed a caller uses to stream text into a continuation synthesis.
///
/// Dropping the sender is equivalent to sending [`TextControl::Finish`]: the engine
/// treats disconnect as end-of-text, so a session that crashes mid-conversation degrades
/// to a completed sentence rather than a stalled loop.
///
/// # Errors
///
/// If `capacity` is zero.
pub fn text_control_queue(
    capacity: usize,
) -> Result<(BoundedSender<TextControl>, BoundedReceiver<TextControl>), EngineError> {
    if capacity == 0 {
        return Err(EngineError::InvalidConfiguration(
            "text control queue capacity must be greater than zero",
        ));
    }
    Ok(bounded_queue(capacity, StreamKind::Text))
}

/// One step of the autoregressive frame loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FrameStep {
    /// A generated 16-code frame.
    Frame(CodeFrame),
    /// The model emitted codec EOS; the utterance is complete.
    Finished,
    /// A continuation utterance caught up with its known text: generating another frame
    /// would substitute the model's "text is over" pad signal and wind the utterance
    /// down early. Side-effect-free by contract — no RNG draw, no KV growth, no position
    /// advance — so a stalled-then-resumed run is bit-identical to a never-stalled one.
    AwaitingText,
}

/// The caller-visible text-normalization policy.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum NormalizationMode {
    /// Pinned upstream semantics: NFC and nothing else.
    #[default]
    Verbatim,
    /// Reserved for unambiguous policies; currently deliberately no-op beyond NFC.
    Conservative,
    /// Apply explicit locale expansion and language-span pronunciation entries after NFC.
    LocaleAware,
}

/// A byte range in normalized text with a caller-supplied language identifier.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LanguageSpan {
    /// The range, expressed over the NFC-normalized input.
    pub range: Range<usize>,
    /// A caller-supplied BCP-47-like language identifier.
    pub language: String,
}

/// An explicit pronunciation expansion.
///
/// Entries are only applied in a matching language span, or globally when
/// `language` is `"und"`. The engine neither persists nor logs this text.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PronunciationEntry {
    /// Language to which the entry applies.
    pub language: String,
    /// Surface text to recognize.
    pub surface: String,
    /// Caller-supplied spoken replacement.
    pub spoken: String,
}

/// Caller-supplied behavior layered over the pinned verbatim path.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct NormalizationOptions {
    /// Requested policy. The default is the ConformanceExact verbatim route.
    pub mode: NormalizationMode,
    /// Explicit locale for text outside language spans, independent of the target
    /// speech language. `None` preserves literal text except for explicit lexicon
    /// entries. The Qwen preparer supports `en-US` and `en-GB` numeric expansion;
    /// unsupported locales retain their original numeric spelling.
    pub locale: Option<String>,
    /// Explicit language overrides for locale-aware entries.
    pub language_spans: Vec<LanguageSpan>,
    /// Caller-supplied pronunciation entries for locale-aware handling.
    pub pronunciation_lexicon: Vec<PronunciationEntry>,
}

/// One observable normalization change.
///
/// This detailed form is returned only to the caller that owns the input text.
/// Observer events use [`NormalizationTraceSummary`] instead, so trace sinks do
/// not receive sensitive before/after text.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NormalizationChange {
    /// Stable name of the rule that made the change.
    pub rule: &'static str,
    /// Input before the rule was applied.
    pub before: String,
    /// Output after the rule was applied.
    pub after: String,
}

/// A deterministic record of what the normalizer did and why.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NormalizationTrace {
    /// Policy used for the request.
    pub mode: NormalizationMode,
    /// Unicode data version used by the tokenizer implementation.
    pub unicode_version: String,
    /// Detailed caller-owned changes.
    pub changes: Vec<NormalizationChange>,
}

impl NormalizationTrace {
    /// Produces the privacy-safe observer form of this trace.
    #[must_use]
    pub fn summary(&self) -> NormalizationTraceSummary {
        let mut rules = self
            .changes
            .iter()
            .map(|change| change.rule.to_owned())
            .collect::<Vec<_>>();
        rules.sort_unstable();
        rules.dedup();
        NormalizationTraceSummary {
            mode: self.mode,
            unicode_version: self.unicode_version.clone(),
            rules,
            change_count: self.changes.len(),
        }
    }
}

/// The privacy-safe normalization information allowed on an observer event.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NormalizationTraceSummary {
    /// Policy used for the request.
    pub mode: NormalizationMode,
    /// Unicode data version used by the tokenizer implementation.
    pub unicode_version: String,
    /// Applied rule names, sorted and deduplicated.
    pub rules: Vec<String>,
    /// Number of detailed changes made by those rules.
    pub change_count: usize,
}

/// Token ids and a caller-owned trace returned by a model-specific text preparer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparedText {
    /// Token ids the model will consume.
    pub token_ids: Vec<u32>,
    /// Detailed normalization record, retained only in request-local memory.
    pub normalization_trace: NormalizationTrace,
}

impl PreparedText {
    /// Constructs a prepared text payload from model-specific tokenization.
    #[must_use]
    pub fn new(token_ids: Vec<u32>, normalization_trace: NormalizationTrace) -> Self {
        Self {
            token_ids,
            normalization_trace,
        }
    }
}

/// Named failure from a model-specific text preparer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TextPreparationError {
    message: String,
}

impl TextPreparationError {
    /// Constructs a named preparation failure without exposing model error types to the engine.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for TextPreparationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for TextPreparationError {}

/// Model-specific text preparation used by the blocking engine facade.
///
/// `ftts-core` owns this boundary so it never depends on a particular model
/// crate. Model crates implement it with their tokenizer and retain ownership
/// of the detailed text trace.
pub trait TextPreparer: Send + Sync {
    /// Normalizes and tokenizes one request according to its explicit options.
    fn prepare(
        &self,
        text: &str,
        options: &NormalizationOptions,
    ) -> Result<PreparedText, TextPreparationError>;
}

/// One generated codec frame: the talker's primary code plus the 15 residual codes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodeFrame {
    /// Group 0 is the primary code; groups 1..16 are the microdecoder residuals, in depth order.
    pub codes: Vec<u32>,
}

/// A model-side failure while generating codec frames.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenerationError {
    message: String,
}

impl GenerationError {
    /// Wraps a model-specific failure description.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for GenerationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for GenerationError {}

/// How one utterance's text stream relates to future [`FrameGenerator::append_text`] calls.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum UtteranceStart {
    /// The whole text is known now; the terminal EOS marker rides in the initial prompt.
    #[default]
    Fresh,
    /// The text stream stays open: codec EOS becomes reachable only after
    /// [`FrameGenerator::finish_text`], and [`FrameGenerator::append_text`] may extend the
    /// utterance while frames are being generated.
    Continuation,
}

/// Allocation-free description of the prompt the generator will actually prefill.
///
/// Prefill positions include codec/reference conditioning and may differ substantially from
/// target text length. The EOS backstop still depends only on prepared target text tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptGeometry {
    /// Talker positions retained before the first generated frame.
    pub prefill_positions: u64,
    /// Actual talker KV storage precision, when known by the generator.
    /// `None` retains the engine's configured precision for generic generators.
    pub kv_dtype: Option<admission::KvDtype>,
    /// Whether appending target text also adds prefill KV positions.
    /// Streaming Qwen consumes trailing text at generated frame positions, so this is false.
    pub continuation_prefills_text: bool,
}

impl PromptGeometry {
    /// Default geometry for generators whose prepared text is their complete prefill.
    #[must_use]
    pub const fn for_text_tokens(text_tokens: u64) -> Self {
        Self {
            prefill_positions: text_tokens,
            kv_dtype: None,
            continuation_prefills_text: true,
        }
    }
}

struct UtteranceAdmission {
    geometry: PromptGeometry,
    text_tokens: u64,
}

/// Model-specific autoregressive frame generation behind the blocking engine facade.
///
/// Like [`TextPreparer`], `ftts-core` owns only the boundary: the model crate implements the
/// prompt assembly, talker forward, and 15-step microdecoder behind these calls, and the
/// engine owns admission, budgets, cancellation, and observer events around them.
pub trait FrameGenerator {
    /// Validates a request against this generator's target-language conditioning.
    ///
    /// The engine calls this before prompt geometry, admission, or prefill. This is
    /// validation, not reconfiguration: callers supplying a prebuilt prompt must
    /// build it for the same language as the request. Implementations supporting
    /// other languages must override this hook and reject mismatched conditioning.
    /// The default preserves English-only generators and refuses other languages
    /// instead of silently ignoring the request.
    fn validate_request_language(
        &self,
        language: SynthesisLanguage,
    ) -> Result<(), GenerationError> {
        if language == SynthesisLanguage::English {
            Ok(())
        } else {
            Err(GenerationError::new(format!(
                "frame generator does not support requested synthesis language {language}; \
                 configure a language-aware generator"
            )))
        }
    }

    /// Reports prompt requirements before allocating prompt embeddings or KV state.
    /// Implementations with reference conditioning or different cache storage must override it.
    fn prompt_geometry(
        &self,
        prepared: &PreparedText,
        _mode: UtteranceStart,
    ) -> Result<PromptGeometry, GenerationError> {
        Ok(PromptGeometry::for_text_tokens(
            prepared.token_ids.len() as u64
        ))
    }

    /// Prepares per-utterance state (prompt assembly and talker prefill) for one request.
    ///
    /// A continuation holds the terminal text EOS. Streaming ICL needs enough initial
    /// target tokens to align with the reference codec prefix before it can start.
    fn begin_utterance(
        &mut self,
        prepared: &PreparedText,
        mode: UtteranceStart,
    ) -> Result<(), GenerationError>;

    /// Initializes one utterance while observing a caller-owned checkpoint.
    ///
    /// Model implementations should checkpoint between bounded prefill stages and
    /// discard partially initialized state on interruption. Individual kernels remain
    /// nonpreemptible. The default preserves existing generators and checks before and
    /// after their synchronous initialization, with cancellation or deadline errors
    /// taking precedence over a simultaneous model failure.
    fn begin_utterance_with_checkpoint(
        &mut self,
        prepared: &PreparedText,
        mode: UtteranceStart,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        checkpoint()?;
        let initialized = self
            .begin_utterance(prepared, mode)
            .map_err(EngineError::Generation);
        checkpoint().and(initialized)
    }

    /// Counts new target-text tokens before admitting a continuation append.
    ///
    /// A model whose prepared chunks contain prompt wrappers must exclude those
    /// structural tokens. Zero means no new speech input: it neither calls
    /// [`Self::append_text`] nor resumes a stalled utterance. This check must not
    /// allocate model state or alter the current utterance.
    fn appended_text_tokens(&self, prepared: &PreparedText) -> Result<u64, GenerationError> {
        Ok(prepared.token_ids.len() as u64)
    }

    /// Extends the open utterance's trailing text with an already-prepared chunk.
    ///
    /// Tokenization and normalization belong to the caller (chunk-boundary hygiene included):
    /// this receives `PreparedText`, runs the cold-table gather and text projection between
    /// frames on the synthesis thread, and changes nothing about position numbering — appended
    /// rows are consumed at future frame indices exactly as if they had always been there.
    fn append_text(&mut self, prepared: &PreparedText) -> Result<(), GenerationError>;

    /// Check for cancellation and expiry while preparing a continuation append.
    ///
    /// A successful return means the model accepted the entire chunk. Implementations
    /// that can interrupt preparation must check before committing text or consuming its
    /// admission allowance. Owners account for accepted text before the next checkpoint.
    fn append_text_with_checkpoint(
        &mut self,
        prepared: &PreparedText,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        checkpoint()?;
        self.append_text(prepared).map_err(EngineError::Generation)
    }

    /// Marks the open continuation's text stream complete, making the terminal EOS reachable.
    fn finish_text(&mut self) -> Result<(), GenerationError>;

    /// Advances the frame loop by one step.
    ///
    /// [`FrameStep::AwaitingText`] is legal only for continuation utterances whose text
    /// is exhausted and unfinished, and MUST be side-effect-free: returning it and being
    /// called again after an append must produce exactly the frames a never-stalled run
    /// would. The engine owns all waiting — implementations never block here.
    fn next_frame(&mut self) -> Result<FrameStep, GenerationError>;

    /// Advances one frame with cooperative cancellation and deadline checks.
    ///
    /// Model implementations should check between bounded layers and discard an
    /// interrupted utterance's partial KV and output. Existing implementations
    /// receive checks before and after their synchronous frame call, with a
    /// checkpoint error taking precedence over a simultaneous model failure.
    fn next_frame_with_checkpoint(
        &mut self,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<FrameStep, EngineError> {
        checkpoint()?;
        let stepped = self.next_frame().map_err(EngineError::Generation);
        checkpoint().and(stepped)
    }

    /// Advances each member of a scheduling cohort by one independent frame step.
    ///
    /// `outputs` has exactly one slot per generator, in the same order. Implementations
    /// must replace every slot, including rows that finish, await text, or fail. A row's
    /// error must not prevent the other rows from advancing; there is no cohort-wide
    /// early return. The scheduler records all outcomes before reporting an error.
    ///
    /// The default preserves sequential execution. Model backends may override this
    /// hook to share matrix operations across compatible rows, while keeping each
    /// stream's KV cache, positions, sampler history and RNG independent. Incompatible
    /// rows must retain their ordinary singleton behavior. A row that awaits text
    /// remains side-effect-free, exactly as in [`Self::next_frame`].
    ///
    /// The caller owns admission, frame limits, cancellation and queue order around
    /// this call. Implementations use the existing shared parallel owner; they must
    /// not create a worker pool or runtime for each stream. `Self: Sized` preserves
    /// the single-stream trait-object interface used by the blocking engine.
    ///
    /// # Panics
    /// The default implementation panics if the two slices have different lengths.
    fn next_frames(generators: &mut [&mut Self], outputs: &mut [Result<FrameStep, GenerationError>])
    where
        Self: Sized,
    {
        assert_eq!(generators.len(), outputs.len());
        for (generator, output) in generators.iter_mut().zip(outputs) {
            *output = generator.next_frame();
        }
    }

    /// Advances a cohort with each request's independent cancellation and deadline.
    ///
    /// All three slices have the same order and length. Replace every output,
    /// preserving the exact checkpoint error for an interrupted row. Check before
    /// model work, between bounded layers or residual depths, and before publishing
    /// a frame. A failed row must not stop healthy peers. An interrupted row must
    /// discard its partial frame and require a fresh utterance before reuse.
    ///
    /// The default uses each generator's interruptible singleton method. Backends
    /// may override this hook to retain shared matrix execution across healthy rows.
    /// Hold each checkpoint's work scope only during operations that include its
    /// row: one scope for serial work, one per participant for shared operations.
    /// Unrelated peer work must not consume a row's no-progress interval. Scopes
    /// nest without double-counting; they never grant progress or frame credits.
    /// [`Self::next_frames`] remains available to callers that own their work limits
    /// outside the model; the engine's finite and live facades use this method.
    ///
    /// # Panics
    /// The default implementation panics if the slices have different lengths.
    fn next_frames_with_checkpoints(
        generators: &mut [&mut Self],
        checkpoints: &[WorkCheckpoint<'_>],
        outputs: &mut [Result<FrameStep, EngineError>],
    ) where
        Self: Sized,
    {
        assert_eq!(generators.len(), checkpoints.len());
        assert_eq!(generators.len(), outputs.len());
        for ((generator, checkpoint), output) in generators.iter_mut().zip(checkpoints).zip(outputs)
        {
            let _scope = checkpoint.scope();
            *output = generator.next_frame_with_checkpoint(&|| checkpoint.check());
        }
    }
}

/// A synchronous synthesis request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SynthesisRequest {
    /// Text to synthesize. The Phase 0 shell accepts an empty request.
    pub text: String,
    /// Target-language conditioning, independent of the reference voice's language.
    /// The supplied generator must be prepared for this language; the engine validates
    /// the match before prefill and does not rewrite a prebuilt model prompt.
    pub language: SynthesisLanguage,
    /// Caller-owned policy passed unchanged to the model-specific tokenizer.
    pub normalization_options: NormalizationOptions,
    /// Whether the observer may receive a privacy-safe normalization summary.
    pub trace_normalization: bool,
}

impl SynthesisRequest {
    /// Creates a request from caller-owned text.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            language: SynthesisLanguage::default(),
            normalization_options: NormalizationOptions::default(),
            trace_normalization: false,
        }
    }

    /// Selects the target language expected from the supplied generator.
    ///
    /// Build the model's prompt header for the same language before synthesis. The
    /// engine validates the match rather than reconfiguring a prebuilt generator.
    #[must_use]
    pub const fn with_language(mut self, language: SynthesisLanguage) -> Self {
        self.language = language;
        self
    }

    /// Replaces the default verbatim normalization policy for this request.
    #[must_use]
    pub fn with_normalization_options(
        mut self,
        normalization_options: NormalizationOptions,
    ) -> Self {
        self.normalization_options = normalization_options;
        self
    }

    /// Allows the caller-owned observer to receive a text-free trace summary.
    #[must_use]
    pub const fn with_normalization_trace(mut self, trace_normalization: bool) -> Self {
        self.trace_normalization = trace_normalization;
        self
    }
}

/// A reference prepared for the model-specific enrollment encoder.
///
/// Callers own container decoding, downmixing, resampling, cleanup and provenance.
/// The same normalized mono PCM must feed the speaker and optional codec encoders.
#[derive(Clone, Debug, PartialEq)]
pub struct EnrollmentRequest {
    /// Normalized, finite mono samples. The engine does not silently resample them.
    pub pcm: Vec<f32>,
    /// Sample rate of `pcm`, which must match the encoder's declared rate.
    pub sample_rate: u32,
    /// Request reference codec tokens as well as an embedding, for transcript-backed ICL.
    /// Unsupported requests fail before encoding instead of becoming embedding-only clones.
    pub include_codec_codes: bool,
}

/// Fixed dimensions of an enrollment encoder's reference-code output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnrollmentCodecLimits {
    /// Number of code groups in each frame, in frame-major order.
    pub code_groups: usize,
    /// Exclusive upper bound for every emitted code id.
    pub vocabulary_size: u32,
    /// Input samples represented by one frame. The last partial frame rounds up.
    pub samples_per_frame: usize,
}

/// The bounded input and output contract supplied by an enrollment encoder.
///
/// `max_samples / sample_rate` bounds reference duration before feature extraction.
/// The engine also checks the known PCM/result payload against its memory budget;
/// encoder weights and temporary activations are not a process-RSS guarantee.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnrollmentLimits {
    /// The one input rate accepted by this encoder.
    pub sample_rate: u32,
    /// Minimum samples needed for the encoder's input padding and feature windows.
    pub min_samples: usize,
    /// Maximum accepted reference samples, including quiet regions.
    pub max_samples: usize,
    /// Exact number of values in the speaker embedding.
    pub embedding_dim: usize,
    /// Codec support and output geometry; `None` means embedding-only enrollment.
    pub codec: Option<EnrollmentCodecLimits>,
}

impl EnrollmentLimits {
    fn validate(&self) -> Result<(), EngineError> {
        if self.sample_rate == 0
            || self.min_samples == 0
            || self.max_samples < self.min_samples
            || self.embedding_dim == 0
        {
            return Err(EngineError::Enrollment(
                "encoder declared invalid sample-rate, duration or embedding limits".to_owned(),
            ));
        }
        if self.codec.is_some_and(|codec| {
            codec.code_groups == 0
                || codec.vocabulary_size == 0
                || codec.samples_per_frame == 0
                || codec.samples_per_frame > self.max_samples
        }) {
            return Err(EngineError::Enrollment(
                "encoder declared invalid reference-code geometry".to_owned(),
            ));
        }
        Ok(())
    }
}

impl EnrollmentRequest {
    /// Checks the declared rate, bounded duration, finite PCM and requested capability.
    /// Direct encoder users share these checks with the [`TtsEngine`] enrollment facade.
    pub fn validate(&self, limits: &EnrollmentLimits) -> Result<(), EngineError> {
        limits.validate()?;
        if self.sample_rate != limits.sample_rate {
            return Err(EngineError::Enrollment(format!(
                "reference sample rate is {} Hz; encoder requires {} Hz mono PCM",
                self.sample_rate, limits.sample_rate
            )));
        }
        let minimum = if self.include_codec_codes {
            let codec = limits.codec.ok_or_else(|| {
                EngineError::Enrollment(
                    "reference codec codes were requested but this encoder supports embeddings only"
                        .to_owned(),
                )
            })?;
            limits.min_samples.max(codec.samples_per_frame)
        } else {
            limits.min_samples
        };
        if !(minimum..=limits.max_samples).contains(&self.pcm.len()) {
            return Err(EngineError::Enrollment(format!(
                "reference has {} samples; encoder accepts {minimum}..={} samples at {} Hz",
                self.pcm.len(),
                limits.max_samples,
                limits.sample_rate
            )));
        }
        if let Some(index) = self.pcm.iter().position(|sample| !sample.is_finite()) {
            return Err(EngineError::Enrollment(format!(
                "reference PCM contains a non-finite sample at index {index}"
            )));
        }
        self.expected_codec_count(limits)?;
        Ok(())
    }

    /// Known retained input and required output bytes, checked before model allocation.
    ///
    /// Includes the PCM vector's capacity, the embedding and requested reference codes.
    /// This is a lower bound: encoder weights and transient activations are excluded.
    pub fn known_payload_bytes(&self, limits: &EnrollmentLimits) -> Result<u64, EngineError> {
        self.validate(limits)?;
        let codec_count = self.expected_codec_count(limits)?;
        let values = self
            .pcm
            .capacity()
            .checked_add(limits.embedding_dim)
            .and_then(|values| values.checked_add(codec_count))
            .ok_or_else(|| {
                EngineError::Enrollment("enrollment payload size overflow".to_owned())
            })?;
        values
            .checked_mul(size_of::<f32>())
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| EngineError::Enrollment("enrollment payload size overflow".to_owned()))
    }

    fn expected_codec_count(&self, limits: &EnrollmentLimits) -> Result<usize, EngineError> {
        if !self.include_codec_codes {
            return Ok(0);
        }
        let codec = limits.codec.ok_or_else(|| {
            EngineError::Enrollment("encoder does not support reference codec codes".to_owned())
        })?;
        if codec.samples_per_frame == 0 {
            return Err(EngineError::Enrollment(
                "encoder declared a zero reference-code frame size".to_owned(),
            ));
        }
        self.pcm
            .len()
            .div_ceil(codec.samples_per_frame)
            .checked_mul(codec.code_groups)
            .ok_or_else(|| EngineError::Enrollment("reference-code count overflow".to_owned()))
    }
}

/// Model-specific enrollment behind the engine's blocking facade.
///
/// The engine owns an `Arc` for the entire worker lifetime, including after a timeout.
/// Encoders must call `checkpoint` between bounded CPU stages and propagate its error.
/// An individual kernel is not forcibly interrupted; the engine retains its inference
/// lease until the worker really stops. Implementations must not publish files or other
/// external effects: callers package a successfully returned result themselves.
pub trait EnrollmentEncoder: Send + Sync + 'static {
    /// Describes the encoder's actual input and output geometry without loading weights.
    fn limits(&self) -> EnrollmentLimits;

    /// Extracts speaker and, when requested, codec features from the same reference.
    fn encode(
        &self,
        request: &EnrollmentRequest,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<EnrollmentResult, EngineError>;
}

/// A completed synthesis result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SynthesisResult {
    /// Observed termination, never inferred from the amount of audio produced.
    pub stop_reason: admission::StopReason,
    /// Effective final admission ceiling (including any continuation re-admission).
    pub frame_limit: u64,
    /// The mode actually passed to the generator for this utterance.
    pub utterance_start: UtteranceStart,
    /// Privacy-safe summary of the initial text preparation, never the input text.
    pub normalization: NormalizationTraceSummary,
    /// Number of generated codec frames.
    pub generated_frames: u64,
    /// Frames collected by [`TtsEngine::synthesize`]. Empty when a frame sink took ownership.
    pub code_frames: Vec<CodeFrame>,
    /// Number of token ids produced by the request-local text preparer.
    pub prepared_token_count: usize,
}

/// Successfully extracted voice features, ready for caller-owned voice packaging.
#[derive(Clone, Debug, PartialEq)]
pub struct EnrollmentResult {
    /// Finite speaker embedding with the encoder's declared dimension.
    pub embedding: Vec<f32>,
    /// Complete frame-major reference codes, present exactly when requested.
    pub codec_codes: Option<Vec<u32>>,
}

impl EnrollmentResult {
    /// Validates exact output geometry and finite values against the accepted reference.
    /// Missing requested codec features are errors, never a silent QUICK-mode fallback.
    pub fn validate(
        &self,
        limits: &EnrollmentLimits,
        request: &EnrollmentRequest,
    ) -> Result<(), EngineError> {
        request.validate(limits)?;
        if self.embedding.len() != limits.embedding_dim {
            return Err(EngineError::Enrollment(format!(
                "encoder returned {} embedding values; expected {}",
                self.embedding.len(),
                limits.embedding_dim
            )));
        }
        if let Some(index) = self.embedding.iter().position(|value| !value.is_finite()) {
            return Err(EngineError::Enrollment(format!(
                "encoder returned a non-finite embedding value at index {index}"
            )));
        }
        match (request.include_codec_codes, self.codec_codes.as_deref()) {
            (false, None) => Ok(()),
            (false, Some(_)) => Err(EngineError::Enrollment(
                "encoder returned reference codec codes that were not requested".to_owned(),
            )),
            (true, None) => Err(EngineError::Enrollment(
                "encoder omitted the requested reference codec codes".to_owned(),
            )),
            (true, Some(codes)) => {
                let expected = request.expected_codec_count(limits)?;
                if codes.len() != expected {
                    return Err(EngineError::Enrollment(format!(
                        "encoder returned {} reference codes; expected {expected} complete frame-major codes",
                        codes.len()
                    )));
                }
                let codec = limits.codec.ok_or_else(|| {
                    EngineError::Enrollment("encoder has no reference-code geometry".to_owned())
                })?;
                if let Some((index, code)) = codes
                    .iter()
                    .enumerate()
                    .find(|(_, code)| **code >= codec.vocabulary_size)
                {
                    return Err(EngineError::Enrollment(format!(
                        "reference code {code} at index {index} exceeds vocabulary 0..{}",
                        codec.vocabulary_size
                    )));
                }
                Ok(())
            }
        }
    }
}

/// A stage named in observer events and budget errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineStage {
    /// The complete synthesis pipeline.
    Synthesis,
    /// The complete enrollment pipeline.
    Enrollment,
}

/// A health signal emitted through the caller-owned observer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HealthEvent {
    /// A request exceeded its configured stage budget.
    BudgetExceeded,
    /// A request observed cooperative cancellation.
    Cancelled,
    /// A runtime-health detector fired ([`health`]).
    ///
    /// Carried through the same observer as every other lifecycle event so a caller learns about
    /// a NaN, a stall, a repetition loop or a silent output *while the run is happening*, rather
    /// than inferring it afterwards from audio it cannot listen to. The violation itself says
    /// whether the output is still usable — see [`health::HealthViolation::invalidates_output`].
    Violation(health::HealthViolation),
}

impl HealthEvent {
    /// Whether this signal means the run's output must not be presented as a clean result.
    #[must_use]
    pub const fn invalidates_output(self) -> bool {
        match self {
            Self::BudgetExceeded | Self::Cancelled => true,
            Self::Violation(violation) => violation.invalidates_output(),
        }
    }

    /// Stable wire string for robot mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BudgetExceeded => "budget_exceeded",
            Self::Cancelled => "cancelled",
            Self::Violation(violation) => violation.as_str(),
        }
    }
}

/// Lifecycle information delivered to a caller-owned observer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SynthesisEvent {
    /// Concurrency admission outcome before model work begins.
    Admission { accepted: bool },
    /// Resource admission outcome: the predicted peak memory for this utterance.
    ///
    /// Distinct from [`SynthesisEvent::Admission`], which is the one-live-synthesis lease. Emitted
    /// for accepted and rejected requests alike, so a capacity problem is visible in the event
    /// stream rather than only in an error string.
    ResourceAdmission {
        /// Whether the request was admitted.
        admitted: bool,
        /// Frames the request may generate.
        predicted_max_frames: u64,
        /// Predicted peak bytes for the utterance.
        predicted_peak_bytes: u64,
        /// The budget it was measured against.
        budget_bytes: u64,
    },
    /// A CPU stage started.
    StageStarted { stage: EngineStage },
    /// A CPU stage completed within its budget.
    StageFinished {
        stage: EngineStage,
        elapsed: Duration,
    },
    /// A talker-frame boundary was reached.
    FrameProgress { frame: u64 },
    /// A continuation stall ended: text arrived after `waited` of [`FrameStep::AwaitingText`].
    ///
    /// Sessions surface this as their `text_underrun` wire event. Generation at >1x
    /// real time normally hides short stalls behind the delivered-audio lead; this event
    /// is how a caller learns the lead ran dry.
    TextUnderrun { waited: Duration },
    /// A continuation stall hit [`EngineConfig::text_stall_timeout`] (or its feed
    /// disconnected / was never supplied): the engine finished the text stream itself so
    /// the utterance ends through the model's own EOS instead of hanging.
    TextStallEnded { waited: Duration },
    /// An append reached the generator after rolling admission, or was an empty no-op.
    ///
    /// One outcome is emitted per consumed append control unless preparation or generation
    /// fails. The count excludes any prompt wrapper, as reported by the frame generator.
    TextAppendAccepted { added_tokens: u64 },
    /// An append was refused by rolling admission (context ceiling); the in-flight
    /// utterance continues unchanged with the text it already has.
    TextAppendRejected { requested_tokens: u64 },
    /// A caller explicitly requested a privacy-safe normalization trace summary.
    TextPrepared {
        /// Number of token ids that entered the model path.
        token_count: usize,
        /// No raw or rewritten text is included in this observer payload.
        normalization: NormalizationTraceSummary,
    },
    /// A packet entered the PCM stream.
    PacketEmitted {
        frame_count: usize,
        sample_count: usize,
    },
    /// A health event for the current request.
    Health { event: HealthEvent },
}

/// Caller-owned telemetry for synthesis and enrollment.
///
/// CLI trace mode, robot NDJSON, and benchmarking all consume this same hook;
/// the engine keeps neither global telemetry nor persisted synthesis state.
pub trait SynthesisObserver: Send + Sync {
    /// Receives one lifecycle event synchronously on the calling thread.
    fn on_event(&self, event: SynthesisEvent);
}

impl<F> SynthesisObserver for F
where
    F: Fn(SynthesisEvent) + Send + Sync,
{
    fn on_event(&self, event: SynthesisEvent) {
        self(event);
    }
}

/// Errors produced by the synchronous engine facade.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineError {
    /// The one-live-inference admission limit rejected synthesis or enrollment.
    Busy,
    /// The caller or an expired stage budget requested cancellation.
    Cancelled,
    /// A CPU stage did not complete within its configured budget.
    BudgetExceeded(EngineStage),
    /// A stream consumer disappeared.
    StreamDisconnected(StreamKind),
    /// A queue receive timed out.
    QueueTimeout,
    /// The model-specific text preparer rejected the request.
    TextPreparation(TextPreparationError),
    /// The model-specific frame generator failed mid-utterance.
    Generation(GenerationError),
    /// Enrollment input, encoder execution, or returned feature validation failed.
    Enrollment(String),
    /// Predicted peak memory for this utterance exceeded the budget.
    ///
    /// Raised **before** any KV or codec state is allocated, so a rejected request has committed
    /// nothing and the caller can retry with shorter text or a different cap.
    ResourceAdmission(admission::AdmissionRejection),
    /// Shared weights plus all admitted requests' private reservations exceed
    /// the engine's aggregate batch budget. No request has begun prefill.
    BatchResourceAdmission {
        /// One shared weight reservation plus the sum of private request state.
        predicted_peak_bytes: u64,
        /// Engine memory ceiling applied to the whole batch.
        budget_bytes: u64,
    },
    /// Engine construction received an invalid setting.
    InvalidConfiguration(&'static str),
    /// The owned runtime could not be constructed.
    Runtime(String),
}

impl fmt::Display for EngineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Busy => formatter.write_str("another synthesis or enrollment is already active"),
            Self::Cancelled => formatter.write_str("operation cancelled"),
            Self::BudgetExceeded(stage) => write!(formatter, "{stage:?} stage budget exceeded"),
            Self::StreamDisconnected(kind) => write!(formatter, "{kind:?} stream disconnected"),
            Self::QueueTimeout => formatter.write_str("bounded queue receive timed out"),
            Self::TextPreparation(error) => write!(formatter, "text preparation failed: {error}"),
            Self::Generation(error) => write!(formatter, "frame generation failed: {error}"),
            Self::Enrollment(message) => write!(formatter, "enrollment failed: {message}"),
            Self::ResourceAdmission(rejection) => {
                write!(
                    formatter,
                    "resource admission refused the request: {rejection}"
                )
            }
            Self::BatchResourceAdmission {
                predicted_peak_bytes,
                budget_bytes,
            } => write!(
                formatter,
                "aggregate batch reservation {predicted_peak_bytes} bytes exceeds \
                 the {budget_bytes} byte engine budget"
            ),
            Self::InvalidConfiguration(message) => formatter.write_str(message),
            Self::Runtime(message) => write!(formatter, "runtime initialization failed: {message}"),
        }
    }
}

impl std::error::Error for EngineError {}

/// Blocking public engine facade.
///
/// With the default `engine-runtime` feature, the runtime is owned below this facade
/// and is never exposed to callers. Synchronous synthesis is available independently
/// of that feature; its frame loop always runs on the calling thread.
/// Admission uses an atomic lease, so no mutex is held across CPU work and one
/// engine never runs more than one synthesis or enrollment fanout at a time.
pub struct TtsEngine {
    #[cfg(feature = "engine-runtime")]
    runtime: Runtime,
    config: EngineConfig,
    synthesis_active: Arc<AtomicBool>,
}

impl TtsEngine {
    /// Creates an engine with explicit, validated limits.
    pub fn new(config: EngineConfig) -> Result<Self, EngineError> {
        config.validate()?;
        #[cfg(feature = "engine-runtime")]
        let runtime = RuntimeBuilder::current_thread()
            .blocking_threads(1, 1)
            .build()
            .map_err(|error| EngineError::Runtime(error.to_string()))?;
        Ok(Self {
            #[cfg(feature = "engine-runtime")]
            runtime,
            config,
            synthesis_active: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Creates an engine from the process-wide environment defaults.
    pub fn from_process_environment() -> Result<Self, EngineError> {
        Self::new(process_engine_config())
    }

    /// Returns the resource policy for callers preparing inputs before synthesis.
    #[must_use]
    pub fn admission_policy(&self) -> admission::AdmissionPolicy {
        self.config.admission
    }

    /// Checks a known prompt shape without starting synthesis or acquiring its concurrency lease.
    /// Callers can use this before materializing large reference embeddings or codec state.
    pub fn admit_prompt(
        &self,
        geometry: PromptGeometry,
        text_tokens: u64,
    ) -> Result<admission::AdmissionPlan, EngineError> {
        Self::admit_prompt_with_policy(self.config.admission, geometry, text_tokens)
    }

    fn admit_prompt_with_policy(
        mut policy: admission::AdmissionPolicy,
        geometry: PromptGeometry,
        text_tokens: u64,
    ) -> Result<admission::AdmissionPlan, EngineError> {
        if let Some(dtype) = geometry.kv_dtype {
            policy.kv_dtype = dtype;
        }
        policy
            .admit_with_text_tokens(geometry.prefill_positions, text_tokens)
            .map_err(EngineError::ResourceAdmission)
    }

    /// Runs one blocking synthesis: text preparation, admission, then the model decode loop.
    ///
    /// The decode loop runs on the calling thread rather than through the blocking pool: frame
    /// generators borrow model weights, so they cannot cross the `'static` spawn boundary, and a
    /// per-frame deadline check is the natural budget seam for an autoregressive loop anyway.
    pub fn synthesize<P: TextPreparer + ?Sized>(
        &self,
        request: SynthesisRequest,
        text_preparer: &P,
        frame_generator: &mut dyn FrameGenerator,
        cancellation: &CancellationToken,
        observer: &dyn SynthesisObserver,
        text_feed: Option<&BoundedReceiver<TextControl>>,
    ) -> Result<SynthesisResult, EngineError> {
        let mut frames = Vec::new();
        let mut result = self.synthesize_to(
            request,
            text_preparer,
            frame_generator,
            cancellation,
            observer,
            text_feed,
            |frame| {
                frames.push(frame);
                Ok(())
            },
        )?;
        result.code_frames = frames;
        Ok(result)
    }

    /// Delivers each frame to a blocking consumer, transferring ownership before reporting
    /// progress. A consumer error aborts generation. The result contains the same counters
    /// and termination evidence as [`Self::synthesize`], with an empty `code_frames` vector.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_to<P: TextPreparer + ?Sized>(
        &self,
        request: SynthesisRequest,
        text_preparer: &P,
        frame_generator: &mut dyn FrameGenerator,
        cancellation: &CancellationToken,
        observer: &dyn SynthesisObserver,
        text_feed: Option<&BoundedReceiver<TextControl>>,
        mut consume_frame: impl FnMut(CodeFrame) -> Result<(), GenerationError>,
    ) -> Result<SynthesisResult, EngineError> {
        self.synthesize_with_consumer(
            request,
            text_preparer,
            frame_generator,
            cancellation,
            observer,
            text_feed,
            &mut consume_frame,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn synthesize_with_consumer<P: TextPreparer + ?Sized>(
        &self,
        request: SynthesisRequest,
        text_preparer: &P,
        frame_generator: &mut dyn FrameGenerator,
        cancellation: &CancellationToken,
        observer: &dyn SynthesisObserver,
        text_feed: Option<&BoundedReceiver<TextControl>>,
        consumer: &mut dyn pcm::FrameConsumer,
    ) -> Result<SynthesisResult, EngineError> {
        let _admission = self.acquire_synthesis_admission(observer)?;
        // The consumer releases codec state before the engine's single-owner lease.
        let mut consumer = pcm::ConsumerGuard::new(consumer);
        let policy = consumer.admission_policy(self.config.admission)?;
        let check_cancellation = || {
            cancellation.checkpoint().inspect_err(|_| {
                observer.on_event(SynthesisEvent::Health {
                    event: HealthEvent::Cancelled,
                });
            })
        };
        check_cancellation()?;
        let prepared = text_preparer
            .prepare(&request.text, &request.normalization_options)
            .map_err(EngineError::TextPreparation)?;
        if request.trace_normalization {
            observer.on_event(SynthesisEvent::TextPrepared {
                token_count: prepared.token_ids.len(),
                normalization: prepared.normalization_trace.summary(),
            });
        }

        check_cancellation()?;
        frame_generator
            .validate_request_language(request.language)
            .map_err(EngineError::Generation)?;
        // Ask the generator for actual prefill geometry before any stage or model allocation.
        // A long ICL reference consumes context even when its target text is only a few tokens.
        // A text feed holds the terminal EOS until Finish, disconnect, or the stall cap.
        let mode = if text_feed.is_some() {
            UtteranceStart::Continuation
        } else {
            UtteranceStart::Fresh
        };
        let geometry = frame_generator
            .prompt_geometry(&prepared, mode)
            .map_err(EngineError::Generation)?;
        let mut utterance_admission = UtteranceAdmission {
            geometry,
            text_tokens: prepared.token_ids.len() as u64,
        };
        let plan =
            match Self::admit_prompt_with_policy(policy, geometry, utterance_admission.text_tokens)
            {
                Ok(plan) => {
                    observer.on_event(SynthesisEvent::ResourceAdmission {
                        admitted: true,
                        predicted_max_frames: plan.predicted_max_frames,
                        predicted_peak_bytes: plan.predicted_peak_bytes,
                        budget_bytes: plan.budget_bytes,
                    });
                    plan
                }
                Err(error) => {
                    if let EngineError::ResourceAdmission(
                        admission::AdmissionRejection::BudgetExceeded { plan },
                    ) = &error
                    {
                        observer.on_event(SynthesisEvent::ResourceAdmission {
                            admitted: false,
                            predicted_max_frames: plan.predicted_max_frames,
                            predicted_peak_bytes: plan.predicted_peak_bytes,
                            budget_bytes: plan.budget_bytes,
                        });
                    }
                    return Err(error);
                }
            };

        check_cancellation()?;
        observer.on_event(SynthesisEvent::StageStarted {
            stage: EngineStage::Synthesis,
        });
        let started = Instant::now();
        // Preserve the aggregate work allowance while bounding the active interval
        // between frames. A fast prefix must not buy extra time for a later stall.
        // Synchronous model/consumer work is checked at cooperative return boundaries.
        let budget = SynthesisBudget::default();
        let mut generated_frames = 0_u64;
        let mut plan = plan;
        // Stall time is a waiting caller, not a wedged generator: it is excluded from the
        // rolling deadline so a slow LLM cannot trip the wedge detector, while a generator
        // that stops moving OUTSIDE a stall is still caught within one frame budget.
        let mut stalled_total = Duration::ZERO;
        // Set once the text stream is over — by Finish, by feed disconnect, or by the
        // stall cap — so end-of-text is applied exactly once.
        let mut text_done = false;
        let mut feed_closed = text_feed.is_none();
        let mut stop_reason = admission::StopReason::FrameCapReached;
        let check_work = |generated_frames: u64, stalled_total: Duration, work_frames| {
            check_cancellation()?;
            budget
                .check_work(
                    generated_frames,
                    started.elapsed().saturating_sub(stalled_total),
                    work_frames,
                    &self.config,
                )
                .inspect_err(|_| {
                    observer.on_event(SynthesisEvent::Health {
                        event: HealthEvent::BudgetExceeded,
                    });
                })
        };
        let checkpoint =
            |generated_frames, stalled_total| check_work(generated_frames, stalled_total, 1);
        let record_progress = |generated_frames, stalled_total, work_frames| {
            check_cancellation()?;
            budget
                .record_progress(
                    generated_frames,
                    started.elapsed().saturating_sub(stalled_total),
                    work_frames,
                    &self.config,
                )
                .inspect_err(|_| {
                    observer.on_event(SynthesisEvent::Health {
                        event: HealthEvent::BudgetExceeded,
                    });
                })
        };
        checkpoint(generated_frames, stalled_total)?;
        consumer.begin(&|| checkpoint(generated_frames, stalled_total))?;
        checkpoint(generated_frames, stalled_total)?;
        frame_generator.begin_utterance_with_checkpoint(&prepared, mode, &|| {
            checkpoint(generated_frames, stalled_total)
        })?;
        while generated_frames < plan.predicted_max_frames {
            checkpoint(generated_frames, stalled_total)?;
            // Apply any text controls that arrived while frames were being generated, so
            // appends land at the earliest frame boundary rather than only during stalls.
            // A bounded queue can still be refilled forever. Yield to speech after a finite
            // quantum, and check cancellation/budget between potentially expensive appends.
            if let Some(feed) = text_feed
                && !feed_closed
                && !text_done
            {
                for _ in 0..TEXT_CONTROLS_PER_FRAME {
                    checkpoint(generated_frames, stalled_total)?;
                    match feed.try_next() {
                        Ok(Some(control)) => {
                            if Self::apply_text_control(
                                control,
                                frame_generator,
                                &mut plan,
                                &mut utterance_admission,
                                &mut text_done,
                                observer,
                                policy,
                                &|| checkpoint(generated_frames, stalled_total),
                            )? {
                                break;
                            }
                        }
                        Ok(None) => break,
                        Err(EngineError::StreamDisconnected(_)) => {
                            // Every sender is gone: nothing more can ever arrive. Treat
                            // it as Finish so the utterance completes instead of stalling
                            // to the cap.
                            self.finish_text_once(
                                frame_generator,
                                &mut text_done,
                                Duration::ZERO,
                                observer,
                            )?;
                            feed_closed = true;
                            break;
                        }
                        Err(other) => return Err(other),
                    }
                }
            }
            checkpoint(generated_frames, stalled_total)?;
            let step = frame_generator
                .next_frame_with_checkpoint(&|| checkpoint(generated_frames, stalled_total));
            // A frame earns its time allowance only after delivery. Check the
            // current deadline and cancellation before exposing a frame or EOS.
            checkpoint(generated_frames, stalled_total)?;
            match step? {
                FrameStep::Frame(frame) => {
                    let work_frames = consumer.consume_work_frames();
                    let delivery = consumer.consume(frame, &|| {
                        check_work(generated_frames, stalled_total, work_frames)
                    });
                    if delivery.is_ok() {
                        // Ownership has transferred even if cancellation or expiry
                        // raced the callback. Preserve that delivery evidence.
                        observer.on_event(SynthesisEvent::FrameProgress {
                            frame: generated_frames,
                        });
                    }
                    // Check the deadline that authorized this frame before earning
                    // another frame's allowance. A slow consumer or progress observer
                    // must not extend its own deadline, including at the frame cap.
                    // Cancellation/expiry also outrank a callback error at this seam.
                    check_work(generated_frames, stalled_total, work_frames)?;
                    delivery?;
                    record_progress(generated_frames, stalled_total, work_frames)?;
                    generated_frames += 1;
                }
                FrameStep::Finished => {
                    stop_reason = admission::StopReason::EndOfSpeech;
                    break;
                }
                FrameStep::AwaitingText => {
                    if text_done {
                        return Err(EngineError::Generation(GenerationError::new(
                            "generator is waiting for text after finish_text",
                        )));
                    }
                    // Deliver ready audio before waiting on a continuation producer.
                    // Packet decoding is CPU work, so it precedes the excluded stall time.
                    let pending = consumer.pending_frames();
                    let flushed =
                        consumer.flush(&|| check_work(generated_frames, stalled_total, pending));
                    check_work(generated_frames, stalled_total, pending)?;
                    flushed?;
                    if pending != 0 {
                        record_progress(generated_frames, stalled_total, pending)?;
                    }
                    let stall_started = Instant::now();
                    let mut stall_waited = Duration::ZERO;
                    let resumed = 'stall: {
                        if feed_closed {
                            // A caller without a feed cannot supply more text.
                            break 'stall false;
                        }
                        let feed = text_feed.expect("feed_closed is true when text_feed is None");
                        loop {
                            check_cancellation()?;
                            if stall_started.elapsed() >= self.config.text_stall_timeout {
                                break 'stall false;
                            }
                            // Only waiting for the caller is excluded from the rolling
                            // synthesis budget. Admission and text projection are CPU work,
                            // even when the accepted chunk arrived during a stall.
                            let wait_started = Instant::now();
                            let received = feed.recv_timeout(TEXT_STALL_POLL);
                            stall_waited = stall_waited.saturating_add(wait_started.elapsed());
                            checkpoint(
                                generated_frames,
                                stalled_total.saturating_add(stall_waited),
                            )?;
                            match received {
                                Ok(control) => {
                                    let previous_tokens = utterance_admission.text_tokens;
                                    let finished = Self::apply_text_control(
                                        control,
                                        frame_generator,
                                        &mut plan,
                                        &mut utterance_admission,
                                        &mut text_done,
                                        observer,
                                        policy,
                                        &|| {
                                            checkpoint(
                                                generated_frames,
                                                stalled_total.saturating_add(stall_waited),
                                            )
                                        },
                                    )?;
                                    checkpoint(
                                        generated_frames,
                                        stalled_total.saturating_add(stall_waited),
                                    )?;
                                    if !finished
                                        && utterance_admission.text_tokens == previous_tokens
                                    {
                                        // Empty or rejected controls supply no speech. Keep the
                                        // original stall deadline instead of allowing an invalid
                                        // producer to keep the utterance alive indefinitely.
                                        continue;
                                    }
                                    if !finished {
                                        observer.on_event(SynthesisEvent::TextUnderrun {
                                            waited: stall_waited,
                                        });
                                    }
                                    break 'stall true;
                                }
                                Err(EngineError::QueueTimeout) => {}
                                Err(EngineError::StreamDisconnected(_)) => {
                                    feed_closed = true;
                                    break 'stall false;
                                }
                                Err(other) => return Err(other),
                            }
                        }
                    };
                    if !resumed {
                        self.finish_text_once(
                            frame_generator,
                            &mut text_done,
                            stall_waited,
                            observer,
                        )?;
                    }
                    stalled_total = stalled_total.saturating_add(stall_waited);
                }
            }
        }
        // At the cap there is no next iteration to observe cancellation from
        // the final blocking consumer or progress callback.
        checkpoint(generated_frames, stalled_total)?;
        let pending = consumer.pending_frames();
        let flushed = consumer.flush(&|| check_work(generated_frames, stalled_total, pending));
        check_work(generated_frames, stalled_total, pending)?;
        flushed?;
        if pending != 0 {
            record_progress(generated_frames, stalled_total, pending)?;
        }
        checkpoint(generated_frames, stalled_total)?;
        observer.on_event(SynthesisEvent::StageFinished {
            stage: EngineStage::Synthesis,
            elapsed: started.elapsed(),
        });
        Ok(SynthesisResult {
            stop_reason,
            frame_limit: plan.predicted_max_frames,
            utterance_start: mode,
            normalization: prepared.normalization_trace.summary(),
            generated_frames,
            code_frames: Vec::new(),
            prepared_token_count: usize::try_from(utterance_admission.text_tokens)
                .unwrap_or(prepared.token_ids.len()),
        })
    }

    /// Applies one [`TextControl`] to the generator on the synthesis thread.
    ///
    /// Returns `true` when the control ended the text stream. An [`TextControl::Append`]
    /// passes ROLLING ADMISSION first — the same policy that admitted the request,
    /// re-evaluated at the grown token count. A refused append leaves the in-flight
    /// utterance untouched (the caller hears about it via
    /// [`SynthesisEvent::TextAppendRejected`] and the utterance speaks the text it has);
    /// an admitted one updates the frame cap so a growing utterance earns proportionally
    /// more frames, with the context ceiling as the hard bound protecting the KV budget.
    #[allow(clippy::too_many_arguments)]
    fn apply_text_control(
        control: TextControl,
        frame_generator: &mut dyn FrameGenerator,
        plan: &mut admission::AdmissionPlan,
        utterance_admission: &mut UtteranceAdmission,
        text_done: &mut bool,
        observer: &dyn SynthesisObserver,
        policy: admission::AdmissionPolicy,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<bool, EngineError> {
        match control {
            TextControl::Append(prepared) => {
                let added = frame_generator
                    .appended_text_tokens(&prepared)
                    .map_err(EngineError::Generation)?;
                if added == 0 {
                    observer.on_event(SynthesisEvent::TextAppendAccepted { added_tokens: 0 });
                    return Ok(false);
                }
                let Some(requested) = utterance_admission.text_tokens.checked_add(added) else {
                    observer.on_event(SynthesisEvent::TextAppendRejected {
                        requested_tokens: u64::MAX,
                    });
                    return Ok(false);
                };
                let mut geometry = utterance_admission.geometry;
                if geometry.continuation_prefills_text {
                    let Some(prefill_positions) = geometry.prefill_positions.checked_add(added)
                    else {
                        observer.on_event(SynthesisEvent::TextAppendRejected {
                            requested_tokens: requested,
                        });
                        return Ok(false);
                    };
                    geometry.prefill_positions = prefill_positions;
                }
                match Self::admit_prompt_with_policy(policy, geometry, requested) {
                    Ok(new_plan) => {
                        frame_generator.append_text_with_checkpoint(&prepared, checkpoint)?;
                        observer.on_event(SynthesisEvent::ResourceAdmission {
                            admitted: true,
                            predicted_max_frames: new_plan.predicted_max_frames,
                            predicted_peak_bytes: new_plan.predicted_peak_bytes,
                            budget_bytes: new_plan.budget_bytes,
                        });
                        *plan = new_plan;
                        utterance_admission.text_tokens = requested;
                        utterance_admission.geometry = geometry;
                        observer.on_event(SynthesisEvent::TextAppendAccepted {
                            added_tokens: added,
                        });
                        Ok(false)
                    }
                    Err(_) => {
                        observer.on_event(SynthesisEvent::TextAppendRejected {
                            requested_tokens: requested,
                        });
                        Ok(false)
                    }
                }
            }
            TextControl::Finish => {
                if !*text_done {
                    frame_generator
                        .finish_text()
                        .map_err(EngineError::Generation)?;
                    *text_done = true;
                }
                Ok(true)
            }
        }
    }

    /// Ends the text stream on the generator's behalf, exactly once, and says so.
    fn finish_text_once(
        &self,
        frame_generator: &mut dyn FrameGenerator,
        text_done: &mut bool,
        waited: Duration,
        observer: &dyn SynthesisObserver,
    ) -> Result<(), EngineError> {
        if !*text_done {
            frame_generator
                .finish_text()
                .map_err(EngineError::Generation)?;
            *text_done = true;
            observer.on_event(SynthesisEvent::TextStallEnded { waited });
        }
        Ok(())
    }

    /// Extracts validated voice features on this engine's owned blocking worker.
    ///
    /// Available with the default `engine-runtime` feature.
    /// Input limits and the known input/result memory payload are checked before
    /// encoding. The budget includes worker queueing and all encoder stages, while
    /// cancellation is cooperative inside each stage. On timeout or cancellation
    /// this call returns without accepting late results, but the inference lease
    /// remains held until the worker actually exits. A timeout also cancels the
    /// caller's request token, consistently with other runtime-backed stages.
    #[cfg(feature = "engine-runtime")]
    pub fn enroll(
        &self,
        request: EnrollmentRequest,
        encoder: Arc<dyn EnrollmentEncoder>,
        cancellation: &CancellationToken,
        observer: &dyn SynthesisObserver,
    ) -> Result<EnrollmentResult, EngineError> {
        cancellation.checkpoint().inspect_err(|_| {
            observer.on_event(SynthesisEvent::Health {
                event: HealthEvent::Cancelled,
            });
        })?;
        let limits = encoder.limits();
        let known_payload = request.known_payload_bytes(&limits).inspect_err(|_| {
            observer.on_event(SynthesisEvent::Admission { accepted: false });
        })?;
        if known_payload > self.config.admission.budget_bytes {
            observer.on_event(SynthesisEvent::Admission { accepted: false });
            return Err(EngineError::Enrollment(format!(
                "known reference/result payload {known_payload} bytes exceeds the {} byte budget; \
                 encoder weights and transient activations are additional costs",
                self.config.admission.budget_bytes
            )));
        }
        let admission = self.acquire_synthesis_admission(observer)?;
        let budget = self.config.enroll_stage_budget;
        let started = Instant::now();
        self.run_stage(
            EngineStage::Enrollment,
            budget,
            cancellation,
            observer,
            move |token| {
                // The worker, not the timed-out caller, owns this permit. An encoder
                // that is inside an indivisible kernel must finish before reuse.
                let _admission = admission;
                let checkpoint = || {
                    token.checkpoint()?;
                    if started.elapsed() >= budget {
                        return Err(EngineError::BudgetExceeded(EngineStage::Enrollment));
                    }
                    Ok(())
                };
                checkpoint()?;
                let result = encoder.encode(&request, &checkpoint);
                checkpoint()?;
                let result = result?;
                result.validate(&limits, &request)?;
                checkpoint()?;
                Ok(result)
            },
        )
    }

    fn acquire_synthesis_admission(
        &self,
        observer: &dyn SynthesisObserver,
    ) -> Result<SynthesisAdmission, EngineError> {
        match self.synthesis_active.compare_exchange(
            false,
            true,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                let admission = SynthesisAdmission {
                    active: Arc::clone(&self.synthesis_active),
                };
                observer.on_event(SynthesisEvent::Admission { accepted: true });
                Ok(admission)
            }
            Err(_) => {
                observer.on_event(SynthesisEvent::Admission { accepted: false });
                Err(EngineError::Busy)
            }
        }
    }

    #[cfg(feature = "engine-runtime")]
    fn run_stage<R, F>(
        &self,
        stage: EngineStage,
        budget: Duration,
        cancellation: &CancellationToken,
        observer: &dyn SynthesisObserver,
        work: F,
    ) -> Result<R, EngineError>
    where
        R: Send + 'static,
        F: FnOnce(CancellationToken) -> Result<R, EngineError> + Send + 'static,
    {
        cancellation.checkpoint().inspect_err(|_| {
            observer.on_event(SynthesisEvent::Health {
                event: HealthEvent::Cancelled,
            });
        })?;
        observer.on_event(SynthesisEvent::StageStarted { stage });
        let started = Instant::now();
        let (sender, receiver) = mpsc::sync_channel(1);
        let stage_cancellation = cancellation.clone();
        let task_cancellation = cancellation.clone();
        let task = self
            .runtime
            .spawn_blocking(move || {
                let result = task_cancellation
                    .checkpoint()
                    .and_then(|()| work(task_cancellation));
                let _ignored_if_timed_out = sender.send(result);
            })
            .ok_or_else(|| EngineError::Runtime("blocking pool was not configured".to_owned()))?;

        loop {
            // Give an expired stage budget a stable classification even when
            // the request token has also been cancelled.
            let elapsed = started.elapsed();
            if elapsed >= budget {
                stage_cancellation.cancel();
                task.cancel();
                observer.on_event(SynthesisEvent::Health {
                    event: HealthEvent::BudgetExceeded,
                });
                return Err(EngineError::BudgetExceeded(stage));
            }
            if cancellation.is_cancelled() {
                task.cancel();
                observer.on_event(SynthesisEvent::Health {
                    event: HealthEvent::Cancelled,
                });
                return Err(EngineError::Cancelled);
            }
            match receiver.recv_timeout((budget - elapsed).min(TEXT_STALL_POLL)) {
                Ok(result) => {
                    // Deadline and caller cancellation take precedence over ANY
                    // result, including a backend error racing the boundary.
                    if started.elapsed() >= budget {
                        stage_cancellation.cancel();
                        observer.on_event(SynthesisEvent::Health {
                            event: HealthEvent::BudgetExceeded,
                        });
                        return Err(EngineError::BudgetExceeded(stage));
                    }
                    cancellation.checkpoint().inspect_err(|_| {
                        observer.on_event(SynthesisEvent::Health {
                            event: HealthEvent::Cancelled,
                        });
                    })?;
                    let result = result.inspect_err(|error| {
                        let event = match error {
                            EngineError::Cancelled => Some(HealthEvent::Cancelled),
                            EngineError::BudgetExceeded(_) => {
                                stage_cancellation.cancel();
                                Some(HealthEvent::BudgetExceeded)
                            }
                            _ => None,
                        };
                        if let Some(event) = event {
                            observer.on_event(SynthesisEvent::Health { event });
                        }
                    })?;
                    observer.on_event(SynthesisEvent::StageFinished {
                        stage,
                        elapsed: started.elapsed(),
                    });
                    return Ok(result);
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(EngineError::Runtime(
                        "blocking stage disconnected before producing a result".to_owned(),
                    ));
                }
            }
        }
    }
}

struct SynthesisAdmission {
    active: Arc<AtomicBool>,
}

impl Drop for SynthesisAdmission {
    fn drop(&mut self) {
        self.active.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn synthesis_request_language_is_explicit_and_defaults_to_english() {
        let request = SynthesisRequest::new("こんにちは");
        assert_eq!(request.language, SynthesisLanguage::English);
        let request = request.with_language(SynthesisLanguage::Japanese);
        assert_eq!(request.language, SynthesisLanguage::Japanese);
        assert_eq!(request.text, "こんにちは");
        assert_eq!(
            request.normalization_options,
            NormalizationOptions::default()
        );
    }

    #[test]
    fn non_english_requests_require_explicit_generator_language_support() {
        let engine = engine_with_frame_ceiling(1);
        for language in SynthesisLanguage::ALL {
            let mut generator = ScriptedFrameGenerator::emitting(1);
            let observer = RecordingObserver::default();
            let outcome = engine.synthesize(
                SynthesisRequest::new("hello").with_language(language),
                &TestTextPreparer,
                &mut generator,
                &CancellationToken::new(),
                &observer,
                None,
            );
            if language == SynthesisLanguage::English {
                assert_eq!(outcome.unwrap().generated_frames, 1);
                assert!(generator.began);
            } else {
                let error =
                    outcome.expect_err("unsupported languages must not fall back to English");
                assert!(matches!(error, EngineError::Generation(_)));
                assert!(error.to_string().contains(language.as_str()));
                assert!(!generator.began, "{language}: refusal must precede prefill");
                assert_eq!(generator.polls, 0);
                assert!(!observer.events().iter().any(|event| matches!(
                    event,
                    SynthesisEvent::ResourceAdmission { .. } | SynthesisEvent::StageStarted { .. }
                )));
            }
        }
    }

    #[test]
    fn generator_language_validation_precedes_geometry_and_preserves_reuse() {
        struct LanguageGenerator {
            inner: ScriptedFrameGenerator,
            validated: std::cell::Cell<Option<SynthesisLanguage>>,
            geometry_calls: std::cell::Cell<usize>,
        }
        impl FrameGenerator for LanguageGenerator {
            fn validate_request_language(
                &self,
                language: SynthesisLanguage,
            ) -> Result<(), GenerationError> {
                self.validated.set(Some(language));
                if language == SynthesisLanguage::Japanese {
                    Ok(())
                } else {
                    Err(GenerationError::new("prepared for japanese"))
                }
            }

            fn prompt_geometry(
                &self,
                prepared: &PreparedText,
                mode: UtteranceStart,
            ) -> Result<PromptGeometry, GenerationError> {
                self.geometry_calls.set(self.geometry_calls.get() + 1);
                self.inner.prompt_geometry(prepared, mode)
            }

            fn begin_utterance(
                &mut self,
                prepared: &PreparedText,
                mode: UtteranceStart,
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
                self.inner.next_frame()
            }
        }

        let engine = engine_with_frame_ceiling(1);
        let mut generator = LanguageGenerator {
            inner: ScriptedFrameGenerator::emitting(1),
            validated: std::cell::Cell::new(None),
            geometry_calls: std::cell::Cell::new(0),
        };
        for language in [SynthesisLanguage::English, SynthesisLanguage::Auto] {
            let error = engine
                .synthesize(
                    SynthesisRequest::new("こんにちは").with_language(language),
                    &TestTextPreparer,
                    &mut generator,
                    &CancellationToken::new(),
                    &|_| {},
                    None,
                )
                .expect_err("a prepared generator must reject mismatched requests");
            assert_eq!(
                error,
                EngineError::Generation(GenerationError::new("prepared for japanese"))
            );
            assert_eq!(generator.validated.get(), Some(language));
            assert_eq!(generator.geometry_calls.get(), 0);
            assert!(!generator.inner.began);
            assert_eq!(generator.inner.polls, 0);
        }
        let result = engine
            .synthesize(
                SynthesisRequest::new("こんにちは").with_language(SynthesisLanguage::Japanese),
                &TestTextPreparer,
                &mut generator,
                &CancellationToken::new(),
                &|_| {},
                None,
            )
            .expect("matching conditioning remains usable after language refusal");
        assert_eq!(result.generated_frames, 1);
        assert_eq!(generator.validated.get(), Some(SynthesisLanguage::Japanese));
        assert_eq!(generator.geometry_calls.get(), 1);
        assert!(generator.inner.began);
    }

    #[derive(Default)]
    struct RecordingObserver {
        events: Mutex<Vec<SynthesisEvent>>,
    }

    impl RecordingObserver {
        fn events(&self) -> Vec<SynthesisEvent> {
            self.events
                .lock()
                .expect("test observer lock poisoned")
                .clone()
        }
    }

    impl SynthesisObserver for RecordingObserver {
        fn on_event(&self, event: SynthesisEvent) {
            self.events
                .lock()
                .expect("test observer lock poisoned")
                .push(event);
        }
    }

    fn engine_with_budget(budget: Duration) -> TtsEngine {
        TtsEngine::new(EngineConfig {
            synthesis_stage_budget: budget,
            ..EngineConfig::default()
        })
        .expect("test engine builds")
    }

    #[test]
    fn active_frame_budget_does_not_bank_a_fast_prefix_or_credit_a_late_frame() {
        let config = EngineConfig {
            synthesis_stage_budget: Duration::from_millis(50),
            synthesis_frame_budget: Duration::from_millis(30),
            ..EngineConfig::default()
        };
        let budget = SynthesisBudget::default();
        for frame in 0..1_000 {
            budget
                .record_progress(frame, Duration::from_millis(40 + frame), 1, &config)
                .unwrap();
        }
        let last = Duration::from_millis(1_039);
        let boundary = last + config.synthesis_frame_budget;
        assert_eq!(budget.check(1_000, boundary, &config), Ok(()));
        let late = boundary + Duration::from_nanos(1);
        let error = EngineError::BudgetExceeded(EngineStage::Synthesis);
        assert_eq!(budget.check(1_000, late, &config), Err(error.clone()));
        assert_eq!(
            budget.record_progress(1_000, late, 1, &config),
            Err(error),
            "a late frame cannot reset the watchdog or earn more time"
        );
        assert_eq!(budget.last_progress_active.get(), Some(last));
    }

    #[test]
    fn active_frame_budget_preserves_startup_grace_and_saturating_aggregate_math() {
        let mut config = EngineConfig {
            synthesis_stage_budget: Duration::from_secs(2),
            synthesis_frame_budget: Duration::from_millis(50),
            ..EngineConfig::default()
        };
        let budget = SynthesisBudget::default();
        assert_eq!(budget.check(0, Duration::from_secs(2), &config), Ok(()));
        assert_eq!(
            budget.record_progress(
                0,
                Duration::from_secs(2) + Duration::from_nanos(1),
                1,
                &config,
            ),
            Err(EngineError::BudgetExceeded(EngineStage::Synthesis))
        );
        assert_eq!(budget.last_progress_active.get(), None);
        budget
            .record_progress(0, Duration::from_secs(1), 1, &config)
            .unwrap();
        assert_eq!(
            budget.check(1, Duration::from_millis(1_051), &config),
            Err(EngineError::BudgetExceeded(EngineStage::Synthesis)),
            "unused startup grace must not extend a later frame"
        );
        config.synthesis_stage_budget = Duration::MAX;
        config.synthesis_frame_budget = Duration::MAX;
        assert_eq!(
            budget.check(u64::MAX, Duration::from_secs(3), &config),
            Ok(()),
            "unrepresentable aggregate allowances saturate without wrapping"
        );
    }

    #[test]
    fn declared_codec_work_gets_bounded_time_without_extending_generation_or_total_budget() {
        let config = EngineConfig {
            synthesis_stage_budget: Duration::from_secs(2),
            synthesis_frame_budget: Duration::from_millis(50),
            ..EngineConfig::default()
        };
        let budget = SynthesisBudget::default();
        budget
            .record_progress(0, Duration::from_secs(1), 1, &config)
            .unwrap();
        let packet_work = audio::MAX_CODEC_PACKET_FRAMES;
        let later = Duration::from_secs(41);
        assert_eq!(
            budget.check_work(4_096, later, packet_work, &config),
            Ok(())
        );
        assert_eq!(
            budget.check(4_096, later, &config),
            Err(EngineError::BudgetExceeded(EngineStage::Synthesis)),
            "a declared codec packet must never enlarge the generator deadline"
        );
        assert_eq!(
            budget.check_work(1, Duration::from_secs(3), packet_work, &config),
            Err(EngineError::BudgetExceeded(EngineStage::Synthesis)),
            "the existing aggregate allowance remains authoritative"
        );
        budget
            .record_progress(4_096, later, packet_work, &config)
            .unwrap();
        assert_eq!(
            budget.check(4_096, later + config.synthesis_frame_budget, &config),
            Ok(()),
            "a completed nonempty partial packet is progress even without new frame credits"
        );
    }

    #[test]
    fn a_fast_prefix_cannot_hide_a_later_slow_frame() {
        const PREFIX: usize = 256;
        let engine = TtsEngine::new(EngineConfig {
            synthesis_stage_budget: Duration::from_secs(2),
            synthesis_frame_budget: Duration::from_millis(50),
            admission: admission::AdmissionPolicy {
                max_new_tokens: PREFIX as u64 + 1,
                heuristic_eos_backstop: false,
                ..admission::AdmissionPolicy::default()
            },
            ..EngineConfig::default()
        })
        .unwrap();
        let observer = RecordingObserver::default();
        let mut generator = PacedFrameGenerator {
            remaining: PREFIX,
            per_frame: Duration::ZERO,
            stall: Some(Duration::from_millis(100)),
            began: false,
        };
        let mut delivered = 0;
        let result = engine.synthesize_to(
            SynthesisRequest::new(""),
            &TestTextPreparer,
            &mut generator,
            &CancellationToken::new(),
            &observer,
            None,
            |_| {
                delivered += 1;
                Ok(())
            },
        );
        assert_eq!(
            result,
            Err(EngineError::BudgetExceeded(EngineStage::Synthesis))
        );
        assert_eq!(delivered, PREFIX, "the late frame must not reach the sink");
        assert!(observer.events().ends_with(&[SynthesisEvent::Health {
            event: HealthEvent::BudgetExceeded,
        }]));
    }

    /// An engine with both synthesis budgets pinned, for exercising the rolling deadline.
    fn engine_with_frame_budget(startup: Duration, per_frame: Duration) -> TtsEngine {
        TtsEngine::new(EngineConfig {
            synthesis_stage_budget: startup,
            synthesis_frame_budget: per_frame,
            ..EngineConfig::default()
        })
        .expect("test engine builds")
    }

    /// Emits `remaining` frames, each costing `per_frame`, then either stops at EOS or hangs.
    ///
    /// Real slowness and a real hang differ only in whether progress continues, which is exactly
    /// what the rolling deadline keys on — so both have to be expressible by one generator.
    /// `stall: None` ends the utterance cleanly; `Some(d)` wedges it, so the deadline is what ends
    /// it. Getting this wrong is easy and silent: a generator that hangs instead of stopping makes
    /// the "slow but legal" case fail as a budget refusal and look like the bug it was testing for.
    struct PacedFrameGenerator {
        remaining: usize,
        per_frame: Duration,
        stall: Option<Duration>,
        began: bool,
    }

    impl FrameGenerator for PacedFrameGenerator {
        fn begin_utterance(
            &mut self,
            _prepared: &PreparedText,
            _mode: UtteranceStart,
        ) -> Result<(), GenerationError> {
            self.began = true;
            Ok(())
        }

        fn append_text(&mut self, _prepared: &PreparedText) -> Result<(), GenerationError> {
            Err(GenerationError::new(
                "the pacing fake does not model text appends",
            ))
        }

        fn finish_text(&mut self) -> Result<(), GenerationError> {
            Err(GenerationError::new(
                "the pacing fake does not model text appends",
            ))
        }

        fn next_frame(&mut self) -> Result<FrameStep, GenerationError> {
            assert!(self.began, "next_frame before begin_utterance");
            if self.remaining == 0 {
                let Some(stall) = self.stall else {
                    return Ok(FrameStep::Finished);
                };
                thread::sleep(stall);
                return Ok(FrameStep::Frame(CodeFrame { codes: vec![0; 16] }));
            }
            self.remaining -= 1;
            thread::sleep(self.per_frame);
            Ok(FrameStep::Frame(CodeFrame { codes: vec![0; 16] }))
        }
    }

    /// The humane case: steady progress that would blow a flat whole-stage deadline still finishes.
    ///
    /// This is the regression that motivated the rolling budget — a twelve-word utterance was
    /// refused for being long while a two-word one passed, with nothing actually wrong. Ten frames
    /// at 20 ms each need ~200 ms, far past the 50 ms startup grace; only the per-frame term makes
    /// the run legal, so a reversion to a flat ceiling fails here.
    #[test]
    fn steady_progress_past_the_startup_grace_is_not_refused_for_being_long() {
        let engine = engine_with_frame_budget(Duration::from_millis(50), Duration::from_millis(30));
        let observer = RecordingObserver::default();
        let mut generator = PacedFrameGenerator {
            remaining: 10,
            per_frame: Duration::from_millis(20),
            stall: None,
            began: false,
        };

        let result = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &CancellationToken::new(),
                &observer,
                None,
            )
            .expect("a steadily-progressing run must not be refused");

        assert_eq!(
            result.generated_frames, 10,
            "all ten frames must survive; a flat 50 ms ceiling would have cut this at ~2"
        );
    }

    /// The other half: a generator that stops progressing is still caught, and caught promptly.
    ///
    /// Without this, "scale the budget with the work" could be satisfied by removing the budget.
    #[test]
    fn a_generator_that_stops_progressing_is_still_caught_within_its_earned_deadline() {
        let engine = engine_with_frame_budget(Duration::from_millis(50), Duration::from_millis(30));
        let observer = RecordingObserver::default();
        let mut generator = PacedFrameGenerator {
            remaining: 3,
            per_frame: Duration::from_millis(1),
            stall: Some(Duration::from_millis(400)),
            began: false,
        };

        let started = Instant::now();
        let error = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &CancellationToken::new(),
                &observer,
                None,
            )
            .expect_err("a stalled generator must still be refused");
        let elapsed = started.elapsed();

        assert_eq!(error, EngineError::BudgetExceeded(EngineStage::Synthesis));
        assert!(
            observer.events().contains(&SynthesisEvent::Health {
                event: HealthEvent::BudgetExceeded,
            }),
            "the stall must be reported on the health channel, not only as a return value"
        );
        assert_eq!(
            observer
                .events()
                .iter()
                .filter(|event| matches!(event, SynthesisEvent::FrameProgress { .. }))
                .count(),
            3,
            "the frame produced after the deadline must not be delivered"
        );
        // Three frames earn 50 + 3*30 = 140 ms. One 400 ms stall crosses it; the run must end on
        // that stall rather than accumulating further deadline it never earned.
        assert!(
            elapsed < Duration::from_millis(2000),
            "stall detection took {elapsed:?}; the deadline is not supposed to keep growing while \
             no frames are produced"
        );
    }

    /// A zero per-frame budget silently restores the flat deadline, so it is a configuration error.
    #[test]
    fn a_zero_frame_budget_is_rejected_rather_than_collapsing_to_a_flat_deadline() {
        let built = TtsEngine::new(EngineConfig {
            synthesis_frame_budget: Duration::ZERO,
            ..EngineConfig::default()
        });
        assert!(
            matches!(built, Err(EngineError::InvalidConfiguration(_))),
            "a zero per-frame budget must be refused, not accepted as a flat deadline"
        );
    }

    /// The unoptimized build gets a larger allowance, because it is slower for reasons that are
    /// not the caller's fault. Asserting the relationship rather than the constant keeps this
    /// honest if the measured multiplier is ever re-calibrated.
    #[test]
    fn an_unoptimized_build_is_granted_a_larger_synthesis_budget() {
        let config = EngineConfig::default();
        let expected = u32::from(cfg!(debug_assertions)) * (DEBUG_BUILD_SLOWDOWN - 1) + 1;
        assert_eq!(
            config.synthesis_frame_budget,
            DEFAULT_SYNTHESIS_FRAME_BUDGET * expected
        );
        assert_eq!(
            config.synthesis_stage_budget,
            DEFAULT_SYNTHESIS_BUDGET * expected
        );
        // Enrollment uses its separately configurable fixed per-reference budget.
        assert_eq!(config.enroll_stage_budget, DEFAULT_ENROLL_BUDGET);
    }

    /// Emits a fixed number of all-zero frames, then EOS. Panics if the loop skips prefill.
    ///
    /// `polls` counts every `next_frame` call, which is what separates "the generator stopped" from
    /// "the loop stopped asking": a ceiling-bound run never polls for the frame past the ceiling,
    /// while an EOS-bound run must poll exactly once more than it received.
    struct ScriptedFrameGenerator {
        remaining: usize,
        began: bool,
        endless: bool,
        polls: usize,
    }

    impl ScriptedFrameGenerator {
        fn emitting(frames: usize) -> Self {
            Self {
                remaining: frames,
                began: false,
                endless: false,
                polls: 0,
            }
        }

        /// Never returns `None`, so only the engine's own ceiling can end the utterance.
        fn endless() -> Self {
            Self {
                remaining: 0,
                began: false,
                endless: true,
                polls: 0,
            }
        }
    }

    impl FrameGenerator for ScriptedFrameGenerator {
        fn begin_utterance(
            &mut self,
            _prepared: &PreparedText,
            _mode: UtteranceStart,
        ) -> Result<(), GenerationError> {
            self.began = true;
            Ok(())
        }

        fn append_text(&mut self, _prepared: &PreparedText) -> Result<(), GenerationError> {
            Err(GenerationError::new(
                "the scripted fake does not model text appends",
            ))
        }

        fn finish_text(&mut self) -> Result<(), GenerationError> {
            Err(GenerationError::new(
                "the scripted fake does not model text appends",
            ))
        }

        fn next_frame(&mut self) -> Result<FrameStep, GenerationError> {
            assert!(self.began, "next_frame before begin_utterance");
            self.polls += 1;
            if self.endless {
                return Ok(FrameStep::Frame(CodeFrame { codes: vec![0; 16] }));
            }
            if self.remaining == 0 {
                return Ok(FrameStep::Finished);
            }
            self.remaining -= 1;
            Ok(FrameStep::Frame(CodeFrame { codes: vec![0; 16] }))
        }
    }

    /// A model that observes cancellation inside a frame, before producing output.
    /// Unguarded execution is forbidden so cohort tests prove the actual dispatch.
    pub(crate) struct FrameCheckpointGenerator<G> {
        pub(crate) inner: G,
        pub(crate) cancel: Option<CancellationToken>,
        pub(crate) completed: Arc<AtomicBool>,
    }

    impl<G: FrameGenerator> FrameGenerator for FrameCheckpointGenerator<G> {
        fn prompt_geometry(
            &self,
            prepared: &PreparedText,
            mode: UtteranceStart,
        ) -> Result<PromptGeometry, GenerationError> {
            self.inner.prompt_geometry(prepared, mode)
        }

        fn begin_utterance(
            &mut self,
            prepared: &PreparedText,
            mode: UtteranceStart,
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
            panic!("cohort bypassed the cooperative frame hook")
        }

        fn next_frame_with_checkpoint(
            &mut self,
            checkpoint: &dyn Fn() -> Result<(), EngineError>,
        ) -> Result<FrameStep, EngineError> {
            checkpoint()?;
            if let Some(token) = &self.cancel {
                token.cancel();
            }
            checkpoint()?;
            self.completed.store(true, Ordering::Release);
            self.inner.next_frame().map_err(EngineError::Generation)
        }
    }

    /// Makes bypassing the cooperative initialization hook an explicit test failure.
    pub(crate) struct CheckpointGenerator<G> {
        pub(crate) inner: G,
        pub(crate) cancel: Option<CancellationToken>,
        pub(crate) delay: Duration,
        pub(crate) completed: Arc<AtomicBool>,
    }

    impl<G: FrameGenerator> FrameGenerator for CheckpointGenerator<G> {
        fn prompt_geometry(
            &self,
            prepared: &PreparedText,
            mode: UtteranceStart,
        ) -> Result<PromptGeometry, GenerationError> {
            self.inner.prompt_geometry(prepared, mode)
        }

        fn begin_utterance(
            &mut self,
            _prepared: &PreparedText,
            _mode: UtteranceStart,
        ) -> Result<(), GenerationError> {
            panic!("engine bypassed the cooperative prefill hook")
        }

        fn begin_utterance_with_checkpoint(
            &mut self,
            prepared: &PreparedText,
            mode: UtteranceStart,
            checkpoint: &dyn Fn() -> Result<(), EngineError>,
        ) -> Result<(), EngineError> {
            checkpoint()?;
            if let Some(token) = &self.cancel {
                token.cancel();
            }
            if !self.delay.is_zero() {
                thread::sleep(self.delay);
            }
            checkpoint()?;
            self.inner
                .begin_utterance(prepared, mode)
                .map_err(EngineError::Generation)?;
            self.completed.store(true, Ordering::Release);
            Ok(())
        }

        fn append_text(&mut self, prepared: &PreparedText) -> Result<(), GenerationError> {
            self.inner.append_text(prepared)
        }

        fn finish_text(&mut self) -> Result<(), GenerationError> {
            self.inner.finish_text()
        }

        fn next_frame(&mut self) -> Result<FrameStep, GenerationError> {
            self.inner.next_frame()
        }
    }

    #[test]
    fn cooperative_prefill_preserves_cancellation_and_releases_engine_for_reuse() {
        let engine = engine_with_budget(Duration::from_secs(5));
        let cancellation = CancellationToken::new();
        let completed = Arc::new(AtomicBool::new(false));
        let mut generator = CheckpointGenerator {
            inner: ScriptedFrameGenerator::emitting(1),
            cancel: Some(cancellation.clone()),
            delay: Duration::ZERO,
            completed: Arc::clone(&completed),
        };
        let observer = RecordingObserver::default();
        let error = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &cancellation,
                &observer,
                None,
            )
            .expect_err("cancellation must interrupt initialization");
        assert_eq!(error, EngineError::Cancelled);
        assert!(!completed.load(Ordering::Acquire));
        assert!(
            !observer
                .events()
                .iter()
                .any(|event| { matches!(event, SynthesisEvent::FrameProgress { .. }) })
        );

        generator.cancel = None;
        let result = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &CancellationToken::new(),
                &RecordingObserver::default(),
                None,
            )
            .expect("cancelled initialization releases engine ownership");
        assert_eq!(result.generated_frames, 1);
        assert!(completed.load(Ordering::Acquire));
    }

    #[test]
    fn cooperative_prefill_keeps_the_startup_deadline_error() {
        let engine = engine_with_budget(Duration::from_millis(2));
        let completed = Arc::new(AtomicBool::new(false));
        let mut generator = CheckpointGenerator {
            inner: ScriptedFrameGenerator::emitting(1),
            cancel: None,
            delay: Duration::from_millis(10),
            completed: Arc::clone(&completed),
        };
        let error = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &CancellationToken::new(),
                &RecordingObserver::default(),
                None,
            )
            .expect_err("prefill consumes the startup budget before its first frame");
        assert_eq!(error, EngineError::BudgetExceeded(EngineStage::Synthesis));
        assert!(!completed.load(Ordering::Acquire));
    }

    #[test]
    fn cooperative_frame_cancellation_stops_before_delivery_and_releases_engine() {
        struct FrameCheckpoint {
            inner: ScriptedFrameGenerator,
            cancel: Option<CancellationToken>,
        }
        impl FrameGenerator for FrameCheckpoint {
            fn begin_utterance(
                &mut self,
                prepared: &PreparedText,
                mode: UtteranceStart,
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
                panic!("the engine bypassed the cooperative frame hook")
            }
            fn next_frame_with_checkpoint(
                &mut self,
                checkpoint: &dyn Fn() -> Result<(), EngineError>,
            ) -> Result<FrameStep, EngineError> {
                checkpoint()?;
                if let Some(token) = &self.cancel {
                    token.cancel();
                }
                checkpoint()?;
                self.inner.next_frame().map_err(EngineError::Generation)
            }
        }
        let engine = engine_with_budget(Duration::from_secs(5));
        let token = CancellationToken::new();
        let mut generator = FrameCheckpoint {
            inner: ScriptedFrameGenerator::emitting(1),
            cancel: Some(token.clone()),
        };
        let observer = RecordingObserver::default();
        let error = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &token,
                &observer,
                None,
            )
            .unwrap_err();
        assert_eq!(error, EngineError::Cancelled);
        assert_eq!(generator.inner.polls, 0);
        assert!(
            !observer
                .events()
                .iter()
                .any(|event| matches!(event, SynthesisEvent::FrameProgress { .. }))
        );
        generator.cancel = None;
        let result = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &CancellationToken::new(),
                &RecordingObserver::default(),
                None,
            )
            .unwrap();
        assert_eq!(result.generated_frames, 1);
    }

    #[test]
    fn default_prefill_postcheck_keeps_cancellation_over_a_model_failure() {
        struct CancellingFailure(CancellationToken);
        impl FrameGenerator for CancellingFailure {
            fn begin_utterance(
                &mut self,
                _prepared: &PreparedText,
                _mode: UtteranceStart,
            ) -> Result<(), GenerationError> {
                self.0.cancel();
                Err(GenerationError::new("simultaneous model failure"))
            }

            fn append_text(&mut self, _: &PreparedText) -> Result<(), GenerationError> {
                unreachable!()
            }

            fn finish_text(&mut self) -> Result<(), GenerationError> {
                unreachable!()
            }

            fn next_frame(&mut self) -> Result<FrameStep, GenerationError> {
                self.0.cancel();
                Err(GenerationError::new("simultaneous frame failure"))
            }
        }
        let token = CancellationToken::new();
        let prepared = TestTextPreparer
            .prepare("", &NormalizationOptions::default())
            .unwrap();
        let error = CancellingFailure(token.clone())
            .begin_utterance_with_checkpoint(&prepared, UtteranceStart::Fresh, &|| {
                token.checkpoint()
            })
            .unwrap_err();
        assert_eq!(error, EngineError::Cancelled);
        let token = CancellationToken::new();
        assert_eq!(
            CancellingFailure(token.clone()).next_frame_with_checkpoint(&|| token.checkpoint()),
            Err(EngineError::Cancelled)
        );
    }

    struct GeneratorWithGeometry<G> {
        inner: G,
        geometry: PromptGeometry,
    }

    impl<G: FrameGenerator> FrameGenerator for GeneratorWithGeometry<G> {
        fn prompt_geometry(
            &self,
            _prepared: &PreparedText,
            _mode: UtteranceStart,
        ) -> Result<PromptGeometry, GenerationError> {
            Ok(self.geometry)
        }

        fn begin_utterance(
            &mut self,
            prepared: &PreparedText,
            mode: UtteranceStart,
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
            self.inner.next_frame()
        }
    }

    /// An engine whose admitted ceiling is exactly `max_new_tokens` frames.
    fn engine_with_frame_ceiling(max_new_tokens: u64) -> TtsEngine {
        TtsEngine::new(EngineConfig {
            synthesis_stage_budget: Duration::from_secs(5),
            admission: admission::AdmissionPolicy {
                max_new_tokens,
                ..admission::AdmissionPolicy::default()
            },
            ..EngineConfig::default()
        })
        .expect("test engine builds")
    }

    /// The ceiling the engine admitted this request under, as the observer saw it.
    fn admitted_ceiling(observer: &RecordingObserver) -> u64 {
        observer
            .events()
            .into_iter()
            .find_map(|event| match event {
                SynthesisEvent::ResourceAdmission {
                    admitted: true,
                    predicted_max_frames,
                    ..
                } => Some(predicted_max_frames),
                _ => None,
            })
            .expect("an admitted request reports its frame ceiling")
    }

    struct TestTextPreparer;

    impl TextPreparer for TestTextPreparer {
        fn prepare(
            &self,
            _text: &str,
            options: &NormalizationOptions,
        ) -> Result<PreparedText, TextPreparationError> {
            Ok(PreparedText::new(
                vec![7, 11],
                NormalizationTrace {
                    mode: options.mode,
                    unicode_version: "15.1.0".to_owned(),
                    changes: vec![NormalizationChange {
                        rule: "unicode_nfc",
                        before: "caller-owned secret".to_owned(),
                        after: "caller-owned secret".to_owned(),
                    }],
                },
            ))
        }
    }

    /// The EOS case: the generator decides, and the loop asks exactly once past the last frame.
    ///
    /// Frame count alone cannot make this claim — a ceiling that happened to equal the frame count
    /// would produce the same number. Asserting the ceiling had slack *and* that the loop polled
    /// for the frame after the last one pins the stop to the generator's `None`.
    #[test]
    fn the_decode_loop_stops_on_the_generators_eos_and_polls_exactly_once_past_it() {
        let engine = engine_with_frame_ceiling(64);
        let observer = RecordingObserver::default();
        let mut generator = ScriptedFrameGenerator::emitting(3);

        let result = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &CancellationToken::new(),
                &observer,
                None,
            )
            .expect("scripted pipeline succeeds");

        let ceiling = admitted_ceiling(&observer);
        assert!(
            ceiling > 3,
            "ceiling {ceiling} must exceed the 3 emitted frames, or the stop is ambiguous"
        );
        assert_eq!(result.generated_frames, 3, "EOS bounds the utterance");
        assert_eq!(result.stop_reason, admission::StopReason::EndOfSpeech);
        assert_eq!(result.frame_limit, ceiling);
        assert_eq!(result.utterance_start, UtteranceStart::Fresh);
        assert_eq!(result.code_frames.len(), 3);
        assert_eq!(
            generator.polls, 4,
            "the loop must poll once past the last frame to observe EOS, and then stop"
        );
    }

    #[test]
    fn a_streamed_frame_has_one_owner_and_is_counted_only_after_delivery() {
        let engine = engine_with_frame_ceiling(64);
        let run = |refuse_at, observer: &RecordingObserver| {
            let mut frames = Vec::new();
            let result = engine.synthesize_to(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut ScriptedFrameGenerator::emitting(3),
                &CancellationToken::new(),
                observer,
                None,
                |frame| {
                    if frames.len() == refuse_at {
                        return Err(GenerationError::new("sink closed"));
                    }
                    frames.push(frame);
                    Ok(())
                },
            );
            (result, frames)
        };
        let (result, accepted) = run(usize::MAX, &RecordingObserver::default());
        let result = result.unwrap();
        assert_eq!(result.generated_frames, accepted.len() as u64);
        assert_eq!(accepted.len(), 3);
        assert_eq!(result.code_frames.capacity(), 0);
        assert_eq!(result.stop_reason, admission::StopReason::EndOfSpeech);

        let observer = RecordingObserver::default();
        let (refused, accepted) = run(1, &observer);
        assert!(matches!(refused, Err(EngineError::Generation(_))));
        assert_eq!(accepted.len(), 1);
        assert_eq!(
            observer
                .events()
                .iter()
                .filter(|event| matches!(event, SynthesisEvent::FrameProgress { .. }))
                .count(),
            1
        );
    }

    /// The ceiling case: a generator that never stops is truncated at exactly the admitted ceiling.
    ///
    /// This is where an off-by-one would live, and where nothing else would catch it — a loop that
    /// ran one frame long or short would still look like "it stopped".
    #[test]
    fn a_generator_that_never_stops_is_truncated_exactly_at_the_admitted_ceiling() {
        let engine = engine_with_frame_ceiling(5);
        let observer = RecordingObserver::default();
        let mut generator = ScriptedFrameGenerator::endless();

        let result = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &CancellationToken::new(),
                &observer,
                None,
            )
            .expect("a ceiling-bound utterance still completes");

        let ceiling = admitted_ceiling(&observer);
        assert_eq!(
            ceiling, 5,
            "the policy's max_new_tokens is the ceiling here"
        );
        assert_eq!(
            result.generated_frames, ceiling,
            "an endless generator must be cut at the ceiling, not one frame either side"
        );
        assert_eq!(result.code_frames.len() as u64, ceiling);
        assert_eq!(result.stop_reason, admission::StopReason::FrameCapReached);
        assert_eq!(result.frame_limit, ceiling);
        assert_eq!(
            generator.polls as u64, ceiling,
            "once the ceiling is reached the loop must stop asking, not poll a discarded frame"
        );
    }

    /// At the ceiling EOS has NOT been observed: do not promote a plausible ending to proof.
    #[test]
    fn eos_landing_exactly_on_the_ceiling_yields_the_ceiling_frames() {
        let engine = engine_with_frame_ceiling(4);
        let observer = RecordingObserver::default();
        let mut generator = ScriptedFrameGenerator::emitting(4);

        let result = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &CancellationToken::new(),
                &observer,
                None,
            )
            .expect("scripted pipeline succeeds");

        assert_eq!(admitted_ceiling(&observer), 4);
        assert_eq!(result.generated_frames, 4);
        assert_eq!(result.stop_reason, admission::StopReason::FrameCapReached);
        assert_eq!(
            generator.polls, 4,
            "the ceiling is reached first, so the generator is never asked for a fifth frame"
        );
    }

    #[test]
    fn cancellation_from_the_final_consumer_preserves_delivery_without_reporting_completion() {
        let engine = engine_with_frame_ceiling(1);
        let token = CancellationToken::new();
        let observer = RecordingObserver::default();
        let mut generator = ScriptedFrameGenerator::endless();
        let mut delivered = 0;
        let error = engine
            .synthesize_to(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &token,
                &observer,
                None,
                |_| {
                    delivered += 1;
                    token.cancel();
                    Ok(())
                },
            )
            .expect_err("a cancellation at the frame cap must end the run");
        assert_eq!(error, EngineError::Cancelled);
        assert_eq!(delivered, 1);
        assert!(observer.events().ends_with(&[
            SynthesisEvent::FrameProgress { frame: 0 },
            SynthesisEvent::Health {
                event: HealthEvent::Cancelled
            },
        ]));
    }

    #[test]
    fn slow_frame_delivery_cannot_pay_for_itself_with_new_deadline_credit() {
        let engine = TtsEngine::new(EngineConfig {
            synthesis_stage_budget: Duration::from_millis(100),
            synthesis_frame_budget: Duration::from_secs(1),
            admission: admission::AdmissionPolicy {
                max_new_tokens: 1,
                ..admission::AdmissionPolicy::default()
            },
            ..EngineConfig::default()
        })
        .unwrap();
        // Exercise a successful sink, a failed sink, and an observer that stalls
        // after a successful delivery. All must use the pre-delivery deadline.
        for (fail_callback, delay_observer) in [(false, false), (true, false), (false, true)] {
            let recorded = RecordingObserver::default();
            let observer = |event| {
                let is_progress = matches!(event, SynthesisEvent::FrameProgress { .. });
                recorded.on_event(event);
                if delay_observer && is_progress {
                    thread::sleep(Duration::from_millis(150));
                }
            };
            let mut generator = ScriptedFrameGenerator::endless();
            let mut deliveries = 0;
            let outcome = engine.synthesize_to(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &CancellationToken::new(),
                &observer,
                None,
                |_| {
                    deliveries += 1;
                    if !delay_observer {
                        thread::sleep(Duration::from_millis(150));
                    }
                    if fail_callback {
                        Err(GenerationError::new("late sink failure"))
                    } else {
                        Ok(())
                    }
                },
            );
            assert_eq!(
                outcome,
                Err(EngineError::BudgetExceeded(EngineStage::Synthesis)),
                "failed={fail_callback}, observer_delay={delay_observer}"
            );
            assert_eq!(deliveries, 1, "the deadline must expire inside delivery");
            assert_eq!(generator.polls, 1, "no subsequent frame may be attempted");
            let events = recorded.events();
            assert_eq!(
                events
                    .iter()
                    .filter(|event| matches!(event, SynthesisEvent::FrameProgress { .. }))
                    .count(),
                usize::from(!fail_callback),
                "accepted ownership must remain visible even when delivery was late"
            );
            assert!(events.ends_with(&[SynthesisEvent::Health {
                event: HealthEvent::BudgetExceeded,
            }]));
            assert!(
                !events
                    .iter()
                    .any(|event| matches!(event, SynthesisEvent::StageFinished { .. }))
            );
        }
        engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut ScriptedFrameGenerator::emitting(1),
                &CancellationToken::new(),
                &|_| {},
                None,
            )
            .expect("an expired delivery must release the engine lease");
    }

    #[test]
    fn a_failing_frame_consumer_preserves_cancellation_precedence() {
        let engine = engine_with_frame_ceiling(1);
        for cancel in [false, true] {
            let token = CancellationToken::new();
            let observer = RecordingObserver::default();
            let sink_error = GenerationError::new("sink failed during delivery");
            let outcome = engine.synthesize_to(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut ScriptedFrameGenerator::endless(),
                &token,
                &observer,
                None,
                |_| {
                    if cancel {
                        token.cancel();
                    }
                    Err(sink_error.clone())
                },
            );
            assert_eq!(
                outcome,
                Err(if cancel {
                    EngineError::Cancelled
                } else {
                    EngineError::Generation(sink_error)
                })
            );
            assert!(!observer.events().iter().any(|event| matches!(
                event,
                SynthesisEvent::FrameProgress { .. } | SynthesisEvent::StageFinished { .. }
            )));
            if cancel {
                assert!(observer.events().ends_with(&[SynthesisEvent::Health {
                    event: HealthEvent::Cancelled,
                }]));
            }
        }
    }

    #[test]
    fn late_pcm_delivery_keeps_packet_evidence_and_releases_decoder_state() {
        struct Decoder {
            ended: bool,
        }
        impl CodecDecoder for Decoder {
            fn codes_per_frame(&self) -> usize {
                16
            }

            fn begin_utterance(
                &mut self,
                checkpoint: &dyn Fn() -> Result<(), EngineError>,
            ) -> Result<(), EngineError> {
                checkpoint()
            }

            fn decode_packet(
                &mut self,
                _codes: &[u32],
                frames: usize,
                output: &mut Vec<f32>,
                checkpoint: &dyn Fn() -> Result<(), EngineError>,
            ) -> Result<(), EngineError> {
                checkpoint()?;
                output.resize(frames * audio::SAMPLES_PER_FRAME, 0.25);
                Ok(())
            }

            fn end_utterance(&mut self) {
                self.ended = true;
            }
        }
        let engine = TtsEngine::new(EngineConfig {
            synthesis_stage_budget: Duration::from_millis(100),
            synthesis_frame_budget: Duration::from_secs(1),
            admission: admission::AdmissionPolicy {
                max_new_tokens: 1,
                ..admission::AdmissionPolicy::default()
            },
            ..EngineConfig::default()
        })
        .unwrap();
        let observer = RecordingObserver::default();
        let mut decoder = Decoder { ended: false };
        let mut delivered = Vec::new();
        let outcome = engine.synthesize_pcm_to(
            SynthesisRequest::new(""),
            &TestTextPreparer,
            &mut ScriptedFrameGenerator::endless(),
            &mut decoder,
            1,
            &CancellationToken::new(),
            &observer,
            None,
            |samples, frames| {
                assert_eq!(frames, 1);
                delivered.extend_from_slice(samples);
                thread::sleep(Duration::from_millis(150));
                Ok(())
            },
        );
        assert_eq!(
            outcome,
            Err(EngineError::BudgetExceeded(EngineStage::Synthesis))
        );
        assert_eq!(delivered, vec![0.25; audio::SAMPLES_PER_FRAME]);
        assert!(
            decoder.ended,
            "expiry must release request-local codec state"
        );
        assert!(observer.events().ends_with(&[
            SynthesisEvent::PacketEmitted {
                frame_count: 1,
                sample_count: audio::SAMPLES_PER_FRAME,
            },
            SynthesisEvent::FrameProgress { frame: 0 },
            SynthesisEvent::Health {
                event: HealthEvent::BudgetExceeded,
            },
        ]));
    }

    #[test]
    fn cancellation_after_preparation_or_admission_prevents_prefill() {
        let engine = engine_with_frame_ceiling(1);
        for cancel_at_preparation in [true, false] {
            let token = CancellationToken::new();
            let mut generator = ScriptedFrameGenerator::endless();
            let error = engine
                .synthesize(
                    SynthesisRequest::new("").with_normalization_trace(true),
                    &TestTextPreparer,
                    &mut generator,
                    &token,
                    &|event| {
                        if (cancel_at_preparation
                            && matches!(event, SynthesisEvent::TextPrepared { .. }))
                            || (!cancel_at_preparation
                                && matches!(event, SynthesisEvent::StageStarted { .. }))
                        {
                            token.cancel();
                        }
                    },
                    None,
                )
                .expect_err("cancel before prefill");
            assert_eq!(error, EngineError::Cancelled);
            assert!(!generator.began);
        }
    }

    #[test]
    fn the_decode_loop_drives_the_generator_and_reports_every_frame() {
        let engine = engine_with_budget(Duration::from_secs(1));
        let cancellation = CancellationToken::new();
        let observer = RecordingObserver::default();
        let mut generator = ScriptedFrameGenerator::emitting(2);

        let result = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &cancellation,
                &observer,
                None,
            )
            .expect("scripted pipeline succeeds");

        assert_eq!(result.generated_frames, 2);
        assert_eq!(result.code_frames.len(), 2);
        assert!(
            result
                .code_frames
                .iter()
                .all(|frame| frame.codes.len() == 16)
        );
        assert_eq!(result.prepared_token_count, 2);
        let events = observer.events();
        assert!(
            matches!(
                events.as_slice(),
                [
                    SynthesisEvent::Admission { accepted: true },
                    // Resource admission runs after tokenization and before the first stage.
                    SynthesisEvent::ResourceAdmission { admitted: true, .. },
                    SynthesisEvent::StageStarted {
                        stage: EngineStage::Synthesis,
                    },
                    SynthesisEvent::FrameProgress { frame: 0 },
                    SynthesisEvent::FrameProgress { frame: 1 },
                    SynthesisEvent::StageFinished {
                        stage: EngineStage::Synthesis,
                        ..
                    },
                ]
            ),
            "unexpected event sequence: {events:?}"
        );
    }

    /// The load-bearing promise: an unaffordable request is refused having allocated nothing.
    ///
    /// Proven by the *absence* of any stage event — if a stage had started, work would already have
    /// been committed, which is the "died halfway through" failure admission exists to prevent.
    #[test]
    fn an_unaffordable_request_is_refused_before_any_stage_runs() {
        let mut config = EngineConfig {
            synthesis_stage_budget: Duration::from_secs(1),
            ..EngineConfig::default()
        };
        // A budget far below even the bounded per-utterance state.
        config.admission.budget_bytes = 1;
        let engine = TtsEngine::new(config).expect("engine builds");
        let cancellation = CancellationToken::new();
        let observer = RecordingObserver::default();

        let error = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut ScriptedFrameGenerator::emitting(0),
                &cancellation,
                &observer,
                None,
            )
            .expect_err("an unaffordable request must be refused");

        assert!(
            matches!(error, EngineError::ResourceAdmission(_)),
            "got {error}"
        );

        let events = observer.events();
        assert!(
            !events.iter().any(|event| matches!(
                event,
                SynthesisEvent::StageStarted { .. }
                    | SynthesisEvent::StageFinished { .. }
                    | SynthesisEvent::FrameProgress { .. }
            )),
            "a refused request must not start any stage; got {events:?}"
        );
        // The rejection is visible in the stream, not only in the error string.
        assert!(
            events.iter().any(|event| matches!(
                event,
                SynthesisEvent::ResourceAdmission {
                    admitted: false,
                    ..
                }
            )),
            "a capacity refusal must appear in the event stream: {events:?}"
        );
    }

    #[test]
    fn a_long_reference_prefix_uses_actual_f32_kv_and_is_refused_before_prefill() {
        let mut config = EngineConfig::default();
        config.admission.max_new_tokens = 128;
        config.admission.heuristic_eos_backstop = false;
        config.admission.kv_dtype = admission::KvDtype::Bf16;
        config.admission.budget_bytes = config
            .admission
            .admit_with_text_tokens(1_210, 2)
            .expect("the incorrect bf16 estimate fits")
            .predicted_peak_bytes;
        let engine = TtsEngine::new(config).expect("engine");
        let observer = RecordingObserver::default();
        let mut generator = GeneratorWithGeometry {
            inner: ScriptedFrameGenerator::emitting(1),
            geometry: PromptGeometry {
                prefill_positions: 1_210,
                kv_dtype: Some(admission::KvDtype::F32),
                continuation_prefills_text: false,
            },
        };
        let error = engine
            .synthesize(
                SynthesisRequest::new("short target"),
                &TestTextPreparer,
                &mut generator,
                &CancellationToken::new(),
                &observer,
                None,
            )
            .expect_err("the actual f32 reference prefix exceeds the budget");
        assert!(matches!(
            error,
            EngineError::ResourceAdmission(admission::AdmissionRejection::BudgetExceeded { .. })
        ));
        assert!(
            !generator.inner.began,
            "rejection must precede generator startup"
        );
        assert_eq!(generator.inner.polls, 0);
        assert!(
            !observer
                .events()
                .iter()
                .any(|event| matches!(event, SynthesisEvent::StageStarted { .. }))
        );
    }

    #[test]
    fn prefix_context_and_arithmetic_overflow_refuse_before_generator_start() {
        for arithmetic_overflow in [false, true] {
            let mut config = EngineConfig::default();
            config.admission.budget_bytes = u64::MAX;
            config.admission.max_new_tokens = 1;
            config.admission.heuristic_eos_backstop = false;
            if arithmetic_overflow {
                config.admission.ring_buffer_bytes = u64::MAX;
            }
            let engine = TtsEngine::new(config).expect("engine");
            let mut generator = GeneratorWithGeometry {
                inner: ScriptedFrameGenerator::emitting(1),
                geometry: PromptGeometry {
                    prefill_positions: if arithmetic_overflow {
                        10
                    } else {
                        admission::MAX_CONTEXT_TOKENS
                    },
                    kv_dtype: Some(admission::KvDtype::F32),
                    continuation_prefills_text: false,
                },
            };
            let error = engine
                .synthesize(
                    SynthesisRequest::new(""),
                    &TestTextPreparer,
                    &mut generator,
                    &CancellationToken::new(),
                    &RecordingObserver::default(),
                    None,
                )
                .expect_err("invalid geometry or overflow must refuse before prefill");
            if arithmetic_overflow {
                assert!(matches!(
                    error,
                    EngineError::ResourceAdmission(admission::AdmissionRejection::Overflow { .. })
                ));
            } else {
                assert!(matches!(
                    error,
                    EngineError::ResourceAdmission(
                        admission::AdmissionRejection::PromptExceedsContext { .. }
                    )
                ));
            }
            assert!(!generator.inner.began);
            assert_eq!(generator.inner.polls, 0);
        }
    }

    #[test]
    fn the_admission_policy_is_configurable_and_defaults_are_documented() {
        let config = EngineConfig::default();
        assert_eq!(
            config.admission.budget_bytes,
            admission::DEFAULT_BUDGET_BYTES
        );
        assert_eq!(
            config.admission.max_new_tokens,
            admission::DEFAULT_MAX_NEW_TOKENS
        );
        // The default policy applies the text-derived EOS backstop: a 512-token prompt is
        // granted `512 * 4 + 64` frames, not the flat 8,192-frame ceiling — the sampled EOS is a
        // stochastic stop, so an unbounded default would let one unlucky utterance run for
        // minutes. The flat ceiling still binds for explicit caps (see the admission tests).
        let plan = config
            .admission
            .admit(512)
            .expect("the documented default must admit its own worked case");
        assert_eq!(
            plan.predicted_max_frames,
            512 * admission::HEURISTIC_FRAMES_PER_PROMPT_TOKEN
                + admission::HEURISTIC_FRAME_HEADROOM
        );
        assert!(plan.fits());

        // And the worked 8192-frame sizing case still admits when the cap is explicit.
        let mut explicit = config.admission;
        explicit.heuristic_eos_backstop = false;
        let plan = explicit
            .admit(512)
            .expect("the documented explicit-cap case must admit");
        assert_eq!(plan.predicted_max_frames, admission::DEFAULT_MAX_NEW_TOKENS);
        assert!(plan.fits());
    }

    #[test]
    fn cancellation_is_observed_before_the_cpu_stage_starts() {
        let engine = engine_with_budget(Duration::from_secs(1));
        let cancellation = CancellationToken::new();
        cancellation.cancel();
        let observer = RecordingObserver::default();

        let error = engine
            .synthesize(
                SynthesisRequest::new("cancelled"),
                &TestTextPreparer,
                &mut ScriptedFrameGenerator::emitting(0),
                &cancellation,
                &observer,
                None,
            )
            .expect_err("cancelled request must not run");

        assert_eq!(error, EngineError::Cancelled);
        assert_eq!(
            observer.events(),
            vec![
                SynthesisEvent::Admission { accepted: true },
                SynthesisEvent::Health {
                    event: HealthEvent::Cancelled,
                },
            ]
        );
    }

    #[cfg(feature = "engine-runtime")]
    #[test]
    fn runtime_context_owned_stage_preserves_caller_and_explicit_cancellation() {
        use asupersync::{Budget, Cx, cx::cap, runtime::SpawnError};

        // This exercises the real blocking pool used by the enrollment shell,
        // not model inference or voice enrollment. The engine owns that pool;
        // submitting a stage must not grant its caller any new Cx capability.
        let engine = engine_with_budget(Duration::from_secs(5));
        let caller = engine
            .runtime
            .request_cx_with_budget(Budget::INFINITE.with_cost_quota(23));
        let _caller = Cx::set_current(Some(caller.clone()));
        {
            let _restriction = caller.restrict::<cap::None>().set_current_restricted();
            let denied = Cx::current().expect("restricted caller installed");
            assert!(denied.timer_driver().is_none());
            assert!(!denied.capabilities().io);
            assert!(matches!(
                denied.spawn_blocking(|_| 42),
                Err(SpawnError::RuntimeUnavailable)
            ));
            let cancellation = CancellationToken::new();
            let observer = RecordingObserver::default();
            let (value, worker) = engine
                .run_stage(
                    EngineStage::Enrollment,
                    Duration::from_secs(5),
                    &cancellation,
                    &observer,
                    |token| {
                        token.checkpoint()?;
                        Ok((42, thread::current().id()))
                    },
                )
                .expect("the explicitly owned pool executes the stage");
            assert_eq!(value, 42);
            assert_ne!(
                worker,
                thread::current().id(),
                "stage must leave the caller"
            );
            assert!(matches!(
                observer.events().as_slice(),
                [
                    SynthesisEvent::StageStarted {
                        stage: EngineStage::Enrollment
                    },
                    SynthesisEvent::StageFinished {
                        stage: EngineStage::Enrollment,
                        ..
                    }
                ]
            ));

            cancellation.cancel();
            let entered = Arc::new(AtomicBool::new(false));
            let entered_work = Arc::clone(&entered);
            assert_eq!(
                engine.run_stage(
                    EngineStage::Enrollment,
                    Duration::from_secs(5),
                    &cancellation,
                    &observer,
                    move |_| {
                        entered_work.store(true, Ordering::Release);
                        Ok(())
                    },
                ),
                Err(EngineError::Cancelled)
            );
            assert!(!entered.load(Ordering::Acquire));
            assert_eq!(Cx::current().unwrap().task_id(), caller.task_id());
            assert_eq!(Cx::current().unwrap().budget(), caller.budget());
            assert_eq!(Cx::current().unwrap().capabilities(), denied.capabilities());
            assert!(matches!(
                Cx::current().unwrap().spawn_blocking(|_| 42),
                Err(SpawnError::RuntimeUnavailable)
            ));
        }
        assert_eq!(Cx::current().unwrap().task_id(), caller.task_id());
        assert_eq!(Cx::current().unwrap().capabilities(), caller.capabilities());
        assert!(
            caller.checkpoint().is_ok(),
            "engine cancellation stays explicit"
        );
    }

    #[cfg(feature = "engine-runtime")]
    #[test]
    fn stage_budget_cancels_cooperative_cpu_work() {
        let engine = engine_with_budget(Duration::from_millis(5));
        let cancellation = CancellationToken::new();
        let observer = RecordingObserver::default();

        let error = engine
            .run_stage(
                EngineStage::Synthesis,
                Duration::from_millis(5),
                &cancellation,
                &observer,
                |token| -> Result<(), EngineError> {
                    loop {
                        token.checkpoint()?;
                        thread::sleep(Duration::from_millis(1));
                    }
                },
            )
            .expect_err("long stage must time out");

        assert_eq!(error, EngineError::BudgetExceeded(EngineStage::Synthesis));
        assert!(cancellation.is_cancelled());
        assert!(observer.events().contains(&SynthesisEvent::Health {
            event: HealthEvent::BudgetExceeded,
        }));
    }

    mod enrollment {
        use super::*;

        fn limits() -> EnrollmentLimits {
            EnrollmentLimits {
                sample_rate: 24_000,
                min_samples: 3,
                max_samples: 16,
                embedding_dim: 3,
                codec: Some(EnrollmentCodecLimits {
                    code_groups: 2,
                    vocabulary_size: 8,
                    samples_per_frame: 4,
                }),
            }
        }

        fn request(include_codec_codes: bool) -> EnrollmentRequest {
            EnrollmentRequest {
                pcm: vec![0.25; 9],
                sample_rate: 24_000,
                include_codec_codes,
            }
        }

        fn features(include_codec_codes: bool) -> EnrollmentResult {
            EnrollmentResult {
                embedding: vec![0.5, -0.25, 0.125],
                codec_codes: include_codec_codes.then(|| vec![0, 1, 2, 3, 4, 5]),
            }
        }

        #[test]
        fn inputs_require_supported_rate_bounded_duration_and_finite_pcm() {
            let valid = request(false);
            valid.validate(&limits()).unwrap();
            for bad in [
                EnrollmentRequest {
                    sample_rate: 48_000,
                    ..valid.clone()
                },
                EnrollmentRequest {
                    pcm: Vec::new(),
                    ..valid.clone()
                },
                EnrollmentRequest {
                    pcm: vec![0.0; 2],
                    ..valid.clone()
                },
                EnrollmentRequest {
                    pcm: vec![0.0; 17],
                    ..valid.clone()
                },
                EnrollmentRequest {
                    pcm: vec![0.0, f32::NAN, 0.0],
                    ..valid.clone()
                },
                EnrollmentRequest {
                    pcm: vec![0.0, f32::INFINITY, 0.0],
                    ..valid.clone()
                },
            ] {
                assert!(matches!(
                    bad.validate(&limits()),
                    Err(EngineError::Enrollment(_))
                ));
            }
            let mut invalid_limits = limits();
            invalid_limits.max_samples = 2;
            assert!(valid.validate(&invalid_limits).is_err());
        }

        #[test]
        fn requested_codec_requires_support_and_a_complete_input_hop() {
            let mut embedding_only = limits();
            embedding_only.codec = None;
            request(false).validate(&embedding_only).unwrap();
            assert!(request(true).validate(&embedding_only).is_err());
            let mut short = request(false);
            short.pcm.truncate(3);
            short.validate(&limits()).unwrap();
            short.include_codec_codes = true;
            assert!(short.validate(&limits()).is_err());
            let mut invalid_geometry = limits();
            invalid_geometry.codec.as_mut().unwrap().code_groups = usize::MAX;
            assert!(request(true).validate(&invalid_geometry).is_err());
        }

        #[test]
        fn memory_preflight_counts_retained_pcm_capacity_and_partial_codec_frame() {
            let mut prepared = request(true);
            prepared.pcm = Vec::with_capacity(32);
            prepared.pcm.extend_from_slice(&[0.25; 9]);
            // Nine samples need three frames, with two codes per frame.
            assert_eq!(
                prepared.known_payload_bytes(&limits()).unwrap(),
                (32 + 3 + 6) * 4
            );
            let mut huge = limits();
            huge.embedding_dim = usize::MAX;
            assert!(prepared.known_payload_bytes(&huge).is_err());
        }

        #[test]
        fn output_contract_refuses_downgrade_wrong_geometry_and_nonfinite_values() {
            features(false)
                .validate(&limits(), &request(false))
                .unwrap();
            features(true).validate(&limits(), &request(true)).unwrap();
            assert!(features(false).validate(&limits(), &request(true)).is_err());
            assert!(features(true).validate(&limits(), &request(false)).is_err());
            for result in [
                EnrollmentResult {
                    embedding: vec![0.0; 2],
                    ..features(true)
                },
                EnrollmentResult {
                    embedding: vec![0.0, f32::NAN, 0.0],
                    ..features(true)
                },
                EnrollmentResult {
                    codec_codes: Some(vec![0; 5]),
                    ..features(true)
                },
                EnrollmentResult {
                    codec_codes: Some(vec![8; 6]),
                    ..features(true)
                },
            ] {
                assert!(result.validate(&limits(), &request(true)).is_err());
            }
        }

        #[cfg(feature = "engine-runtime")]
        struct FixedEncoder {
            result: Result<EnrollmentResult, EngineError>,
            entered: Mutex<Option<thread::ThreadId>>,
        }

        #[cfg(feature = "engine-runtime")]
        impl FixedEncoder {
            fn new(result: Result<EnrollmentResult, EngineError>) -> Self {
                Self {
                    result,
                    entered: Mutex::new(None),
                }
            }
        }

        #[cfg(feature = "engine-runtime")]
        impl EnrollmentEncoder for FixedEncoder {
            fn limits(&self) -> EnrollmentLimits {
                limits()
            }

            fn encode(
                &self,
                _: &EnrollmentRequest,
                checkpoint: &dyn Fn() -> Result<(), EngineError>,
            ) -> Result<EnrollmentResult, EngineError> {
                checkpoint()?;
                *self.entered.lock().unwrap() = Some(thread::current().id());
                self.result.clone()
            }
        }

        #[cfg(feature = "engine-runtime")]
        #[test]
        fn engine_returns_actual_features_from_its_worker() {
            let engine = engine_with_budget(Duration::from_secs(5));
            for include_codec in [false, true] {
                let encoder = Arc::new(FixedEncoder::new(Ok(features(include_codec))));
                let observer = RecordingObserver::default();
                let actual = engine
                    .enroll(
                        request(include_codec),
                        encoder.clone(),
                        &CancellationToken::new(),
                        &observer,
                    )
                    .unwrap();
                assert_eq!(actual, features(include_codec));
                assert_ne!(
                    encoder.entered.lock().unwrap().unwrap(),
                    thread::current().id()
                );
                assert!(matches!(
                    observer.events().last(),
                    Some(SynthesisEvent::StageFinished {
                        stage: EngineStage::Enrollment,
                        ..
                    })
                ));
            }
        }

        #[cfg(feature = "engine-runtime")]
        #[test]
        fn refusals_and_precancellation_do_not_enter_the_encoder() {
            let mut config = EngineConfig::default();
            config.admission.budget_bytes =
                request(true).known_payload_bytes(&limits()).unwrap() - 1;
            let engine = TtsEngine::new(config).unwrap();
            let encoder = Arc::new(FixedEncoder::new(Ok(features(true))));
            let observer = RecordingObserver::default();
            assert!(matches!(
                engine.enroll(
                    request(true),
                    encoder.clone(),
                    &CancellationToken::new(),
                    &observer,
                ),
                Err(EngineError::Enrollment(_))
            ));
            assert_eq!(
                observer.events(),
                vec![SynthesisEvent::Admission { accepted: false }]
            );
            let mut invalid = request(false);
            invalid.pcm[0] = f32::NAN;
            assert!(
                engine
                    .enroll(
                        invalid,
                        encoder.clone(),
                        &CancellationToken::new(),
                        &RecordingObserver::default(),
                    )
                    .is_err()
            );
            let cancelled = CancellationToken::new();
            cancelled.cancel();
            assert_eq!(
                engine.enroll(
                    request(false),
                    encoder.clone(),
                    &cancelled,
                    &RecordingObserver::default(),
                ),
                Err(EngineError::Cancelled)
            );
            assert!(encoder.entered.lock().unwrap().is_none());
        }

        #[cfg(feature = "engine-runtime")]
        #[test]
        fn backend_failure_and_bad_output_release_lease_without_success() {
            let engine = engine_with_budget(Duration::from_secs(5));
            for result in [
                Err(EngineError::Enrollment("encoder refused".to_owned())),
                Ok(features(false)), // A requested ICL output may not downgrade.
                Ok(EnrollmentResult {
                    embedding: vec![f32::INFINITY; 3],
                    ..features(true)
                }),
            ] {
                let observer = RecordingObserver::default();
                assert!(
                    engine
                        .enroll(
                            request(true),
                            Arc::new(FixedEncoder::new(result)),
                            &CancellationToken::new(),
                            &observer,
                        )
                        .is_err()
                );
                assert!(!engine.synthesis_active.load(Ordering::Acquire));
                assert!(
                    !observer
                        .events()
                        .iter()
                        .any(|event| matches!(event, SynthesisEvent::StageFinished { .. }))
                );
            }
            engine
                .enroll(
                    request(true),
                    Arc::new(FixedEncoder::new(Ok(features(true)))),
                    &CancellationToken::new(),
                    &RecordingObserver::default(),
                )
                .unwrap();
        }

        #[cfg(feature = "engine-runtime")]
        #[test]
        fn synthesis_lease_also_refuses_enrollment() {
            let engine = engine_with_budget(Duration::from_secs(5));
            let encoder = Arc::new(FixedEncoder::new(Ok(features(false))));
            let lease = engine
                .acquire_synthesis_admission(&RecordingObserver::default())
                .unwrap();
            assert_eq!(
                engine.enroll(
                    request(false),
                    encoder.clone(),
                    &CancellationToken::new(),
                    &RecordingObserver::default(),
                ),
                Err(EngineError::Busy)
            );
            assert!(encoder.entered.lock().unwrap().is_none());
            drop(lease);
            engine
                .enroll(
                    request(false),
                    encoder,
                    &CancellationToken::new(),
                    &RecordingObserver::default(),
                )
                .unwrap();
        }

        #[cfg(feature = "engine-runtime")]
        struct HeldEncoder {
            entered: SyncSender<()>,
            release: Mutex<Receiver<()>>,
            returned: AtomicBool,
        }

        #[cfg(feature = "engine-runtime")]
        impl EnrollmentEncoder for HeldEncoder {
            fn limits(&self) -> EnrollmentLimits {
                limits()
            }

            fn encode(
                &self,
                _: &EnrollmentRequest,
                _: &dyn Fn() -> Result<(), EngineError>,
            ) -> Result<EnrollmentResult, EngineError> {
                self.entered.send(()).unwrap();
                // Simulate an indivisible model kernel, but bound the test even on failure.
                self.release
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(3))
                    .unwrap();
                self.returned.store(true, Ordering::Release);
                Ok(features(false))
            }
        }

        #[cfg(feature = "engine-runtime")]
        fn abandoned_worker_retains_lease(cancel: bool) {
            let engine = Arc::new(
                TtsEngine::new(EngineConfig {
                    enroll_stage_budget: if cancel {
                        Duration::from_secs(5)
                    } else {
                        Duration::from_millis(200)
                    },
                    ..EngineConfig::default()
                })
                .unwrap(),
            );
            let (entered_tx, entered_rx) = mpsc::sync_channel(1);
            let (release_tx, release_rx) = mpsc::sync_channel(1);
            let encoder = Arc::new(HeldEncoder {
                entered: entered_tx,
                release: Mutex::new(release_rx),
                returned: AtomicBool::new(false),
            });
            let observer = Arc::new(RecordingObserver::default());
            let cancellation = CancellationToken::new();
            let (done_tx, done_rx) = mpsc::sync_channel(1);
            let caller = {
                let engine = Arc::clone(&engine);
                let encoder = Arc::clone(&encoder);
                let observer = Arc::clone(&observer);
                let cancellation = cancellation.clone();
                thread::spawn(move || {
                    let result = engine.enroll(request(false), encoder, &cancellation, &*observer);
                    done_tx.send(result).unwrap();
                })
            };
            entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            if cancel {
                cancellation.cancel();
            }
            let outcome = done_rx.recv_timeout(Duration::from_secs(2));
            let still_running = !encoder.returned.load(Ordering::Acquire);
            let second = engine.enroll(
                request(false),
                Arc::new(FixedEncoder::new(Ok(features(false)))),
                &CancellationToken::new(),
                &RecordingObserver::default(),
            );
            let mut generator = ScriptedFrameGenerator::emitting(1);
            let synthesis = engine.synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &CancellationToken::new(),
                &RecordingObserver::default(),
                None,
            );
            // Release before assertions so a test failure cannot strand the runtime worker.
            release_tx.send(()).unwrap();
            caller.join().unwrap();
            let deadline = Instant::now() + Duration::from_secs(1);
            while engine.synthesis_active.load(Ordering::Acquire) && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(
                outcome.unwrap(),
                Err(if cancel {
                    EngineError::Cancelled
                } else {
                    EngineError::BudgetExceeded(EngineStage::Enrollment)
                })
            );
            assert!(
                still_running,
                "caller must return before an indivisible worker ends"
            );
            assert_eq!(second, Err(EngineError::Busy));
            assert!(matches!(synthesis, Err(EngineError::Busy)));
            assert!(
                !generator.began,
                "an outstanding enrollment prevents synthesis prefill"
            );
            assert!(
                !observer
                    .events()
                    .iter()
                    .any(|event| matches!(event, SynthesisEvent::StageFinished { .. }))
            );
            assert!(
                !engine.synthesis_active.load(Ordering::Acquire),
                "worker must eventually release admission"
            );
            engine
                .enroll(
                    request(false),
                    Arc::new(FixedEncoder::new(Ok(features(false)))),
                    &CancellationToken::new(),
                    &RecordingObserver::default(),
                )
                .unwrap();
        }

        #[cfg(feature = "engine-runtime")]
        #[test]
        fn timed_out_worker_blocks_all_inference_until_it_really_stops() {
            abandoned_worker_retains_lease(false);
        }

        #[cfg(feature = "engine-runtime")]
        #[test]
        fn cancelled_worker_blocks_all_inference_until_it_really_stops() {
            abandoned_worker_retains_lease(true);
        }
    }

    #[test]
    fn nonblocking_send_retains_refused_items_and_recovers_after_capacity_is_available() {
        let (sender, receiver) = bounded_queue(1, StreamKind::Text);
        sender.try_send(String::from("first")).expect("first item");
        let pending = match sender.try_send(String::from("second")) {
            Err(mpsc::TrySendError::Full(item)) => item,
            other => panic!("a full queue must refuse immediately, got {other:?}"),
        };
        assert_eq!(pending, "second");
        assert_eq!(receiver.try_next().unwrap().as_deref(), Some("first"));
        sender.try_send(pending).expect("retry after drain");
        assert_eq!(receiver.try_next().unwrap().as_deref(), Some("second"));
        assert_eq!(receiver.try_next().unwrap(), None);

        drop(receiver);
        assert_eq!(
            sender.try_send(String::from("third")),
            Err(mpsc::TrySendError::Disconnected(String::from("third")))
        );
    }

    #[test]
    fn pcm_and_events_have_independent_bounded_queues() {
        let queues = StreamQueues::new(1).expect("queue config is valid");
        let cancellation = CancellationToken::new();
        queues
            .events
            .send(SynthesisEvent::Admission { accepted: true }, &cancellation)
            .expect("event queue accepts first event");
        queues
            .pcm
            .send(
                PcmPacket {
                    frame_count: 1,
                    samples: vec![1, -1],
                },
                &cancellation,
            )
            .expect("full event queue cannot block PCM queue");

        assert_eq!(
            queues
                .pcm_receiver
                .recv_timeout(Duration::from_millis(10))
                .expect("PCM arrives"),
            PcmPacket {
                frame_count: 1,
                samples: vec![1, -1],
            }
        );
    }

    #[test]
    fn explicit_normalization_trace_is_text_free() {
        let engine = engine_with_budget(Duration::from_secs(1));
        let observer = RecordingObserver::default();
        let request = SynthesisRequest::new("caller-owned secret")
            .with_normalization_options(NormalizationOptions {
                mode: NormalizationMode::LocaleAware,
                ..NormalizationOptions::default()
            })
            .with_normalization_trace(true);

        engine
            .synthesize(
                request,
                &TestTextPreparer,
                &mut ScriptedFrameGenerator::emitting(0),
                &CancellationToken::new(),
                &observer,
                None,
            )
            .expect("explicit trace request succeeds");

        let trace = observer
            .events()
            .into_iter()
            .find_map(|event| match event {
                SynthesisEvent::TextPrepared {
                    token_count,
                    normalization,
                } => Some((token_count, normalization)),
                _ => None,
            })
            .expect("explicit request emits a trace summary");
        assert_eq!(trace.0, 2);
        assert_eq!(trace.1.mode, NormalizationMode::LocaleAware);
        assert_eq!(trace.1.unicode_version, "15.1.0");
        assert_eq!(trace.1.rules, vec!["unicode_nfc"]);
        assert_eq!(trace.1.change_count, 1);
        assert!(
            !format!("{:?}", trace.1).contains("caller-owned secret"),
            "observer trace summaries must never contain sensitive before/after text"
        );
    }

    #[test]
    fn a_health_violation_reaches_the_caller_through_the_observer() {
        // The wiring the reliability bead requires: a detector firing must be visible to the
        // caller through the SAME hook as every other lifecycle event. A violation that only
        // exists inside the engine is a violation nobody can act on.
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let observer = move |event: SynthesisEvent| {
            if let SynthesisEvent::Health { event } = event {
                sink.lock().expect("observer lock").push(event);
            }
        };

        let violation = health::HealthViolation::OutputSilent {
            silent_millis: 1_500,
        };
        observer(SynthesisEvent::Health {
            event: HealthEvent::Violation(violation),
        });
        let demotion = health::HealthViolation::KernelDemoted {
            from: health::KernelTier::Optimized("i8mm"),
            to: health::KernelTier::Scalar,
        };
        observer(SynthesisEvent::Health {
            event: HealthEvent::Violation(demotion),
        });

        let events = seen.lock().expect("observer lock").clone();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0], HealthEvent::Violation(violation));
        assert_eq!(events[0].as_str(), "output_silent");
        // Silence invalidates the result; a kernel demotion does not — the run is still correct.
        assert!(events[0].invalidates_output());
        assert!(!events[1].invalidates_output());
        assert_eq!(events[1].as_str(), "kernel_demoted");
    }

    #[test]
    fn many_utterances_without_deadlock_watchdog() {
        let (done_sender, done_receiver) = mpsc::sync_channel(1);
        let worker = thread::spawn(move || {
            let engine = engine_with_budget(Duration::from_secs(1));
            let observer = RecordingObserver::default();
            for _ in 0..64 {
                engine
                    .synthesize(
                        SynthesisRequest::new("watchdog"),
                        &TestTextPreparer,
                        &mut ScriptedFrameGenerator::emitting(1),
                        &CancellationToken::new(),
                        &observer,
                        None,
                    )
                    .expect("empty utterance succeeds");
            }
            done_sender
                .send(())
                .expect("watchdog completion receiver lives");
        });

        done_receiver
            .recv_timeout(Duration::from_secs(2))
            .expect("many utterances watchdog expired");
        worker.join().expect("watchdog worker does not panic");
    }

    /// Cancellation-storm variant of the watchdog (bead frankentts-9t5v): many
    /// consecutive utterances on ONE engine, each cancelled at a deterministic
    /// pseudo-random frame boundary. The tripwire for any new channel topology: a
    /// cancel that leaks a slot, wedges a bounded send, or loses the admission guard
    /// hangs this within a few utterances. LCG "randomness" so failures reproduce.
    #[test]
    fn cancel_storm_across_many_utterances_without_deadlock() {
        struct CancelPartway {
            remaining: usize,
            token: CancellationToken,
            terminal_step: FrameStep,
        }
        impl FrameGenerator for CancelPartway {
            fn begin_utterance(
                &mut self,
                _prepared: &PreparedText,
                _mode: UtteranceStart,
            ) -> Result<(), GenerationError> {
                Ok(())
            }

            fn append_text(&mut self, _prepared: &PreparedText) -> Result<(), GenerationError> {
                Ok(())
            }

            fn finish_text(&mut self) -> Result<(), GenerationError> {
                Ok(())
            }

            fn next_frame(&mut self) -> Result<FrameStep, GenerationError> {
                if self.remaining == 0 {
                    self.token.cancel();
                    return Ok(self.terminal_step.clone());
                }
                self.remaining -= 1;
                Ok(FrameStep::Frame(CodeFrame { codes: vec![0; 16] }))
            }
        }

        let (done_sender, done_receiver) = mpsc::sync_channel(1);
        let worker = thread::spawn(move || {
            let engine = engine_with_budget(Duration::from_secs(1));
            let observer = RecordingObserver::default();
            let mut state = 0x2545_F491_4F6C_DD1D_u64;
            let mut next = move || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 33) as usize
            };
            for _ in 0..64 {
                let token = CancellationToken::new();
                let frames = 1 + next() % 8;
                let cancel_after = next() % (frames + 1);
                let mut delivered = 0;
                let outcome = engine.synthesize_to(
                    SynthesisRequest::new("storm"),
                    &TestTextPreparer,
                    &mut CancelPartway {
                        remaining: cancel_after,
                        token: token.clone(),
                        terminal_step: if frames % 2 == 0 {
                            FrameStep::Finished
                        } else {
                            FrameStep::Frame(CodeFrame { codes: vec![0; 16] })
                        },
                    },
                    &token,
                    &observer,
                    None,
                    |_| {
                        delivered += 1;
                        Ok(())
                    },
                );
                assert_eq!(outcome.unwrap_err(), EngineError::Cancelled);
                assert_eq!(
                    delivered, cancel_after,
                    "late frames must not reach the sink"
                );
            }
            done_sender
                .send(())
                .expect("watchdog completion receiver lives");
        });

        done_receiver
            .recv_timeout(Duration::from_secs(8))
            .expect("cancel-storm watchdog expired");
        worker.join().expect("storm worker does not panic");
    }

    // ------------------------------------------------------------------ continuation stalls

    /// A continuation-aware fake: emits one frame per "supplied" text unit, returns
    /// `AwaitingText` when it catches up on an open continuation, and after `finish_text`
    /// emits `tail` more frames before `Finished` (the model's pad-driven windup).
    struct ContinuationFakeGenerator {
        supplied: usize,
        consumed: usize,
        text_done: bool,
        continuation: bool,
        tail: usize,
        appends: usize,
    }

    impl ContinuationFakeGenerator {
        fn starting_with(supplied: usize, tail: usize) -> Self {
            Self {
                supplied,
                consumed: 0,
                text_done: false,
                continuation: false,
                tail,
                appends: 0,
            }
        }
    }

    impl FrameGenerator for ContinuationFakeGenerator {
        fn begin_utterance(
            &mut self,
            _prepared: &PreparedText,
            mode: UtteranceStart,
        ) -> Result<(), GenerationError> {
            self.continuation = matches!(mode, UtteranceStart::Continuation);
            if !self.continuation {
                self.text_done = true;
            }
            Ok(())
        }

        fn append_text(&mut self, prepared: &PreparedText) -> Result<(), GenerationError> {
            assert!(self.continuation, "append on a fresh utterance");
            assert!(!self.text_done, "append after finish_text");
            self.supplied += prepared.token_ids.len();
            self.appends += 1;
            Ok(())
        }

        fn finish_text(&mut self) -> Result<(), GenerationError> {
            assert!(!self.text_done, "finish_text twice");
            self.text_done = true;
            Ok(())
        }

        fn next_frame(&mut self) -> Result<FrameStep, GenerationError> {
            if self.consumed < self.supplied {
                self.consumed += 1;
                return Ok(FrameStep::Frame(CodeFrame { codes: vec![0; 16] }));
            }
            if !self.text_done {
                return Ok(FrameStep::AwaitingText);
            }
            if self.tail > 0 {
                self.tail -= 1;
                return Ok(FrameStep::Frame(CodeFrame { codes: vec![0; 16] }));
            }
            Ok(FrameStep::Finished)
        }
    }

    #[test]
    fn trailing_text_appends_do_not_charge_for_nonexistent_prefill_kv() {
        let mut config = EngineConfig::default();
        config.admission.max_new_tokens = 256;
        config.admission.heuristic_eos_backstop = false;
        config.admission.budget_bytes = config
            .admission
            .admit_with_text_tokens(10, 2)
            .expect("initial geometry")
            .predicted_peak_bytes;
        let engine = TtsEngine::new(config).expect("engine");
        let observer = RecordingObserver::default();
        let mut generator = GeneratorWithGeometry {
            inner: ContinuationFakeGenerator::starting_with(2, 0),
            geometry: PromptGeometry {
                prefill_positions: 10,
                kv_dtype: Some(admission::KvDtype::F32),
                continuation_prefills_text: false,
            },
        };
        let (sender, receiver) = text_control_queue(8).expect("queue");
        let cancellation = CancellationToken::new();
        sender
            .send(TextControl::Append(appended_text(100)), &cancellation)
            .expect("append");
        sender
            .send(TextControl::Finish, &cancellation)
            .expect("finish");
        let result = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &cancellation,
                &observer,
                Some(&receiver),
            )
            .expect("appended text consumes already-budgeted frame positions");
        assert_eq!(generator.inner.appends, 1);
        assert_eq!(result.generated_frames, 102);
        assert_eq!(result.prepared_token_count, 102);
        assert!(
            !observer
                .events()
                .iter()
                .any(|event| matches!(event, SynthesisEvent::TextAppendRejected { .. }))
        );
    }

    fn stall_engine(text_stall_timeout: Duration) -> TtsEngine {
        TtsEngine::new(EngineConfig {
            synthesis_stage_budget: Duration::from_secs(5),
            text_stall_timeout,
            ..EngineConfig::default()
        })
        .expect("engine starts")
    }

    fn appended_text(tokens: usize) -> PreparedText {
        PreparedText::new(
            vec![7; tokens],
            NormalizationTrace {
                mode: NormalizationMode::Verbatim,
                unicode_version: "15.1.0".to_owned(),
                changes: Vec::new(),
            },
        )
    }

    /// Refill a one-slot queue synchronously as each append is consumed. This produces
    /// the same always-ready input as a fast concurrent sender, without timing races.
    struct ReplenishingGenerator {
        sender: BoundedSender<TextControl>,
        cancellation: CancellationToken,
        appends: usize,
        frames: usize,
        cancel_after: Option<usize>,
        append_delay: Duration,
        stall_before_append: bool,
        cancel_before_append: bool,
    }

    impl ReplenishingGenerator {
        fn new(sender: BoundedSender<TextControl>, cancellation: CancellationToken) -> Self {
            Self {
                sender,
                cancellation,
                appends: 0,
                frames: 0,
                cancel_after: None,
                append_delay: Duration::ZERO,
                stall_before_append: false,
                cancel_before_append: false,
            }
        }
    }

    impl FrameGenerator for ReplenishingGenerator {
        fn begin_utterance(
            &mut self,
            _prepared: &PreparedText,
            _mode: UtteranceStart,
        ) -> Result<(), GenerationError> {
            Ok(())
        }

        fn append_text(&mut self, _prepared: &PreparedText) -> Result<(), GenerationError> {
            self.appends += 1;
            if !self.append_delay.is_zero() {
                thread::sleep(self.append_delay);
            }
            // A finite guard keeps a regressed implementation from hanging the test runner.
            if self.appends < 4 * TEXT_CONTROLS_PER_FRAME {
                self.sender
                    .sender
                    .try_send(TextControl::Append(appended_text(1)))
                    .expect("consuming the control freed the only queue slot");
            }
            if self.cancel_after == Some(self.appends) {
                self.cancellation.cancel();
            }
            Ok(())
        }

        fn append_text_with_checkpoint(
            &mut self,
            prepared: &PreparedText,
            checkpoint: &dyn Fn() -> Result<(), EngineError>,
        ) -> Result<(), EngineError> {
            if self.cancel_before_append {
                self.cancellation.cancel();
            }
            checkpoint()?;
            self.append_text(prepared).map_err(EngineError::Generation)
        }

        fn finish_text(&mut self) -> Result<(), GenerationError> {
            Ok(())
        }

        fn next_frame(&mut self) -> Result<FrameStep, GenerationError> {
            if self.stall_before_append && self.appends == 0 {
                self.sender
                    .sender
                    .try_send(TextControl::Append(appended_text(1)))
                    .expect("the first append arrives as the generator stalls");
                return Ok(FrameStep::AwaitingText);
            }
            self.frames += 1;
            Ok(FrameStep::Frame(CodeFrame { codes: vec![0; 16] }))
        }
    }

    #[test]
    fn continuously_replenished_text_yields_to_audio_at_a_bounded_frame_boundary() {
        let engine = stall_engine(Duration::from_secs(5));
        let cancellation = CancellationToken::new();
        let (sender, receiver) = text_control_queue(1).expect("queue");
        sender
            .send(TextControl::Append(appended_text(1)), &cancellation)
            .expect("initial control");
        let mut generator = ReplenishingGenerator::new(sender, cancellation.clone());
        let stop_after_first_frame = GenerationError::new("first frame delivered");
        let error = engine
            .synthesize_to(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &cancellation,
                &RecordingObserver::default(),
                Some(&receiver),
                |_| Err(stop_after_first_frame.clone()),
            )
            .expect_err("the test sink stops after observing actual frame delivery");

        assert_eq!(error, EngineError::Generation(stop_after_first_frame));
        assert_eq!(generator.frames, 1);
        assert_eq!(generator.appends, TEXT_CONTROLS_PER_FRAME);
        assert!(
            receiver.try_next().expect("live producer").is_some(),
            "speech must progress while more input is still queued"
        );
    }

    #[test]
    fn interrupted_append_never_acknowledges_queued_or_stalled_input() {
        for stalled in [false, true] {
            let engine = stall_engine(Duration::from_secs(5));
            let cancellation = CancellationToken::new();
            let (sender, receiver) = text_control_queue(1).expect("queue");
            if !stalled {
                sender
                    .send(TextControl::Append(appended_text(1)), &cancellation)
                    .expect("initial control");
            }
            let mut generator = ReplenishingGenerator::new(sender, cancellation.clone());
            generator.stall_before_append = stalled;
            generator.cancel_before_append = true;
            let observer = RecordingObserver::default();
            let error = engine
                .synthesize(
                    SynthesisRequest::new(""),
                    &TestTextPreparer,
                    &mut generator,
                    &cancellation,
                    &observer,
                    Some(&receiver),
                )
                .unwrap_err();
            assert_eq!(error, EngineError::Cancelled);
            assert_eq!(generator.appends, 0);
            assert_eq!(generator.frames, 0);
            assert!(
                !observer
                    .events()
                    .iter()
                    .any(|event| matches!(event, SynthesisEvent::TextAppendAccepted { .. }))
            );
        }
    }

    #[test]
    fn cancellation_interrupts_a_continuously_replenished_text_queue_before_audio() {
        let engine = stall_engine(Duration::from_secs(5));
        let cancellation = CancellationToken::new();
        let (sender, receiver) = text_control_queue(1).expect("queue");
        sender
            .send(TextControl::Append(appended_text(1)), &cancellation)
            .expect("initial control");
        let mut generator = ReplenishingGenerator::new(sender, cancellation.clone());
        generator.cancel_after = Some(1);
        let observer = RecordingObserver::default();
        let error = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &cancellation,
                &observer,
                Some(&receiver),
            )
            .expect_err("cancellation during append must interrupt the drain");

        assert_eq!(error, EngineError::Cancelled);
        assert_eq!(generator.appends, 1);
        assert_eq!(generator.frames, 0);
        assert!(observer.events().iter().any(|event| matches!(
            event,
            SynthesisEvent::Health {
                event: HealthEvent::Cancelled
            }
        )));
    }

    #[test]
    fn rolling_deadline_interrupts_text_projection_before_the_next_control() {
        let engine = TtsEngine::new(EngineConfig {
            synthesis_stage_budget: Duration::from_millis(10),
            ..EngineConfig::default()
        })
        .expect("engine");
        let cancellation = CancellationToken::new();
        let (sender, receiver) = text_control_queue(1).expect("queue");
        sender
            .send(TextControl::Append(appended_text(1)), &cancellation)
            .expect("initial control");
        let mut generator = ReplenishingGenerator::new(sender, cancellation.clone());
        generator.append_delay = Duration::from_millis(20);
        let error = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &cancellation,
                &RecordingObserver::default(),
                Some(&receiver),
            )
            .expect_err("expensive appends consume the same rolling synthesis budget");

        assert_eq!(error, EngineError::BudgetExceeded(EngineStage::Synthesis));
        assert!(generator.appends <= 1);
        assert_eq!(generator.frames, 0);
    }

    #[test]
    fn waiting_for_text_after_an_explicit_finish_is_a_generator_error() {
        let engine = stall_engine(Duration::from_secs(5));
        let token = CancellationToken::new();
        let (sender, receiver) = text_control_queue(1).expect("queue");
        sender.send(TextControl::Finish, &token).expect("finish");
        let mut generator = ReplenishingGenerator::new(sender, token.clone());
        generator.stall_before_append = true;
        let error = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &token,
                &RecordingObserver::default(),
                Some(&receiver),
            )
            .expect_err("finish is final");
        assert!(matches!(error, EngineError::Generation(_)));
        assert_eq!(generator.appends, 0);
        assert_eq!(generator.frames, 0);
    }

    #[test]
    fn text_projection_after_a_stall_is_work_not_exempt_waiting_time() {
        let engine = TtsEngine::new(EngineConfig {
            synthesis_stage_budget: Duration::from_millis(10),
            ..EngineConfig::default()
        })
        .expect("engine");
        let cancellation = CancellationToken::new();
        let (sender, receiver) = text_control_queue(1).expect("queue");
        let mut generator = ReplenishingGenerator::new(sender, cancellation.clone());
        generator.stall_before_append = true;
        generator.append_delay = Duration::from_millis(20);
        let error = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &cancellation,
                &RecordingObserver::default(),
                Some(&receiver),
            )
            .expect_err("append projection is charged even when it arrives during a stall");

        assert_eq!(error, EngineError::BudgetExceeded(EngineStage::Synthesis));
        assert!(generator.appends <= 1);
        assert_eq!(generator.frames, 0);
    }

    /// Each false resume queues another unusable control. A correct implementation
    /// stays in the first stall until its original timeout, then finishes the stream.
    struct ReplenishingStallGenerator {
        sender: BoundedSender<TextControl>,
        cancellation: CancellationToken,
        control: PreparedText,
        effective_tokens: Option<u64>,
        stalls: usize,
        appends: usize,
        text_done: bool,
    }

    impl FrameGenerator for ReplenishingStallGenerator {
        fn begin_utterance(
            &mut self,
            _prepared: &PreparedText,
            _mode: UtteranceStart,
        ) -> Result<(), GenerationError> {
            Ok(())
        }

        fn append_text(&mut self, _prepared: &PreparedText) -> Result<(), GenerationError> {
            self.appends += 1;
            Ok(())
        }

        fn appended_text_tokens(&self, prepared: &PreparedText) -> Result<u64, GenerationError> {
            Ok(self
                .effective_tokens
                .unwrap_or(prepared.token_ids.len() as u64))
        }

        fn finish_text(&mut self) -> Result<(), GenerationError> {
            assert!(!self.text_done, "finish applies exactly once");
            self.text_done = true;
            Ok(())
        }

        fn next_frame(&mut self) -> Result<FrameStep, GenerationError> {
            if self.text_done {
                return Ok(FrameStep::Finished);
            }
            self.stalls += 1;
            if self.stalls == 16 {
                // Avoid an endless test if unusable input wrongly restarts the timer.
                self.cancellation.cancel();
            }
            self.sender
                .sender
                .try_send(TextControl::Append(self.control.clone()))
                .expect("a false resume drained the previous control");
            Ok(FrameStep::AwaitingText)
        }
    }

    #[test]
    fn empty_and_rejected_appends_do_not_restart_the_text_stall_deadline() {
        for (token_count, effective_tokens) in [
            (0, None),
            (admission::MAX_CONTEXT_TOKENS as usize, None),
            // Model wrappers are structurally nonempty but can carry no target text.
            (8, Some(0)),
        ] {
            let engine = stall_engine(Duration::from_millis(20));
            let cancellation = CancellationToken::new();
            let (sender, receiver) = text_control_queue(1).expect("queue");
            let mut generator = ReplenishingStallGenerator {
                sender,
                cancellation: cancellation.clone(),
                control: appended_text(token_count),
                effective_tokens,
                stalls: 0,
                appends: 0,
                text_done: false,
            };
            let observer = RecordingObserver::default();
            let result = engine
                .synthesize(
                    SynthesisRequest::new(""),
                    &TestTextPreparer,
                    &mut generator,
                    &cancellation,
                    &observer,
                    Some(&receiver),
                )
                .expect("unusable input cannot hold the stream open forever");

            assert_eq!(result.stop_reason, admission::StopReason::EndOfSpeech);
            assert_eq!(
                generator.stalls, 1,
                "invalid controls must not resume speech"
            );
            assert_eq!(generator.appends, 0);
            assert!(
                observer
                    .events()
                    .iter()
                    .any(|event| matches!(event, SynthesisEvent::TextStallEnded { .. }))
            );
            assert!(
                !observer
                    .events()
                    .iter()
                    .any(|event| matches!(event, SynthesisEvent::TextUnderrun { .. }))
            );
        }
    }

    /// Controls queued before the loop starts are drained at frame boundaries: the run
    /// never stalls, no underrun event fires, and appended text extends the utterance.
    #[test]
    fn pre_queued_appends_extend_the_utterance_without_a_stall() {
        let engine = stall_engine(Duration::from_secs(5));
        let observer = RecordingObserver::default();
        let mut generator = ContinuationFakeGenerator::starting_with(2, 1);
        let (feed_tx, feed_rx) = text_control_queue(8).expect("queue");
        let token = CancellationToken::new();
        feed_tx
            .send(TextControl::Append(appended_text(0)), &token)
            .expect("empty append queued");
        feed_tx
            .send(TextControl::Append(appended_text(3)), &token)
            .expect("append queued");
        feed_tx
            .send(TextControl::Finish, &token)
            .expect("finish queued");

        let result = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &CancellationToken::new(),
                &observer,
                Some(&feed_rx),
            )
            .expect("continuation completes");

        // 2 initial + 3 appended + 1 tail frame after finish.
        assert_eq!(result.generated_frames, 6);
        assert_eq!(result.utterance_start, UtteranceStart::Continuation);
        assert_eq!(result.stop_reason, admission::StopReason::EndOfSpeech);
        assert_eq!(generator.appends, 1);
        let accepted: Vec<u64> = observer
            .events()
            .into_iter()
            .filter_map(|event| match event {
                SynthesisEvent::TextAppendAccepted { added_tokens } => Some(added_tokens),
                _ => None,
            })
            .collect();
        assert_eq!(accepted, [0, 3], "one receipt outcome per consumed append");
        assert!(
            !observer
                .events()
                .iter()
                .any(|event| matches!(event, SynthesisEvent::TextUnderrun { .. })),
            "pre-queued text must not register as an underrun"
        );
    }

    #[test]
    fn generator_append_failure_does_not_report_accepted_text() {
        let engine = stall_engine(Duration::from_secs(5));
        let observer = RecordingObserver::default();
        let mut generator = PacedFrameGenerator {
            remaining: 1,
            per_frame: Duration::ZERO,
            stall: None,
            began: false,
        };
        let (feed_tx, feed_rx) = text_control_queue(1).expect("queue");
        feed_tx
            .send(
                TextControl::Append(appended_text(1)),
                &CancellationToken::new(),
            )
            .expect("append queued");
        let result = engine.synthesize(
            SynthesisRequest::new(""),
            &TestTextPreparer,
            &mut generator,
            &CancellationToken::new(),
            &observer,
            Some(&feed_rx),
        );
        assert!(matches!(result, Err(EngineError::Generation(_))));
        assert!(
            !observer
                .events()
                .iter()
                .any(|event| matches!(event, SynthesisEvent::TextAppendAccepted { .. }))
        );
    }

    /// A genuine stall: text arrives while the loop is parked in AwaitingText. The run
    /// resumes, completes, and reports the underrun with a non-zero wait.
    #[test]
    fn a_stall_resumes_on_late_text_and_reports_the_underrun() {
        let engine = stall_engine(Duration::from_secs(5));
        let observer = RecordingObserver::default();
        let mut generator = ContinuationFakeGenerator::starting_with(1, 0);
        let (feed_tx, feed_rx) = text_control_queue(8).expect("queue");

        let sender = thread::spawn(move || {
            thread::sleep(Duration::from_millis(60));
            let token = CancellationToken::new();
            feed_tx
                .send(TextControl::Append(appended_text(2)), &token)
                .expect("late append");
            feed_tx.send(TextControl::Finish, &token).expect("finish");
            // Sender drops here; disconnect after Finish is a no-op for the engine.
        });

        let result = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &CancellationToken::new(),
                &observer,
                Some(&feed_rx),
            )
            .expect("stalled continuation completes");
        sender.join().expect("sender thread");

        assert_eq!(result.generated_frames, 3);
        let underrun_waits: Vec<Duration> = observer
            .events()
            .iter()
            .filter_map(|event| match event {
                SynthesisEvent::TextUnderrun { waited } => Some(*waited),
                _ => None,
            })
            .collect();
        assert!(
            underrun_waits
                .iter()
                .any(|waited| *waited >= Duration::from_millis(40)),
            "the stall must be visible as an underrun with a real wait, got {underrun_waits:?}"
        );
    }

    /// Cancellation reaches a parked stall within the poll interval, not the stall cap.
    #[test]
    fn cancellation_interrupts_a_stall_promptly() {
        let engine = stall_engine(Duration::from_secs(60));
        let observer = RecordingObserver::default();
        let mut generator = ContinuationFakeGenerator::starting_with(1, 0);
        let (_feed_tx, feed_rx) = text_control_queue(8).expect("queue");
        let cancellation = CancellationToken::new();
        let trip = cancellation.clone();
        let canceller = thread::spawn(move || {
            thread::sleep(Duration::from_millis(40));
            trip.cancel();
        });

        let started = Instant::now();
        let error = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &cancellation,
                &observer,
                Some(&feed_rx),
            )
            .expect_err("cancel during stall must abort");
        canceller.join().expect("canceller");

        assert_eq!(error, EngineError::Cancelled);
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "cancel must not wait out the 60 s stall cap"
        );
    }

    /// The stall cap is a deterministic fallback: with no text ever arriving, the engine
    /// finishes the stream itself and the utterance ends through the generator's windup.
    #[test]
    fn the_stall_cap_finishes_the_text_stream_deterministically() {
        let engine = stall_engine(Duration::from_millis(40));
        let observer = RecordingObserver::default();
        let mut generator = ContinuationFakeGenerator::starting_with(1, 2);
        // Sender stays alive: this is a silent LLM, not a dropped one.
        let (_feed_tx, feed_rx) = text_control_queue(8).expect("queue");

        let result = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &CancellationToken::new(),
                &observer,
                Some(&feed_rx),
            )
            .expect("capped stall still completes");

        assert_eq!(result.generated_frames, 3, "1 supplied + 2 windup frames");
        assert!(
            observer
                .events()
                .iter()
                .any(|event| matches!(event, SynthesisEvent::TextStallEnded { .. })),
            "the cap must be visible on the record"
        );
    }

    /// Dropping every sender IS finish: the engine treats disconnect as end-of-text.
    #[test]
    fn feed_disconnect_is_end_of_text() {
        let engine = stall_engine(Duration::from_secs(60));
        let observer = RecordingObserver::default();
        let mut generator = ContinuationFakeGenerator::starting_with(2, 1);
        let (feed_tx, feed_rx) = text_control_queue(8).expect("queue");
        drop(feed_tx);

        let started = Instant::now();
        let result = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &CancellationToken::new(),
                &observer,
                Some(&feed_rx),
            )
            .expect("disconnected feed completes the utterance");

        assert_eq!(result.generated_frames, 3);
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "disconnect must not wait out the stall cap"
        );
    }

    /// Stall time is excluded from the rolling budget: a frame budget that would refuse a
    /// 200 ms delay as a wedge does not refuse the same delay spent waiting for text.
    #[test]
    fn stall_time_is_not_charged_against_the_synthesis_budget() {
        let engine = TtsEngine::new(EngineConfig {
            synthesis_stage_budget: Duration::from_millis(80),
            synthesis_frame_budget: Duration::from_millis(10),
            text_stall_timeout: Duration::from_secs(5),
            ..EngineConfig::default()
        })
        .expect("engine starts");
        let observer = RecordingObserver::default();
        let mut generator = ContinuationFakeGenerator::starting_with(1, 0);
        let (feed_tx, feed_rx) = text_control_queue(8).expect("queue");

        let sender = thread::spawn(move || {
            thread::sleep(Duration::from_millis(200));
            let token = CancellationToken::new();
            feed_tx
                .send(TextControl::Append(appended_text(1)), &token)
                .expect("late append");
            feed_tx.send(TextControl::Finish, &token).expect("finish");
        });

        let result = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &CancellationToken::new(),
                &observer,
                Some(&feed_rx),
            )
            .expect("a 200 ms text wait is a stall, not a wedge");
        sender.join().expect("sender");
        assert_eq!(result.generated_frames, 2);
    }

    /// An append that would blow the context ceiling is refused, visibly, and the run
    /// keeps speaking the text it already has.
    #[test]
    fn a_ceiling_breaking_append_is_rejected_and_the_run_survives() {
        let engine = stall_engine(Duration::from_millis(40));
        let observer = RecordingObserver::default();
        let mut generator = ContinuationFakeGenerator::starting_with(2, 1);
        let (feed_tx, feed_rx) = text_control_queue(8).expect("queue");
        let token = CancellationToken::new();
        // Far past MAX_CONTEXT_TOKENS in one append.
        feed_tx
            .send(TextControl::Append(appended_text(100_000)), &token)
            .expect("oversized append queued");

        let result = engine
            .synthesize(
                SynthesisRequest::new(""),
                &TestTextPreparer,
                &mut generator,
                &CancellationToken::new(),
                &observer,
                Some(&feed_rx),
            )
            .expect("the run survives a rejected append");

        assert_eq!(
            generator.appends, 0,
            "the rejected append never reached the generator"
        );
        assert_eq!(
            result.generated_frames, 3,
            "2 supplied + 1 windup after the stall cap"
        );
        assert!(
            observer
                .events()
                .iter()
                .any(|event| matches!(event, SynthesisEvent::TextAppendRejected { .. })),
            "the rejection must be on the record"
        );
        assert!(
            !observer
                .events()
                .iter()
                .any(|event| matches!(event, SynthesisEvent::TextAppendAccepted { .. })),
            "a refused append must not enter a consumed-text receipt"
        );
    }
}

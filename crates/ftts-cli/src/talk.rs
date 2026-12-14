//! `ftts talk` — one long-lived session per conversation (bead frankentts-edz0).
//!
//! One process holds the warm model for a whole spoken exchange: NDJSON ops arrive on
//! stdin, schema-v2 events leave on stdout (the frozen `session_protocol` vocabulary),
//! and raw mono audio flows on a SEPARATE channel — `/dev/fd/3` when the
//! spawner inherited fd 3 open (Unix), else `--pcm-out <path|fifo>`. PCM never
//! interleaves with NDJSON anywhere; the audio channel carries one continuous
//! session-global byte stream, silence between utterances is the ABSENCE of writes,
//! and `audio` events' `byte_offset`/`bytes` are the cross-channel sequencing truth.
//! The default is s16le at 24 kHz. `--format mulaw-8khz` emits G.711 mu-law in
//! 160-byte, 20 ms packets, with output-sample offsets in each `audio` event.
//! Packet duration is not wall-clock pacing: the model still generates 80 ms frames.
//!
//! # Thread topology (one parallel owner, bounded channels only)
//!
//! - **stdin reader**: line-oriented; parses and forwards ops to the router.
//! - **router (this thread)**: owns session state (contexts, the single active
//!   utterance) and is the only producer of lifecycle decisions. Ops touching the
//!   active utterance travel through the engine's bounded text feed / the cancel
//!   token; a `say` starting a new utterance becomes a job for the synthesis thread.
//! - **voice preparation**: one scoped worker resolves voices with a per-open cancel
//!   token; only the router installs a matching, still-pending context generation.
//! - **synthesis thread**: runs each utterance over a private warm [`LoadedModel`]
//!   by default. With `--resident`, it forwards the same continuation feed and
//!   packet sink to the daemon's shared model owner; this process loads only the
//!   tokenizer and voice conditioning.
//! - **PCM writer**: consumes decoded packets, writes + flushes the audio channel,
//!   keeps the delivered-byte accounting, and emits `audio` events.
//! - **stdout writer**: the one owner of stdout, so NDJSON lines stay atomic.
//!
//! Text-feed backpressure never parks the control router: a full feed refuses the
//! chunk without changing its tail or token accounting, and the caller can retry.
//! Voice preparation also leaves the router responsive. Dependent ops wait in a
//! bounded queue; cancel/close/shutdown discard them and invalidate the pending open.
//! Checked resolvers must cooperate with the per-open cancellation token.
//! Finishing an accepted text stream is a pending control, retried while the router
//! continues receiving cancellation. PCM/event queues and drain fences have a bounded
//! transport deadline. A stalled output poisons the session, never produces a settled
//! delivery receipt, and stops inference. OS writes already in progress cannot be
//! interrupted by Rust deadlines: their tasks own their state and teardown can detach
//! them, so process stdio is single-use even after startup fails. Clients must drain
//! both streams concurrently. Coalescable events (`progress`, `buffer`) may be dropped.
//!
//! Statelessness: no transcript, no audio, no history is persisted anywhere; session
//! lifetime is the process. stdin EOF == `shutdown`. Resident execution is an
//! explicit opt-in and never falls back to loading private model weights.

use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::error::{FttsError, FttsExitCode};
use crate::session_protocol::{
    SESSION_TEXT_FEED_CAPACITY, SessionEvent, SessionInput, SessionTextLedger,
    check_session_context_capacity, combine_session_text, read_session_input, utterance_seed,
    validate_session_op,
};
use crate::synth::{self, LoadedModel, PcmPacketSink};
use crate::talk_transport::{self, Transport, TransportError};
use ftts_core::telephony::{MULAW_FRAME_SAMPLES, MULAW_LOOKAHEAD_SAMPLES, MULAW_SAMPLE_RATE_HZ};
use ftts_core::{
    BoundedSender, CancellationToken, SynthesisEvent, SynthesisRequest, TextControl, TextPreparer,
    TtsEngine, text_control_queue,
};
use ftts_model_qwen::tokenizer::{QwenTokenizer, TokenizerFiles};

mod voice_preparation;

use voice_preparation::{OpenRequest, VoicePreparations, VoiceResolver, with_voice_preparation};

/// Interactive packet size: the session exists for conversation, so first audio must
/// not wait for a 4-frame packet (the profile contract, bead frankentts-6xcf).
const PACKET_FRAMES: usize = 1;
/// Retry pending finish controls even when no further client operations arrive.
const ROUTER_POLL: Duration = Duration::from_millis(10);
/// Decoded packets awaiting the PCM writer. Barge-in discards packets that have
/// not started their write, independently of how full this queue is.
const PCM_QUEUE_PACKETS: usize = 32;
/// Event-line queue to the stdout owner.
const EVENT_QUEUE_LINES: usize = 256;
/// Raw NDJSON frames are capped at 1 MiB; keep their queued memory bounded on small hosts.
const ROUTER_QUEUE_MESSAGES: usize = 16;
/// A detached process-stdio reader/writer must never overlap a later session.
static TALK_STDIO_CLAIMED: AtomicBool = AtomicBool::new(false);

/// Encoding negotiated once for the session's separate audio channel.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, clap::ValueEnum)]
pub enum TalkAudioFormat {
    /// Signed little-endian 16-bit PCM, mono, at the codec's native 24 kHz.
    #[default]
    S16le,
    /// G.711 mu-law, mono, 8 kHz, in 160-byte (20 ms) packets.
    #[value(name = "mulaw-8khz")]
    Mulaw8Khz,
}

impl TalkAudioFormat {
    fn descriptor(self) -> Value {
        match self {
            Self::S16le => json!({"format": "s16le", "rate": 24_000, "channels": 1}),
            Self::Mulaw8Khz => json!({
                "format": "mulaw-8khz", "rate": MULAW_SAMPLE_RATE_HZ, "channels": 1,
                "packet_samples": MULAW_FRAME_SAMPLES, "packet_bytes": MULAW_FRAME_SAMPLES,
                "packet_ms": 20,
            }),
        }
    }
}

/// Model packets and transport packets have distinct units. A mu-law packet is
/// one quarter of an 80 ms model frame; its samples exclude terminal silence padding.
enum AudioPacket {
    Pcm {
        samples: Vec<f32>,
        frames: usize,
    },
    Mulaw {
        bytes: [u8; MULAW_FRAME_SAMPLES],
        samples: usize,
    },
}

fn transport_error(error: TransportError) -> FttsError {
    match error {
        TransportError::Cancelled => {
            FttsError::Cancelled("synthesis cancelled while waiting for output".to_owned())
        }
        TransportError::Failed(message) => FttsError::SessionTransport(message),
    }
}

#[derive(Clone)]
struct EventSender {
    sender: SyncSender<serde_json::Map<String, Value>>,
    transport: Transport,
}

/// Work for the PCM writer: decoded packets, or a drain fence.
// The queue has 32 slots. Keep fixed-size G.711 packets inline: boxing the
// larger Audio variant would add a heap allocation to every 20 ms packet.
#[allow(clippy::large_enum_variant)]
enum PcmJob {
    /// One decoded packet on its way to the audio channel.
    Audio {
        context: String,
        utterance: u64,
        packet: AudioPacket,
        cancellation: CancellationToken,
        /// Start clock carried only by the first packet; the writer measures delivery.
        utterance_started: Option<Instant>,
    },
    /// A drain barrier: acknowledged only after every prior packet is written and
    /// accounted. The synthesis thread fences before reporting an utterance done, so
    /// the router's receipt (frames_delivered et al.) can never race the last write.
    Fence(SyncSender<()>),
}

/// Everything the router tracks per open context.
struct ContextState {
    language: ftts_core::SynthesisLanguage,
    voice: Arc<synth::VoiceConditioning>,
    reference: Option<ReferenceGeometry>,
    seed: u64,
    utterances_started: u64,
    /// Uncommitted text. Live x-vector turns withhold an unstable suffix, while
    /// ICL turns retain their complete input until sufficient target text is available for reference alignment.
    tail: String,
    pending_icl_seed: Option<u64>,
}

impl ContextState {
    fn discard_pending(&mut self) {
        self.tail.clear();
        self.pending_icl_seed = None;
    }
}

#[derive(Clone, Copy)]
struct ReferenceGeometry {
    text_tokens: usize,
    codec_frames: usize,
}

impl ReferenceGeometry {
    fn from_voice(
        voice: &synth::VoiceConditioning,
        tokenizer: &QwenTokenizer,
    ) -> Result<Option<Self>, FttsError> {
        let synth::VoiceConditioning::Icl {
            transcript,
            codec_codes,
            ..
        } = voice
        else {
            return Ok(None);
        };
        let groups = ftts_model_qwen::codec::CODEC_GROUPS;
        if transcript.len() > ftts_core::transcript::MAX_TRANSCRIPT_BYTES
            || codec_codes.is_empty()
            || !codec_codes.len().is_multiple_of(groups)
            || (codec_codes.len() / groups) as u64 >= ftts_core::admission::MAX_CONTEXT_TOKENS
        {
            return Err(FttsError::Input(
                "ICL reference exceeds the session limits or has incomplete codec frames".into(),
            ));
        }
        let (ids, codec_frames) = voice
            .wrapped_reference(tokenizer)?
            .expect("ICL voice has a reference");
        let text_tokens = ftts_model_qwen::prompt::reference_text_ids(&ids)
            .map_err(|error| FttsError::Input(error.to_string()))?
            .len();
        Ok(Some(Self {
            text_tokens,
            codec_frames,
        }))
    }

    fn prompt_geometry(
        self,
        language: ftts_core::SynthesisLanguage,
        target_tokens: usize,
    ) -> Result<ftts_core::PromptGeometry, FttsError> {
        use ftts_model_qwen::prompt::{CloneMode, PromptMode, prefill_positions_for_header};
        let positions = prefill_positions_for_header(
            PromptMode {
                clone_mode: CloneMode::Icl,
                non_streaming_mode: false,
            },
            ftts_model_qwen::checkpoint::clone_header_positions(language),
            target_tokens,
            Some(self.text_tokens),
            Some(self.codec_frames),
            false,
        )
        .map_err(|error| FttsError::Input(error.to_string()))?;
        Ok(ftts_core::PromptGeometry {
            prefill_positions: positions as u64,
            kv_dtype: Some(ftts_core::admission::KvDtype::F32),
            continuation_prefills_text: false,
        })
    }

    // The first generated frame sees the text aligned with BOS and every reference
    // codec frame. Later generated frames consume at most one more target token each.
    fn consumed_at(self, delivered: u64) -> u64 {
        if delivered == 0 {
            return 0;
        }
        delivered
            .saturating_add(self.codec_frames as u64)
            .saturating_sub(self.text_tokens as u64)
    }
}

/// The one in-flight utterance.
struct ActiveUtterance {
    context: String,
    utterance: u64,
    feed: BoundedSender<TextControl>,
    cancellation: CancellationToken,
    /// Queued ids reserve space; only engine-accepted ids enter cancellation receipts.
    text_ledger: Arc<Mutex<SessionTextLedger>>,
    geometry: ftts_core::PromptGeometry,
    // Includes the initial target wrapper, matching the ledger’s rolling token count.
    max_requested_tokens: u64,
    reference: Option<ReferenceGeometry>,
    /// Whether the client has finished the stream; later appends are refused.
    text_finished: bool,
    /// A finish accepted by the router but not yet enqueued behind existing text.
    finish_pending: bool,
}

impl ActiveUtterance {
    /// Refuse a full feed without changing receipt bookkeeping. The caller likewise
    /// keeps its withheld tail until this returns true, so retrying cannot lose text.
    fn try_append(
        &mut self,
        engine: &TtsEngine,
        raw: Vec<u32>,
        wrapped: Vec<u32>,
    ) -> Result<bool, FttsError> {
        if self.cancellation.is_cancelled() {
            return Err(FttsError::Cancelled("the utterance is ending".to_owned()));
        }
        if self.text_finished {
            return Err(FttsError::SessionTransport(
                "the utterance's text stream is already finished".to_owned(),
            ));
        }
        let reservation = {
            let mut receipt = self.text_ledger.lock().map_err(|_| {
                FttsError::SessionTransport("text receipt accounting lock was poisoned".to_owned())
            })?;
            if self.cancellation.is_cancelled() {
                return Err(FttsError::Cancelled("the utterance is ending".to_owned()));
            }
            let requested = receipt
                .requested_tokens(raw.len())
                .map_err(|message| FttsError::Input(message.to_owned()))?;
            if requested > self.max_requested_tokens {
                return Err(FttsError::Input(
                    "the combined reference and target text exceeds the ICL context limit".into(),
                ));
            }
            engine
                .admit_prompt(self.geometry, requested)
                .map_err(|error| {
                    FttsError::Input(format!(
                        "text append was not accepted: {error}; flush or cancel the current utterance"
                    ))
                })?;
            receipt
                .reserve(raw)
                .map_err(|message| FttsError::Input(message.to_owned()))?
        };
        let prepared = ftts_core::PreparedText::new(
            wrapped,
            ftts_core::NormalizationTrace {
                mode: ftts_core::NormalizationMode::Verbatim,
                unicode_version: String::new(),
                changes: Vec::new(),
            },
        );
        // Never hold the ledger lock across a queue operation. The synthesis thread
        // may acknowledge older entries before this send reports Full or Disconnected.
        match self.feed.try_send(TextControl::Append(prepared)) {
            Ok(()) => Ok(true),
            Err(error) => {
                let rollback = self
                    .text_ledger
                    .lock()
                    .map_err(|_| {
                        FttsError::SessionTransport(
                            "text receipt accounting lock was poisoned".to_owned(),
                        )
                    })
                    .and_then(|mut receipt| {
                        receipt
                            .rollback(reservation)
                            .map_err(|message| FttsError::SessionTransport(message.to_owned()))
                    });
                if let Err(error) = rollback {
                    self.cancellation.cancel();
                    return Err(error);
                }
                match error {
                    TrySendError::Full(_) => Ok(false),
                    TrySendError::Disconnected(_) => Err(FttsError::SessionTransport(
                        "the utterance stopped accepting text".to_owned(),
                    )),
                }
            }
        }
    }

    /// Acceptance closes the text stream immediately; the Finish control may wait
    /// for capacity. Repeated flush operations must not enqueue duplicate finishes.
    fn request_finish(&mut self) {
        if !self.text_finished {
            self.text_finished = true;
            self.finish_pending = true;
        }
        self.retry_finish();
    }

    fn retry_finish(&mut self) {
        if !self.finish_pending {
            return;
        }
        if self.cancellation.is_cancelled() {
            self.finish_pending = false;
            return;
        }
        match self.feed.try_send(TextControl::Finish) {
            Ok(()) | Err(TrySendError::Disconnected(_)) => self.finish_pending = false,
            Err(TrySendError::Full(_)) => {}
        }
    }
}

impl Drop for ActiveUtterance {
    fn drop(&mut self) {
        // A router error must not leave the worker generating after its owner exits.
        self.cancellation.cancel();
    }
}

/// Service pending finish controls without delaying an already-arrived cancel or
/// shutdown. The timeout also retries a finish when the client has gone quiet.
fn next_router_message(
    inbox: &Receiver<RouterIn>,
    active: &mut Option<ActiveUtterance>,
    transport: &Transport,
    sigint_strikes: &AtomicU32,
) -> Result<Option<RouterIn>, FttsError> {
    loop {
        transport.check().map_err(transport_error)?;
        // The signal hook never blocks behind queued input. Its atomic strike
        // record keeps the first cancellation visible even if try_send was full.
        if sigint_strikes.load(Ordering::Acquire) > 0 {
            return Ok(Some(RouterIn::Sigint));
        }
        if let Some(utterance) = active.as_mut() {
            utterance.retry_finish();
        }
        match inbox.recv_timeout(ROUTER_POLL) {
            Ok(message) => {
                transport.check().map_err(transport_error)?;
                return Ok(Some(message));
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Ok(None),
        }
    }
}

/// A rejected chunk is not acknowledged. In particular, a full feed leaves the
/// previous tail intact, and a caller retries the same operation once capacity frees.
fn append_refusal(result: Result<bool, FttsError>) -> Option<(&'static str, String, &'static str)> {
    match result {
        Ok(true) => None,
        Ok(false) => Some((
            "backpressure",
            "the text feed is full; this operation was not accepted".to_owned(),
            "retry this same say or flush operation; cancel and shutdown remain available",
        )),
        Err(error) => {
            let kind = if matches!(&error, FttsError::Input(_)) {
                "input"
            } else {
                "ending"
            };
            Some((
                kind,
                error.to_string(),
                "the utterance's receipt is authoritative; say again after it arrives",
            ))
        }
    }
}

/// What the synthesis thread reports back to the router when an utterance ends.
pub(crate) enum UtteranceOutcome {
    Complete {
        frames: u64,
        ttfa_ms: Option<u64>,
        elapsed_ms: u64,
    },
    Cancelled,
    Failed(String),
}

impl UtteranceOutcome {
    /// Generation can reach EOS before a client interrupts delivery. The router
    /// serializes cancellation with the terminal receipt, after the PCM fence.
    fn at_receipt(self, state: Option<&ActiveUtterance>) -> Self {
        if matches!(self, Self::Complete { .. })
            && state.is_some_and(|active| active.cancellation.is_cancelled())
        {
            Self::Cancelled
        } else {
            self
        }
    }
}

/// Router inbox: stdin ops, synthesis-thread completions, and SIGINT strikes share one
/// queue.
pub(crate) enum RouterIn {
    Line(String),
    InvalidInput(&'static str),
    InputFailed(String),
    StdinClosed,
    /// First SIGINT strike, delivered by the shared signal bridge
    /// ([`crate::TALK_SIGNAL_INBOX`]): cancel in flight, settle its receipt, end the
    /// session with the cancelled exit code. A second strike force-exits in the handler.
    Sigint,
    VoicePrepared {
        context: String,
        generation: u64,
        result: Result<synth::VoiceConditioning, FttsError>,
    },
    Done {
        context: String,
        utterance: u64,
        outcome: UtteranceOutcome,
    },
}

/// A `say` job handed to the synthesis thread.
struct SpeakJob {
    context: String,
    utterance: u64,
    request: SynthesisRequest,
    effective_seed: u64,
    live_text: bool,
    voice: Arc<synth::VoiceConditioning>,
    feed_rx: ftts_core::BoundedReceiver<TextControl>,
    cancellation: CancellationToken,
    text_ledger: Arc<Mutex<SessionTextLedger>>,
}

/// The router needs a tokenizer and admission policy, not model weights. Keep the
/// two execution routes behind this boundary so their text ledger, cancellation,
/// and audio delivery fences remain identical.
enum TalkBackend {
    Inline(Box<LoadedModel>),
    Resident(Box<QwenTokenizer>),
}

impl TalkBackend {
    fn load(
        bundle: &synth::ModelBundle,
        resident: bool,
        checkpoint: &(dyn Fn() -> Result<(), ftts_core::EngineError> + Sync),
    ) -> Result<Self, FttsError> {
        checkpoint().map_err(synth::engine_error)?;
        if !resident {
            return LoadedModel::load_with_human_progress_and_checkpoint(bundle, checkpoint)
                .map(Box::new)
                .map(Self::Inline);
        }
        let result = (|| {
            crate::resident::talk_client::validate_configuration(bundle)?;
            let read = |name: &str| {
                checkpoint().map_err(synth::engine_error)?;
                let path = bundle.root.join(name);
                let result = std::fs::read_to_string(&path).map_err(|error| {
                    FttsError::ArtifactFormat(format!("cannot read {}: {error}", path.display()))
                });
                checkpoint().map_err(synth::engine_error)?;
                result
            };
            let vocab = read("vocab.json")?;
            let merges = read("merges.txt")?;
            let config = read("tokenizer_config.json")?;
            QwenTokenizer::from_files_using_environment(TokenizerFiles {
                vocab_json: &vocab,
                merges_txt: &merges,
                tokenizer_config_json: &config,
            })
            .map(Box::new)
            .map(Self::Resident)
            .map_err(|error| FttsError::Input(format!("cannot load talk tokenizer: {error}")))
        })();
        checkpoint().map_err(synth::engine_error)?;
        result
    }

    fn tokenizer(&self) -> &QwenTokenizer {
        match self {
            Self::Inline(loaded) => loaded.shared_tokenizer(),
            Self::Resident(tokenizer) => tokenizer,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn synthesize(
        &self,
        bundle: &synth::ModelBundle,
        engine: &TtsEngine,
        job: &SpeakJob,
        observer: &dyn ftts_core::SynthesisObserver,
        sink: &mut dyn PcmPacketSink,
    ) -> Result<synth::SynthesizedAudio, FttsError> {
        let feed = job.live_text.then_some(&job.feed_rx);
        match self {
            Self::Inline(loaded) => synth::synthesize(
                loaded,
                engine,
                &job.request,
                &job.voice,
                job.effective_seed,
                &job.cancellation,
                observer,
                PACKET_FRAMES,
                feed,
                Some(sink),
            ),
            Self::Resident(tokenizer) => crate::resident::talk_client::synthesize(
                bundle,
                &job.request,
                &job.voice,
                job.effective_seed,
                tokenizer.fingerprint(),
                &job.cancellation,
                observer,
                feed,
                sink,
            ),
        }
    }
}

/// The observer releases this lock before emitting events or entering transport code.
fn record_text_outcome(
    text_ledger: &Mutex<SessionTextLedger>,
    event: &SynthesisEvent,
    cancellation: &CancellationToken,
) -> Result<(), FttsError> {
    let accepted = match event {
        SynthesisEvent::TextAppendAccepted { added_tokens } => Some(*added_tokens),
        SynthesisEvent::TextAppendRejected { .. } => None,
        _ => return Ok(()),
    };
    let mut receipt = text_ledger.lock().map_err(|_| {
        FttsError::SessionTransport("text receipt accounting lock was poisoned".to_owned())
    })?;
    let result = match accepted {
        Some(added_tokens) => receipt.accept_next(added_tokens),
        None => receipt.reject_next().and_then(|()| {
            receipt.fail(
                "the engine refused queued text; this utterance must end before more text is accepted",
            )
        }),
    };
    if result.is_err() {
        cancellation.cancel();
    }
    result.map_err(|message| FttsError::SessionTransport(message.to_owned()))
}

/// Sink bridging the codec worker to the PCM writer queue.
struct QueueSink {
    queue: SyncSender<PcmJob>,
    context: String,
    utterance: u64,
    started: Instant,
    first_sent: bool,
    cancellation: CancellationToken,
    transport: Transport,
}

impl PcmPacketSink for QueueSink {
    fn retain_pcm(&self) -> bool {
        false
    }

    fn deliver(&mut self, samples: &[f32], frames: usize) -> Result<(), FttsError> {
        self.send_packet(AudioPacket::Pcm {
            samples: samples.to_vec(),
            frames,
        })
    }
}

impl QueueSink {
    fn with_format(mut self, format: TalkAudioFormat) -> Box<dyn PcmPacketSink> {
        match format {
            TalkAudioFormat::S16le => Box::new(self),
            TalkAudioFormat::Mulaw8Khz => Box::new(crate::telephony::MulawPacketSink::new(
                move |bytes, samples| {
                    self.send_packet(AudioPacket::Mulaw {
                        bytes: *bytes,
                        samples,
                    })
                },
            )),
        }
    }

    fn send_packet(&mut self, packet: AudioPacket) -> Result<(), FttsError> {
        let utterance_started = (!self.first_sent).then_some(self.started);
        self.transport
            .send(
                &self.queue,
                PcmJob::Audio {
                    context: self.context.clone(),
                    utterance: self.utterance,
                    packet,
                    cancellation: self.cancellation.clone(),
                    utterance_started,
                },
                || self.cancellation.is_cancelled(),
                "PCM queue",
            )
            .map_err(transport_error)?;
        self.first_sent = true;
        Ok(())
    }
}

/// Settle the writer after generation ends. Before acknowledging this fence it
/// finishes any in-progress packet and discards queued packets of a cancelled
/// utterance. A failed fence cannot authorize a receipt or a new utterance.
fn drain_pcm(queue: &SyncSender<PcmJob>, transport: &Transport) -> Result<(), TransportError> {
    let (fence_tx, fence_rx) = sync_channel(1);
    let deadline = transport.deadline();
    transport.send_until(
        queue,
        PcmJob::Fence(fence_tx),
        || false,
        deadline,
        "PCM drain",
    )?;
    transport.receive_until(&fence_rx, deadline, "PCM drain")
}

/// Shared counters the PCM writer maintains and the router reads for receipts.
struct DeliveryLedger {
    session_bytes: AtomicU64,
    /// Frames of the CURRENT utterance actually written to the audio channel.
    utterance_frames: AtomicU64,
    /// Actual delivered duration, including a cancelled partial model frame.
    utterance_audio_ms: AtomicU64,
    /// Source model frames that may contribute to delivered audio, including
    /// a partial frame and the telephony FIR's lookahead. This is a text-prefix
    /// upper bound, distinct from fully delivered 80 ms frames.
    utterance_text_frames: AtomicU64,
    /// The CURRENT utterance's delivery TTFA in ms (u64::MAX until the first packet
    /// lands). Same clock as the first `audio` event's `ttfa_ms`, so `speak_complete`
    /// reports the number the orchestrator already saw — one basis, no confusion.
    utterance_ttfa_ms: AtomicU64,
}

impl Default for DeliveryLedger {
    fn default() -> Self {
        Self {
            session_bytes: AtomicU64::new(0),
            utterance_frames: AtomicU64::new(0),
            utterance_audio_ms: AtomicU64::new(0),
            utterance_text_frames: AtomicU64::new(0),
            utterance_ttfa_ms: AtomicU64::new(u64::MAX),
        }
    }
}

/// Lifecycle delivery is bounded; a full queue that does not drain fails the
/// session. Coalescable progress may be shed, but disconnection is still fatal.
fn emit(
    events: &EventSender,
    object: serde_json::Map<String, Value>,
    coalescable: bool,
) -> Result<(), FttsError> {
    events.transport.check().map_err(transport_error)?;
    if coalescable {
        match events.sender.try_send(object) {
            Ok(()) | Err(TrySendError::Full(_)) => Ok(()),
            Err(TrySendError::Disconnected(_)) => Err(transport_error(
                events.transport.fail("the event writer stopped"),
            )),
        }
    } else {
        events
            .transport
            .send(&events.sender, object, || false, "event queue")
            .map_err(transport_error)
    }
}

/// Sequence numbers describe stdout delivery order. Producers can enqueue in a
/// different order from their provisional sequence allocations, so only this
/// single writer assigns the final wire value, immediately before serialization.
fn event_writer_loop(
    mut output: impl Write,
    events: Receiver<serde_json::Map<String, Value>>,
    transport: &Transport,
) -> Result<(), TransportError> {
    let mut sequence = 0_u64;
    while let Some(mut object) = transport.receive(&events)? {
        object.insert("seq".to_owned(), json!(sequence));
        let mut line = Value::Object(object).to_string();
        line.push('\n');
        transport.write_chunk(&mut output, line.as_bytes(), "event write")?;
        sequence = sequence
            .checked_add(1)
            .ok_or_else(|| transport.fail("the session exhausted its event sequence numbers"))?;
    }
    Ok(())
}

/// The session id: same shape discipline as robot run ids — no text, no filesystem.
fn session_id() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    format!("s{:x}{nanos:08x}", std::process::id())
}

/// Where session PCM goes.
enum AudioChannel {
    File(std::fs::File),
}

impl Write for AudioChannel {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::File(file) => file.write(bytes),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::File(file) => file.flush(),
        }
    }
}

/// Opening a named pipe can itself wait forever for a reader. Bound that startup
/// independently of model hydration, while retaining ordinary path errors as usage errors.
fn open_audio_with_deadline(
    pcm_out: Option<&PathBuf>,
    transport: &Transport,
) -> Result<AudioChannel, FttsError> {
    let path = pcm_out.cloned();
    let open = transport.spawn_worker("open PCM output", move || {
        Ok(open_audio_channel(path.as_ref()))
    });
    transport
        .join_worker(open, "open PCM output")
        .map_err(transport_error)?
}

/// Resolve the audio channel: `--pcm-out` wins; otherwise fd 3 via `/dev/fd/3` on Unix
/// (a pure-`std` way to adopt an inherited descriptor — no unsafe, per the workspace
/// forbid). On Windows fd inheritance is a unixism: `--pcm-out` is the only route.
fn open_audio_channel(pcm_out: Option<&PathBuf>) -> Result<AudioChannel, FttsError> {
    if let Some(path) = pcm_out {
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(|error| {
                FttsError::Usage(format!("cannot open --pcm-out {}: {error}", path.display()))
            })?;
        return Ok(AudioChannel::File(file));
    }
    #[cfg(unix)]
    {
        if let Ok(file) = std::fs::OpenOptions::new().write(true).open("/dev/fd/3") {
            return Ok(AudioChannel::File(file));
        }
        Err(FttsError::Usage(
            "ftts talk needs an audio channel: spawn with fd 3 open, or pass --pcm-out <path|fifo>"
                .to_owned(),
        ))
    }
    #[cfg(not(unix))]
    {
        Err(FttsError::Usage(
            "on this platform pass --pcm-out <path>; fd-3 inheritance is Unix-only".to_owned(),
        ))
    }
}

/// Both Qwen regexes end a letter/number piece before these clause marks, but can
/// attach the mark to the *next* word. Keep the mark with the withheld suffix.
fn cjk_clause_mark(character: char) -> bool {
    matches!(character, '。' | '、' | '，' | '！' | '？' | '；' | '：')
}

/// Common Han, kana and Hangul letters, or an ASCII word/number in mixed text.
/// A punctuation run must stay together. Combining marks are conservative here
/// because the official and native Qwen regexes classify them differently.
fn clause_word_end(character: char) -> bool {
    character.is_ascii_alphanumeric()
        || matches!(character, '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}'
            | '\u{3041}'..='\u{3096}' | '\u{30a1}'..='\u{30fa}' | '\u{ac00}'..='\u{d7a3}')
}

fn split_tail<'a>(text: &'a str, tokenizer: &QwenTokenizer) -> (&'a str, &'a str) {
    tokenizer.split_stable_prefix(text)
}

/// Keep literal pronunciation matches and locale tokens intact across incremental
/// input. The final word is still provisional (including NFC composition with a
/// later combining mark), so scan only through its latest separator. A possible
/// longer rule holds its entire prefix; a selected rule is consumed atomically
/// and its spoken replacement is never scanned again.
///
/// Cut before a literal space or East Asian clause mark after stable *spoken* text.
/// This keeps the complete separator with the next word, including when a rule
/// consumes spaces or inserts trailing spaces. Other whitespace stays buffered
/// until such a boundary or an explicit flush. The original bytes are retained
/// for the tokenizer's normalization trace and for retryable input refusals.
/// With an explicit locale, only a whitespace boundary completes an automatic
/// numeric token: a later digit, decimal point, currency symbol or punctuation
/// can still change its interpretation. Clause marks therefore remain buffered
/// with that token instead of committing a provisional numeric prefix.
fn split_pronunciation_tail<'a>(
    text: &'a str,
    tokenizer: &QwenTokenizer,
    normalization: &ftts_core::NormalizationOptions,
) -> Result<(&'a str, &'a str), FttsError> {
    let locale_tokens = normalization.locale.is_some();
    if normalization.mode != ftts_core::NormalizationMode::LocaleAware
        || (normalization.pronunciation_lexicon.is_empty() && !locale_tokens)
    {
        return Ok(split_tail(text, tokenizer));
    }
    let baseline = ftts_core::NormalizationOptions::default();
    let nfc = ftts_model_qwen::tokenizer::normalize_text_bounded(
        text,
        &baseline,
        crate::session_protocol::MAX_SESSION_TEXT_BYTES,
    )
    .map_err(|error| FttsError::Input(format!("text preparation failed: {error}")))?
    .text;
    let stable_end = nfc
        .char_indices()
        .rev()
        .find(|(_, character)| {
            character.is_whitespace() || (!locale_tokens && cjk_clause_mark(*character))
        })
        .map_or(0, |(at, character)| at + character.len_utf8());
    let stable = &nfc[..stable_end];
    let mut cursor = 0;
    let mut cut = 0;
    let mut last_spoken = None;
    while cursor < stable.len() {
        let remainder = &stable[cursor..];
        let mut selected: Option<&ftts_core::PronunciationEntry> = None;
        for entry in &normalization.pronunciation_lexicon {
            if entry.language != "und" {
                continue;
            }
            if entry.surface.is_empty() {
                return Err(FttsError::Input(
                    "pronunciation entry surface is empty".to_owned(),
                ));
            }
            if entry.surface.len() > remainder.len() && entry.surface.starts_with(remainder) {
                // Nothing at or after this cursor is irrevocably pronounced yet.
                return original_pronunciation_split(text, &nfc, cut, &baseline);
            }
            if remainder.starts_with(&entry.surface)
                && selected.is_none_or(|previous| entry.surface.len() > previous.surface.len())
            {
                selected = Some(entry);
            }
        }
        if let Some(entry) = selected {
            if let Some(last) = entry.spoken.chars().last() {
                last_spoken = Some(last);
            }
            cursor += entry.surface.len();
        } else {
            let character = remainder.chars().next().expect("nonempty remainder");
            let safe = (character == ' ' && last_spoken.is_some_and(|c| !c.is_whitespace()))
                || (!locale_tokens
                    && cjk_clause_mark(character)
                    && last_spoken.is_some_and(clause_word_end));
            if safe && !tokenizer.added_token_spans_separator(character) {
                cut = cursor;
            }
            last_spoken = Some(character);
            cursor += character.len_utf8();
        }
    }
    original_pronunciation_split(text, &nfc, cut, &baseline)
}

/// NFC can change byte offsets before a separator. Map the unchanged mark or space by
/// ordinal and verify the exact prefix instead of applying a normalized offset
/// to the original UTF-8 text. A nonmatching map conservatively withholds it all.
fn original_pronunciation_split<'a>(
    text: &'a str,
    nfc: &str,
    cut: usize,
    baseline: &ftts_core::NormalizationOptions,
) -> Result<(&'a str, &'a str), FttsError> {
    if cut == 0 {
        return Ok(("", text));
    }
    let separator = nfc[cut..].chars().next().expect("cut precedes a separator");
    let ordinal = nfc[..cut].matches(separator).count();
    let Some((original_cut, _)) = text.match_indices(separator).nth(ordinal) else {
        return Ok(("", text));
    };
    let prefix = ftts_model_qwen::tokenizer::normalize_text_bounded(
        &text[..original_cut],
        baseline,
        crate::session_protocol::MAX_SESSION_TEXT_BYTES,
    )
    .map_err(|error| FttsError::Input(format!("text preparation failed: {error}")))?;
    if prefix.text != nfc[..cut] {
        return Ok(("", text));
    }
    Ok(text.split_at(original_cut))
}

/// The production PCM owner is independent of model inference so fence ordering,
/// failure accounting, and cancellation under pressure can be tested without weights.
fn pcm_writer_loop(
    mut audio: impl Write,
    packets: Receiver<PcmJob>,
    events: EventSender,
    ledger: Arc<DeliveryLedger>,
    seq: Arc<AtomicU64>,
    sid: String,
) -> Result<(), TransportError> {
    let transport = events.transport.clone();
    // At most one utterance is active; its successful fence retires this counter.
    let mut frame_index = 0_u64;
    let mut sample_index = 0_u64;
    while let Some(job) = transport.receive(&packets)? {
        let PcmJob::Audio {
            context,
            utterance,
            packet,
            cancellation,
            utterance_started,
        } = job
        else {
            if let PcmJob::Fence(ack) = job {
                transport.check()?;
                ack.try_send(()).map_err(|error| {
                    transport.fail(format!("PCM drain acknowledgement failed: {error}"))
                })?;
                frame_index = 0;
                sample_index = 0;
            }
            continue;
        };
        // Only this thread writes audio. Once a packet enters the writer its
        // write, flush and accounting must complete even if barge-in arrives.
        // All later packets of the interrupted utterance stop at this boundary.
        if cancellation.is_cancelled() {
            continue;
        }
        let mut pcm_bytes = Vec::new();
        let (bytes, frames, output_samples) = match &packet {
            AudioPacket::Pcm { samples, frames } => {
                pcm_bytes.reserve(samples.len() * 2);
                for sample in samples {
                    pcm_bytes
                        .extend_from_slice(&ftts_core::audio::sample_to_i16(*sample).to_le_bytes());
                }
                (pcm_bytes.as_slice(), *frames as u64, None)
            }
            AudioPacket::Mulaw { bytes, samples } => {
                // The first three 20 ms packets each complete zero model frames.
                // Text-prefix bounds also include partial frames and FIR support.
                let samples = *samples as u64;
                let samples_per_model_frame = u64::from(MULAW_SAMPLE_RATE_HZ) * 80 / 1000;
                let frames = (sample_index + samples) / samples_per_model_frame
                    - sample_index / samples_per_model_frame;
                (bytes.as_slice(), frames, Some(samples))
            }
        };
        let offset_before = ledger.session_bytes.load(Ordering::Relaxed);
        // Written PCM precedes accounting, which precedes the audio event and fence.
        // A timed-out OS write may return late; write_chunk refuses late success.
        transport.write_chunk(&mut audio, bytes, "PCM write")?;
        // Measure the first packet after the OS write and flush settle. Queueing or
        // producing samples earlier is not delivery to the conversation's consumer.
        let ttfa_ms = utterance_started
            .map(|started| u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX));
        ledger
            .session_bytes
            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        ledger.utterance_frames.fetch_add(frames, Ordering::Relaxed);
        if let Some(samples) = output_samples {
            let delivered_samples = sample_index + samples;
            ledger.utterance_audio_ms.store(
                delivered_samples * 1000 / u64::from(MULAW_SAMPLE_RATE_HZ),
                Ordering::Relaxed,
            );
            // Output sample n is centred on input sample 3*n and can include
            // LOOKAHEAD samples after it. Even a complete 80 ms output frame
            // may therefore contain some of the *next* target token. Count
            // the exclusive end of that input support, never just output time.
            let source_samples = (delivered_samples - 1)
                * u64::from(ftts_core::audio::SAMPLE_RATE_HZ / MULAW_SAMPLE_RATE_HZ)
                + MULAW_LOOKAHEAD_SAMPLES as u64
                + 1;
            ledger.utterance_text_frames.store(
                source_samples.div_ceil(ftts_core::audio::SAMPLES_PER_FRAME as u64),
                Ordering::Relaxed,
            );
        } else {
            ledger
                .utterance_audio_ms
                .fetch_add(frames * 80, Ordering::Relaxed);
            ledger
                .utterance_text_frames
                .fetch_add(frames, Ordering::Relaxed);
        }
        if let Some(ttfa_ms) = ttfa_ms {
            ledger.utterance_ttfa_ms.store(ttfa_ms, Ordering::Relaxed);
        }
        let mut event = SessionEvent::Audio.object(&sid, seq.fetch_add(1, Ordering::Relaxed));
        event.insert("context".to_owned(), json!(context));
        event.insert("utterance".to_owned(), json!(utterance));
        event.insert("byte_offset".to_owned(), json!(offset_before));
        event.insert("bytes".to_owned(), json!(bytes.len() as u64));
        event.insert("frames".to_owned(), json!(frames));
        event.insert("frame_index".to_owned(), json!(frame_index));
        if let Some(samples) = output_samples {
            event.insert("samples".to_owned(), json!(samples));
            event.insert("sample_index".to_owned(), json!(sample_index));
            sample_index += samples;
        }
        if let Some(ttfa_ms) = ttfa_ms {
            event.insert("ttfa_ms".to_owned(), json!(ttfa_ms));
        }
        frame_index += frames;
        emit(&events, event, false).map_err(|error| transport.fail(error.to_string()))?;
    }
    Ok(())
}

/// Run the process-owned talk session to completion. Stdio is single-use even on
/// failure because detached OS reads/writes cannot be safely reassigned. Model-free
/// tests exercise the same PCM owner and transport helpers used by this entry point.
/// This convenience callback has no cancellation argument: a custom resolver that
/// blocks must return before its scope can join. The CLI uses the checked resolver.
pub fn run_talk(
    bundle: &synth::ModelBundle,
    pcm_out: Option<&PathBuf>,
    voices: &(dyn Fn(&str) -> Result<Vec<f32>, FttsError> + Sync),
    normalization: ftts_core::NormalizationOptions,
    default_context_seed: u64,
    language: ftts_core::SynthesisLanguage,
    format: TalkAudioFormat,
) -> Result<(), FttsError> {
    run_talk_with_conditioning(
        bundle,
        pcm_out,
        &|name, _cancellation| voices(name).map(synth::VoiceConditioning::XVector),
        normalization,
        default_context_seed,
        language,
        false,
        format,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_talk_with_conditioning(
    bundle: &synth::ModelBundle,
    pcm_out: Option<&PathBuf>,
    voices: &VoiceResolver<'_>,
    normalization: ftts_core::NormalizationOptions,
    default_context_seed: u64,
    language: ftts_core::SynthesisLanguage,
    report_conditioning: bool,
    format: TalkAudioFormat,
    resident: bool,
) -> Result<(), FttsError> {
    talk_transport::claim_stdio(&TALK_STDIO_CLAIMED).map_err(transport_error)?;
    let transport = Transport::new(talk_transport::STALL_TIMEOUT);
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let audio = open_audio_with_deadline(pcm_out, &transport)?;
    let (router_tx, router_rx) = sync_channel::<RouterIn>(ROUTER_QUEUE_MESSAGES);
    // Arm the real router inbox before hydration. Its strike counter also drives
    // loader checkpoints, so a first SIGINT cannot be lost between cold loading
    // and session startup. Second strikes keep the process-wide force-exit path.
    *crate::TALK_SIGNAL_INBOX
        .lock()
        .expect("talk signal inbox mutex") = Some(router_tx.clone());
    struct DisarmTalkSignals;
    impl Drop for DisarmTalkSignals {
        fn drop(&mut self) {
            if let Ok(mut armed) = crate::TALK_SIGNAL_INBOX.lock() {
                *armed = None;
            }
        }
    }
    let _disarm_talk_signals = DisarmTalkSignals;
    let load_checkpoint = || {
        if crate::TALK_STRIKES.load(Ordering::Acquire) > 0 {
            Err(ftts_core::EngineError::Cancelled)
        } else {
            Ok(())
        }
    };
    // Eager model hydration has no transport deadline: no writer owns an outstanding
    // output yet, and loading a large model is not evidence of an output stall.
    let backend = TalkBackend::load(bundle, resident, &load_checkpoint)?;
    let engine = TtsEngine::from_process_environment()
        .map_err(|error| FttsError::Generic(format!("cannot start the engine: {error}")));
    load_checkpoint().map_err(synth::engine_error)?;
    let engine = engine?;
    let sid = session_id();

    let (event_sender, event_rx) = sync_channel(EVENT_QUEUE_LINES);
    let event_tx = EventSender {
        sender: event_sender,
        transport: transport.clone(),
    };
    let (pcm_tx, pcm_rx) = sync_channel::<PcmJob>(PCM_QUEUE_PACKETS);
    let (job_tx, job_rx) = sync_channel::<SpeakJob>(1);
    let ledger = Arc::new(DeliveryLedger::default());
    let seq = Arc::new(AtomicU64::new(0));
    let next_seq = || seq.fetch_add(1, Ordering::Relaxed);

    std::thread::scope(|scope| -> Result<(), FttsError> {
        // --- stdout owner ---------------------------------------------------------
        // An OS write cannot be interrupted portably. The task owns its stream and
        // all state, so bounded teardown may detach it after poisoning this session.
        let writer_transport = transport.clone();
        let writer = transport.spawn_worker("event writer", move || {
            event_writer_loop(stdout, event_rx, &writer_transport)
        });

        // --- stdin reader ---------------------------------------------------------
        // Detached: shutdown must not wait for a client to close its input stream.
        // The process-wide claim also prevents this old reader from consuming input
        // belonging to a later run_talk invocation, including after failed startup.
        let stdin_tx = router_tx.clone();
        std::thread::spawn(move || {
            let mut stdin = stdin.lock();
            loop {
                let message = match read_session_input(&mut stdin) {
                    Ok(SessionInput::Line(line)) => RouterIn::Line(line),
                    Ok(SessionInput::Invalid(message)) => RouterIn::InvalidInput(message),
                    Ok(SessionInput::Eof) => {
                        let _ = stdin_tx.send(RouterIn::StdinClosed);
                        return;
                    }
                    Err(error) => {
                        let _ = stdin_tx.send(RouterIn::InputFailed(error.to_string()));
                        return;
                    }
                };
                if stdin_tx.send(message).is_err() {
                    return;
                }
            }
        });

        // --- PCM writer -----------------------------------------------------------
        let pcm_events = event_tx.clone();
        let pcm_ledger = Arc::clone(&ledger);
        let pcm_seq = Arc::clone(&seq);
        let sid_pcm = sid.clone();
        let pcm_writer = transport.spawn_worker("PCM writer", move || {
            pcm_writer_loop(audio, pcm_rx, pcm_events, pcm_ledger, pcm_seq, sid_pcm)
        });

        // --- synthesis thread -----------------------------------------------------
        let synth_events = event_tx.clone();
        let synth_router = router_tx.clone();
        let backend_ref = &backend;
        let engine_ref = &engine;
        let pcm_tx_synth = pcm_tx.clone();
        let sid_synth = sid.clone();
        let synth_seq = Arc::clone(&seq);
        let synth_transport = transport.clone();
        let synthesis = scope.spawn(move || {
            let _panic_guard = synth_transport.panic_guard("synthesis");
            while let Ok(Some(job)) = synth_transport.receive(&job_rx) {
                let started = Instant::now();
                let mut start = SessionEvent::SpeakStart
                    .object(&sid_synth, synth_seq.fetch_add(1, Ordering::Relaxed));
                start.insert("context".to_owned(), json!(job.context));
                start.insert("utterance".to_owned(), json!(job.utterance));
                start.insert("seed".to_owned(), json!(job.effective_seed));
                if emit(&synth_events, start, false).is_err() {
                    return;
                }
                let mut sink = QueueSink {
                    queue: pcm_tx_synth.clone(),
                    context: job.context.clone(),
                    utterance: job.utterance,
                    started,
                    first_sent: false,
                    cancellation: job.cancellation.clone(),
                    transport: synth_transport.clone(),
                }.with_format(format);
                // No observer lock spans transport waits. Underrun progress may be
                // shed; admission receipts added by other observers are lifecycle data.
                let observer_events = synth_events.clone();
                let observer_sid = sid_synth.clone();
                let observer_context = job.context.clone();
                let observer_utterance = job.utterance;
                let observer_seq = Arc::clone(&synth_seq);
                let observer_receipt = Arc::clone(&job.text_ledger);
                let observer_cancellation = job.cancellation.clone();
                let observer = move |event: SynthesisEvent| {
                    if let Err(error) = record_text_outcome(
                        &observer_receipt,
                        &event,
                        &observer_cancellation,
                    ) {
                        observer_cancellation.cancel();
                        let mut object = SessionEvent::SessionError
                            .object(&observer_sid, observer_seq.fetch_add(1, Ordering::Relaxed));
                        object.insert("kind".to_owned(), json!("synthesis"));
                        object.insert(
                            "message".to_owned(),
                            json!(format!(
                                "context {observer_context} utterance {observer_utterance}: {error}"
                            )),
                        );
                        object.insert(
                            "remediation".to_owned(),
                            json!("text accounting failed; do not infer a spoken prefix from this utterance"),
                        );
                        let _ = emit(&observer_events, object, false);
                        return;
                    }
                    let (object, coalescable) = match event {
                        SynthesisEvent::TextUnderrun { waited } => {
                            let mut object = SessionEvent::TextUnderrun
                                .object(&observer_sid, observer_seq.fetch_add(1, Ordering::Relaxed));
                            object.insert("context".to_owned(), json!(observer_context));
                            object.insert(
                                "waited_ms".to_owned(),
                                json!(u64::try_from(waited.as_millis()).unwrap_or(u64::MAX)),
                            );
                            (object, true)
                        }
                        _ => return,
                    };
                    // record_text_outcome has dropped the receipt lock. A failed emit
                    // latches the shared transport fault and prevents a settled receipt.
                    let _ = emit(&observer_events, object, coalescable);
                };
                let result = backend_ref.synthesize(
                    bundle,
                    engine_ref,
                    &job,
                    &observer,
                    sink.as_mut(),
                );
                // No engine consumes further controls after synthesis returns. Close
                // the feed before PCM drain so later appends are refused immediately.
                drop(job.feed_rx);
                // Even a cancelled synthesis must fence the PCM writer. A
                // transport fault outranks cancellation and MUST NOT post Done.
                if drain_pcm(&pcm_tx_synth, &synth_transport).is_err() {
                    return;
                }
                // A rolling-admission disagreement must not become a successful
                // completion, even if the generator had already reached EOS.
                let text_failure = match job.text_ledger.lock() {
                    Ok(receipt) => receipt.failure(),
                    Err(_) => Some("text receipt accounting lock was poisoned"),
                };
                let result = if let Some(message) = text_failure {
                    Err(FttsError::Input(message.to_owned()))
                } else {
                    result
                };
                let outcome = match result.and_then(synth::SynthesizedAudio::into_complete) {
                    Ok(done) => UtteranceOutcome::Complete {
                        frames: done.frames,
                        ttfa_ms: done
                            .ttfa_audible
                            .or(done.ttfa)
                            .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX)),
                        elapsed_ms: u64::try_from(started.elapsed().as_millis())
                            .unwrap_or(u64::MAX),
                    },
                    Err(error) if error.exit_code() == FttsExitCode::Cancelled => {
                        UtteranceOutcome::Cancelled
                    }
                    Err(error) => UtteranceOutcome::Failed(error.to_string()),
                };
                if synth_transport
                    .send(
                        &synth_router,
                        RouterIn::Done {
                            context: job.context,
                            utterance: job.utterance,
                            outcome,
                        },
                        || false,
                        "utterance completion",
                    )
                    .is_err()
                {
                    return;
                }
            }
        });

        // --- router (this thread) --------------------------------------------------
        let result = with_voice_preparation(voices, &router_tx, &transport, |preparations| {
            route(
                &sid,
                &bundle.root.display().to_string(),
                &engine,
                backend.tokenizer(),
                &normalization,
                language,
                report_conditioning,
                format,
                preparations,
                default_context_seed,
                &router_rx,
                &event_tx,
                &job_tx,
                &pcm_tx,
                &ledger,
                &next_seq,
            )
        });
        if let Err(error) = &result
            && error.exit_code() != FttsExitCode::Cancelled
        {
            // Drop of the router's ActiveUtterance has already cancelled inference.
            // Poisoning also wakes output/queue waits that otherwise have no traffic.
            transport.fail(error.to_string());
        }

        // Close jobs, settle the model owner, then bound both owned output joins.
        // Collect every teardown result so one failed writer cannot skip the other.
        drop(job_tx);
        drop(pcm_tx);
        if synthesis.join().is_err() {
            transport.fail("synthesis worker panicked");
        }
        let pcm_result = transport.join_worker(pcm_writer, "PCM writer shutdown");
        drop(event_tx);
        let event_result = transport.join_worker(writer, "event writer shutdown");
        transport.check().map_err(transport_error)?;
        pcm_result.map_err(transport_error)?;
        event_result.map_err(transport_error)?;
        result
    })
}

/// A first partial word has no synthesis job until a boundary or explicit flush.
/// Reuse normal utterance startup for that flush without rewriting the client op
/// used by its acknowledgement. The saved tail stays borrowed until admission succeeds.
fn dispatch_session_op<'a>(
    op: &'a str,
    has_active_utterance: bool,
    context_tail: Option<&str>,
) -> &'a str {
    if op == "flush" && !has_active_utterance && context_tail.is_some_and(|tail| !tail.is_empty()) {
        "say"
    } else {
        op
    }
}

/// A successful model stop can precede codec/PCM drain. The router may have queued
/// more text in that interval; report it before completion rather than implying it
/// was spoken. Cancellation deliberately discards pending text and needs no refusal.
fn report_unconsumed_text(
    sid: &str,
    active: Option<&ActiveUtterance>,
    outcome: &UtteranceOutcome,
    events: &EventSender,
    next_seq: &dyn Fn() -> u64,
) -> Result<(), FttsError> {
    if !matches!(outcome, UtteranceOutcome::Complete { .. }) {
        return Ok(());
    }
    let Some(active) = active else {
        return Ok(());
    };
    let pending_tokens = {
        let receipt = active.text_ledger.lock().map_err(|_| {
            FttsError::SessionTransport("text receipt accounting lock was poisoned".to_owned())
        })?;
        receipt
            .pending_tokens()
            .map_err(|message| FttsError::SessionTransport(message.to_owned()))?
    };
    if pending_tokens == 0 {
        return Ok(());
    }
    let mut object = SessionEvent::SessionError.object(sid, next_seq());
    object.insert("kind".to_owned(), json!("input"));
    object.insert(
        "message".to_owned(),
        json!(format!(
            "context {} utterance {}: synthesis ended before {pending_tokens} queued target tokens \
             were accepted; that queued text was not consumed",
            active.context, active.utterance,
        )),
    );
    object.insert(
        "remediation".to_owned(),
        json!("wait for the completion receipt, then retry the unconsumed text in a new utterance"),
    );
    // The ledger guard has been dropped before entering bounded transport code.
    emit(events, object, false)
}

/// The router loop: session state and the op vocabulary.
#[allow(clippy::too_many_arguments)]
fn route(
    sid: &str,
    model_label: &str,
    engine: &TtsEngine,
    tokenizer: &QwenTokenizer,
    normalization: &ftts_core::NormalizationOptions,
    language: ftts_core::SynthesisLanguage,
    report_conditioning: bool,
    format: TalkAudioFormat,
    preparations: &mut VoicePreparations,
    default_context_seed: u64,
    inbox: &Receiver<RouterIn>,
    events: &EventSender,
    jobs: &SyncSender<SpeakJob>,
    _pcm: &SyncSender<PcmJob>,
    ledger: &DeliveryLedger,
    next_seq: &dyn Fn() -> u64,
) -> Result<(), FttsError> {
    let mut contexts: HashMap<String, ContextState> = HashMap::new();
    let mut active: Option<ActiveUtterance> = None;
    let mut replay = VecDeque::new();

    // The ready handshake.
    let mut start = SessionEvent::SessionStart.object(sid, next_seq());
    start.insert("version".to_owned(), json!(env!("CARGO_PKG_VERSION")));
    start.insert("model".to_owned(), json!(model_label));
    start.insert(
        "route".to_owned(),
        json!(if ftts_kernels::route::optimized_default("FTTS_INT8") {
            "int8"
        } else {
            "f32-reference"
        }),
    );
    start.insert("pcm".to_owned(), format.descriptor());
    start.insert("pid".to_owned(), json!(std::process::id()));
    emit(events, start, false)?;

    let error_event = |kind: &str, message: String, remediation: &str, seq: u64| {
        let mut object = SessionEvent::SessionError.object(sid, seq);
        object.insert("kind".to_owned(), json!(kind));
        object.insert("message".to_owned(), json!(message));
        object.insert("remediation".to_owned(), json!(remediation));
        object
    };

    let interrupted_open = |request: &OpenRequest, reason: &str| {
        emit(
            events,
            error_event(
                "voice",
                format!(
                    "voice preparation for context {} was {reason}",
                    request.context
                ),
                "open the context again when its voice is needed",
                next_seq(),
            ),
            false,
        )
    };

    // Set when a SIGINT strike ends the session: the loop exits through the same
    // SessionEnd path as EOF, but the caller must surface exit code 6.
    let mut sigint_exit = false;
    loop {
        events.transport.check().map_err(transport_error)?;
        let message = if crate::TALK_STRIKES.load(Ordering::Acquire) > 0 {
            RouterIn::Sigint
        } else if let Some(line) = replay.pop_front() {
            RouterIn::Line(line)
        } else {
            let Some(message) =
                next_router_message(inbox, &mut active, &events.transport, &crate::TALK_STRIKES)?
            else {
                break;
            };
            message
        };
        match message {
            RouterIn::InvalidInput(message) => {
                emit(
                    events,
                    error_event(
                        "input",
                        message.to_owned(),
                        "send one UTF-8 JSON object per line, no larger than 1048576 bytes",
                        next_seq(),
                    ),
                    false,
                )?;
            }
            RouterIn::InputFailed(message) => {
                let message = format!("cannot read session input: {message}");
                emit(
                    events,
                    error_event(
                        "transport",
                        message.clone(),
                        "restart the session with a readable UTF-8 stdin stream",
                        next_seq(),
                    ),
                    false,
                )?;
                return Err(FttsError::SessionTransport(message));
            }
            RouterIn::StdinClosed => {
                preparations.cancel_all();
                // EOF == shutdown: cancel anything in flight, EMIT ITS RECEIPT, then end.
                if let Some(state) = active.take() {
                    state.cancellation.cancel();
                    settle_utterance(sid, tokenizer, &state, inbox, events, ledger, next_seq)?;
                }
                break;
            }
            RouterIn::Sigint => {
                preparations.cancel_all();
                // Strike one: the `cancel`-op contract plus session end — partial audio
                // stays delivered, the cancelled utterance gets its speak_cancelled
                // receipt, and the process exits 6 (strike two never reaches the router;
                // the handler force-exits). Mirrors the `say` SIGINT contract.
                if let Some(state) = active.take() {
                    state.cancellation.cancel();
                    settle_utterance(sid, tokenizer, &state, inbox, events, ledger, next_seq)?;
                }
                sigint_exit = true;
                break;
            }
            RouterIn::VoicePrepared {
                context,
                generation,
                result,
            } => {
                let Some(completed) = preparations.complete(&context, generation, result)? else {
                    continue;
                };
                let request = completed.request;
                let resolved = completed.result.and_then(|conditioning| {
                    let reference = ReferenceGeometry::from_voice(&conditioning, tokenizer)?;
                    if let Some(reference) = reference {
                        engine
                            .admit_prompt(reference.prompt_geometry(request.language, 0)?, 0)
                            .map_err(|error| {
                                FttsError::Input(format!("ICL reference was not accepted: {error}"))
                            })?;
                    }
                    Ok((Arc::new(conditioning), reference))
                });
                match resolved {
                    Ok((conditioning, reference)) => {
                        contexts.insert(
                            request.context.clone(),
                            ContextState {
                                language: request.language,
                                voice: conditioning,
                                reference,
                                seed: request.seed,
                                utterances_started: 0,
                                tail: String::new(),
                                pending_icl_seed: None,
                            },
                        );
                        if let Some(id) = request.id.as_ref() {
                            let mut ack = SessionEvent::Ack.object(sid, next_seq());
                            ack.insert("id".to_owned(), json!(id));
                            ack.insert("op".to_owned(), json!("open"));
                            ack.insert("context".to_owned(), json!(request.context));
                            emit(events, ack, false)?;
                        }
                        let mut object = SessionEvent::ContextOpen.object(sid, next_seq());
                        object.insert("context".to_owned(), json!(request.context));
                        object.insert("voice".to_owned(), json!(request.voice));
                        if let Some(selected) = request.explicit_language {
                            object.insert("language".to_owned(), json!(selected.as_str()));
                        }
                        if report_conditioning {
                            object.insert(
                                "conditioning".to_owned(),
                                json!(if reference.is_some() {
                                    "icl"
                                } else {
                                    "xvector"
                                }),
                            );
                        }
                        object.insert("seed".to_owned(), json!(request.seed));
                        emit(events, object, false)?;
                    }
                    Err(error) => emit(
                        events,
                        error_event(
                            "voice",
                            error.to_string(),
                            "name a preset, a .spk or .ftvoice file, or a voice card image",
                            next_seq(),
                        ),
                        false,
                    )?,
                }
                // Apply dependent commands in their original order after this open
                // has either installed its voice or failed, retaining the old context.
                replay.extend(completed.deferred);
            }
            RouterIn::Done {
                context,
                utterance,
                outcome,
            } => {
                let state = active.take();
                let outcome = outcome.at_receipt(state.as_ref());
                let interrupted = matches!(
                    &outcome,
                    UtteranceOutcome::Cancelled | UtteranceOutcome::Failed(_)
                );
                report_unconsumed_text(sid, state.as_ref(), &outcome, events, next_seq)?;
                let receipt = finish_utterance(
                    sid,
                    tokenizer,
                    state.as_ref(),
                    &context,
                    utterance,
                    outcome,
                    ledger,
                    next_seq,
                );
                emit(events, receipt, false)?;
                if interrupted && let Some(context) = contexts.get_mut(&context) {
                    context.discard_pending();
                }
            }
            RouterIn::Line(line) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let value: Value = match serde_json::from_str(trimmed) {
                    Ok(value) => value,
                    Err(error) => {
                        emit(
                            events,
                            error_event(
                                "malformed",
                                format!("stdin line is not JSON: {error}"),
                                "send one JSON object per line; see `ftts robot schema --contract session`",
                                next_seq(),
                            ),
                            false,
                        )?;
                        continue;
                    }
                };
                let violations = validate_session_op(&value);
                if !violations.is_empty() {
                    emit(
                        events,
                        error_event(
                            "invalid-op",
                            format!("op rejected: {}", violations.join("; ")),
                            "fix the op shape; unknown fields and ops are refused fail-closed",
                            next_seq(),
                        ),
                        false,
                    )?;
                    continue;
                }
                let op = value["op"].as_str().unwrap_or_default().to_owned();
                let id = value.get("id").and_then(Value::as_str).map(str::to_owned);
                let context_name = value
                    .get("context")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();

                // Only commands dependent on this open wait for preparation.
                // Controls for this or another context stay immediately actionable.
                // A later reopen cannot discard text already waiting for this one.
                if preparations.contains(&context_name)
                    && (matches!(op.as_str(), "say" | "flush")
                        || (op == "open" && preparations.has_deferred(&context_name)))
                {
                    if !preparations.defer(&context_name, line) {
                        emit(
                            events,
                            error_event(
                                "backpressure",
                                format!(
                                    "voice preparation input for context {context_name} is full; this operation was not accepted"
                                ),
                                "wait for context_open or its error, then retry the unacknowledged operation",
                                next_seq(),
                            ),
                            false,
                        )?;
                    }
                    continue;
                }

                // The ack is the id-echo mechanism and `ack.id` is REQUIRED by the frozen
                // schema: an op without a client id gets no ack (its effects are its
                // acknowledgement). `maybe_ack` returns None in that case.
                let maybe_ack = |seq: &dyn Fn() -> u64| -> Option<serde_json::Map<String, Value>> {
                    let id = id.as_ref()?;
                    let mut object = SessionEvent::Ack.object(sid, seq());
                    object.insert("id".to_owned(), json!(id));
                    object.insert("op".to_owned(), json!(op));
                    if !context_name.is_empty() {
                        object.insert("context".to_owned(), json!(context_name));
                    }
                    Some(object)
                };

                let dispatch = dispatch_session_op(
                    op.as_str(),
                    active.is_some(),
                    contexts.get(&context_name).map(|state| state.tail.as_str()),
                );
                match dispatch {
                    "shutdown" => {
                        preparations.cancel_all();
                        if let Some(ack) = maybe_ack(&next_seq) {
                            emit(events, ack, false)?;
                        }
                        if let Some(state) = active.take() {
                            state.cancellation.cancel();
                            settle_utterance(
                                sid, tokenizer, &state, inbox, events, ledger, next_seq,
                            )?;
                        }
                        break;
                    }
                    "open" => {
                        if active
                            .as_ref()
                            .is_some_and(|utterance| utterance.context == context_name)
                        {
                            emit(
                                events,
                                error_event(
                                    "busy",
                                    format!("context {context_name} is speaking"),
                                    "cancel or wait for the receipt before reopening a context",
                                    next_seq(),
                                ),
                                false,
                            )?;
                            continue;
                        }
                        let context_count = contexts.len()
                            + preparations
                                .contexts()
                                .filter(|name| !contexts.contains_key(*name))
                                .count();
                        if let Err(message) = check_session_context_capacity(
                            context_count,
                            contexts.contains_key(&context_name)
                                || preparations.contains(&context_name),
                        ) {
                            emit(
                                events,
                                error_event(
                                    "input",
                                    message.to_owned(),
                                    "close an unused context before opening another",
                                    next_seq(),
                                ),
                                false,
                            )?;
                            continue;
                        }
                        let language_override = match value
                            .get("language")
                            .and_then(Value::as_str)
                            .map(str::parse::<ftts_core::SynthesisLanguage>)
                            .transpose()
                        {
                            Ok(language) => language,
                            Err(error) => {
                                emit(
                                    events,
                                    error_event(
                                        "input",
                                        error.to_string(),
                                        "use a supported target language or omit language to inherit the session default",
                                        next_seq(),
                                    ),
                                    false,
                                )?;
                                continue;
                            }
                        };
                        let context_language = language_override.unwrap_or(language);
                        let voice = value
                            .get("voice")
                            .and_then(Value::as_str)
                            .unwrap_or("matt")
                            .to_owned();
                        let seed = value
                            .get("seed")
                            .and_then(Value::as_u64)
                            .unwrap_or(default_context_seed);
                        if let Some(replaced) = preparations.submit(OpenRequest {
                            context: context_name,
                            voice,
                            seed,
                            language: context_language,
                            explicit_language: language_override,
                            id,
                        })? {
                            interrupted_open(&replaced, "replaced by a later open")?;
                        }
                    }
                    "close" => {
                        if active
                            .as_ref()
                            .is_some_and(|utterance| utterance.context == context_name)
                        {
                            emit(
                                events,
                                error_event(
                                    "busy",
                                    format!("context {context_name} is speaking"),
                                    "cancel or flush the utterance before closing the context",
                                    next_seq(),
                                ),
                                false,
                            )?;
                            continue;
                        }
                        if let Some(pending) = preparations.cancel(&context_name) {
                            interrupted_open(&pending, "closed")?;
                        }
                        contexts.remove(&context_name);
                        if let Some(ack) = maybe_ack(&next_seq) {
                            emit(events, ack, false)?;
                        }
                        let mut object = SessionEvent::ContextClosed.object(sid, next_seq());
                        object.insert("context".to_owned(), json!(context_name));
                        emit(events, object, false)?;
                    }
                    "cancel" => {
                        let cancelled_preparation = preparations.cancel(&context_name);
                        if let Some(pending) = &cancelled_preparation {
                            interrupted_open(pending, "cancelled")?;
                        }
                        let report_state =
                            value.get("report_state").and_then(Value::as_bool) == Some(true);
                        let state = contexts.get_mut(&context_name);
                        let disposition = match (active.as_ref(), state) {
                            (Some(utterance), Some(state)) if utterance.context == context_name => {
                                utterance.cancellation.cancel();
                                state.discard_pending();
                                "active"
                            }
                            (_, Some(state)) if !state.tail.is_empty() => {
                                state.discard_pending();
                                "buffered"
                            }
                            (_, Some(_)) if report_state => "idle",
                            _ if cancelled_preparation.is_some() => "idle",
                            _ => {
                                emit(
                                    events,
                                    error_event(
                                        "idle",
                                        format!("context {context_name} has no active utterance"),
                                        "cancel targets the currently speaking context",
                                        next_seq(),
                                    ),
                                    false,
                                )?;
                                continue;
                            }
                        };
                        if let Some(mut ack) = maybe_ack(&next_seq) {
                            if report_state {
                                ack.insert("cancel_state".to_owned(), json!(disposition));
                            }
                            emit(events, ack, false)?;
                        }
                    }
                    "flush" => {
                        match (&mut active, contexts.get_mut(&context_name)) {
                            (Some(utterance), Some(state)) if utterance.context == context_name => {
                                if utterance.cancellation.is_cancelled() {
                                    emit(events, error_event(
                                    "ending", "the utterance is ending; this operation was not accepted".to_owned(),
                                    "start the next say after the receipt", next_seq(),
                                ), false)?;
                                    continue;
                                }
                                let append = if state.tail.is_empty() {
                                    Ok(true)
                                } else {
                                    send_append(
                                        tokenizer,
                                        engine,
                                        normalization,
                                        utterance,
                                        &state.tail,
                                    )
                                };
                                if let Some((kind, message, remediation)) = append_refusal(append) {
                                    emit(
                                        events,
                                        error_event(kind, message, remediation, next_seq()),
                                        false,
                                    )?;
                                    continue;
                                }
                                state.discard_pending();
                                utterance.request_finish();
                                if let Some(ack) = maybe_ack(&next_seq) {
                                    emit(events, ack, false)?;
                                }
                            }
                            (Some(other), Some(state))
                                if state.reference.is_some() && !state.tail.is_empty() =>
                            {
                                emit(
                                    events,
                                    error_event(
                                        "busy",
                                        format!("context {} is speaking", other.context),
                                        "retry the flush after the active utterance's receipt",
                                        next_seq(),
                                    ),
                                    false,
                                )?;
                            }
                            _ => emit(
                                events,
                                error_event(
                                    "idle",
                                    format!(
                                        "context {context_name} has no open utterance to flush"
                                    ),
                                    "flush ends the text stream of the active utterance",
                                    next_seq(),
                                ),
                                false,
                            )?,
                        }
                    }
                    "say" => {
                        let text = value
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned();
                        let keep_open = value
                            .get("continue")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        let Some(state) = contexts.get_mut(&context_name) else {
                            emit(
                                events,
                                error_event(
                                    "no-context",
                                    format!("context {context_name} is not open"),
                                    "send open before say",
                                    next_seq(),
                                ),
                                false,
                            )?;
                            continue;
                        };
                        match &mut active {
                            Some(utterance) if utterance.context == context_name => {
                                if utterance.cancellation.is_cancelled() {
                                    emit(events, error_event(
                                        "ending", "the utterance is ending; this operation was not accepted".to_owned(),
                                        "start the next say after the receipt", next_seq(),
                                    ), false)?;
                                    continue;
                                }
                                if utterance.text_finished {
                                    emit(
                                        events,
                                        error_event(
                                            "busy",
                                            "the utterance is finishing; wait for speak_complete"
                                                .to_owned(),
                                            "start the next say after the receipt",
                                            next_seq(),
                                        ),
                                        false,
                                    )?;
                                    continue;
                                }
                                // Append path: keep the previous tail until the whole
                                // operation is accepted. A full feed must be retryable.
                                let combined = match combine_session_text(&state.tail, &text) {
                                    Ok(combined) => combined,
                                    Err(message) => {
                                        emit(
                                            events,
                                            error_event(
                                                "input",
                                                message.to_owned(),
                                                "shorten this operation or cancel and reopen the context",
                                                next_seq(),
                                            ),
                                            false,
                                        )?;
                                        continue;
                                    }
                                };
                                let (head, tail) = if keep_open {
                                    match split_pronunciation_tail(
                                        &combined,
                                        tokenizer,
                                        normalization,
                                    ) {
                                        Ok(parts) => parts,
                                        Err(error) => {
                                            emit(
                                                events,
                                                error_event(
                                                    "input",
                                                    error.to_string(),
                                                    "fix the text; the saved tail is unchanged",
                                                    next_seq(),
                                                ),
                                                false,
                                            )?;
                                            continue;
                                        }
                                    }
                                } else {
                                    (combined.as_str(), "")
                                };
                                let append = if head.is_empty() {
                                    Ok(true)
                                } else {
                                    send_append(tokenizer, engine, normalization, utterance, head)
                                };
                                if let Some((kind, message, remediation)) = append_refusal(append) {
                                    emit(
                                        events,
                                        error_event(kind, message, remediation, next_seq()),
                                        false,
                                    )?;
                                    continue;
                                }
                                state.tail = tail.to_owned();
                                if !keep_open {
                                    // Finish follows the accepted append when capacity
                                    // becomes available, without blocking cancellation.
                                    utterance.request_finish();
                                }
                                if let Some(ack) = maybe_ack(&next_seq) {
                                    emit(events, ack, false)?;
                                }
                            }
                            Some(other) => {
                                emit(
                                    events,
                                    error_event(
                                        "busy",
                                        format!("context {} is speaking", other.context),
                                        "one utterance at a time: cancel it or wait for its receipt",
                                        next_seq(),
                                    ),
                                    false,
                                )?;
                            }
                            None => {
                                // New utterance. The head starts synthesis; a withheld
                                // tail (continue:true) waits for the next chunk.
                                let combined = match combine_session_text(&state.tail, &text) {
                                    Ok(combined) => combined,
                                    Err(message) => {
                                        emit(
                                            events,
                                            error_event(
                                                "input",
                                                message.to_owned(),
                                                "shorten this operation or cancel and reopen the context",
                                                next_seq(),
                                            ),
                                            false,
                                        )?;
                                        continue;
                                    }
                                };
                                let seed = value.get("seed").and_then(Value::as_u64);
                                let (head, tail) = if keep_open {
                                    match split_pronunciation_tail(
                                        &combined,
                                        tokenizer,
                                        normalization,
                                    ) {
                                        Ok(parts) => parts,
                                        Err(error) => {
                                            emit(
                                                events,
                                                error_event(
                                                    "input",
                                                    error.to_string(),
                                                    "fix the text; the saved tail is unchanged",
                                                    next_seq(),
                                                ),
                                                false,
                                            )?;
                                            continue;
                                        }
                                    }
                                } else {
                                    (combined.as_str(), "")
                                };
                                let start = match admit_talk_start(
                                    engine,
                                    tokenizer,
                                    normalization,
                                    state.language,
                                    state.reference,
                                    head,
                                    keep_open,
                                ) {
                                    Ok(Some(start)) => start,
                                    Ok(None) => {
                                        if state.reference.is_some()
                                            && keep_open
                                            && !combined.is_empty()
                                        {
                                            state.pending_icl_seed =
                                                state.pending_icl_seed.or(seed);
                                        }
                                        state.tail = combined;
                                        if let Some(ack) = maybe_ack(&next_seq) {
                                            emit(events, ack, false)?;
                                        }
                                        continue;
                                    }
                                    Err(error) => {
                                        emit(
                                            events,
                                            error_event(
                                                "input",
                                                error.to_string(),
                                                "fix the text; the context and its saved tail are unchanged",
                                                next_seq(),
                                            ),
                                            false,
                                        )?;
                                        continue;
                                    }
                                };
                                let live_text = state.reference.is_none() || keep_open;
                                let text_ledger = Arc::new(Mutex::new(start.ledger));
                                state.tail = tail.to_owned();
                                let utterance_index = state.utterances_started;
                                state.utterances_started += 1;
                                let pending_seed = state.pending_icl_seed.take();
                                let effective_seed = if keep_open {
                                    pending_seed.or(seed)
                                } else {
                                    seed.or(pending_seed)
                                }
                                .unwrap_or_else(|| utterance_seed(state.seed, utterance_index));
                                let (feed_tx, feed_rx) = text_control_queue(
                                    SESSION_TEXT_FEED_CAPACITY,
                                )
                                .map_err(|error| {
                                    FttsError::Generic(format!(
                                        "cannot create the text feed: {error}"
                                    ))
                                })?;
                                let cancellation = CancellationToken::new();
                                let mut utterance = ActiveUtterance {
                                    context: context_name.clone(),
                                    utterance: utterance_index,
                                    feed: feed_tx,
                                    cancellation: cancellation.clone(),
                                    text_ledger: Arc::clone(&text_ledger),
                                    geometry: start.geometry,
                                    max_requested_tokens: start.max_requested_tokens,
                                    reference: state.reference,
                                    text_finished: !live_text,
                                    finish_pending: false,
                                };
                                if !keep_open {
                                    utterance.request_finish();
                                }
                                ledger.utterance_frames.store(0, Ordering::Relaxed);
                                ledger.utterance_audio_ms.store(0, Ordering::Relaxed);
                                ledger.utterance_text_frames.store(0, Ordering::Relaxed);
                                ledger.utterance_ttfa_ms.store(u64::MAX, Ordering::Relaxed);
                                jobs.send(SpeakJob {
                                    context: context_name.clone(),
                                    utterance: utterance_index,
                                    request: SynthesisRequest::new(head)
                                        .with_language(state.language)
                                        .with_normalization_options(normalization.clone()),
                                    effective_seed,
                                    live_text,
                                    voice: Arc::clone(&state.voice),
                                    feed_rx,
                                    cancellation,
                                    text_ledger,
                                })
                                .map_err(|_| {
                                    FttsError::SessionTransport(
                                        "the synthesis thread stopped".to_owned(),
                                    )
                                })?;
                                active = Some(utterance);
                                if let Some(ack) = maybe_ack(&next_seq) {
                                    emit(events, ack, false)?;
                                }
                            }
                        }
                    }
                    other => {
                        emit(
                            events,
                            error_event(
                                "invalid-op",
                                format!("unknown op {other}"),
                                "see `ftts robot schema --contract session`",
                                next_seq(),
                            ),
                            false,
                        )?;
                    }
                }
            }
        }
    }

    let end = SessionEvent::SessionEnd.object(sid, next_seq());
    emit(events, end, false)?;
    if sigint_exit {
        return Err(FttsError::Cancelled(
            "SIGINT ended the talk session; delivered audio is already on the wire".to_owned(),
        ));
    }
    Ok(())
}

/// Tokenize one chunk exactly as synthesis does, returning `(raw ids, wrapped ids)` —
/// wrapped for the engine, raw for the truncation receipt (the wrapper is scaffolding).
fn chunk_target_ids(
    tokenizer: &QwenTokenizer,
    text: &str,
    normalization: &ftts_core::NormalizationOptions,
) -> Result<(Vec<u32>, Vec<u32>), FttsError> {
    // Rule expansion must be refused before unbounded tokenizer preparation can
    // allocate its result. This same source/options pair is used by synthesis.
    ftts_model_qwen::tokenizer::normalize_text_bounded(
        text,
        normalization,
        crate::session_protocol::MAX_SESSION_TEXT_BYTES,
    )
    .map_err(|error| FttsError::Input(format!("text preparation failed: {error}")))?;
    let prepared = tokenizer
        .prepare(text, normalization)
        .map_err(|error| FttsError::Input(format!("text preparation failed: {error}")))?;
    let wrapped =
        ftts_model_qwen::checkpoint::TalkerCheckpoint::wrap_target_ids(&prepared.token_ids);
    Ok((prepared.token_ids, wrapped))
}

struct AdmittedStart {
    ledger: SessionTextLedger,
    geometry: ftts_core::PromptGeometry,
    max_requested_tokens: u64,
}

fn admit_talk_start(
    engine: &TtsEngine,
    tokenizer: &QwenTokenizer,
    normalization: &ftts_core::NormalizationOptions,
    language: ftts_core::SynthesisLanguage,
    reference: Option<ReferenceGeometry>,
    head: &str,
    keep_open: bool,
) -> Result<Option<AdmittedStart>, FttsError> {
    if head.trim().is_empty() {
        return Ok(None);
    }
    let (ids, wrapped) = chunk_target_ids(tokenizer, head, normalization)?;
    let geometry = match reference {
        Some(reference) => reference.prompt_geometry(language, ids.len())?,
        None => talk_prompt_geometry(language, !ids.is_empty()),
    };
    engine
        .admit_prompt(geometry, wrapped.len() as u64)
        .map_err(|error| FttsError::Input(format!("text was not accepted: {error}")))?;

    let max_requested_tokens = if let Some(reference) = reference {
        use ftts_model_qwen::prompt::{icl_continuation_min_target_tokens, icl_max_target_tokens};
        let minimum =
            icl_continuation_min_target_tokens(reference.text_tokens, reference.codec_frames)
                .map_err(|error| FttsError::Input(error.to_string()))?;
        if keep_open && ids.len() < minimum {
            // The first codec frames align with target rows whose text is still unknown.
            // Keep the exact input until another append supplies them, or the client flushes.
            return Ok(None);
        }
        let maximum = icl_max_target_tokens(
            ftts_model_qwen::checkpoint::clone_header_positions(language),
            reference.text_tokens,
        )
        .map_err(|error| FttsError::Input(error.to_string()))?;
        (maximum + (wrapped.len() - ids.len())) as u64
    } else {
        u64::MAX
    };
    let ledger = SessionTextLedger::new(ids, wrapped.len())
        .map_err(|message| FttsError::Input(message.to_owned()))?;
    Ok(Some(AdmittedStart {
        ledger,
        geometry,
        max_requested_tokens,
    }))
}

/// Try one already-hygienic chunk without parking the control router.
/// False means the feed is full and neither text nor bookkeeping changed.
fn send_append(
    tokenizer: &QwenTokenizer,
    engine: &TtsEngine,
    normalization: &ftts_core::NormalizationOptions,
    utterance: &mut ActiveUtterance,
    chunk: &str,
) -> Result<bool, FttsError> {
    let (raw, wrapped) = chunk_target_ids(tokenizer, chunk, normalization)?;
    utterance.try_append(engine, raw, wrapped)
}

/// Streaming x-vector prefill consumes three role rows, the language-dependent codec
/// header (excluding BOS), and the first target row. Later text feeds generated
/// positions rather than adding prefill KV.
fn talk_prompt_geometry(
    language: ftts_core::SynthesisLanguage,
    has_target: bool,
) -> ftts_core::PromptGeometry {
    ftts_core::PromptGeometry {
        prefill_positions: ftts_model_qwen::checkpoint::clone_header_positions(language) as u64
            + u64::from(has_target),
        kv_dtype: Some(ftts_core::admission::KvDtype::F32),
        continuation_prefills_text: false,
    }
}

/// Build the terminal receipt for an utterance and clear the active slot.
#[allow(clippy::too_many_arguments)]
fn finish_utterance(
    sid: &str,
    tokenizer: &QwenTokenizer,
    state: Option<&ActiveUtterance>,
    context: &str,
    utterance: u64,
    outcome: UtteranceOutcome,
    ledger: &DeliveryLedger,
    next_seq: &dyn Fn() -> u64,
) -> serde_json::Map<String, Value> {
    match outcome {
        UtteranceOutcome::Complete {
            frames,
            ttfa_ms,
            elapsed_ms,
        } => {
            let audio_ms = frames * 80;
            let mut object = SessionEvent::SpeakComplete.object(sid, next_seq());
            object.insert("context".to_owned(), json!(context));
            object.insert("utterance".to_owned(), json!(utterance));
            object.insert("frames".to_owned(), json!(frames));
            object.insert("audio_ms".to_owned(), json!(audio_ms));
            // One TTFA basis per session: the delivery clock the first `audio` event
            // used. The synthesize-internal audible mark is the fallback for the
            // degenerate no-delivery case only.
            let delivered_ttfa = ledger.utterance_ttfa_ms.load(Ordering::Relaxed);
            let ttfa_ms = if delivered_ttfa == u64::MAX {
                ttfa_ms
            } else {
                Some(delivered_ttfa)
            };
            if let Some(ttfa_ms) = ttfa_ms {
                object.insert("ttfa_ms".to_owned(), json!(ttfa_ms));
            }
            let rtf = if elapsed_ms > 0 {
                (audio_ms as f64) / (elapsed_ms as f64)
            } else {
                0.0
            };
            object.insert("rtf".to_owned(), json!((rtf * 100.0).round() / 100.0));
            object
        }
        UtteranceOutcome::Cancelled => {
            let frames_delivered = ledger.utterance_frames.load(Ordering::Relaxed);
            let audio_ms = ledger.utterance_audio_ms.load(Ordering::Relaxed);
            let mut object = SessionEvent::SpeakCancelled.object(sid, next_seq());
            object.insert("context".to_owned(), json!(context));
            object.insert("utterance".to_owned(), json!(utterance));
            object.insert("frames_delivered".to_owned(), json!(frames_delivered));
            object.insert("audio_ms".to_owned(), json!(audio_ms));
            // Include partial model frames and the telephony filter's source
            // support, even where output duration ends on an 80 ms boundary.
            let text_frames = ledger.utterance_text_frames.load(Ordering::Relaxed);
            let prefix = state
                .map(|active| spoken_prefix(tokenizer, active, text_frames))
                .unwrap_or_else(|| Ok((0, String::new())));
            let (spoken_tokens, spoken_text) = match prefix {
                Ok(prefix) => prefix,
                Err(error) => {
                    let mut failure = SessionEvent::SessionError.object(sid, next_seq());
                    failure.insert("kind".to_owned(), json!("synthesis"));
                    failure.insert(
                        "message".to_owned(),
                        json!(format!("context {context} utterance {utterance}: {error}")),
                    );
                    failure.insert(
                        "remediation".to_owned(),
                        json!("text accounting failed; do not infer a spoken prefix from this utterance"),
                    );
                    return failure;
                }
            };
            object.insert("text_spoken_tokens".to_owned(), json!(spoken_tokens));
            object.insert("spoken_text".to_owned(), json!(spoken_text));
            object
        }
        UtteranceOutcome::Failed(message) => {
            let mut object = SessionEvent::SessionError.object(sid, next_seq());
            object.insert("kind".to_owned(), json!("synthesis"));
            // session_error carries no utterance field (frozen shape), so the
            // correlation the orchestrator needs rides in the message text.
            object.insert(
                "message".to_owned(),
                json!(format!(
                    "context {context} utterance {utterance}: {message}"
                )),
            );
            object.insert(
                "remediation".to_owned(),
                json!("the session survives; open a fresh utterance or context"),
            );
            object
        }
    }
}

/// The token-accurate spoken prefix: text is consumed one target token per frame, so
/// frames DELIVERED bound the tokens the listener heard. Decoded defensively — a
/// partial multi-byte sequence at the cut is dropped rather than emitted as mojibake.
fn spoken_prefix(
    tokenizer: &QwenTokenizer,
    active: &ActiveUtterance,
    frames_delivered: u64,
) -> Result<(u64, String), FttsError> {
    let (tokens, prefix_ids) = {
        let receipt = active.text_ledger.lock().map_err(|_| {
            FttsError::SessionTransport("text receipt accounting lock was poisoned".to_owned())
        })?;
        let ids = receipt
            .admitted_ids()
            .map_err(|message| FttsError::SessionTransport(message.to_owned()))?;
        // Raw ids exclude prompt scaffolding. Queued or rejected appends cannot
        // inflate this consumed-text upper bound, even if older audio is delivered.
        let consumed = active.reference.map_or(frames_delivered, |reference| {
            reference.consumed_at(frames_delivered)
        });
        let tokens = consumed.min(u64::try_from(ids.len()).unwrap_or(u64::MAX));
        let take = usize::try_from(tokens).unwrap_or(usize::MAX);
        (tokens, ids.iter().copied().take(take).collect::<Vec<u32>>())
    };
    let text = tokenizer
        .decode(&prefix_ids)
        .map_err(|error| {
            FttsError::SessionTransport(format!(
                "cannot decode accepted text for the cancellation receipt: {error}"
            ))
        })?
        .trim_end_matches(char::REPLACEMENT_CHARACTER)
        .to_owned();
    Ok((tokens, text))
}

/// Wait out a cancelled utterance during shutdown and emit its terminal receipt — the
/// orchestrator's transcript truncation depends on it even when the session is ending.
fn settle_utterance(
    sid: &str,
    tokenizer: &QwenTokenizer,
    state: &ActiveUtterance,
    inbox: &Receiver<RouterIn>,
    events: &EventSender,
    ledger: &DeliveryLedger,
    next_seq: &dyn Fn() -> u64,
) -> Result<(), FttsError> {
    while let Some(message) = events.transport.receive(inbox).map_err(transport_error)? {
        if let RouterIn::Done {
            context,
            utterance,
            outcome,
        } = message
            && context == state.context
            && utterance == state.utterance
        {
            let outcome = outcome.at_receipt(Some(state));
            report_unconsumed_text(sid, Some(state), &outcome, events, next_seq)?;
            let receipt = finish_utterance(
                sid,
                tokenizer,
                Some(state),
                &context,
                utterance,
                outcome,
                ledger,
                next_seq,
            );
            return emit(events, receipt, false);
        }
    }
    Err(transport_error(events.transport.fail(
        "the utterance completion channel closed before delivery was settled",
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_load_preserves_interruptions_before_source_access() {
        let bundle = synth::ModelBundle {
            root: PathBuf::from("/nonexistent/ftts-talk-cancelled-load"),
            main: PathBuf::from("/nonexistent/ftts-talk-cancelled-load/model.safetensors"),
            canonical_main: None,
            codec: PathBuf::from("/nonexistent/ftts-talk-cancelled-load/codec.safetensors"),
        };
        for resident in [false, true] {
            for (interruption, exit_code) in [
                (ftts_core::EngineError::Cancelled, FttsExitCode::Cancelled),
                (
                    ftts_core::EngineError::BudgetExceeded(ftts_core::EngineStage::Synthesis),
                    FttsExitCode::BudgetTimeout,
                ),
            ] {
                let Err(error) =
                    TalkBackend::load(&bundle, resident, &|| Err(interruption.clone()))
                else {
                    panic!("an interrupted talk startup must not publish a backend");
                };
                assert_eq!(error.exit_code(), exit_code, "resident={resident}");
            }
        }
    }

    fn test_config() -> ftts_core::EngineConfig {
        let mut config = ftts_core::EngineConfig::default();
        config.admission.max_new_tokens = 16;
        config.admission.heuristic_eos_backstop = false;
        config.admission.budget_bytes = u64::MAX;
        config
    }

    fn test_engine() -> TtsEngine {
        TtsEngine::new(test_config()).unwrap()
    }

    fn active_with_feed() -> (ActiveUtterance, ftts_core::BoundedReceiver<TextControl>) {
        let (feed, receiver) = text_control_queue(1).expect("bounded text feed");
        (
            ActiveUtterance {
                context: "test".to_owned(),
                utterance: 0,
                feed,
                cancellation: CancellationToken::new(),
                text_ledger: Arc::new(Mutex::new(SessionTextLedger::new(vec![10], 9).unwrap())),
                geometry: talk_prompt_geometry(ftts_core::SynthesisLanguage::Auto, true),
                reference: None,
                max_requested_tokens: u64::MAX,
                text_finished: false,
                finish_pending: false,
            },
            receiver,
        )
    }

    fn receipt_ids(active: &ActiveUtterance) -> Vec<u32> {
        active
            .text_ledger
            .lock()
            .unwrap()
            .admitted_ids()
            .unwrap()
            .to_vec()
    }

    fn pronunciation_options(rules: &[(&str, &str)]) -> ftts_core::NormalizationOptions {
        ftts_core::NormalizationOptions {
            mode: ftts_core::NormalizationMode::LocaleAware,
            pronunciation_lexicon: rules
                .iter()
                .map(|(surface, spoken)| ftts_core::PronunciationEntry {
                    language: "und".to_owned(),
                    surface: (*surface).to_owned(),
                    spoken: (*spoken).to_owned(),
                })
                .collect(),
            ..ftts_core::NormalizationOptions::default()
        }
    }

    /// Exercise the actual regex/BPE tokenizer with every byte symbol and several
    /// cross-character merges. In particular, splitting `tony` or a space from its
    /// following word must change these IDs and fail the equality gate below.
    fn pronunciation_tokenizer() -> QwenTokenizer {
        continuation_tokenizer(
            ftts_model_qwen::tokenizer::TokenizerRegex::Official,
            r#"{"added_tokens_decoder":{}}"#,
        )
    }

    fn continuation_tokenizer(
        regex: ftts_model_qwen::tokenizer::TokenizerRegex,
        config: &str,
    ) -> QwenTokenizer {
        let mut vocab: serde_json::Map<String, Value> = (0..512)
            .filter_map(|value| char::from_u32(value).map(|character| (character, value)))
            .map(|(character, value)| (character.to_string(), json!(value)))
            .collect();
        let pairs = [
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
            ("ãĢ", "Ĥ"), // 。
            ("æ", "Ĺ"),
            ("æĹ", "¥"),    // 日
            ("ãĢĤ", "æĹ¥"), // 。日 must stay in one regex piece
            ("ĠĠ", "Ġ"),
            ("!", "!"),
            ("!!", "Ċ"),
            ("ãĢĤ", "ä"),
        ];
        let mut merges = String::from("#version: 0.2\n");
        for (index, (left, right)) in pairs.iter().enumerate() {
            vocab.insert(format!("{left}{right}"), json!(512 + index));
            merges.push_str(&format!("{left} {right}\n"));
        }
        QwenTokenizer::from_files(
            ftts_model_qwen::tokenizer::TokenizerFiles {
                vocab_json: &Value::Object(vocab).to_string(),
                merges_txt: &merges,
                tokenizer_config_json: config,
            },
            regex,
        )
        .expect("real tokenizer with merge-sensitive byte fixtures")
    }

    fn chunked_pronunciation(
        tokenizer: &QwenTokenizer,
        options: &ftts_core::NormalizationOptions,
        chunks: &[&str],
    ) -> (String, Vec<u32>) {
        let mut tail = String::new();
        let mut spoken = String::new();
        let mut ids = Vec::new();
        for (index, chunk) in chunks.iter().enumerate() {
            let combined = combine_session_text(&tail, chunk).unwrap();
            let (head, next_tail) = if index + 1 == chunks.len() {
                (combined.as_str(), "")
            } else {
                split_pronunciation_tail(&combined, tokenizer, options).unwrap()
            };
            if !head.is_empty() {
                spoken.push_str(
                    &ftts_model_qwen::tokenizer::normalize_text(head, options)
                        .unwrap()
                        .text,
                );
                ids.extend(chunk_target_ids(tokenizer, head, options).unwrap().0);
            }
            tail = next_tail.to_owned();
        }
        assert!(
            tail.is_empty(),
            "the final operation flushes all retained text"
        );
        (spoken, ids)
    }

    #[test]
    fn punctuation_and_separator_continuations_match_both_whole_text_tokenizers() {
        use ftts_model_qwen::tokenizer::TokenizerRegex;
        let options = ftts_core::NormalizationOptions::default();
        for mode in [TokenizerRegex::Official, TokenizerRegex::Native] {
            let tokenizer = continuation_tokenizer(mode, r#"{"added_tokens_decoder":{}}"#);
            for text in [
                "Hello   world!!\nNext\r\nline",
                "go。中。你好，世界！真的？",
                "日本語です。次の文章、そして最後です。",
                "한글。다음 문장",
                "Cafe\u{301}  au\t \nlait.  🇫🇷",
                "What's new?\r\nGPU  42",
            ] {
                let expected = chunk_target_ids(&tokenizer, text, &options).unwrap().0;
                let chunks: Vec<_> = text
                    .char_indices()
                    .map(|(at, character)| &text[at..at + character.len_utf8()])
                    .collect();
                let (spoken, ids) = chunked_pronunciation(&tokenizer, &options, &chunks);
                assert_eq!(
                    spoken,
                    ftts_model_qwen::tokenizer::normalize_text(text, &options)
                        .unwrap()
                        .text
                );
                assert_eq!(ids, expected, "{mode}: one scalar per call, {text:?}");
                for (split, _) in text.char_indices() {
                    let (_, ids) = chunked_pronunciation(
                        &tokenizer,
                        &options,
                        &[&text[..split], &text[split..]],
                    );
                    assert_eq!(ids, expected, "{mode}: {text:?} at byte {split}");
                }
            }
        }
    }

    #[test]
    fn cjk_sentence_boundary_starts_a_talk_job_without_flush() {
        let (events, jobs, _) = run_router_script(vec![
            json!({"op":"open", "context":"c"}),
            json!({"op":"say", "context":"c", "text":"中", "continue":true}),
            json!({"op":"say", "context":"c", "text":"。", "continue":true}),
            json!({"op":"cancel", "context":"c"}),
            json!({"op":"shutdown"}),
        ]);
        assert_eq!(jobs, [("中".to_owned(), 0, 11)]);
        assert!(!events.iter().any(|event| event["event"] == "session_error"));
    }

    #[test]
    fn pronunciation_continuations_match_whole_text_at_every_unicode_split() {
        let tokenizer = pronunciation_tokenizer();
        let fixtures: &[(&str, &[(&str, &str)])] = &[
            ("go New York now", &[("New", "old"), ("New York", "NY")]),
            ("to New York now", &[(" New York", "ny")]),
            ("GPU and you now", &[("GPU", "gee pee you"), ("you", "U")]),
            ("go Cafe\u{301} au lait now", &[("Café au lait", "coffee")]),
            ("abcXnow  a b end", &[("X", "trail "), ("a b", "abc")]),
            ("go Z later", &[("Z", "e\u{301}")]),
            ("你好 世界 today", &[("你好 世界", "Hello")]),
            ("go GPU\tlater\nnext  word", &[("GPU", "gee pee you")]),
        ];
        for &(text, rules) in fixtures {
            let options = pronunciation_options(rules);
            let expected_text = ftts_model_qwen::tokenizer::normalize_text(text, &options)
                .unwrap()
                .text;
            let expected_ids = chunk_target_ids(&tokenizer, text, &options).unwrap().0;
            for split in text
                .char_indices()
                .map(|(index, _)| index)
                .chain([text.len()])
            {
                let (spoken, ids) =
                    chunked_pronunciation(&tokenizer, &options, &[&text[..split], &text[split..]]);
                assert_eq!(spoken, expected_text, "text={text:?}, split={split}");
                assert_eq!(ids, expected_ids, "text={text:?}, split={split}");
            }
            let chunks: Vec<_> = text
                .char_indices()
                .map(|(index, character)| &text[index..index + character.len_utf8()])
                .collect();
            let (spoken, ids) = chunked_pronunciation(&tokenizer, &options, &chunks);
            assert_eq!(spoken, expected_text, "one-scalar chunks: {text:?}");
            assert_eq!(ids, expected_ids, "one-scalar chunks: {text:?}");
        }
    }

    #[test]
    fn locale_continuations_match_whole_text_at_every_unicode_split() {
        use ftts_model_qwen::tokenizer::TokenizerRegex;
        let fixtures: &[(&str, &[(&str, &str)])] = &[
            ("Pay $12.50 or £1,234.05 and €0.25 now", &[]),
            ("Count 0 21 101 1,000 and 1,234,567 then stop", &[]),
            ("Read -0.25 +8 0.125 and 5% today", &[]),
            ("Read ($12.50), [£1.01] and \"25%\" now", &[]),
            ("Keep 1/2 2026-12-03 v1.2.3 0012 1e3 1-2 as written", &[]),
            ("go。12。next 13，word 14! then Cafe\u{301}  15", &[]),
            ("Pay $12.50\tthen\n£3.25\r\nand €2.00 now", &[]),
            (
                "Pay $12.50 then 5% today",
                &[("$12.50", "the agreed price"), ("5% today", "five today")],
            ),
            (
                "Pay $12.50 and £12 then 112 now",
                &[("12", "a dozen"), ("a dozen", "changed")],
            ),
            (
                "go New York then budget and GPU now",
                &[
                    ("New", "old"),
                    ("New York", "NY"),
                    ("budget", "$12.50"),
                    ("GPU", "e\u{301}"),
                ],
            ),
            (
                "Pay $12.50 now 2 later",
                &[(" $12.50", "amount "), ("2 later", "tomorrow")],
            ),
        ];
        for mode in [TokenizerRegex::Official, TokenizerRegex::Native] {
            let tokenizer = continuation_tokenizer(mode, r#"{"added_tokens_decoder":{}}"#);
            for locale in ["en-US", "en-GB"] {
                for &(text, rules) in fixtures {
                    let mut options = pronunciation_options(rules);
                    options.locale = Some(locale.to_owned());
                    let expected_text = ftts_model_qwen::tokenizer::normalize_text(text, &options)
                        .unwrap()
                        .text;
                    let expected_ids = chunk_target_ids(&tokenizer, text, &options).unwrap().0;
                    for split in text
                        .char_indices()
                        .map(|(index, _)| index)
                        .chain([text.len()])
                    {
                        let (spoken, ids) = chunked_pronunciation(
                            &tokenizer,
                            &options,
                            &[&text[..split], &text[split..]],
                        );
                        assert_eq!(
                            spoken, expected_text,
                            "{mode}, {locale}, text={text:?}, split={split}"
                        );
                        assert_eq!(
                            ids, expected_ids,
                            "{mode}, {locale}, text={text:?}, split={split}"
                        );
                    }
                    let chunks: Vec<_> = text
                        .char_indices()
                        .map(|(index, character)| &text[index..index + character.len_utf8()])
                        .collect();
                    let (spoken, ids) = chunked_pronunciation(&tokenizer, &options, &chunks);
                    assert_eq!(
                        spoken, expected_text,
                        "{mode}, {locale}: one-scalar chunks: {text:?}"
                    );
                    assert_eq!(
                        ids, expected_ids,
                        "{mode}, {locale}: one-scalar chunks: {text:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn locale_streaming_waits_for_the_complete_source_token() {
        let tokenizer = pronunciation_tokenizer();
        let mut options = pronunciation_options(&[]);
        options.locale = Some("en-US".to_owned());
        for text in [
            "Pay $",
            "Pay $12",
            "Pay $12.",
            "Pay $12.50",
            "Pay $12.50。",
            "Pay 1,",
            "Pay -0.",
            "Pay 25%",
        ] {
            assert_eq!(
                split_pronunciation_tail(text, &tokenizer, &options).unwrap(),
                ("Pay", &text[3..]),
                "a partial token must not be spoken: {text:?}"
            );
        }
        assert_eq!(
            split_pronunciation_tail("Pay $12.50 ", &tokenizer, &options).unwrap(),
            ("Pay $12.50", " ")
        );
        let (spoken, ids) = chunked_pronunciation(
            &tokenizer,
            &options,
            &["Pay $", "12", ".", "50", " ", "now"],
        );
        assert_ne!(spoken, "Pay $12.50 now", "the completed amount is expanded");
        assert_eq!(
            ids,
            chunk_target_ids(&tokenizer, "Pay $12.50 now", &options)
                .unwrap()
                .0
        );

        let mut options = pronunciation_options(&[("budget", "$12.50"), ("GPU", "e\u{301}")]);
        options.locale = Some("en-US".to_owned());
        assert_eq!(
            chunked_pronunciation(&tokenizer, &options, &["budget ", "GPU", " now"]).0,
            "$12.50 e\u{301} now",
            "literal replacement bytes are not normalized or expanded again"
        );
    }

    #[test]
    fn cjk_clauses_start_before_flush_and_match_whole_tokenization() {
        use ftts_model_qwen::tokenizer::TokenizerRegex;
        for mode in [TokenizerRegex::Official, TokenizerRegex::Native] {
            let tokenizer = continuation_tokenizer(mode, r#"{"added_tokens_decoder":{}}"#);
            let plain = ftts_core::NormalizationOptions::default();
            assert_eq!(split_tail("你好。", &tokenizer), ("你好", "。"));
            assert_eq!(split_tail("中。日本、", &tokenizer), ("中。日本", "、"));
            assert_eq!(split_tail("まだ", &tokenizer), ("", "まだ"));
            // The fixture has a cross-character 。日 merge. Releasing 。 early
            // changes a real BPE ID even though the decoded text is identical.
            assert_ne!(
                tokenizer.encode("。日").unwrap(),
                [
                    tokenizer.encode("。").unwrap(),
                    tokenizer.encode("日").unwrap()
                ]
                .concat(),
            );
            for options in [&plain, &pronunciation_options(&[("中国。日本", "両国")])] {
                for text in [
                    "你好。日本、東京です！",
                    "中国。日本，明天？好的。",
                    "한글。日本語！？続き",
                    "先頭。。日本：説明；完了",
                    "東京  日本。日本",
                ] {
                    let chunks: Vec<_> = text
                        .char_indices()
                        .map(|(index, c)| &text[index..index + c.len_utf8()])
                        .collect();
                    let (spoken, ids) = chunked_pronunciation(&tokenizer, options, &chunks);
                    let (whole, _) = tokenizer.encode_with_normalization(text, options).unwrap();
                    assert_eq!(ids, whole, "{mode}: {text}, {spoken}");
                    for (split, _) in text.char_indices() {
                        let (_, ids) = chunked_pronunciation(
                            &tokenizer,
                            options,
                            &[&text[..split], &text[split..]],
                        );
                        assert_eq!(ids, whole, "{mode}: {text} at {split}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_tokenizer_added_token_can_span_a_clause_separator() {
        let tokenizer = continuation_tokenizer(
            ftts_model_qwen::tokenizer::TokenizerRegex::Official,
            r#"{"added_tokens_decoder":{"700":{"content":"中。日","special":true}}}"#,
        );
        assert_eq!(split_tail("中。", &tokenizer), ("", "中。"));
        assert_eq!(tokenizer.encode("中。日").unwrap(), [700]);
    }

    #[test]
    fn pronunciation_holds_ambiguous_phrases_but_releases_a_stable_prefix() {
        let options = pronunciation_options(&[("New", "old"), ("New York", "NY")]);
        assert_eq!(
            split_pronunciation_tail("go New ", &pronunciation_tokenizer(), &options).unwrap(),
            ("go", " New ")
        );
        assert_eq!(
            split_pronunciation_tail(" New York now ", &pronunciation_tokenizer(), &options)
                .unwrap(),
            (" New York now", " ")
        );
        let options = pronunciation_options(&[(" New York", "NY")]);
        assert_eq!(
            split_pronunciation_tail("to New ", &pronunciation_tokenizer(), &options).unwrap(),
            ("", "to New "),
            "a source space consumed by a pronunciation cannot be a BPE seam"
        );
    }

    #[test]
    fn pronunciation_split_preserves_raw_unicode_and_noncascading_trace() {
        let options = pronunciation_options(&[("Café au lait", "GPU"), ("GPU", "gee")]);
        let raw = "Cafe\u{301} au lait now ";
        let (head, tail) =
            split_pronunciation_tail(raw, &pronunciation_tokenizer(), &options).unwrap();
        assert_eq!(head, "Cafe\u{301} au lait now");
        assert_eq!(tail, " ");
        let normalized = ftts_model_qwen::tokenizer::normalize_text(head, &options).unwrap();
        assert_eq!(normalized.text, "GPU now");
        assert!(
            normalized
                .trace
                .changes
                .iter()
                .any(|change| { change.rule == "unicode_nfc" && change.before == head })
        );
    }

    #[test]
    fn pronunciation_expansion_is_bounded_before_token_allocation() {
        let tokenizer = pronunciation_tokenizer();
        let spoken = "b".repeat(1024);
        let options = pronunciation_options(&[("a", &spoken)]);
        let input = "a".repeat(crate::session_protocol::MAX_SESSION_TEXT_BYTES / spoken.len() + 1);
        assert!(matches!(
            chunk_target_ids(&tokenizer, &input, &options),
            Err(FttsError::Input(message)) if message.contains("65536-byte limit")
        ));
        assert_eq!(
            split_pronunciation_tail(
                "a b",
                &tokenizer,
                &ftts_core::NormalizationOptions::default()
            )
            .unwrap(),
            split_tail("a b", &tokenizer),
            "sessions without rules retain their existing chunk schedule"
        );
    }

    #[test]
    fn flush_releases_an_idle_partial_word_and_preserves_the_client_operation() {
        // A boundary-free first chunk has not started inference yet.
        let (head, saved_tail) = split_tail("Hello", &pronunciation_tokenizer());
        assert!(head.is_empty());
        assert_eq!(saved_tail, "Hello");
        let flush = json!({"op": "flush", "context": "c", "id": "flush-1"});
        assert!(validate_session_op(&flush).is_empty());
        let original_op = flush["op"].as_str().unwrap();
        assert_eq!(
            dispatch_session_op(original_op, false, Some(saved_tail)),
            "say"
        );

        // The existing startup path receives the entire saved word, no additional
        // text, and a closed stream. No synthetic model result is needed for this gate.
        let new_text = flush
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let keep_open = flush
            .get("continue")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        assert_eq!(combine_session_text(saved_tail, new_text).unwrap(), "Hello");
        assert!(!keep_open);
        assert_eq!(original_op, "flush", "the acknowledgement must echo flush");
        assert_eq!(
            saved_tail, "Hello",
            "dispatch cannot consume a refused tail"
        );
    }

    #[test]
    fn active_empty_and_unknown_context_flushes_keep_their_existing_routes() {
        assert_eq!(dispatch_session_op("flush", true, Some("Hello")), "flush");
        assert_eq!(dispatch_session_op("flush", false, Some("")), "flush");
        assert_eq!(dispatch_session_op("flush", false, None), "flush");
        assert_eq!(dispatch_session_op("say", false, Some("Hello")), "say");
    }

    #[test]
    fn unconsumed_queued_text_is_reported_only_for_a_completed_utterance() {
        let engine = test_engine();
        let transport = Transport::new(Duration::from_secs(1));
        let (events, event_rx) = test_events(&transport, 2);
        let (mut active, receiver) = active_with_feed();
        assert!(
            active
                .try_append(&engine, vec![12, 13], vec![312, 313])
                .unwrap()
        );
        let complete = UtteranceOutcome::Complete {
            frames: 1,
            ttfa_ms: None,
            elapsed_ms: 80,
        };
        report_unconsumed_text("test", Some(&active), &complete, &events, &|| 0).unwrap();
        let error = event_rx.try_recv().unwrap();
        assert_eq!(error["event"], json!("session_error"));
        assert_eq!(error["kind"], json!("input"));
        assert!(
            error["message"]
                .as_str()
                .unwrap()
                .contains("2 queued target tokens")
        );
        assert!(crate::session_protocol::validate_session_event(&Value::Object(error)).is_empty());
        assert_eq!(
            receipt_ids(&active),
            [10],
            "pending ids stay out of receipts"
        );

        report_unconsumed_text(
            "test",
            Some(&active),
            &UtteranceOutcome::Cancelled,
            &events,
            &|| 0,
        )
        .unwrap();
        assert!(event_rx.try_recv().is_err());
        assert!(matches!(
            receiver.try_next().unwrap(),
            Some(TextControl::Append(_))
        ));
        record_text_outcome(
            &active.text_ledger,
            &SynthesisEvent::TextAppendAccepted { added_tokens: 2 },
            &active.cancellation,
        )
        .unwrap();
        report_unconsumed_text("test", Some(&active), &complete, &events, &|| 0).unwrap();
        assert!(event_rx.try_recv().is_err());

        let (mut empty, _empty_receiver) = active_with_feed();
        assert!(empty.try_append(&engine, Vec::new(), Vec::new()).unwrap());
        report_unconsumed_text("test", Some(&empty), &complete, &events, &|| 0).unwrap();
        assert!(
            event_rx.try_recv().is_err(),
            "empty controls cannot lose target text"
        );
    }

    #[test]
    fn full_text_feed_refuses_without_inflating_receipts_and_accepts_a_retry() {
        let engine = test_engine();
        let (mut active, receiver) = active_with_feed();
        assert!(active.try_append(&engine, vec![12], vec![312]).unwrap());
        assert!(
            !active
                .try_append(&engine, vec![13, 14], vec![313, 314])
                .unwrap()
        );
        assert_eq!(receipt_ids(&active), [10]);
        let Some(TextControl::Append(first)) = receiver.try_next().unwrap() else {
            panic!("first queued append");
        };
        assert_eq!(first.token_ids, [312]);
        record_text_outcome(
            &active.text_ledger,
            &SynthesisEvent::TextAppendAccepted { added_tokens: 1 },
            &active.cancellation,
        )
        .unwrap();
        assert_eq!(receipt_ids(&active), [10, 12]);

        assert!(
            active
                .try_append(&engine, vec![13, 14], vec![313, 314])
                .unwrap()
        );
        assert_eq!(receipt_ids(&active), [10, 12]);
        let Some(TextControl::Append(second)) = receiver.try_next().unwrap() else {
            panic!("retried append");
        };
        assert_eq!(second.token_ids, [313, 314]);
        record_text_outcome(
            &active.text_ledger,
            &SynthesisEvent::TextAppendAccepted { added_tokens: 2 },
            &active.cancellation,
        )
        .unwrap();
        assert_eq!(receipt_ids(&active), [10, 12, 13, 14]);
        assert!(receiver.try_next().unwrap().is_none());
    }

    #[test]
    fn engine_rejected_append_ends_the_utterance_before_later_text_is_accepted() {
        let engine = test_engine();
        let (mut active, receiver) = active_with_feed();
        assert!(active.try_append(&engine, vec![12], vec![312]).unwrap());
        assert!(matches!(
            receiver.try_next().unwrap(),
            Some(TextControl::Append(_))
        ));
        assert!(active.try_append(&engine, vec![13], vec![313]).unwrap());
        assert!(
            record_text_outcome(
                &active.text_ledger,
                &SynthesisEvent::TextAppendRejected {
                    requested_tokens: 10,
                },
                &active.cancellation,
            )
            .is_err()
        );
        assert!(active.cancellation.is_cancelled());
        assert!(active.text_ledger.lock().unwrap().admitted_ids().is_err());
        assert!(active.try_append(&engine, vec![14], vec![314]).is_err());
        assert!(
            record_text_outcome(
                &active.text_ledger,
                &SynthesisEvent::TextAppendAccepted { added_tokens: 1 },
                &active.cancellation,
            )
            .is_err()
        );
    }

    #[test]
    fn pending_finish_follows_accepted_text_exactly_once() {
        let engine = test_engine();
        let (mut active, receiver) = active_with_feed();
        assert!(active.try_append(&engine, vec![12], vec![312]).unwrap());
        active.request_finish();
        active.request_finish();
        assert!(active.text_finished);
        assert!(active.finish_pending);
        assert!(active.try_append(&engine, vec![13], vec![313]).is_err());
        assert_eq!(receipt_ids(&active), [10]);
        assert!(matches!(
            receiver.try_next().unwrap(),
            Some(TextControl::Append(_))
        ));

        active.retry_finish();
        assert!(!active.finish_pending);
        active.request_finish();
        assert!(matches!(
            receiver.try_next().unwrap(),
            Some(TextControl::Finish)
        ));
        active.retry_finish();
        assert!(receiver.try_next().unwrap().is_none());
    }

    #[test]
    fn full_text_feed_does_not_delay_a_router_cancel_or_send_a_late_finish() {
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let engine = test_engine();
            let (mut utterance, receiver) = active_with_feed();
            assert!(utterance.try_append(&engine, vec![12], vec![312]).unwrap());
            utterance.request_finish();
            let cancellation = utterance.cancellation.clone();
            let mut active = Some(utterance);
            let (inbox_tx, inbox_rx) = sync_channel(1);
            inbox_tx.send(RouterIn::Sigint).unwrap();

            assert!(matches!(
                next_router_message(
                    &inbox_rx,
                    &mut active,
                    &Transport::new(talk_transport::STALL_TIMEOUT),
                    &AtomicU32::new(0),
                )
                .unwrap(),
                Some(RouterIn::Sigint)
            ));
            cancellation.cancel();
            let utterance = active.as_mut().unwrap();
            utterance.retry_finish();
            assert!(!utterance.finish_pending);
            assert!(utterance.try_append(&engine, vec![13], vec![313]).is_err());
            assert!(matches!(
                receiver.try_next().unwrap(),
                Some(TextControl::Append(_))
            ));
            utterance.retry_finish();
            assert!(receiver.try_next().unwrap().is_none());
            done_tx.send(()).unwrap();
        });
        done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("a full text feed must not park the control router");
        worker.join().unwrap();
    }

    #[test]
    fn disconnected_feed_does_not_count_text_and_owner_drop_cancels_work() {
        let engine = test_engine();
        let (mut active, receiver) = active_with_feed();
        let cancellation = active.cancellation.clone();
        drop(receiver);
        assert!(active.try_append(&engine, vec![12], vec![312]).is_err());
        assert_eq!(receipt_ids(&active), [10]);
        active.request_finish();
        assert!(!active.finish_pending);
        assert!(!cancellation.is_cancelled());
        drop(active);
        assert!(cancellation.is_cancelled());
    }

    #[test]
    fn pending_appends_reserve_the_actual_engine_memory_budget() {
        let mut config = test_config();
        config.admission.max_new_tokens = 512;
        config.admission.heuristic_eos_backstop = true;
        let geometry = talk_prompt_geometry(ftts_core::SynthesisLanguage::Auto, true);
        let unbounded = TtsEngine::new(config.clone()).unwrap();
        config.admission.budget_bytes = unbounded
            .admit_prompt(geometry, 10)
            .unwrap()
            .predicted_peak_bytes;
        let engine = TtsEngine::new(config).unwrap();
        let (mut active, receiver) = active_with_feed();
        assert!(active.try_append(&engine, vec![12], vec![312]).unwrap());
        assert!(matches!(
            active.try_append(&engine, vec![13], vec![313]),
            Err(FttsError::Input(_))
        ));
        assert_eq!(
            active
                .text_ledger
                .lock()
                .unwrap()
                .requested_tokens(0)
                .unwrap(),
            10
        );
        assert_eq!(receipt_ids(&active), [10]);
        assert!(matches!(
            receiver.try_next().unwrap(),
            Some(TextControl::Append(_))
        ));
        assert!(receiver.try_next().unwrap().is_none());
    }

    fn test_tokenizer() -> QwenTokenizer {
        QwenTokenizer::from_files(
            ftts_model_qwen::tokenizer::TokenizerFiles {
                vocab_json: r#"{"a":0,"b":1,"Ġ":2,"ä":3,"¸":4,"Ń":5,"Ċ":198}"#,
                merges_txt: "#version: 0.2\n",
                tokenizer_config_json: r#"{"added_tokens_decoder":{"151644":{"content":"<|im_start|>"},"151645":{"content":"<|im_end|>"},"77091":{"content":"assistant"}}}"#,
            },
            ftts_model_qwen::tokenizer::TokenizerRegex::Official,
        )
        .expect("small real tokenizer")
    }

    type RouterScriptResult = (Vec<Value>, Vec<(String, u64, u64)>, usize);

    fn run_router_script(operations: Vec<Value>) -> RouterScriptResult {
        run_router_script_with(operations, test_config(), None)
    }

    /// Run the real router with a tiny tokenizer and a cancellable fake synthesis
    /// worker. A scripted first failure lets the next turn test terminal cleanup.
    fn run_router_script_with(
        operations: Vec<Value>,
        config: ftts_core::EngineConfig,
        failure_followup: Option<Vec<Value>>,
    ) -> RouterScriptResult {
        run_router_script_with_normalization(
            operations,
            config,
            failure_followup,
            ftts_core::NormalizationOptions::default(),
        )
    }

    fn run_router_script_with_normalization(
        operations: Vec<Value>,
        config: ftts_core::EngineConfig,
        failure_followup: Option<Vec<Value>>,
        normalization: ftts_core::NormalizationOptions,
    ) -> RouterScriptResult {
        record_router_script(operations, config, failure_followup, normalization).0
    }

    // Also expose the actual issued job seeds to tests of delayed utterance startup.
    fn record_router_script(
        operations: Vec<Value>,
        config: ftts_core::EngineConfig,
        failure_followup: Option<Vec<Value>>,
        normalization: ftts_core::NormalizationOptions,
    ) -> (
        RouterScriptResult,
        Vec<u64>,
        Vec<ftts_core::SynthesisLanguage>,
    ) {
        let (done_tx, done_rx) = sync_channel(1);
        let worker = std::thread::spawn(move || {
            let engine = TtsEngine::new(config).unwrap();
            let tokenizer = test_tokenizer();
            let (router_tx, router_rx) = sync_channel(operations.len() + 4);
            let transport = Transport::new(Duration::from_secs(5));
            let (events, event_rx) = test_events(&transport, EVENT_QUEUE_LINES);
            let (jobs, job_rx) = sync_channel::<SpeakJob>(1);
            let (pcm, _pcm_rx) = sync_channel(PCM_QUEUE_PACKETS);
            let input = router_tx.clone();
            let feeder = std::thread::spawn(move || {
                let mut emitted = Vec::new();
                for operation in operations {
                    let opens_context = operation["op"] == "open";
                    input.send(RouterIn::Line(operation.to_string())).unwrap();
                    if opens_context {
                        // These lifecycle fixtures establish each context before
                        // later work. Their earlier ops have no outstanding errors.
                        // Separate preparation tests pipeline opens and dependent
                        // commands without this receipt gate.
                        loop {
                            let event = Value::Object(
                                event_rx
                                    .recv_timeout(Duration::from_secs(5))
                                    .expect("open must resolve or report its error"),
                            );
                            let resolved = event["event"] == "context_open"
                                || event["event"] == "session_error";
                            emitted.push(event);
                            if resolved {
                                break;
                            }
                        }
                    }
                }
                emitted.extend(event_rx.into_iter().map(Value::Object));
                emitted
            });
            let synthesis_router = router_tx.clone();
            let synthesis = std::thread::spawn(move || {
                let router_tx = synthesis_router;
                let mut seen = Vec::new();
                let mut seeds = Vec::new();
                let mut languages = Vec::new();
                let mut failure_followup = failure_followup;
                while let Ok(job) = job_rx.recv() {
                    let failed = failure_followup.take();
                    if failed.is_none() {
                        while !job.cancellation.is_cancelled() {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                    }
                    seeds.push(job.effective_seed);
                    languages.push(job.request.language);
                    seen.push((
                        job.request.text,
                        job.utterance,
                        job.text_ledger.lock().unwrap().requested_tokens(0).unwrap(),
                    ));
                    router_tx
                        .send(RouterIn::Done {
                            context: job.context,
                            utterance: job.utterance,
                            outcome: if failed.is_some() {
                                UtteranceOutcome::Failed("scripted model failure".to_owned())
                            } else {
                                UtteranceOutcome::Cancelled
                            },
                        })
                        .unwrap();
                    if let Some(followup) = failed {
                        for operation in followup {
                            router_tx
                                .send(RouterIn::Line(operation.to_string()))
                                .unwrap();
                        }
                    }
                }
                (seen, seeds, languages)
            });
            let voice_calls = std::sync::atomic::AtomicUsize::new(0);
            let voices = |_voice: &str, _cancellation: &CancellationToken| {
                voice_calls.fetch_add(1, Ordering::Relaxed);
                if _voice == "test-icl" {
                    Ok(synth::VoiceConditioning::Icl {
                        transcript: "a".into(),
                        codec_codes: vec![0; ftts_model_qwen::codec::CODEC_GROUPS * 2],
                        embedding: vec![0.0; 1024],
                    })
                } else {
                    Ok(synth::VoiceConditioning::XVector(vec![0.0; 1024]))
                }
            };
            let seq = std::cell::Cell::new(0_u64);
            let next_seq = || {
                let current = seq.get();
                seq.set(current + 1);
                current
            };
            with_voice_preparation(&voices, &router_tx, &transport, |preparations| {
                route(
                    "test-session",
                    "no-model",
                    &engine,
                    &tokenizer,
                    &normalization,
                    ftts_core::SynthesisLanguage::English,
                    true,
                    TalkAudioFormat::S16le,
                    preparations,
                    0,
                    &router_rx,
                    &events,
                    &jobs,
                    &pcm,
                    &DeliveryLedger::default(),
                    &next_seq,
                )
            })
            .expect("rejected input preserves the session");
            drop(jobs);
            drop(events);
            let (seen, seeds, languages) = synthesis.join().unwrap();
            let emitted = feeder.join().unwrap();
            done_tx
                .send((
                    (emitted, seen, voice_calls.load(Ordering::Relaxed)),
                    seeds,
                    languages,
                ))
                .unwrap();
        });
        let result = done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("rejected input must leave cancel and shutdown responsive");
        worker.join().unwrap();
        result
    }

    /// Drive the real router without waiting between an open and its dependent ops.
    /// The fake synthesis consumer stays in the script so tests control receipts.
    fn run_preparing_router(
        voices: impl Fn(&str, &CancellationToken) -> Result<synth::VoiceConditioning, FttsError>
        + Sync
        + Send
        + 'static,
        script: impl FnOnce(
            SyncSender<RouterIn>,
            Receiver<serde_json::Map<String, Value>>,
            Receiver<SpeakJob>,
        ) -> Vec<Value>
        + Send
        + 'static,
    ) -> (Vec<Value>, Result<(), FttsError>) {
        let (done_tx, done_rx) = sync_channel(1);
        let worker = std::thread::spawn(move || {
            let engine = TtsEngine::new(test_config()).unwrap();
            let tokenizer = test_tokenizer();
            let (router_tx, router_rx) = sync_channel(ROUTER_QUEUE_MESSAGES);
            let transport = Transport::new(Duration::from_secs(5));
            let (events, event_rx) = test_events(&transport, EVENT_QUEUE_LINES);
            let (jobs, job_rx) = sync_channel(1);
            let (pcm, _pcm_rx) = sync_channel(PCM_QUEUE_PACKETS);
            let input = router_tx.clone();
            let driver = std::thread::spawn(move || script(input, event_rx, job_rx));
            let seq = std::cell::Cell::new(0);
            let result = with_voice_preparation(&voices, &router_tx, &transport, |preparations| {
                route(
                    "preparation-test",
                    "no-model",
                    &engine,
                    &tokenizer,
                    &Default::default(),
                    ftts_core::SynthesisLanguage::English,
                    true,
                    TalkAudioFormat::S16le,
                    preparations,
                    0,
                    &router_rx,
                    &events,
                    &jobs,
                    &pcm,
                    &DeliveryLedger::default(),
                    &|| {
                        let current = seq.get();
                        seq.set(current + 1);
                        current
                    },
                )
            });
            drop(jobs);
            drop(events);
            let emitted = driver.join().unwrap();
            done_tx.send((emitted, result)).unwrap();
        });
        let result = done_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("voice preparation must not strand the router or scoped teardown");
        worker.join().unwrap();
        result
    }

    fn preparation_op(input: &SyncSender<RouterIn>, operation: Value) {
        input.send(RouterIn::Line(operation.to_string())).unwrap();
    }

    fn preparation_event(
        events: &Receiver<serde_json::Map<String, Value>>,
        seen: &mut Vec<Value>,
        predicate: impl Fn(&Value) -> bool,
    ) {
        loop {
            let event = Value::Object(
                events
                    .recv_timeout(Duration::from_secs(2))
                    .expect("control receipt must not wait for voice preparation"),
            );
            let matched = predicate(&event);
            seen.push(event);
            if matched {
                return;
            }
        }
    }

    #[test]
    fn voice_preparation_replays_pipelined_say_and_flush_without_losing_text() {
        let (started_tx, started_rx) = sync_channel(1);
        let (release_tx, release_rx) = sync_channel(1);
        let release_rx = Mutex::new(release_rx);
        let (events, result) = run_preparing_router(
            move |_, _| {
                started_tx.send(()).unwrap();
                release_rx
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(2))
                    .unwrap();
                Ok(synth::VoiceConditioning::Icl {
                    transcript: "a".into(),
                    codec_codes: vec![0; ftts_model_qwen::codec::CODEC_GROUPS * 2],
                    embedding: vec![0.0; 1024],
                })
            },
            move |input, events, jobs| {
                let mut seen = Vec::new();
                preparation_op(&input, json!({"op":"open","context":"c","id":"open"}));
                started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
                preparation_op(
                    &input,
                    json!({"op":"say","context":"c","text":"a ","continue":true,"seed":47,"id":"first"}),
                );
                preparation_op(
                    &input,
                    json!({"op":"say","context":"c","text":"b","continue":true,"seed":89,"id":"second"}),
                );
                preparation_op(&input, json!({"op":"flush","context":"c","id":"flush"}));
                // A different context's close proves the router has consumed the
                // whole dependent prefix while preparation remains blocked.
                preparation_op(&input, json!({"op":"close","context":"probe","id":"probe"}));
                preparation_event(&events, &mut seen, |event| event["id"] == "probe");
                assert!(jobs.try_recv().is_err());
                assert!(!seen.iter().any(|event| event["event"] == "context_open"));
                release_tx.send(()).unwrap();
                preparation_event(&events, &mut seen, |event| event["id"] == "flush");
                let job = jobs.recv_timeout(Duration::from_secs(2)).unwrap();
                assert_eq!(job.request.text, "a b");
                assert_eq!(job.effective_seed, 47);
                assert!(matches!(&*job.voice, synth::VoiceConditioning::Icl { .. }));
                input
                    .send(RouterIn::Done {
                        context: job.context,
                        utterance: job.utterance,
                        outcome: UtteranceOutcome::Complete {
                            frames: 0,
                            ttfa_ms: None,
                            elapsed_ms: 0,
                        },
                    })
                    .unwrap();
                preparation_event(&events, &mut seen, |event| {
                    event["event"] == "speak_complete"
                });
                preparation_op(&input, json!({"op":"shutdown"}));
                preparation_event(&events, &mut seen, |event| event["event"] == "session_end");
                seen
            },
        );
        result.unwrap();
        let acknowledged: Vec<_> = events
            .iter()
            .filter(|event| event["event"] == "ack" && event["id"] != "probe")
            .map(|event| event["id"].as_str().unwrap())
            .collect();
        assert_eq!(acknowledged, ["open", "first", "second", "flush"]);
        assert!(!events.iter().any(|event| event["event"] == "session_error"));
    }

    #[test]
    fn voice_preparation_cancelled_reopen_keeps_the_old_voice_and_rejects_late_result() {
        let (started_tx, started_rx) = sync_channel(1);
        let (release_tx, release_rx) = sync_channel(1);
        let release_rx = Mutex::new(release_rx);
        let (events, result) = run_preparing_router(
            move |voice, _| {
                let marker = if voice == "blocked" {
                    started_tx.send(()).unwrap();
                    // Deliberately return success after cancellation to prove that
                    // generation fencing, rather than callback good behavior, wins.
                    release_rx
                        .lock()
                        .unwrap()
                        .recv_timeout(Duration::from_secs(2))
                        .unwrap();
                    2.0
                } else {
                    1.0
                };
                Ok(synth::VoiceConditioning::XVector(vec![marker; 1024]))
            },
            move |input, events, jobs| {
                let mut seen = Vec::new();
                preparation_op(
                    &input,
                    json!({"op":"open","context":"c","voice":"old","id":"old"}),
                );
                preparation_event(&events, &mut seen, |event| event["event"] == "context_open");
                preparation_op(
                    &input,
                    json!({"op":"open","context":"c","voice":"blocked","id":"replacement"}),
                );
                started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
                preparation_op(
                    &input,
                    json!({"op":"say","context":"c","text":"b","id":"discarded"}),
                );
                preparation_op(
                    &input,
                    json!({"op":"cancel","context":"c","report_state":true,"id":"cancel-open"}),
                );
                preparation_event(&events, &mut seen, |event| event["id"] == "cancel-open");
                assert_eq!(seen.last().unwrap()["cancel_state"], "idle");
                preparation_op(
                    &input,
                    json!({"op":"say","context":"c","text":"a","id":"retained"}),
                );
                let job = jobs.recv_timeout(Duration::from_secs(2)).unwrap();
                assert_eq!(job.request.text, "a");
                assert!(
                    matches!(&*job.voice, synth::VoiceConditioning::XVector(vector) if vector[0] == 1.0)
                );
                preparation_op(
                    &input,
                    json!({"op":"cancel","context":"c","id":"cancel-speech"}),
                );
                preparation_event(&events, &mut seen, |event| event["id"] == "cancel-speech");
                assert!(job.cancellation.is_cancelled());
                input
                    .send(RouterIn::Done {
                        context: job.context,
                        utterance: job.utterance,
                        outcome: UtteranceOutcome::Cancelled,
                    })
                    .unwrap();
                preparation_event(&events, &mut seen, |event| {
                    event["event"] == "speak_cancelled"
                });
                // A newer generation of the same context must survive the stale
                // completion before its own preparation can run.
                preparation_op(
                    &input,
                    json!({"op":"open","context":"c","voice":"next","id":"next"}),
                );
                release_tx.send(()).unwrap();
                preparation_event(&events, &mut seen, |event| {
                    event["event"] == "context_open" && event["context"] == "c"
                });
                assert!(jobs.try_recv().is_err());
                preparation_op(&input, json!({"op":"shutdown"}));
                preparation_event(&events, &mut seen, |event| event["event"] == "session_end");
                seen
            },
        );
        result.unwrap();
        assert_eq!(
            events
                .iter()
                .filter(|event| event["event"] == "context_open" && event["context"] == "c")
                .count(),
            2
        );
        assert!(!events.iter().any(|event| event["event"] == "ack"
            && matches!(event["id"].as_str(), Some("replacement" | "discarded"))));
        assert_eq!(
            events
                .iter()
                .filter(|event| event["event"] == "speak_cancelled")
                .count(),
            1
        );
    }

    #[test]
    fn voice_preparation_backpressure_preserves_control_and_shutdown_cancels_the_worker() {
        let (started_tx, started_rx) = sync_channel(1);
        let cancelled = Arc::new(AtomicBool::new(false));
        let worker_cancelled = Arc::clone(&cancelled);
        let (events, result) = run_preparing_router(
            move |_, cancellation| {
                started_tx.send(()).unwrap();
                let deadline = Instant::now() + Duration::from_secs(3);
                while !cancellation.is_cancelled() {
                    assert!(
                        Instant::now() < deadline,
                        "shutdown never cancelled preparation"
                    );
                    std::thread::sleep(Duration::from_millis(1));
                }
                worker_cancelled.store(true, Ordering::Release);
                Ok(synth::VoiceConditioning::XVector(vec![0.0; 1024]))
            },
            move |input, events, jobs| {
                let mut seen = Vec::new();
                preparation_op(&input, json!({"op":"open","context":"c"}));
                started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
                for index in 0..17 {
                    preparation_op(
                        &input,
                        json!({"op":"say","context":"c","text":"a","continue":true,"id":format!("chunk-{index}")}),
                    );
                }
                preparation_event(&events, &mut seen, |event| event["kind"] == "backpressure");
                preparation_op(&input, json!({"op":"shutdown","id":"stop"}));
                preparation_event(&events, &mut seen, |event| event["event"] == "session_end");
                assert!(jobs.try_recv().is_err());
                seen
            },
        );
        result.unwrap();
        assert!(cancelled.load(Ordering::Acquire));
        assert_eq!(
            events
                .iter()
                .filter(|event| event["kind"] == "backpressure")
                .count(),
            1
        );
        assert!(!events.iter().any(|event| event["event"] == "context_open"));
        assert!(
            !events
                .iter()
                .any(|event| event["event"] == "ack" && event["op"] == "say")
        );
        assert!(
            events
                .iter()
                .any(|event| event["event"] == "ack" && event["id"] == "stop")
        );
    }

    #[test]
    fn voice_preparation_does_not_delay_other_context_cancellation_or_close() {
        let (started_tx, started_rx) = sync_channel(1);
        let cancelled = Arc::new(AtomicBool::new(false));
        let worker_cancelled = Arc::clone(&cancelled);
        let (events, result) = run_preparing_router(
            move |voice, cancellation| {
                if voice == "blocked" {
                    started_tx.send(()).unwrap();
                    let deadline = Instant::now() + Duration::from_secs(3);
                    while !cancellation.is_cancelled() {
                        assert!(
                            Instant::now() < deadline,
                            "close never cancelled preparation"
                        );
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    worker_cancelled.store(true, Ordering::Release);
                }
                Ok(synth::VoiceConditioning::XVector(vec![0.0; 1024]))
            },
            move |input, events, jobs| {
                let mut seen = Vec::new();
                preparation_op(&input, json!({"op":"open","context":"b","voice":"ready"}));
                preparation_event(&events, &mut seen, |event| event["event"] == "context_open");
                preparation_op(&input, json!({"op":"say","context":"b","text":"a"}));
                let job = jobs.recv_timeout(Duration::from_secs(2)).unwrap();
                preparation_op(&input, json!({"op":"open","context":"a","voice":"blocked"}));
                started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
                preparation_op(
                    &input,
                    json!({"op":"cancel","context":"b","report_state":true,"id":"barge-in"}),
                );
                preparation_event(&events, &mut seen, |event| event["id"] == "barge-in");
                assert_eq!(seen.last().unwrap()["cancel_state"], "active");
                assert!(job.cancellation.is_cancelled());
                input
                    .send(RouterIn::Done {
                        context: job.context,
                        utterance: job.utterance,
                        outcome: UtteranceOutcome::Cancelled,
                    })
                    .unwrap();
                preparation_event(&events, &mut seen, |event| {
                    event["event"] == "speak_cancelled"
                });
                preparation_op(
                    &input,
                    json!({"op":"close","context":"a","id":"close-pending"}),
                );
                preparation_event(&events, &mut seen, |event| {
                    event["event"] == "context_closed" && event["context"] == "a"
                });
                preparation_op(&input, json!({"op":"shutdown"}));
                preparation_event(&events, &mut seen, |event| event["event"] == "session_end");
                assert!(jobs.try_recv().is_err());
                seen
            },
        );
        result.unwrap();
        assert!(cancelled.load(Ordering::Acquire));
        assert!(
            !events
                .iter()
                .any(|event| event["event"] == "context_open" && event["context"] == "a")
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| event["event"] == "speak_cancelled")
                .count(),
            1
        );
    }

    #[test]
    fn cancellation_reports_whether_a_terminal_receipt_is_owed_without_reopening() {
        let (events, jobs, voice_calls) = run_router_script(vec![
            json!({"op":"open","context":"a"}),
            json!({"op":"open","context":"b"}),
            json!({"op":"say","context":"b","text":"a","continue":true}),
            json!({"op":"say","context":"a","text":"a"}),
            // The status of b is independent of the speech running in a.
            json!({"op":"cancel","context":"b","report_state":true}),
            json!({"op":"cancel","context":"b","id":"discard","report_state":true}),
            json!({"op":"cancel","context":"b","id":"empty","report_state":true}),
            json!({"op":"cancel","context":"b","id":"legacy"}),
            json!({"op":"cancel","context":"missing","id":"missing","report_state":true}),
            json!({"op":"cancel","context":"a","id":"stop","report_state":true}),
            json!({"op":"shutdown"}),
        ]);
        let states: Vec<_> = events
            .iter()
            .filter(|e| e.get("cancel_state").is_some())
            .map(|e| {
                (
                    e["id"].as_str().unwrap(),
                    e["cancel_state"].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            states,
            [
                ("discard", "buffered"),
                ("empty", "idle"),
                ("stop", "active")
            ]
        );
        assert_eq!(events.iter().filter(|e| e["kind"] == "idle").count(), 2);
        assert!(events.iter().any(|e| e["kind"] == "invalid-op"));
        assert_eq!(
            events
                .iter()
                .filter(|e| e["event"] == "speak_cancelled")
                .count(),
            1
        );
        assert_eq!(voice_calls, 2);
        assert_eq!(jobs.len(), 1);
    }

    #[test]
    fn context_language_survives_buffering_invalid_reopens_and_switching_contexts() {
        use ftts_core::SynthesisLanguage::{Auto, English, Japanese};
        // Each run drives the actual router and inspects the synthesis request consumed
        // by either backend. One context has an incomplete ICL prefix at reopen time.
        for (selection, expected) in [("AUTO", Auto), ("jA", Japanese)] {
            let ((events, jobs, voice_calls), _, languages) = record_router_script(
                vec![
                    json!({"op":"open","context":"a","voice":"test-icl","language":selection}),
                    json!({"op":"open","context":"b"}),
                    json!({"op":"say","context":"a","text":"a","continue":true}),
                    json!({"op":"open","context":"a","voice":"unused","language":"unknown","id":"bad"}),
                    json!({"op":"say","context":"b","text":"b"}),
                ],
                test_config(),
                Some(vec![
                    json!({"op":"flush","context":"a"}),
                    json!({"op":"shutdown"}),
                ]),
                Default::default(),
            );
            assert_eq!(languages, [English, expected]);
            assert_eq!(jobs.len(), 2);
            assert_eq!(jobs[1].0, "a");
            assert_eq!(voice_calls, 2);
            let opened: Vec<_> = events
                .iter()
                .filter(|e| e["event"] == "context_open")
                .collect();
            assert_eq!(opened.len(), 2);
            assert_eq!(opened[0]["language"], expected.as_str());
            assert!(opened[1].get("language").is_none());
            assert!(events.iter().any(|e| {
                e["kind"] == "input"
                    && e["message"]
                        .as_str()
                        .unwrap()
                        .contains("unsupported synthesis language")
            }));
            assert!(
                !events
                    .iter()
                    .any(|e| e["event"] == "ack" && e["id"] == "bad")
            );
        }
    }

    #[test]
    fn icl_starts_at_the_aligned_prefix_and_accepts_later_target_ids() {
        let ((events, jobs, _), seeds, _) = record_router_script(
            vec![
                json!({"op":"open", "context":"c", "voice":"test-icl"}),
                json!({"op":"say", "context":"c", "text":"a ", "continue":true, "seed":47}),
                json!({"op":"say", "context":"c", "text":"b ", "continue":true, "seed":89}),
                json!({"op":"say", "context":"c", "text":"a", "id":"end"}),
                json!({"op":"cancel", "context":"c"}),
                json!({"op":"shutdown"}),
            ],
            test_config(),
            None,
            Default::default(),
        );
        // Two reference frames and one reference text token require two stable target
        // IDs. "a" alone waits, "a b" starts, and " a" joins the same utterance.
        assert_eq!(jobs, [("a b".to_owned(), 0, 13)]);
        assert_eq!(seeds, [47]);
        assert!(
            events
                .iter()
                .any(|e| e["event"] == "ack" && e["id"] == "end")
        );
        assert!(!events.iter().any(|e| e["event"] == "session_error"));
    }

    #[test]
    fn queued_appends_cannot_exceed_the_reference_adjusted_text_limit() {
        let (mut active, _feed) = active_with_feed();
        active.max_requested_tokens = 10;
        let engine = test_engine();
        let single = ftts_model_qwen::checkpoint::TalkerCheckpoint::wrap_target_ids(&[10]);
        assert!(
            active
                .try_append(&engine, vec![10], single.clone())
                .unwrap()
        );
        assert!(matches!(active.try_append(&engine, vec![10], single),
            Err(FttsError::Input(message)) if message.contains("ICL context")));
        assert_eq!(
            active.text_ledger.lock().unwrap().requested_tokens(0),
            Ok(10)
        );
    }

    #[test]
    fn buffered_icl_flush_preserves_chunks_and_seed_across_refusals() {
        let ((events, jobs, _), seeds, _) = record_router_script(
            vec![
                json!({"op":"open", "context":"c", "voice":"test-icl"}),
                json!({"op":"say", "context":"c", "text":"a ", "continue":true, "id":"first", "seed":47}),
                json!({"op":"say", "context":"c", "text":"b", "continue":true, "id":"second", "seed":89}),
                json!({"op":"say", "context":"c", "text":"a".repeat(crate::session_protocol::MAX_SESSION_TEXT_BYTES), "continue":true, "id":"too-large"}),
                json!({"op":"say", "context":"c", "text":"z", "seed":71, "id":"invalid-commit"}),
                json!({"op":"flush", "context":"c", "id":"commit"}),
                json!({"op":"flush", "context":"c", "id":"complete"}),
                json!({"op":"close", "context":"c", "id":"busy-close"}),
                json!({"op":"cancel", "context":"c"}),
                json!({"op":"shutdown"}),
            ],
            test_config(),
            None,
            pronunciation_options(&[("a b", "b")]),
        );
        // The cross-chunk pronunciation is one token plus the eight wrapper IDs.
        assert_eq!(jobs, [("a b".to_owned(), 0, 9)]);
        assert_eq!(seeds, [47]);
        assert!(
            events
                .iter()
                .any(|e| e["event"] == "context_open" && e["conditioning"] == "icl")
        );
        for id in ["first", "second", "commit", "complete"] {
            assert!(events.iter().any(|e| e["event"] == "ack" && e["id"] == id));
        }
        for id in ["too-large", "invalid-commit", "busy-close"] {
            assert!(!events.iter().any(|e| e["event"] == "ack" && e["id"] == id));
        }
        assert_eq!(events.iter().filter(|e| e["kind"] == "input").count(), 2);
        assert!(
            events
                .iter()
                .any(|e| e["event"] == "speak_cancelled" && e["text_spoken_tokens"] == 0)
        );
    }

    #[test]
    fn buffered_icl_cancel_discards_text_and_seed_and_final_say_can_choose_seed() {
        for final_seed in [None, Some(23_u64)] {
            let mut commit = json!({"op":"say","context":"c","text":"b","continue":false});
            if let Some(seed) = final_seed {
                commit["seed"] = json!(seed);
            }
            let mut buffered = json!({"op":"say","context":"c","text":"b ","continue":true});
            if final_seed.is_some() {
                buffered["seed"] = json!(11);
            }
            let ((events, jobs, _), seeds, _) = record_router_script(
                vec![
                    json!({"op":"open","context":"c","voice":"test-icl","seed":17}),
                    json!({"op":"say","context":"c","text":"a ","continue":true,"seed":99}),
                    json!({"op":"cancel","context":"c","id":"clear"}),
                    buffered,
                    commit,
                    json!({"op":"cancel","context":"c"}),
                    json!({"op":"shutdown"}),
                ],
                test_config(),
                None,
                Default::default(),
            );
            assert_eq!(jobs, [("b b".to_owned(), 0, 11)]);
            assert_eq!(seeds, [final_seed.unwrap_or_else(|| utterance_seed(17, 0))]);
            assert!(
                events
                    .iter()
                    .any(|e| e["event"] == "ack" && e["id"] == "clear")
            );
            assert!(!events.iter().any(|e| e["event"] == "session_error"));
        }
    }

    #[test]
    fn another_speaking_context_cannot_modify_or_consume_a_buffered_icl_turn() {
        let ((events, jobs, _), seeds, _) = record_router_script(
            vec![
                json!({"op":"open","context":"c","voice":"test-icl"}),
                json!({"op":"say","context":"c","text":"b","continue":true,"seed":33}),
                json!({"op":"open","context":"other"}),
                json!({"op":"say","context":"other","text":"a","seed":22}),
                json!({"op":"say","context":"c","text":"a","continue":true,"id":"busy-append"}),
                json!({"op":"flush","context":"c","id":"busy-flush"}),
            ],
            test_config(),
            Some(vec![
                json!({"op":"flush","context":"c","id":"retry"}),
                json!({"op":"cancel","context":"c"}),
                json!({"op":"shutdown"}),
            ]),
            Default::default(),
        );
        assert_eq!(jobs, [("a".to_owned(), 0, 9), ("b".to_owned(), 0, 9)]);
        assert_eq!(seeds, [22, 33]);
        assert_eq!(events.iter().filter(|e| e["kind"] == "busy").count(), 2);
        assert!(
            !events
                .iter()
                .any(|e| e["event"] == "ack"
                    && (e["id"] == "busy-append" || e["id"] == "busy-flush"))
        );
        assert!(
            events
                .iter()
                .any(|e| e["event"] == "ack" && e["id"] == "retry")
        );
    }

    #[test]
    fn icl_open_enforces_reference_cost_and_preserves_a_previous_context() {
        let language = ftts_core::SynthesisLanguage::English;
        let mut config = test_config();
        config.admission.budget_bytes = test_engine()
            .admit_prompt(talk_prompt_geometry(language, true), 9)
            .unwrap()
            .predicted_peak_bytes;
        let (events, jobs, _) = run_router_script_with(
            vec![
                json!({"op":"open", "context":"c", "voice":"embedding"}),
                json!({"op":"open", "context":"c", "voice":"test-icl", "id":"too-large"}),
                json!({"op":"say", "context":"c", "text":"b ", "continue":true, "id":"live"}),
                json!({"op":"cancel", "context":"c"}),
                json!({"op":"shutdown"}),
            ],
            config,
            None,
        );
        assert_eq!(jobs, [("b".to_owned(), 0, 9)]);
        assert!(
            events
                .iter()
                .any(|e| e["event"] == "context_open" && e["conditioning"] == "xvector")
        );
        assert!(events.iter().any(|e| {
            e["event"] == "session_error"
                && e["message"]
                    .as_str()
                    .unwrap_or("")
                    .contains("ICL reference was not accepted")
        }));
        assert!(
            !events
                .iter()
                .any(|e| e["event"] == "ack" && e["id"] == "too-large")
        );
        assert!(
            events
                .iter()
                .any(|e| e["event"] == "ack" && e["id"] == "live")
        );
    }

    #[test]
    fn icl_consumed_prefix_accounts_for_reference_alignment() {
        let long_audio = ReferenceGeometry {
            codec_frames: 7,
            text_tokens: 3,
        };
        let long_text = ReferenceGeometry {
            codec_frames: 3,
            text_tokens: 7,
        };
        assert_eq!(long_audio.consumed_at(0), 0);
        assert_eq!(long_audio.consumed_at(1), 5);
        assert_eq!(long_text.consumed_at(4), 0);
        assert_eq!(long_text.consumed_at(5), 1);
    }

    #[test]
    fn router_flush_pronounces_a_multiword_surface_across_say_operations() {
        let (events, jobs, _) = run_router_script_with_normalization(
            vec![
                json!({"op":"open", "context":"c"}),
                json!({"op":"say", "context":"c", "text":"a ", "continue":true}),
                json!({"op":"say", "context":"c", "text":"b", "continue":true}),
                json!({"op":"flush", "context":"c", "id":"flush"}),
                json!({"op":"cancel", "context":"c"}),
                json!({"op":"shutdown"}),
            ],
            test_config(),
            None,
            pronunciation_options(&[("a b", "a")]),
        );
        assert_eq!(jobs, [("a b".to_owned(), 0, 9)]);
        assert!(!events.iter().any(|event| event["event"] == "session_error"));
        assert!(
            events
                .iter()
                .any(|event| event["event"] == "ack" && event["id"] == "flush")
        );
    }

    #[test]
    fn router_pronunciation_refusal_preserves_the_tail_and_utterance_index() {
        let spoken = "b".repeat(1024);
        let (events, jobs, _) = run_router_script_with_normalization(
            vec![
                json!({"op":"open", "context":"c"}),
                json!({"op":"say", "context":"c", "text":"a", "continue":true}),
                json!({"op":"say", "context":"c", "text":" a".repeat(65), "id":"bad"}),
                json!({"op":"flush", "context":"c", "id":"flush"}),
                json!({"op":"cancel", "context":"c"}),
                json!({"op":"shutdown"}),
            ],
            test_config(),
            None,
            pronunciation_options(&[("a", &spoken)]),
        );
        assert_eq!(jobs, [("a".to_owned(), 0, 1032)]);
        assert!(
            events
                .iter()
                .any(|event| event["event"] == "session_error" && event["kind"] == "input")
        );
        assert!(
            !events
                .iter()
                .any(|event| event["event"] == "ack" && event["id"] == "bad")
        );
        assert!(
            events
                .iter()
                .any(|event| event["event"] == "ack" && event["id"] == "flush")
        );
    }

    #[test]
    fn router_cancel_discards_a_withheld_pronunciation_prefix() {
        let (events, jobs, _) = run_router_script_with_normalization(
            vec![
                json!({"op":"open", "context":"c"}),
                json!({"op":"say", "context":"c", "text":"a ", "continue":true}),
                json!({"op":"cancel", "context":"c", "id":"clear"}),
                json!({"op":"say", "context":"c", "text":"b"}),
                json!({"op":"cancel", "context":"c"}),
                json!({"op":"shutdown"}),
            ],
            test_config(),
            None,
            pronunciation_options(&[("a b", "a")]),
        );
        assert_eq!(jobs, [("b".to_owned(), 0, 9)]);
        assert!(!events.iter().any(|event| event["event"] == "session_error"));
        assert!(
            events
                .iter()
                .any(|event| event["event"] == "ack" && event["id"] == "clear")
        );
    }

    #[test]
    fn live_cjk_clause_starts_synthesis_before_flush() {
        let (events, jobs, _) = run_router_script(vec![
            json!({"op":"open", "context":"c"}),
            json!({"op":"say", "context":"c", "text":"中", "continue":true}),
            json!({"op":"say", "context":"c", "text":"。", "continue":true}),
            json!({"op":"cancel", "context":"c"}),
            json!({"op":"shutdown"}),
        ]);
        assert_eq!(jobs, [("中".to_owned(), 0, 11)]);
        assert!(!events.iter().any(|event| event["event"] == "session_error"));
    }

    #[test]
    fn withheld_cjk_can_be_flushed_without_starting_an_earlier_job() {
        let (events, jobs, _) = run_router_script(vec![
            json!({"op":"open", "context":"c"}),
            json!({"op":"say", "context":"c", "text":"中", "continue":true}),
            json!({"op":"flush", "context":"c", "id":"flush"}),
            json!({"op":"cancel", "context":"c"}),
            json!({"op":"shutdown"}),
        ]);
        assert_eq!(jobs, [("中".to_owned(), 0, 11)]);
        assert!(
            events
                .iter()
                .any(|event| event["event"] == "ack" && event["id"] == "flush")
        );
        assert!(!events.iter().any(|event| event["event"] == "session_error"));
    }

    #[test]
    fn withheld_text_remains_retryable_after_tokenization_failure() {
        let (events, jobs, _) = run_router_script(vec![
            json!({"op":"open", "context":"c"}),
            json!({"op":"say", "context":"c", "text":"a", "continue":true}),
            json!({"op":"say", "context":"c", "text":"z", "id":"bad"}),
            json!({"op":"flush", "context":"c", "id":"flush"}),
            json!({"op":"cancel", "context":"c"}),
            json!({"op":"shutdown"}),
        ]);
        assert_eq!(jobs, [("a".to_owned(), 0, 9)]);
        assert!(
            events
                .iter()
                .any(|event| event["event"] == "session_error" && event["kind"] == "input")
        );
        assert!(
            !events
                .iter()
                .any(|event| event["event"] == "ack" && event["id"] == "bad")
        );
        assert!(
            events
                .iter()
                .any(|event| event["event"] == "ack" && event["id"] == "flush")
        );
    }

    #[test]
    fn repeated_cjk_fragments_hit_the_tail_bound_and_cancel_discards_them() {
        let chunk = "中".repeat(1024);
        let mut operations = vec![json!({"op":"open", "context":"c"})];
        for _ in 0..(crate::session_protocol::MAX_SESSION_TEXT_BYTES / chunk.len() + 3) {
            operations.push(json!({"op":"say", "context":"c", "text":chunk, "continue":true}));
        }
        operations.extend([
            json!({"op":"cancel", "context":"c", "id":"clear"}),
            json!({"op":"say", "context":"c", "text":"a"}),
            json!({"op":"cancel", "context":"c"}),
            json!({"op":"shutdown"}),
        ]);
        let (events, jobs, _) = run_router_script(operations);
        assert_eq!(jobs, [("a".to_owned(), 0, 9)]);
        assert_eq!(
            events
                .iter()
                .filter(|event| event["event"] == "session_error")
                .count(),
            3
        );
        assert!(
            events
                .iter()
                .any(|event| event["event"] == "ack" && event["id"] == "clear")
        );
        assert_eq!(events.last().unwrap()["event"], "session_end");
    }

    #[test]
    fn cancelled_utterances_refuse_wholly_withheld_continuations_and_empty_flushes() {
        let (events, jobs, _) = run_router_script(vec![
            json!({"op":"open", "context":"c"}),
            json!({"op":"say", "context":"c", "text":"a ", "continue":true}),
            json!({"op":"cancel", "context":"c"}),
            json!({"op":"say", "context":"c", "text":"b", "continue":true, "id":"late"}),
            json!({"op":"flush", "context":"c", "id":"late-flush"}),
            json!({"op":"shutdown"}),
        ]);
        assert_eq!(jobs, [("a".to_owned(), 0, 9)]);
        assert!(!events.iter().any(|event| event["event"] == "ack"
            && (event["id"] == "late" || event["id"] == "late-flush")));
        assert_eq!(
            events
                .iter()
                .filter(|event| event["event"] == "session_error" && event["kind"] == "ending")
                .count(),
            2
        );
    }

    #[test]
    fn initial_resource_refusal_does_not_acknowledge_or_start_text() {
        let mut config = test_config();
        config.admission.budget_bytes = 1;
        let (events, jobs, _) = run_router_script_with(
            vec![
                json!({"op":"open", "context":"c"}),
                json!({"op":"say", "context":"c", "text":"a", "id":"too-large"}),
                json!({"op":"shutdown"}),
            ],
            config,
            None,
        );
        assert!(jobs.is_empty());
        assert!(
            events
                .iter()
                .any(|event| event["event"] == "session_error" && event["kind"] == "input")
        );
        assert!(
            !events
                .iter()
                .any(|event| event["event"] == "ack" && event["id"] == "too-large")
        );
    }

    #[test]
    fn failed_utterance_cannot_leak_its_tail_into_the_next_turn() {
        let (events, jobs, _) = run_router_script_with(
            vec![
                json!({"op":"open", "context":"c"}),
                json!({"op":"say", "context":"c", "text":"a b", "continue":true}),
            ],
            test_config(),
            Some(vec![
                json!({"op":"say", "context":"c", "text":"a"}),
                json!({"op":"cancel", "context":"c"}),
                json!({"op":"shutdown"}),
            ]),
        );
        assert_eq!(jobs, [("a".to_owned(), 0, 9), ("a".to_owned(), 1, 9)]);
        assert!(
            events
                .iter()
                .any(|event| event["event"] == "session_error" && event["kind"] == "synthesis")
        );
        assert_eq!(events.last().unwrap()["event"], "session_end");
    }

    #[derive(Clone, Default)]
    struct CapturedPcm(Arc<std::sync::Mutex<Vec<u8>>>);

    impl Write for CapturedPcm {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn stdout_sequences_follow_queue_order_even_when_producers_allocate_out_of_order() {
        let transport = Transport::new(Duration::from_secs(1));
        let (events, receiver) = test_events(&transport, 3);
        for (context, provisional) in [("second-producer", 9), ("first-producer", 2)] {
            let mut object = SessionEvent::TextUnderrun.object("test-session", provisional);
            object.insert("context".to_owned(), json!(context));
            object.insert("waited_ms".to_owned(), json!(1));
            emit(&events, object, false).unwrap();
        }
        drop(events);
        let mut output = Vec::new();
        event_writer_loop(&mut output, receiver, &transport).unwrap();
        let text = String::from_utf8(output).unwrap();
        let events: Vec<Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0]["seq"], json!(0));
        assert_eq!(events[1]["seq"], json!(1));
        assert_eq!(events[0]["context"], json!("second-producer"));
        assert_eq!(events[1]["context"], json!("first-producer"));
        for event in &events {
            assert!(crate::session_protocol::validate_session_event(event).is_empty());
        }
    }

    #[test]
    fn first_audio_timing_includes_output_write_delay() {
        const WRITE_DELAY: Duration = Duration::from_millis(35);
        struct DelayedPcm;
        impl Write for DelayedPcm {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                std::thread::sleep(WRITE_DELAY);
                Ok(bytes.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let transport = Transport::new(Duration::from_secs(1));
        let (events, event_rx) = test_events(&transport, 1);
        let (pcm_tx, pcm_rx) = sync_channel(1);
        let ledger = Arc::new(DeliveryLedger::default());
        pcm_tx.send(test_audio(0)).unwrap();
        drop(pcm_tx);
        pcm_writer_loop(
            DelayedPcm,
            pcm_rx,
            events,
            Arc::clone(&ledger),
            Arc::new(AtomicU64::new(0)),
            "test-session".to_owned(),
        )
        .unwrap();
        let measured = ledger.utterance_ttfa_ms.load(Ordering::Relaxed);
        assert!(measured >= u64::try_from(WRITE_DELAY.as_millis()).unwrap());
        assert_eq!(event_rx.try_recv().unwrap()["ttfa_ms"], json!(measured));
    }

    fn test_events(
        transport: &Transport,
        capacity: usize,
    ) -> (EventSender, Receiver<serde_json::Map<String, Value>>) {
        let (sender, receiver) = sync_channel(capacity);
        (
            EventSender {
                sender,
                transport: transport.clone(),
            },
            receiver,
        )
    }

    #[test]
    fn event_sequences_follow_wire_order_after_reordered_producers_and_dropped_progress() {
        let transport = Transport::new(Duration::from_secs(2));
        let (events, event_rx) = test_events(&transport, 2);
        let mut constructed_first = SessionEvent::Ack.object("test-session", 10);
        constructed_first.insert("id".to_owned(), json!("constructed-first"));
        constructed_first.insert("op".to_owned(), json!("say"));
        let mut constructed_second = SessionEvent::Ack.object("test-session", 11);
        constructed_second.insert("id".to_owned(), json!("constructed-second"));
        constructed_second.insert("op".to_owned(), json!("say"));

        // A producer can pause after constructing its event while another enqueues.
        // Fill the queue before starting the writer to make this interleaving exact.
        emit(&events, constructed_second, false).unwrap();
        emit(&events, constructed_first, false).unwrap();
        emit(
            &events,
            SessionEvent::TextUnderrun.object("test-session", 12),
            true,
        )
        .unwrap();
        let output = CapturedPcm::default();
        let captured = output.clone();
        let writer_transport = transport.clone();
        let writer = transport.spawn_worker("test event writer", move || {
            event_writer_loop(output, event_rx, &writer_transport)
        });
        let mut after_drop = SessionEvent::Ack.object("test-session", 13);
        after_drop.insert("id".to_owned(), json!("after-drop"));
        after_drop.insert("op".to_owned(), json!("say"));
        emit(&events, after_drop, false).unwrap();
        drop(events);
        transport.join_worker(writer, "test event writer").unwrap();

        let bytes = captured.0.lock().unwrap();
        let wire: Vec<Value> = std::str::from_utf8(&bytes)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(wire.len(), 3, "the full queue shed only the progress event");
        assert_eq!(wire[0]["id"], "constructed-second");
        assert_eq!(wire[1]["id"], "constructed-first");
        assert_eq!(wire[2]["id"], "after-drop");
        for (sequence, event) in wire.iter().enumerate() {
            assert_eq!(event["seq"], json!(sequence));
        }
    }

    fn test_audio(utterance: u64) -> PcmJob {
        PcmJob::Audio {
            context: "test".to_owned(),
            utterance,
            packet: AudioPacket::Pcm {
                samples: vec![0.5, -0.5],
                frames: 1,
            },
            cancellation: CancellationToken::new(),
            utterance_started: Some(Instant::now()),
        }
    }

    #[derive(Clone, Default)]
    struct CapturedPackets {
        packets: Arc<Mutex<Vec<Vec<u8>>>>,
        flushes: Arc<AtomicU64>,
    }

    impl Write for CapturedPackets {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.packets.lock().unwrap().push(bytes.to_vec());
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.flushes.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    fn mulaw_queue_sink(
        queue: SyncSender<PcmJob>,
        utterance: u64,
        cancellation: CancellationToken,
        transport: &Transport,
    ) -> Box<dyn PcmPacketSink> {
        QueueSink {
            queue,
            context: "test".to_owned(),
            utterance,
            started: Instant::now(),
            first_sent: false,
            cancellation,
            transport: transport.clone(),
        }
        .with_format(TalkAudioFormat::Mulaw8Khz)
    }

    #[test]
    fn mulaw_session_streams_twenty_ms_packets_and_resets_between_utterances() {
        let transport = Transport::new(Duration::from_secs(2));
        let (events, event_rx) = test_events(&transport, 16);
        let (pcm_tx, pcm_rx) = sync_channel(4);
        let ledger = Arc::new(DeliveryLedger::default());
        let output = CapturedPackets::default();
        let captured = output.clone();
        let writer_ledger = Arc::clone(&ledger);
        let writer = transport.spawn_worker("test mu-law writer", move || {
            pcm_writer_loop(
                output,
                pcm_rx,
                events,
                writer_ledger,
                Arc::new(AtomicU64::new(0)),
                "test-session".to_owned(),
            )
        });
        let samples: Vec<f32> = (0..ftts_core::audio::SAMPLES_PER_FRAME)
            .map(|index| (index as f32 * std::f32::consts::TAU / 24.0).sin() * 0.5)
            .collect();
        for utterance in 0..2 {
            ledger.utterance_frames.store(0, Ordering::Relaxed);
            ledger.utterance_audio_ms.store(0, Ordering::Relaxed);
            ledger.utterance_text_frames.store(0, Ordering::Relaxed);
            ledger.utterance_ttfa_ms.store(u64::MAX, Ordering::Relaxed);
            let mut sink = mulaw_queue_sink(
                pcm_tx.clone(),
                utterance,
                CancellationToken::new(),
                &transport,
            );
            assert!(!sink.retain_pcm());
            sink.deliver(&samples, 1).unwrap();
            // Three phone packets arrive before utterance completion. The final
            // 20 ms needs the FIR's bounded lookahead, supplied at finish.
            let mut emitted: Vec<_> = (0..3)
                .map(|_| event_rx.recv_timeout(Duration::from_secs(2)).unwrap())
                .collect();
            assert_eq!(ledger.utterance_frames.load(Ordering::Relaxed), 0);
            assert_eq!(ledger.utterance_audio_ms.load(Ordering::Relaxed), 60);
            sink.finish().unwrap();
            drain_pcm(&pcm_tx, &transport).unwrap();
            emitted.push(event_rx.try_recv().unwrap());
            assert_eq!(ledger.utterance_frames.load(Ordering::Relaxed), 1);
            assert_eq!(ledger.utterance_audio_ms.load(Ordering::Relaxed), 80);
            assert_eq!(
                ledger.session_bytes.load(Ordering::Relaxed),
                (utterance + 1) * 640
            );
            for (index, event) in emitted.iter().enumerate() {
                assert_eq!(event["bytes"], 160);
                assert_eq!(event["samples"], 160);
                assert_eq!(event["sample_index"], index * 160);
                assert_eq!(event["byte_offset"], utterance * 640 + index as u64 * 160);
                assert_eq!(event["frames"], u64::from(index == 3));
                assert_eq!(event["frame_index"], 0);
                assert_eq!(event.contains_key("ttfa_ms"), index == 0);
                let problems =
                    crate::session_protocol::validate_session_event(&Value::Object(event.clone()));
                assert!(problems.is_empty(), "{problems:?}");
            }
            let complete = finish_utterance(
                "test-session",
                &test_tokenizer(),
                None,
                "test",
                utterance,
                UtteranceOutcome::Complete {
                    frames: 1,
                    ttfa_ms: None,
                    elapsed_ms: 100,
                },
                &ledger,
                &|| 0,
            );
            assert_eq!(complete["audio_ms"], 80);
            assert_eq!(complete["ttfa_ms"], emitted[0]["ttfa_ms"]);
        }
        drop(pcm_tx);
        transport.join_worker(writer, "test mu-law writer").unwrap();
        let packets = captured.packets.lock().unwrap();
        assert_eq!(packets.len(), 8);
        assert!(packets.iter().all(|packet| packet.len() == 160));
        assert_eq!(
            packets[..4],
            packets[4..],
            "filter history must not leak into the next utterance"
        );
        assert_eq!(captured.flushes.load(Ordering::Relaxed), 8);
        assert_eq!(
            TalkAudioFormat::Mulaw8Khz.descriptor(),
            json!({
                "format": "mulaw-8khz", "rate": 8000, "channels": 1,
                "packet_samples": 160, "packet_bytes": 160, "packet_ms": 20,
            })
        );
        assert_eq!(
            TalkAudioFormat::default().descriptor(),
            json!({
                "format": "s16le", "rate": 24000, "channels": 1,
            })
        );
    }

    #[test]
    fn mulaw_barge_in_counts_delivered_twenty_ms_prefixes_and_discards_filter_tail() {
        struct CancelOnFlush {
            output: CapturedPackets,
            cancellation: CancellationToken,
            after: u64,
            flushed: SyncSender<()>,
        }
        impl Write for CancelOnFlush {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.output.write(bytes)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                self.output.flush()?;
                if self.output.flushes.load(Ordering::Relaxed) == self.after {
                    self.cancellation.cancel();
                }
                self.flushed.try_send(()).map_err(std::io::Error::other)
            }
        }
        for accepted in 1..=4_u64 {
            let transport = Transport::new(Duration::from_secs(2));
            let (events, event_rx) = test_events(&transport, 8);
            let (pcm_tx, pcm_rx) = sync_channel(1);
            // A test-only flush acknowledgement ensures cancellation precedes
            // the next send attempt. A rendezvous queue alone cannot do this:
            // the token check could race with the following queue handoff.
            let (flushed_tx, flushed_rx) = sync_channel(1);
            let cancellation = CancellationToken::new();
            let ledger = Arc::new(DeliveryLedger::default());
            let captured = CapturedPackets::default();
            let audio = CancelOnFlush {
                output: captured.clone(),
                cancellation: cancellation.clone(),
                after: accepted,
                flushed: flushed_tx,
            };
            let writer_ledger = Arc::clone(&ledger);
            let writer = transport.spawn_worker("test cancelled mu-law writer", move || {
                pcm_writer_loop(
                    audio,
                    pcm_rx,
                    events,
                    writer_ledger,
                    Arc::new(AtomicU64::new(0)),
                    "test-session".to_owned(),
                )
            });
            let mut queue_sink = QueueSink {
                queue: pcm_tx.clone(),
                context: "test".to_owned(),
                utterance: 0,
                started: Instant::now(),
                first_sent: false,
                cancellation,
                transport: transport.clone(),
            };
            let mut sink = crate::telephony::MulawPacketSink::new(move |bytes, samples| {
                queue_sink.send_packet(AudioPacket::Mulaw {
                    bytes: *bytes,
                    samples,
                })?;
                flushed_rx
                    .recv_timeout(Duration::from_secs(2))
                    .map_err(|error| {
                        FttsError::SessionTransport(format!("test flush acknowledgement: {error}"))
                    })?;
                Ok(())
            });
            // Four packets use source samples from the second model frame.
            // With one source frame, cancellation after three also exercises
            // refusal of the final filter flush.
            let input_frames = if accepted == 4 { 2 } else { 1 };
            let result = sink
                .deliver(
                    &vec![0.25; input_frames * ftts_core::audio::SAMPLES_PER_FRAME],
                    input_frames,
                )
                .and_then(|()| sink.finish());
            assert_eq!(result.unwrap_err().exit_code(), FttsExitCode::Cancelled);
            drain_pcm(&pcm_tx, &transport).unwrap();
            assert_eq!(ledger.session_bytes.load(Ordering::Relaxed), accepted * 160);
            assert_eq!(
                ledger.utterance_frames.load(Ordering::Relaxed),
                accepted / 4
            );
            assert_eq!(
                ledger.utterance_audio_ms.load(Ordering::Relaxed),
                accepted * 20
            );
            let expected_tokens = if accepted == 4 { 2 } else { 1 };
            assert_eq!(
                ledger.utterance_text_frames.load(Ordering::Relaxed),
                expected_tokens
            );
            let (mut active, _feed) = active_with_feed();
            active.text_ledger =
                Arc::new(Mutex::new(SessionTextLedger::new(vec![0, 1], 10).unwrap()));
            let receipt = finish_utterance(
                "test-session",
                &test_tokenizer(),
                Some(&active),
                "test",
                0,
                UtteranceOutcome::Cancelled,
                &ledger,
                &|| 0,
            );
            assert_eq!(receipt["frames_delivered"], accepted / 4);
            assert_eq!(receipt["audio_ms"], accepted * 20);
            assert_eq!(
                receipt["text_spoken_tokens"], expected_tokens,
                "a token mixed into a partial frame or FIR lookahead belongs in the upper bound"
            );
            assert_eq!(
                receipt["spoken_text"],
                if accepted == 4 { "ab" } else { "a" }
            );
            assert_eq!(event_rx.try_iter().count() as u64, accepted);
            drop(sink);
            drop(pcm_tx);
            transport
                .join_worker(writer, "test cancelled mu-law writer")
                .unwrap();
            assert_eq!(captured.packets.lock().unwrap().len() as u64, accepted);
        }
    }

    #[test]
    fn mulaw_write_failure_keeps_only_acknowledged_packet_counts() {
        struct FailSecondPacket(CapturedPackets);
        impl Write for FailSecondPacket {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                if !self.0.packets.lock().unwrap().is_empty() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::BrokenPipe,
                        "phone output closed",
                    ));
                }
                self.0.write(bytes)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                self.0.flush()
            }
        }
        let transport = Transport::new(Duration::from_secs(2));
        let (events, event_rx) = test_events(&transport, 8);
        let (pcm_tx, pcm_rx) = sync_channel(4);
        let ledger = Arc::new(DeliveryLedger::default());
        let captured = CapturedPackets::default();
        let output = FailSecondPacket(captured.clone());
        let writer_ledger = Arc::clone(&ledger);
        let writer = transport.spawn_worker("test failed mu-law writer", move || {
            pcm_writer_loop(
                output,
                pcm_rx,
                events,
                writer_ledger,
                Arc::new(AtomicU64::new(0)),
                "test-session".to_owned(),
            )
        });
        let mut sink = mulaw_queue_sink(pcm_tx.clone(), 0, CancellationToken::new(), &transport);
        let _ = sink.deliver(&vec![0.25; ftts_core::audio::SAMPLES_PER_FRAME], 1);
        assert!(drain_pcm(&pcm_tx, &transport).is_err());
        assert_eq!(ledger.session_bytes.load(Ordering::Relaxed), 160);
        assert_eq!(ledger.utterance_frames.load(Ordering::Relaxed), 0);
        assert_eq!(ledger.utterance_audio_ms.load(Ordering::Relaxed), 20);
        assert_eq!(event_rx.try_iter().count(), 1);
        assert!(
            transport
                .join_worker(writer, "test failed mu-law writer")
                .is_err()
        );
        assert_eq!(captured.packets.lock().unwrap().len(), 1);
    }

    #[test]
    fn pcm_fence_settles_bytes_events_and_retires_frame_indices() {
        let transport = Transport::new(Duration::from_secs(1));
        let (events, event_rx) = test_events(&transport, 8);
        let (pcm_tx, pcm_rx) = sync_channel(4);
        let ledger = Arc::new(DeliveryLedger::default());
        let output = CapturedPcm::default();
        let captured = output.clone();
        let writer_ledger = Arc::clone(&ledger);
        let writer = transport.spawn_worker("test PCM writer", move || {
            pcm_writer_loop(
                output,
                pcm_rx,
                events,
                writer_ledger,
                Arc::new(AtomicU64::new(0)),
                "test-session".to_owned(),
            )
        });

        pcm_tx.send(test_audio(0)).unwrap();
        drain_pcm(&pcm_tx, &transport).unwrap();
        assert_eq!(ledger.session_bytes.load(Ordering::Relaxed), 4);
        assert_eq!(ledger.utterance_frames.load(Ordering::Relaxed), 1);
        assert_eq!(ledger.utterance_audio_ms.load(Ordering::Relaxed), 80);
        assert_eq!(ledger.utterance_text_frames.load(Ordering::Relaxed), 1);
        let first = event_rx.try_recv().unwrap();
        assert_eq!(
            first["ttfa_ms"],
            json!(ledger.utterance_ttfa_ms.load(Ordering::Relaxed))
        );
        assert_eq!(first["frame_index"], json!(0));
        assert_eq!(first["byte_offset"], json!(0));

        // The router resets utterance counters only after this same drain contract.
        ledger.utterance_frames.store(0, Ordering::Relaxed);
        ledger.utterance_audio_ms.store(0, Ordering::Relaxed);
        ledger.utterance_text_frames.store(0, Ordering::Relaxed);
        pcm_tx.send(test_audio(1)).unwrap();
        drain_pcm(&pcm_tx, &transport).unwrap();
        let second = event_rx.try_recv().unwrap();
        assert_eq!(second["utterance"], json!(1));
        assert_eq!(second["frame_index"], json!(0));
        assert_eq!(second["byte_offset"], json!(4));
        assert_eq!(ledger.session_bytes.load(Ordering::Relaxed), 8);
        assert_eq!(ledger.utterance_frames.load(Ordering::Relaxed), 1);
        assert_eq!(ledger.utterance_audio_ms.load(Ordering::Relaxed), 80);
        assert_eq!(ledger.utterance_text_frames.load(Ordering::Relaxed), 1);
        assert_eq!(captured.0.lock().unwrap().len(), 8);

        drop(pcm_tx);
        transport.join_worker(writer, "test PCM writer").unwrap();
    }

    #[test]
    fn barge_in_discards_a_full_audio_backlog_at_the_next_wire_packet_boundary() {
        struct InterruptOnFlush {
            output: CapturedPackets,
            interrupt: CancellationToken,
        }

        impl Write for InterruptOnFlush {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.output.write(bytes)
            }

            fn flush(&mut self) -> std::io::Result<()> {
                // Barge-in while the first packet is in flight. It counts as
                // delivered; every other packet waiting from this turn does not.
                self.interrupt.cancel();
                self.output.flush()
            }
        }

        for (format, bytes, duration_ms, whole_frames) in [
            (TalkAudioFormat::S16le, 3840_u64, 80, 1),
            (TalkAudioFormat::Mulaw8Khz, 160, 20, 0),
        ] {
            let packet = || match format {
                TalkAudioFormat::S16le => AudioPacket::Pcm {
                    samples: vec![0.5; ftts_core::audio::SAMPLES_PER_FRAME],
                    frames: 1,
                },
                TalkAudioFormat::Mulaw8Khz => AudioPacket::Mulaw {
                    bytes: [0x80; MULAW_FRAME_SAMPLES],
                    samples: MULAW_FRAME_SAMPLES,
                },
            };
            let transport = Transport::new(Duration::from_secs(5));
            let (events, event_rx) = test_events(&transport, PCM_QUEUE_PACKETS + 2);
            let (pcm_tx, pcm_rx) = sync_channel(PCM_QUEUE_PACKETS);
            let mut sink = QueueSink {
                queue: pcm_tx.clone(),
                context: "test".to_owned(),
                utterance: 0,
                started: Instant::now(),
                first_sent: false,
                cancellation: CancellationToken::new(),
                transport: transport.clone(),
            };
            for _ in 0..PCM_QUEUE_PACKETS {
                sink.send_packet(packet()).unwrap();
            }

            let captured = CapturedPackets::default();
            let output = InterruptOnFlush {
                output: captured.clone(),
                interrupt: sink.cancellation.clone(),
            };
            let ledger = Arc::new(DeliveryLedger::default());
            let writer_ledger = Arc::clone(&ledger);
            let writer = transport.spawn_worker("test PCM writer", move || {
                pcm_writer_loop(
                    output,
                    pcm_rx,
                    events,
                    writer_ledger,
                    Arc::new(AtomicU64::new(0)),
                    "test-session".to_owned(),
                )
            });
            drain_pcm(&pcm_tx, &transport).unwrap();
            assert_eq!(ledger.session_bytes.load(Ordering::Relaxed), bytes);
            assert_eq!(
                ledger.utterance_frames.load(Ordering::Relaxed),
                whole_frames
            );
            assert_eq!(
                ledger.utterance_audio_ms.load(Ordering::Relaxed),
                duration_ms
            );
            assert_eq!(ledger.utterance_text_frames.load(Ordering::Relaxed), 1);
            let first = event_rx.try_recv().unwrap();
            assert_eq!(first["byte_offset"], 0);
            assert_eq!(first["bytes"], bytes);
            assert!(event_rx.try_recv().is_err());

            // Reuse the channel; the old token must not affect a fresh turn.
            sink.cancellation = CancellationToken::new();
            sink.utterance = 1;
            sink.first_sent = false;
            sink.send_packet(packet()).unwrap();
            drain_pcm(&pcm_tx, &transport).unwrap();
            let next = event_rx.try_recv().unwrap();
            assert_eq!(next["byte_offset"], bytes);
            assert_eq!(next["frame_index"], 0);
            assert_eq!(next["utterance"], 1);
            if format == TalkAudioFormat::Mulaw8Khz {
                assert_eq!(next["sample_index"], 0);
            }
            assert_eq!(captured.packets.lock().unwrap().len(), 2);
            assert_eq!(ledger.session_bytes.load(Ordering::Relaxed), 2 * bytes);
            drop(sink);
            drop(pcm_tx);
            transport.join_worker(writer, "test PCM writer").unwrap();
        }
    }

    #[test]
    fn client_cancel_before_the_terminal_receipt_wins_over_eos_but_preserves_failures() {
        let (active, _feed) = active_with_feed();
        let completed = || UtteranceOutcome::Complete {
            frames: 4,
            ttfa_ms: None,
            elapsed_ms: 1,
        };
        assert!(matches!(
            completed().at_receipt(Some(&active)),
            UtteranceOutcome::Complete { .. }
        ));
        active.cancellation.cancel();
        assert!(matches!(
            completed().at_receipt(Some(&active)),
            UtteranceOutcome::Cancelled
        ));
        assert!(matches!(
            UtteranceOutcome::Failed("codec error".into()).at_receipt(Some(&active)),
            UtteranceOutcome::Failed(_)
        ));
    }

    #[test]
    fn failed_pcm_write_never_acknowledges_delivery() {
        struct BrokenPcm;
        impl Write for BrokenPcm {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "closed PCM pipe",
                ))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let transport = Transport::new(Duration::from_secs(1));
        let (events, event_rx) = test_events(&transport, 8);
        let (pcm_tx, pcm_rx) = sync_channel(4);
        let ledger = Arc::new(DeliveryLedger::default());
        let writer_ledger = Arc::clone(&ledger);
        let writer = transport.spawn_worker("test PCM writer", move || {
            pcm_writer_loop(
                BrokenPcm,
                pcm_rx,
                events,
                writer_ledger,
                Arc::new(AtomicU64::new(0)),
                "test-session".to_owned(),
            )
        });
        pcm_tx.send(test_audio(0)).unwrap();
        assert!(drain_pcm(&pcm_tx, &transport).is_err());
        assert_eq!(ledger.session_bytes.load(Ordering::Relaxed), 0);
        assert_eq!(ledger.utterance_frames.load(Ordering::Relaxed), 0);
        assert!(event_rx.try_recv().is_err());
        assert!(transport.join_worker(writer, "test PCM writer").is_err());
    }

    #[test]
    fn stalled_audio_event_queue_prevents_a_successful_pcm_fence() {
        let transport = Transport::new(Duration::from_millis(30));
        let (events, event_rx) = test_events(&transport, 1);
        events.sender.send(serde_json::Map::new()).unwrap();
        let (pcm_tx, pcm_rx) = sync_channel(4);
        let ledger = Arc::new(DeliveryLedger::default());
        let writer_ledger = Arc::clone(&ledger);
        let writer = transport.spawn_worker("test PCM writer", move || {
            pcm_writer_loop(
                CapturedPcm::default(),
                pcm_rx,
                events,
                writer_ledger,
                Arc::new(AtomicU64::new(0)),
                "test-session".to_owned(),
            )
        });
        pcm_tx.send(test_audio(0)).unwrap();
        assert!(drain_pcm(&pcm_tx, &transport).is_err());
        assert!(transport.check().is_err());
        assert!(event_rx.try_recv().unwrap().is_empty());
        assert!(transport.join_worker(writer, "test PCM writer").is_err());
    }

    #[test]
    fn cancelling_a_full_pcm_queue_refuses_only_the_unaccepted_packet() {
        let transport = Transport::new(Duration::from_millis(30));
        let (pcm_tx, pcm_rx) = sync_channel(1);
        pcm_tx.send(test_audio(0)).unwrap();
        let cancellation = CancellationToken::new();
        cancellation.cancel();
        let mut sink = QueueSink {
            queue: pcm_tx,
            context: "test".to_owned(),
            utterance: 0,
            started: Instant::now(),
            first_sent: false,
            cancellation,
            transport: transport.clone(),
        };
        let error = sink.deliver(&[0.25], 1).unwrap_err();
        assert_eq!(error.exit_code(), FttsExitCode::Cancelled);
        assert!(!sink.first_sent);
        assert!(transport.check().is_ok());
        assert!(matches!(pcm_rx.try_recv(), Ok(PcmJob::Audio { .. })));
        assert!(pcm_rx.try_recv().is_err());
    }

    #[test]
    fn coalescable_events_may_drop_but_critical_event_stalls_poison_the_session() {
        let transport = Transport::new(Duration::from_millis(30));
        let (events, _event_rx) = test_events(&transport, 1);
        events.sender.send(serde_json::Map::new()).unwrap();
        let progress = SessionEvent::TextUnderrun.object("test-session", 0);
        emit(&events, progress, true).unwrap();
        assert!(transport.check().is_ok());
        let receipt = SessionEvent::SpeakComplete.object("test-session", 1);
        assert!(emit(&events, receipt, false).is_err());
        assert!(transport.check().is_err());
    }

    #[test]
    fn pending_sigint_is_not_lost_behind_a_full_input_queue() {
        let transport = Transport::new(Duration::from_secs(1));
        let (sender, receiver) = sync_channel(1);
        sender
            .send(RouterIn::Line("queued input".to_owned()))
            .unwrap();
        // The handler's try_send failed because the input queue was already full.
        assert!(matches!(
            sender.try_send(RouterIn::Sigint),
            Err(TrySendError::Full(_))
        ));
        let strikes = AtomicU32::new(1);
        assert!(matches!(
            next_router_message(&receiver, &mut None, &transport, &strikes).unwrap(),
            Some(RouterIn::Sigint)
        ));
        assert!(matches!(receiver.try_recv(), Ok(RouterIn::Line(_))));
    }
}

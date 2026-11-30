//! `ftts talk` — one long-lived session per conversation (bead frankentts-edz0).
//!
//! One process holds the warm model for a whole spoken exchange: NDJSON ops arrive on
//! stdin, schema-v2 events leave on stdout (the frozen `session_protocol` vocabulary),
//! and raw mono s16le 24 kHz PCM flows on a SEPARATE channel — `/dev/fd/3` when the
//! spawner inherited fd 3 open (Unix), else `--pcm-out <path|fifo>`. PCM never
//! interleaves with NDJSON anywhere; the audio channel carries one continuous
//! session-global byte stream, silence between utterances is the ABSENCE of writes,
//! and `audio` events' `byte_offset`/`bytes` are the cross-channel sequencing truth.
//!
//! # Thread topology (one parallel owner, bounded channels only)
//!
//! - **stdin reader**: line-oriented; parses and forwards ops to the router.
//! - **router (this thread)**: owns session state (contexts, the single active
//!   utterance) and is the only producer of lifecycle decisions. Ops touching the
//!   active utterance travel through the engine's bounded text feed / the cancel
//!   token; a `say` starting a new utterance becomes a job for the synthesis thread.
//! - **synthesis thread**: the single parallel owner — runs `synth::synthesize` per
//!   utterance over the shared warm [`LoadedModel`] (the int8 route is a process asset
//!   cached inside it), with the engine's continuation feed and a packet sink.
//! - **PCM writer**: consumes decoded packets, writes + flushes the audio channel,
//!   keeps the delivered-byte accounting, and emits `audio` events.
//! - **stdout writer**: the one owner of stdout, so NDJSON lines stay atomic.
//!
//! Text-feed backpressure never parks the control router: a full feed refuses the
//! chunk without changing its tail or token accounting, and the caller can retry.
//! Finishing an accepted text stream is a pending control, retried while the router
//! continues receiving cancellation. PCM/event delivery still requires the client
//! to drain both streams concurrently: blocking OS writes and the PCM drain fence
//! are not made interruptible by this text-feed policy. Coalescable event classes
//! (`progress`, `buffer`) are dropped under pressure.
//!
//! Statelessness: no transcript, no audio, no history is persisted anywhere; session
//! lifetime is the process. stdin EOF == `shutdown`. The resident daemon is never
//! consulted or spawned — this process IS the warm engine for its conversation.

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError, sync_channel};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::error::{FttsError, FttsExitCode};
use crate::session_protocol::{
    SessionEvent, SessionInput, read_session_input, utterance_seed, validate_session_op,
};
use crate::synth::{self, LoadedModel, PcmPacketSink};
use ftts_core::{
    BoundedSender, CancellationToken, SynthesisEvent, SynthesisRequest, TextControl, TextPreparer,
    TtsEngine, text_control_queue,
};

/// Interactive packet size: the session exists for conversation, so first audio must
/// not wait for a 4-frame packet (the profile contract, bead frankentts-6xcf).
const PACKET_FRAMES: usize = 1;
/// Capacity of the engine text feed. Excess chunks are refused for retry, keeping
/// the control router responsive rather than parking it behind a busy synthesizer.
const TEXT_FEED_CAPACITY: usize = 64;
/// Retry pending finish controls even when no further client operations arrive.
const ROUTER_POLL: Duration = Duration::from_millis(10);
/// Decoded packets in flight between the codec worker and the PCM writer (one frame
/// each under the interactive packet size — a small, deliberate delivery lead).
const PCM_QUEUE_PACKETS: usize = 32;
/// Event-line queue to the stdout owner.
const EVENT_QUEUE_LINES: usize = 256;

/// Work for the PCM writer: decoded packets, or a drain fence.
enum PcmJob {
    /// One decoded packet on its way to the audio channel.
    Audio {
        context: String,
        utterance: u64,
        samples: Vec<f32>,
        frames: usize,
        /// Set on the first packet of an utterance: milliseconds from synthesis start.
        ttfa_ms: Option<u64>,
    },
    /// A drain barrier: acknowledged only after every prior packet is written and
    /// accounted. The synthesis thread fences before reporting an utterance done, so
    /// the router's receipt (frames_delivered et al.) can never race the last write.
    Fence(SyncSender<()>),
}

/// Everything the router tracks per open context.
struct ContextState {
    speaker: Vec<f32>,
    seed: u64,
    utterances_started: u64,
    /// Withheld tail of the last `continue:true` chunk — never ends mid-word, so BPE
    /// cannot merge across a chunk seam (the producer half of the chunked==whole gate).
    tail: String,
}

/// The one in-flight utterance.
struct ActiveUtterance {
    context: String,
    utterance: u64,
    feed: BoundedSender<TextControl>,
    cancellation: CancellationToken,
    /// Target-token count admitted so far (initial text + accepted appends), for the
    /// truncation receipt.
    target_tokens: u64,
    /// The RAW target ids (pre-wrapper) fed so far: what the listener can actually
    /// hear, and what the spoken-prefix decode must draw from — the assistant wrapper
    /// is prompt scaffolding, never speech.
    target_ids: Vec<u32>,
    /// Whether the client has finished the stream; later appends are refused.
    text_finished: bool,
    /// A finish accepted by the router but not yet enqueued behind existing text.
    finish_pending: bool,
}

impl ActiveUtterance {
    /// Refuse a full feed without changing receipt bookkeeping. The caller likewise
    /// keeps its withheld tail until this returns true, so retrying cannot lose text.
    fn try_append(&mut self, raw: Vec<u32>, wrapped: Vec<u32>) -> Result<bool, FttsError> {
        if self.cancellation.is_cancelled() {
            return Err(FttsError::Cancelled("the utterance is ending".to_owned()));
        }
        if self.text_finished {
            return Err(FttsError::SessionTransport(
                "the utterance's text stream is already finished".to_owned(),
            ));
        }
        let prepared = ftts_core::PreparedText::new(
            wrapped,
            ftts_core::NormalizationTrace {
                mode: ftts_core::NormalizationMode::Verbatim,
                unicode_version: String::new(),
                changes: Vec::new(),
            },
        );
        match self.feed.try_send(TextControl::Append(prepared)) {
            Ok(()) => {
                self.target_tokens += raw.len() as u64;
                self.target_ids.extend_from_slice(&raw);
                Ok(true)
            }
            Err(TrySendError::Full(_)) => Ok(false),
            Err(TrySendError::Disconnected(_)) => Err(FttsError::SessionTransport(
                "the utterance stopped accepting text".to_owned(),
            )),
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
) -> Option<RouterIn> {
    loop {
        if let Some(utterance) = active.as_mut() {
            utterance.retry_finish();
        }
        match inbox.recv_timeout(ROUTER_POLL) {
            Ok(message) => return Some(message),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return None,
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
    text: String,
    normalization: ftts_core::NormalizationOptions,
    effective_seed: u64,
    speaker: Vec<f32>,
    feed_rx: ftts_core::BoundedReceiver<TextControl>,
    cancellation: CancellationToken,
}

/// Sink bridging the codec worker to the PCM writer queue.
struct QueueSink {
    queue: SyncSender<PcmJob>,
    context: String,
    utterance: u64,
    started: Instant,
    first_sent: bool,
}

impl PcmPacketSink for QueueSink {
    fn retain_pcm(&self) -> bool {
        false
    }

    fn deliver(&mut self, samples: &[f32], frames: usize) -> Result<(), FttsError> {
        let ttfa_ms = if self.first_sent {
            None
        } else {
            self.first_sent = true;
            Some(u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX))
        };
        self.queue
            .send(PcmJob::Audio {
                context: self.context.clone(),
                utterance: self.utterance,
                samples: samples.to_vec(),
                frames,
                ttfa_ms,
            })
            .map_err(|_| {
                FttsError::SessionTransport("the PCM writer stopped accepting packets".to_owned())
            })
    }
}

/// Shared counters the PCM writer maintains and the router reads for receipts.
struct DeliveryLedger {
    session_bytes: AtomicU64,
    /// Frames of the CURRENT utterance actually written to the audio channel.
    utterance_frames: AtomicU64,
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
            utterance_ttfa_ms: AtomicU64::new(u64::MAX),
        }
    }
}

/// Emit one event line to the stdout owner. Lifecycle events block (never dropped);
/// pass `coalescable` for progress-class events that may be shed under pressure.
fn emit(
    events: &SyncSender<String>,
    object: serde_json::Map<String, Value>,
    coalescable: bool,
) -> Result<(), FttsError> {
    let line = Value::Object(object).to_string();
    if coalescable {
        match events.try_send(line) {
            Ok(()) | Err(TrySendError::Full(_)) => Ok(()),
            Err(TrySendError::Disconnected(_)) => Err(FttsError::SessionTransport(
                "the event writer stopped".to_owned(),
            )),
        }
    } else {
        events
            .send(line)
            .map_err(|_| FttsError::SessionTransport("the event writer stopped".to_owned()))
    }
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

impl AudioChannel {
    fn write_all_flush(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        match self {
            Self::File(file) => {
                file.write_all(bytes)?;
                file.flush()
            }
        }
    }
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

/// Split `text` so the emitted head never ends mid-word: everything up to and
/// including the last whitespace goes out now, the trailing partial word is withheld
/// for the next chunk (or a flush). `continue:false` sends everything.
fn split_tail(text: &str) -> (&str, &str) {
    match text.rfind(char::is_whitespace) {
        // The whitespace goes WITH the tail: BPE attaches a space to the FOLLOWING
        // word ("Ġword"), so a head ending in space would tokenize the next chunk's
        // first word bare and diverge from the whole-text stream — the exact seam the
        // chunked==whole gate exists to catch (and did, live). Known residual: a run
        // of MULTIPLE whitespace characters at a chunk boundary can still split a
        // multi-space token; LLM sentence streams do not produce those, and the
        // chunked==whole gate is the tripwire if one ever matters.
        Some(at) => text.split_at(at),
        None => ("", text),
    }
}

/// Run one talk session to completion. Returns the process exit code.
/// Owns the process's real stdio: a session is inherently a live transport, its lock
/// types are `Send` (the background reader/writer threads need that), and injected
/// `dyn` handles would not be. The test surface is process-level e2e (the 7pgn
/// driver), same as the resident daemon.
pub fn run_talk(
    bundle: &synth::ModelBundle,
    pcm_out: Option<&PathBuf>,
    voices: &(dyn Fn(&str) -> Result<Vec<f32>, FttsError> + Sync),
    normalization: ftts_core::NormalizationOptions,
    default_context_seed: u64,
    language: ftts_core::SynthesisLanguage,
) -> Result<(), FttsError> {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut audio = open_audio_channel(pcm_out)?;
    // Eager load, announced by session_start: a conversation's first turn must not pay
    // the multi-second hydration silently. Memory-sensitive callers use one-shot `say`.
    let loaded = LoadedModel::load_with_human_progress(bundle)?;
    let engine = TtsEngine::from_process_environment()
        .map_err(|error| FttsError::Generic(format!("cannot start the engine: {error}")))?;
    let sid = session_id();

    let (event_tx, event_rx) = sync_channel::<String>(EVENT_QUEUE_LINES);
    let (router_tx, router_rx) = sync_channel::<RouterIn>(EVENT_QUEUE_LINES);
    let (pcm_tx, pcm_rx) = sync_channel::<PcmJob>(PCM_QUEUE_PACKETS);
    let (job_tx, job_rx) = sync_channel::<SpeakJob>(1);
    // SIGINT bridge: while this session lives, strikes arrive as RouterIn::Sigint
    // (cancel current utterance, settle receipt, exit 6). Disarmed on drop so a late
    // strike after teardown force-exits instead of messaging a dead router.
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
    let ledger = DeliveryLedger::default();
    let seq = AtomicU64::new(0);
    let next_seq = || seq.fetch_add(1, Ordering::Relaxed);

    std::thread::scope(|scope| -> Result<(), FttsError> {
        // --- stdout owner ---------------------------------------------------------
        // The owned `Stdout` handle is Send; its lock is taken INSIDE the thread (the
        // lock guards are deliberately !Send). One thread, one owner, atomic lines.
        let writer = scope.spawn(move || -> Result<(), FttsError> {
            let mut out = stdout.lock();
            while let Ok(line) = event_rx.recv() {
                writeln!(out, "{line}")
                    .and_then(|()| out.flush())
                    .map_err(|error| {
                        FttsError::SessionTransport(format!("cannot write events: {error}"))
                    })?;
            }
            Ok(())
        });

        // --- stdin reader ---------------------------------------------------------
        // DETACHED, not scope-joined: a client that sends `shutdown` while keeping
        // stdin open would otherwise pin the scope (and the process) on a blocked
        // read_line forever. The reader owns the process Stdin ('static), its sends
        // fail harmlessly once the router is gone, and process exit reaps it.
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
        let ledger_ref = &ledger;
        let audio_ref = &mut audio;
        let sid_pcm = sid.clone();
        let seq_ref = &seq;
        let pcm_writer = scope.spawn(move || -> Result<(), FttsError> {
            let mut frame_index_in_utterance: HashMap<(String, u64), u64> = HashMap::new();
            while let Ok(job) = pcm_rx.recv() {
                let PcmJob::Audio {
                    context,
                    utterance,
                    samples,
                    frames,
                    ttfa_ms,
                } = job
                else {
                    if let PcmJob::Fence(ack) = job {
                        let _ = ack.send(());
                    }
                    continue;
                };
                let mut bytes = Vec::with_capacity(samples.len() * 2);
                for sample in &samples {
                    bytes
                        .extend_from_slice(&ftts_core::audio::sample_to_i16(*sample).to_le_bytes());
                }
                let offset_before = ledger_ref.session_bytes.load(Ordering::Relaxed);
                // Audio first, accounting second, event last: the event stream can lag
                // audio, never the reverse.
                audio_ref.write_all_flush(&bytes).map_err(|error| {
                    FttsError::SessionTransport(format!("cannot write PCM: {error}"))
                })?;
                ledger_ref
                    .session_bytes
                    .fetch_add(bytes.len() as u64, Ordering::Relaxed);
                ledger_ref
                    .utterance_frames
                    .fetch_add(frames as u64, Ordering::Relaxed);
                if let Some(ttfa_ms) = ttfa_ms {
                    ledger_ref
                        .utterance_ttfa_ms
                        .store(ttfa_ms, Ordering::Relaxed);
                }
                let key = (context.clone(), utterance);
                let frame_index = frame_index_in_utterance.entry(key).or_insert(0);
                let mut event =
                    SessionEvent::Audio.object(&sid_pcm, seq_ref.fetch_add(1, Ordering::Relaxed));
                event.insert("context".to_owned(), json!(context));
                event.insert("utterance".to_owned(), json!(utterance));
                event.insert("byte_offset".to_owned(), json!(offset_before));
                event.insert("bytes".to_owned(), json!(bytes.len() as u64));
                event.insert("frames".to_owned(), json!(frames as u64));
                event.insert("frame_index".to_owned(), json!(*frame_index));
                if let Some(ttfa_ms) = ttfa_ms {
                    event.insert("ttfa_ms".to_owned(), json!(ttfa_ms));
                }
                *frame_index += frames as u64;
                emit(&pcm_events, event, false)?;
            }
            Ok(())
        });

        // --- synthesis thread -------------------------------------------------------
        let synth_events = event_tx.clone();
        let synth_router = router_tx.clone();
        let loaded_ref = &loaded;
        let engine_ref = &engine;
        let pcm_tx_synth = pcm_tx.clone();
        let sid_synth = sid.clone();
        let synthesis = scope.spawn(move || {
            while let Ok(job) = job_rx.recv() {
                let started = Instant::now();
                let mut start = SessionEvent::SpeakStart
                    .object(&sid_synth, seq_ref.fetch_add(1, Ordering::Relaxed));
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
                };
                // Underruns and stall receipts surface live from the engine's observer;
                // progress-class, so shed under pressure rather than blocking frames.
                let observer_state = Mutex::new(synth_events.clone());
                let observer_sid = sid_synth.clone();
                let observer_context = job.context.clone();
                let observer = move |event: SynthesisEvent| {
                    let SynthesisEvent::TextUnderrun { waited } = event else {
                        return;
                    };
                    let Ok(events) = observer_state.lock() else {
                        return;
                    };
                    let mut object = SessionEvent::TextUnderrun
                        .object(&observer_sid, seq_ref.fetch_add(1, Ordering::Relaxed));
                    object.insert("context".to_owned(), json!(observer_context));
                    object.insert(
                        "waited_ms".to_owned(),
                        json!(u64::try_from(waited.as_millis()).unwrap_or(u64::MAX)),
                    );
                    let _ = emit(&events, object, true);
                };
                let request = SynthesisRequest::new(job.text.clone())
                    .with_language(language)
                    .with_normalization_options(job.normalization.clone());
                let result = synth::synthesize(
                    loaded_ref,
                    engine_ref,
                    &request,
                    // Talk continuations require streaming x-vector assembly; ICL packs
                    // would be rejected by the generator mid-session, so talk stays on the
                    // embedding path until a continuation-capable ICL design lands.
                    &crate::synth::VoiceConditioning::XVector(job.speaker.clone()),
                    job.effective_seed,
                    &job.cancellation,
                    &observer,
                    PACKET_FRAMES,
                    Some(&job.feed_rx),
                    Some(&mut sink),
                );
                // Drain fence: every packet this utterance queued is written and
                // accounted before the router hears Done — receipts never race audio.
                let (fence_tx, fence_rx) = sync_channel::<()>(1);
                if pcm_tx_synth.send(PcmJob::Fence(fence_tx)).is_ok() {
                    let _ = fence_rx.recv();
                }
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
                if synth_router
                    .send(RouterIn::Done {
                        context: job.context,
                        utterance: job.utterance,
                        outcome,
                    })
                    .is_err()
                {
                    return;
                }
            }
        });

        // --- router (this thread) ---------------------------------------------------
        let result = route(
            &sid,
            &bundle.root.display().to_string(),
            &engine,
            &loaded,
            &normalization,
            voices,
            default_context_seed,
            &router_rx,
            &event_tx,
            &job_tx,
            &pcm_tx,
            &ledger,
            &next_seq,
        );

        // Shutdown order: close the job queue (synthesis exits), then PCM, then events.
        drop(job_tx);
        drop(pcm_tx);
        synthesis.join().expect("synthesis thread");
        pcm_writer.join().expect("pcm writer")?;
        drop(event_tx);
        writer.join().expect("stdout owner")?;
        result
    })
}

/// The router loop: session state and the op vocabulary.
#[allow(clippy::too_many_arguments)]
fn route(
    sid: &str,
    model_label: &str,
    _engine: &TtsEngine,
    loaded: &LoadedModel,
    normalization: &ftts_core::NormalizationOptions,
    voices: &dyn Fn(&str) -> Result<Vec<f32>, FttsError>,
    default_context_seed: u64,
    inbox: &Receiver<RouterIn>,
    events: &SyncSender<String>,
    jobs: &SyncSender<SpeakJob>,
    _pcm: &SyncSender<PcmJob>,
    ledger: &DeliveryLedger,
    next_seq: &dyn Fn() -> u64,
) -> Result<(), FttsError> {
    let mut contexts: HashMap<String, ContextState> = HashMap::new();
    let mut active: Option<ActiveUtterance> = None;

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
    start.insert(
        "pcm".to_owned(),
        json!({"format": "s16le", "rate": 24_000, "channels": 1}),
    );
    start.insert("pid".to_owned(), json!(std::process::id()));
    emit(events, start, false)?;

    let error_event = |kind: &str, message: String, remediation: &str, seq: u64| {
        let mut object = SessionEvent::SessionError.object(sid, seq);
        object.insert("kind".to_owned(), json!(kind));
        object.insert("message".to_owned(), json!(message));
        object.insert("remediation".to_owned(), json!(remediation));
        object
    };

    // Set when a SIGINT strike ends the session: the loop exits through the same
    // SessionEnd path as EOF, but the caller must surface exit code 6.
    let mut sigint_exit = false;
    while let Some(message) = next_router_message(inbox, &mut active) {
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
                // EOF == shutdown: cancel anything in flight, EMIT ITS RECEIPT, then end.
                if let Some(state) = active.take() {
                    state.cancellation.cancel();
                    settle_utterance(sid, loaded, &state, inbox, events, ledger, next_seq)?;
                }
                break;
            }
            RouterIn::Sigint => {
                // Strike one: the `cancel`-op contract plus session end — partial audio
                // stays delivered, the cancelled utterance gets its speak_cancelled
                // receipt, and the process exits 6 (strike two never reaches the router;
                // the handler force-exits). Mirrors the `say` SIGINT contract.
                if let Some(state) = active.take() {
                    state.cancellation.cancel();
                    settle_utterance(sid, loaded, &state, inbox, events, ledger, next_seq)?;
                }
                sigint_exit = true;
                break;
            }
            RouterIn::Done {
                context,
                utterance,
                outcome,
            } => {
                let state = active.take();
                let receipt = finish_utterance(
                    sid,
                    loaded,
                    state.as_ref(),
                    &context,
                    utterance,
                    outcome,
                    ledger,
                    next_seq,
                );
                emit(events, receipt, false)?;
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

                match op.as_str() {
                    "shutdown" => {
                        if let Some(ack) = maybe_ack(&next_seq) {
                            emit(events, ack, false)?;
                        }
                        if let Some(state) = active.take() {
                            state.cancellation.cancel();
                            settle_utterance(sid, loaded, &state, inbox, events, ledger, next_seq)?;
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
                        let voice = value
                            .get("voice")
                            .and_then(Value::as_str)
                            .unwrap_or("matt")
                            .to_owned();
                        let seed = value
                            .get("seed")
                            .and_then(Value::as_u64)
                            .unwrap_or(default_context_seed);
                        match voices(&voice) {
                            Ok(speaker) => {
                                contexts.insert(
                                    context_name.clone(),
                                    ContextState {
                                        speaker,
                                        seed,
                                        utterances_started: 0,
                                        tail: String::new(),
                                    },
                                );
                                if let Some(ack) = maybe_ack(&next_seq) {
                                    emit(events, ack, false)?;
                                }
                                let mut object = SessionEvent::ContextOpen.object(sid, next_seq());
                                object.insert("context".to_owned(), json!(context_name));
                                object.insert("voice".to_owned(), json!(voice));
                                object.insert("seed".to_owned(), json!(seed));
                                emit(events, object, false)?;
                            }
                            Err(error) => emit(
                                events,
                                error_event(
                                    "voice",
                                    error.to_string(),
                                    "name a preset, a .spk file, or a voice card image",
                                    next_seq(),
                                ),
                                false,
                            )?,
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
                        contexts.remove(&context_name);
                        if let Some(ack) = maybe_ack(&next_seq) {
                            emit(events, ack, false)?;
                        }
                        let mut object = SessionEvent::ContextClosed.object(sid, next_seq());
                        object.insert("context".to_owned(), json!(context_name));
                        emit(events, object, false)?;
                    }
                    "cancel" => {
                        match &active {
                            Some(utterance) if utterance.context == context_name => {
                                utterance.cancellation.cancel();
                                // The withheld tail belonged to the utterance being
                                // killed; leaking it into the NEXT say would prepend a
                                // fragment of the interrupted turn to the new reply.
                                if let Some(state) = contexts.get_mut(&context_name) {
                                    state.tail.clear();
                                }
                                if let Some(ack) = maybe_ack(&next_seq) {
                                    emit(events, ack, false)?;
                                }
                                // The receipt follows via Done{Cancelled}.
                            }
                            _ => emit(
                                events,
                                error_event(
                                    "idle",
                                    format!("context {context_name} has no active utterance"),
                                    "cancel targets the currently speaking context",
                                    next_seq(),
                                ),
                                false,
                            )?,
                        }
                    }
                    "flush" => match (&mut active, contexts.get_mut(&context_name)) {
                        (Some(utterance), Some(state)) if utterance.context == context_name => {
                            let append = if state.tail.is_empty() {
                                Ok(true)
                            } else {
                                send_append(loaded, normalization, utterance, &state.tail)
                            };
                            if let Some((kind, message, remediation)) = append_refusal(append) {
                                emit(
                                    events,
                                    error_event(kind, message, remediation, next_seq()),
                                    false,
                                )?;
                                continue;
                            }
                            state.tail.clear();
                            utterance.request_finish();
                            if let Some(ack) = maybe_ack(&next_seq) {
                                emit(events, ack, false)?;
                            }
                        }
                        _ => emit(
                            events,
                            error_event(
                                "idle",
                                format!("context {context_name} has no open utterance to flush"),
                                "flush ends the text stream of the active utterance",
                                next_seq(),
                            ),
                            false,
                        )?,
                    },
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
                                let combined = format!("{}{}", state.tail, text);
                                let (head, tail) = if keep_open {
                                    split_tail(&combined)
                                } else {
                                    (combined.as_str(), "")
                                };
                                let append = if head.is_empty() {
                                    Ok(true)
                                } else {
                                    send_append(loaded, normalization, utterance, head)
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
                                let combined = format!("{}{}", state.tail, text);
                                state.tail.clear();
                                let (head_owned, tail) = if keep_open {
                                    let (head, tail) = split_tail(&combined);
                                    (head.to_owned(), tail.to_owned())
                                } else {
                                    (combined.clone(), String::new())
                                };
                                if head_owned.trim().is_empty() {
                                    // Nothing speakable yet: hold everything.
                                    state.tail = combined;
                                    if let Some(ack) = maybe_ack(&next_seq) {
                                        emit(events, ack, false)?;
                                    }
                                    continue;
                                }
                                state.tail = tail;
                                // Tokenize FIRST: a refused text must not burn an
                                // utterance index or kill the session (kind "input").
                                let target_ids =
                                    match chunk_target_ids(loaded, &head_owned, normalization) {
                                        Ok((raw, _)) => raw,
                                        Err(error) => {
                                            emit(
                                                events,
                                                error_event(
                                                    "input",
                                                    error.to_string(),
                                                    "fix the text; the context is unharmed",
                                                    next_seq(),
                                                ),
                                                false,
                                            )?;
                                            continue;
                                        }
                                    };
                                let utterance_index = state.utterances_started;
                                state.utterances_started += 1;
                                let effective_seed = value
                                    .get("seed")
                                    .and_then(Value::as_u64)
                                    .unwrap_or_else(|| utterance_seed(state.seed, utterance_index));
                                let (feed_tx, feed_rx) = text_control_queue(TEXT_FEED_CAPACITY)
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
                                    target_tokens: target_ids.len() as u64,
                                    target_ids,
                                    text_finished: false,
                                    finish_pending: false,
                                };
                                if !keep_open {
                                    utterance.request_finish();
                                }
                                ledger.utterance_frames.store(0, Ordering::Relaxed);
                                ledger.utterance_ttfa_ms.store(u64::MAX, Ordering::Relaxed);
                                jobs.send(SpeakJob {
                                    context: context_name.clone(),
                                    utterance: utterance_index,
                                    text: head_owned,
                                    normalization: normalization.clone(),
                                    effective_seed,
                                    speaker: state.speaker.clone(),
                                    feed_rx,
                                    cancellation,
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
    loaded: &LoadedModel,
    text: &str,
    normalization: &ftts_core::NormalizationOptions,
) -> Result<(Vec<u32>, Vec<u32>), FttsError> {
    let prepared = loaded
        .shared_tokenizer()
        .prepare(text, normalization)
        .map_err(|error| FttsError::Input(format!("text preparation failed: {error}")))?;
    let wrapped =
        ftts_model_qwen::checkpoint::TalkerCheckpoint::wrap_target_ids(&prepared.token_ids);
    Ok((prepared.token_ids, wrapped))
}

/// Try one already-hygienic chunk without parking the control router.
/// False means the feed is full and neither text nor bookkeeping changed.
fn send_append(
    loaded: &LoadedModel,
    normalization: &ftts_core::NormalizationOptions,
    utterance: &mut ActiveUtterance,
    chunk: &str,
) -> Result<bool, FttsError> {
    let (raw, wrapped) = chunk_target_ids(loaded, chunk, normalization)?;
    utterance.try_append(raw, wrapped)
}

/// Build the terminal receipt for an utterance and clear the active slot.
#[allow(clippy::too_many_arguments)]
fn finish_utterance(
    sid: &str,
    loaded: &LoadedModel,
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
            let mut object = SessionEvent::SpeakCancelled.object(sid, next_seq());
            object.insert("context".to_owned(), json!(context));
            object.insert("utterance".to_owned(), json!(utterance));
            object.insert("frames_delivered".to_owned(), json!(frames_delivered));
            object.insert("audio_ms".to_owned(), json!(frames_delivered * 80));
            let (spoken_tokens, spoken_text) = state
                .map(|active| spoken_prefix(loaded, active, frames_delivered))
                .unwrap_or((0, String::new()));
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
    loaded: &LoadedModel,
    active: &ActiveUtterance,
    frames_delivered: u64,
) -> (u64, String) {
    // `target_ids` are the RAW target ids (wrapper scaffolding excluded at capture).
    // Conservative rule: cap at delivered frames, never exceed the ids actually fed —
    // and per the documented semantics this is a consumed-text UPPER BOUND on speech.
    let tokens = frames_delivered.min(active.target_tokens);
    let take = usize::try_from(tokens).unwrap_or(usize::MAX);
    let prefix_ids: Vec<u32> = active.target_ids.iter().copied().take(take).collect();
    let text = loaded
        .shared_tokenizer()
        .decode(&prefix_ids)
        .unwrap_or_default()
        .trim_end_matches(char::REPLACEMENT_CHARACTER)
        .to_owned();
    (tokens, text)
}

/// Wait out a cancelled utterance during shutdown and emit its terminal receipt — the
/// orchestrator's transcript truncation depends on it even when the session is ending.
fn settle_utterance(
    sid: &str,
    loaded: &LoadedModel,
    state: &ActiveUtterance,
    inbox: &Receiver<RouterIn>,
    events: &SyncSender<String>,
    ledger: &DeliveryLedger,
    next_seq: &dyn Fn() -> u64,
) -> Result<(), FttsError> {
    while let Ok(message) = inbox.recv() {
        if let RouterIn::Done {
            context,
            utterance,
            outcome,
        } = message
            && context == state.context
            && utterance == state.utterance
        {
            let receipt = finish_utterance(
                sid,
                loaded,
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
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn active_with_feed() -> (ActiveUtterance, ftts_core::BoundedReceiver<TextControl>) {
        let (feed, receiver) = text_control_queue(1).expect("bounded text feed");
        (
            ActiveUtterance {
                context: "test".to_owned(),
                utterance: 0,
                feed,
                cancellation: CancellationToken::new(),
                target_tokens: 1,
                target_ids: vec![10],
                text_finished: false,
                finish_pending: false,
            },
            receiver,
        )
    }

    #[test]
    fn full_text_feed_refuses_without_inflating_receipts_and_accepts_a_retry() {
        let (mut active, receiver) = active_with_feed();
        assert!(active.try_append(vec![12], vec![312]).unwrap());
        assert!(!active.try_append(vec![13, 14], vec![313, 314]).unwrap());
        assert_eq!(active.target_ids, [10, 12]);
        assert_eq!(active.target_tokens, 2);
        let Some(TextControl::Append(first)) = receiver.try_next().unwrap() else {
            panic!("first accepted append");
        };
        assert_eq!(first.token_ids, [312]);

        assert!(active.try_append(vec![13, 14], vec![313, 314]).unwrap());
        assert_eq!(active.target_ids, [10, 12, 13, 14]);
        assert_eq!(active.target_tokens, 4);
        let Some(TextControl::Append(second)) = receiver.try_next().unwrap() else {
            panic!("retried append");
        };
        assert_eq!(second.token_ids, [313, 314]);
        assert!(receiver.try_next().unwrap().is_none());
    }

    #[test]
    fn pending_finish_follows_accepted_text_exactly_once() {
        let (mut active, receiver) = active_with_feed();
        assert!(active.try_append(vec![12], vec![312]).unwrap());
        active.request_finish();
        active.request_finish();
        assert!(active.text_finished);
        assert!(active.finish_pending);
        assert!(active.try_append(vec![13], vec![313]).is_err());
        assert_eq!(active.target_ids, [10, 12]);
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
            let (mut utterance, receiver) = active_with_feed();
            assert!(utterance.try_append(vec![12], vec![312]).unwrap());
            utterance.request_finish();
            let cancellation = utterance.cancellation.clone();
            let mut active = Some(utterance);
            let (inbox_tx, inbox_rx) = sync_channel(1);
            inbox_tx.send(RouterIn::Sigint).unwrap();

            assert!(matches!(
                next_router_message(&inbox_rx, &mut active),
                Some(RouterIn::Sigint)
            ));
            cancellation.cancel();
            let utterance = active.as_mut().unwrap();
            utterance.retry_finish();
            assert!(!utterance.finish_pending);
            assert!(utterance.try_append(vec![13], vec![313]).is_err());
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
        let (mut active, receiver) = active_with_feed();
        let cancellation = active.cancellation.clone();
        drop(receiver);
        assert!(active.try_append(vec![12], vec![312]).is_err());
        assert_eq!(active.target_tokens, 1);
        assert_eq!(active.target_ids, [10]);
        active.request_finish();
        assert!(!active.finish_pending);
        assert!(!cancellation.is_cancelled());
        drop(active);
        assert!(cancellation.is_cancelled());
    }
}

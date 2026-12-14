//! One resident model owner, independent of connection parsing and socket writes.
//!
//! The default keeps the established singleton synthesis path and its ICL caches.
//! An explicit multi-stream configuration admits dynamic native rows under one
//! engine lease. Neither path retains complete audio or waits on a client socket.

use std::collections::{BTreeMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use ftts_core::batching::{BatchSchedulerConfig, BatchingPolicy, StreamId, StreamStatus};
use ftts_core::{
    CancellationToken, GenerationError, LivePcmCompletion, NormalizationMode, NormalizationTrace,
    PreparedText, SynthesisLanguage, TtsEngine, UtteranceStart,
};
use serde_json::{Value, json};

use super::serving::{Job, ReplySink, ServingConfig, Shared};
use super::{
    LiveRequest, artifact_stamp, control, process_math_mode, remove_state_if_ours, state_path,
};
use crate::error::FttsError;
use crate::synth::{
    self, LoadedModel, ModelBundle, PcmPacketSink, QwenLiveContext, SynthesizedAudio,
};

const OWNER_POLL: Duration = Duration::from_millis(100);
const TEXT_POLL: Duration = Duration::from_millis(5);

struct Resident {
    model: LoadedModel,
    engine: TtsEngine,
    stamp: (u64, u64),
}

/// Hydrate only after an eligible request's stream header has entered its bounded
/// writer queue. Queue deadlines therefore cover waiting for capacity, not a cold
/// model load that has already started on that request's behalf.
pub(super) fn run(
    receiver: &Receiver<Job>,
    bundle: &ModelBundle,
    port: u16,
    idle: Duration,
    config: ServingConfig,
    shared: &Shared,
) -> Result<(), FttsError> {
    let mut last_activity = Instant::now();
    loop {
        let Some(mut first) = wait_job(receiver, idle, &mut last_activity, config, shared) else {
            return Ok(());
        };
        if shared.stopping.load(Ordering::Acquire) {
            refuse_stopping(first);
            refuse_inbox(receiver, config, shared);
            return Ok(());
        }
        if shared.retiring.load(Ordering::Acquire) {
            refuse_retiring(first);
            refuse_inbox(receiver, config, shared);
            return Ok(());
        }
        if let Some(error) = queued_error(&first, false, config.queue_timeout) {
            first.reply.fail(error);
            continue;
        }
        if let Err(error) = begin_reply(&mut first.reply, &first.request) {
            first.reply.fail(error);
            continue;
        }
        let loaded = catch_unwind(AssertUnwindSafe(|| {
            let stamp = artifact_stamp(bundle);
            let engine = TtsEngine::from_process_environment().map_err(synth::engine_error)?;
            let model = LoadedModel::load_with_checkpoint(bundle, &|| {
                if shared.stopping.load(Ordering::Acquire)
                    || shared.retiring.load(Ordering::Acquire)
                {
                    return Err(ftts_core::EngineError::Cancelled);
                }
                first.cancellation.checkpoint()
            })?;
            Ok::<_, FttsError>(Resident {
                model,
                engine,
                stamp,
            })
        }));
        let resident = match loaded {
            Ok(Ok(resident)) => resident,
            Ok(Err(error)) => {
                first.reply.fail(error);
                continue;
            }
            Err(_) => {
                first.reply.fail(owner_panic());
                continue;
            }
        };
        return if config.max_streams == 1 && !first.request.live_text {
            run_serial(
                receiver, bundle, port, idle, config, shared, &resident, first,
            )
        } else {
            run_live(
                receiver, bundle, port, idle, config, shared, &resident, first,
            )
        };
    }
}

fn owner_panic() -> FttsError {
    FttsError::Generic("resident synthesis panicked; request state was discarded".into())
}

fn queued_error(job: &Job, begun: bool, timeout: Duration) -> Option<FttsError> {
    if let Some(error) = job.controls.as_ref().and_then(control::Inbox::take_failure) {
        Some(error)
    } else if job.cancellation.is_cancelled() {
        Some(FttsError::Cancelled(
            "resident request cancelled while queued".into(),
        ))
    } else if !begun && job.received.elapsed() >= timeout {
        Some(queue_timeout_error())
    } else {
        None
    }
}

fn queue_timeout_error() -> FttsError {
    FttsError::BudgetTimeout("resident request expired while waiting for model capacity".into())
}

fn begin_reply(reply: &mut ReplySink, request: &LiveRequest) -> Result<(), FttsError> {
    if request.talk {
        reply.begin_talk(request.synthesis.language, request.live_text)
    } else {
        reply.begin(request.synthesis.language)
    }
}

fn validate_tokenizer(request: &LiveRequest, fingerprint: &[u8; 32]) -> Result<(), FttsError> {
    if !request.talk {
        return Ok(());
    }
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let matches = request.tokenizer_sha256.as_ref().is_some_and(|digest| {
        digest.len() == 64
            && digest
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .zip(fingerprint)
                .all(|(digits, byte)| {
                    digits[0].to_ascii_lowercase() == HEX[usize::from(byte >> 4)]
                        && digits[1].to_ascii_lowercase() == HEX[usize::from(byte & 15)]
                })
    });
    if matches {
        Ok(())
    } else {
        Err(FttsError::Input("resident tokenizer differs from the talk client; restart the resident daemon with the same tokenizer".into()))
    }
}

fn refuse_retiring(mut job: Job) {
    // No audio has been generated for this request. A transport-shaped stale
    // response permits the client to retry with the current artifact inline.
    job.reply.finish(json!({
        "ok": false,
        "kind": "stale",
        "message": "resident daemon is retiring; retry with the current model",
    }));
}

fn refuse_stopping(mut job: Job) {
    job.cancellation.cancel();
    job.reply
        .fail(FttsError::Cancelled("resident daemon is stopping".into()));
}

fn refuse_inbox(receiver: &Receiver<Job>, config: ServingConfig, shared: &Shared) {
    // At most this many connection slots can own requests. Bound each drain even
    // if another connection finishes and a new reader races the shutdown flag.
    for job in receiver.try_iter().take(config.max_connections) {
        if shared.stopping.load(Ordering::Acquire) {
            refuse_stopping(job);
        } else {
            refuse_retiring(job);
        }
    }
}

fn wait_job(
    receiver: &Receiver<Job>,
    idle: Duration,
    last_activity: &mut Instant,
    config: ServingConfig,
    shared: &Shared,
) -> Option<Job> {
    loop {
        if shared.stopping.load(Ordering::Acquire) {
            refuse_inbox(receiver, config, shared);
            return None;
        }
        if shared.retiring.load(Ordering::Acquire) {
            refuse_inbox(receiver, config, shared);
            return None;
        }
        // A connection may still be draining an already finished reply. Keep the
        // daemon alive until that bounded writer completes or times out.
        if shared.connections.load(Ordering::Acquire) > 0 {
            *last_activity = Instant::now();
        }
        match receiver.try_recv() {
            Ok(job) => {
                *last_activity = Instant::now();
                return Some(job);
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => return None,
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
        if last_activity.elapsed() >= idle {
            return None;
        }
        match receiver.recv_timeout(OWNER_POLL.min(idle.saturating_sub(last_activity.elapsed()))) {
            Ok(job) => {
                *last_activity = Instant::now();
                return Some(job);
            }
            Err(RecvTimeoutError::Disconnected) => return None,
            Err(RecvTimeoutError::Timeout) => {}
        }
    }
}

fn retire_changed(bundle: &ModelBundle, port: u16, resident: &Resident, shared: &Shared) -> bool {
    if shared.retiring.load(Ordering::Acquire) {
        return true;
    }
    if artifact_stamp(bundle) != resident.stamp {
        shared.retiring.store(true, Ordering::Release);
        if let Some(path) = state_path(&bundle.root) {
            remove_state_if_ours(&path, port);
        }
    }
    shared.retiring.load(Ordering::Acquire)
}

struct SerialSink<'a>(&'a mut ReplySink);

impl PcmPacketSink for SerialSink<'_> {
    fn retain_pcm(&self) -> bool {
        false
    }

    fn deliver(&mut self, pcm: &[f32], frames: usize) -> Result<(), FttsError> {
        self.0.packet(pcm, frames)
    }
}

fn successful_reply(audio: &SynthesizedAudio, samples: u64) -> Value {
    json!({
        "ok": true,
        "language": audio.language.as_str(),
        "math_mode": process_math_mode(),
        "samples": samples,
        "frames": audio.frames,
        "stop_reason": audio.stop_reason.as_str(),
        "frame_limit": audio.frame_limit,
        "prepared_token_count": audio.prepared_token_count,
        "utterance_start": match audio.utterance_start {
            ftts_core::UtteranceStart::Fresh => "fresh",
            ftts_core::UtteranceStart::Continuation => "continuation",
        },
        "ttfa_ms": audio.ttfa.map(|time| u64::try_from(time.as_millis()).unwrap_or(u64::MAX)),
    })
}

#[allow(clippy::too_many_arguments)]
fn run_serial(
    receiver: &Receiver<Job>,
    bundle: &ModelBundle,
    port: u16,
    idle: Duration,
    config: ServingConfig,
    shared: &Shared,
    resident: &Resident,
    first: Job,
) -> Result<(), FttsError> {
    let mut pending = Some(first);
    let mut last_activity = Instant::now();
    loop {
        let (mut job, begun) = match pending.take() {
            Some(first) => (first, true),
            None => {
                let Some(job) = wait_job(receiver, idle, &mut last_activity, config, shared) else {
                    return Ok(());
                };
                (job, false)
            }
        };
        if shared.stopping.load(Ordering::Acquire) {
            refuse_stopping(job);
            refuse_inbox(receiver, config, shared);
            return Ok(());
        }
        if retire_changed(bundle, port, resident, shared) {
            refuse_retiring(job);
            refuse_inbox(receiver, config, shared);
            return Ok(());
        }
        if let Some(error) = queued_error(&job, begun, config.queue_timeout) {
            job.reply.fail(error);
            continue;
        }
        if let Err(error) = validate_tokenizer(
            &job.request,
            resident.model.shared_tokenizer().fingerprint(),
        ) {
            job.reply.fail(error);
            continue;
        }
        if let Err(error) = begin_reply(&mut job.reply, &job.request) {
            job.reply.fail(error);
            continue;
        }
        // A continuation needs a live native row even at singleton capacity.
        // Keep the already hydrated model and its one owner; subsequent arrivals
        // can share the same session without constructing a second engine.
        if job.request.live_text {
            return run_live(receiver, bundle, port, idle, config, shared, resident, job);
        }
        let rendered = catch_unwind(AssertUnwindSafe(|| {
            synth::synthesize(
                &resident.model,
                &resident.engine,
                &job.request.synthesis,
                &job.request.voice,
                job.request.seed,
                &job.cancellation,
                &|_event: ftts_core::SynthesisEvent| {},
                usize::from(job.request.packet_frames),
                None,
                Some(&mut SerialSink(&mut job.reply)),
            )
        }));
        if let Some(error) = job.controls.as_ref().and_then(control::Inbox::take_failure) {
            job.reply.fail(error);
        } else {
            match rendered {
                Ok(Ok(audio)) => job
                    .reply
                    .finish(successful_reply(&audio, job.reply.samples())),
                Ok(Err(error)) => job.reply.fail(error),
                Err(_) => job.reply.fail(owner_panic()),
            }
        }
        last_activity = Instant::now();
    }
}

struct QueuedJob {
    job: Job,
    begun: bool,
    // A standalone-valid row can fit only after at least one active peer retires.
    retry_below: Option<usize>,
}

impl QueuedJob {
    fn new(job: Job, begun: bool) -> Self {
        Self {
            job,
            begun,
            retry_below: None,
        }
    }
}

struct ActiveJob {
    reply: ReplySink,
    cancellation: CancellationToken,
    language: SynthesisLanguage,
    seed: u64,
    started: Instant,
    ttfa: Option<Duration>,
    controls: Option<control::Inbox>,
    normalization: NormalizationMode,
}

#[derive(Default)]
struct LiveJobs {
    pending: VecDeque<QueuedJob>,
    // Keep this outside the unwind boundary so a panic during prefill still gets
    // one explicit terminal failure, without retaining a partially built row.
    admitting: Option<QueuedJob>,
    active: BTreeMap<StreamId, ActiveJob>,
}

impl LiveJobs {
    fn collect(&mut self, receiver: &Receiver<Job>, limit: usize) {
        let room = limit.saturating_sub(self.pending.len() + self.active.len());
        for job in receiver.try_iter().take(room) {
            self.pending.push_back(QueuedJob::new(job, false));
        }
    }

    fn expire_pending(&mut self, timeout: Duration) {
        self.pending.retain_mut(|queued| {
            if let Some(error) = queued_error(&queued.job, queued.begun, timeout) {
                queued.job.reply.fail(error);
                false
            } else {
                true
            }
        });
    }

    fn refuse_pending(&mut self, stopping: bool) {
        for queued in self.pending.drain(..).chain(self.admitting.take()) {
            if stopping {
                refuse_stopping(queued.job);
            } else {
                refuse_retiring(queued.job);
            }
        }
    }

    fn fail_active(&mut self, message: &str) {
        if let Some(mut queued) = self.admitting.take() {
            queued.job.cancellation.cancel();
            queued.job.reply.fail(FttsError::Generic(message.into()));
        }
        for (_, mut active) in std::mem::take(&mut self.active) {
            active.cancellation.cancel();
            active.reply.fail(FttsError::Generic(message.into()));
        }
    }
}

type LivePacketCallback<'a> =
    dyn FnMut(StreamId, &[f32], usize) -> Result<(), GenerationError> + 'a;

/// Only the owner-loop operations, so the same arrival/output glue can be driven
/// by the real core scheduler with small deterministic model fixtures in tests.
trait LiveSession {
    fn try_admit(
        &mut self,
        request: &synth::BatchSynthesisRequest<'_>,
        start_mode: UtteranceStart,
        before_prefill: impl FnOnce() -> Result<(), FttsError>,
    ) -> Result<Option<StreamId>, FttsError>;
    fn append_prepared(
        &mut self,
        id: StreamId,
        prepared: &PreparedText,
    ) -> Result<usize, FttsError>;
    fn finish_text(&mut self, id: StreamId) -> Result<(), FttsError>;
    fn stream_prepared_token_count(&self, id: StreamId) -> Option<u64>;
    fn stream_status(&self, id: StreamId) -> Option<StreamStatus>;
    fn step(
        &mut self,
        consume: &mut LivePacketCallback<'_>,
    ) -> Result<Vec<LivePcmCompletion>, FttsError>;
    fn cancel(&mut self, id: StreamId) -> Option<LivePcmCompletion>;
    fn stream_count(&self) -> usize;
    fn is_empty(&self) -> bool;
}

impl LiveSession for synth::QwenLiveSession<'_, '_> {
    fn try_admit(
        &mut self,
        request: &synth::BatchSynthesisRequest<'_>,
        start_mode: UtteranceStart,
        before_prefill: impl FnOnce() -> Result<(), FttsError>,
    ) -> Result<Option<StreamId>, FttsError> {
        self.try_admit_with_start(request, start_mode, before_prefill)
    }

    fn append_prepared(
        &mut self,
        id: StreamId,
        prepared: &PreparedText,
    ) -> Result<usize, FttsError> {
        synth::QwenLiveSession::append_prepared(self, id, prepared)
    }

    fn finish_text(&mut self, id: StreamId) -> Result<(), FttsError> {
        synth::QwenLiveSession::finish_text(self, id)
    }

    fn stream_prepared_token_count(&self, id: StreamId) -> Option<u64> {
        synth::QwenLiveSession::stream_prepared_token_count(self, id)
    }

    fn stream_status(&self, id: StreamId) -> Option<StreamStatus> {
        synth::QwenLiveSession::stream_status(self, id)
    }

    fn step(
        &mut self,
        consume: &mut LivePacketCallback<'_>,
    ) -> Result<Vec<LivePcmCompletion>, FttsError> {
        synth::QwenLiveSession::step(self, consume)
    }

    fn cancel(&mut self, id: StreamId) -> Option<LivePcmCompletion> {
        synth::QwenLiveSession::cancel(self, id)
    }

    fn stream_count(&self) -> usize {
        synth::QwenLiveSession::stream_count(self)
    }

    fn is_empty(&self) -> bool {
        synth::QwenLiveSession::is_empty(self)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_live(
    receiver: &Receiver<Job>,
    bundle: &ModelBundle,
    port: u16,
    idle: Duration,
    config: ServingConfig,
    shared: &Shared,
    resident: &Resident,
    first: Job,
) -> Result<(), FttsError> {
    let mut jobs = LiveJobs::default();
    jobs.pending.push_back(QueuedJob::new(first, true));
    loop {
        let mut session_started = false;
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let context = QwenLiveContext::new(&resident.model);
            let mut session = context.session(
                &resident.engine,
                BatchSchedulerConfig {
                    max_admitted_streams: config.max_streams,
                    policy: BatchingPolicy::Throughput {
                        max_batch_size: config.max_streams,
                        queue_delay: config.queue_delay,
                    },
                    ..Default::default()
                },
            )?;
            session_started = true;
            drive_live(
                &mut session,
                &mut jobs,
                receiver,
                idle,
                config,
                shared,
                resident.model.shared_tokenizer().fingerprint(),
                || retire_changed(bundle, port, resident, shared),
            )
        }));
        match outcome {
            Ok(Ok(())) => return Ok(()),
            Ok(Err(error)) => {
                jobs.fail_active(&error.to_string());
                for mut queued in jobs.pending.drain(..) {
                    queued.job.reply.fail(FttsError::Generic(error.to_string()));
                }
                return Err(error);
            }
            Err(_) => {
                jobs.fail_active("resident synthesis panicked; request state was discarded");
                if !session_started {
                    for mut queued in jobs.pending.drain(..) {
                        queued.job.reply.fail(owner_panic());
                    }
                    // Repeating a broken context/session constructor cannot make
                    // progress or advance queued requests to their deadlines.
                    return Err(owner_panic());
                }
                // The poisoned session and its lease have unwound. Immutable model
                // assets remain warm; a new lease can serve later, unrelated jobs.
            }
        }
    }
}

fn coalesce_initial(
    jobs: &mut LiveJobs,
    receiver: &Receiver<Job>,
    config: ServingConfig,
    shared: &Shared,
) {
    let Some(start) = jobs.pending.iter().map(|queued| queued.job.received).min() else {
        return;
    };
    while jobs.pending.len() < config.max_streams
        && start.elapsed() < config.queue_delay
        && !shared.stopping.load(Ordering::Acquire)
        && !shared.retiring.load(Ordering::Acquire)
    {
        let wait = OWNER_POLL.min(config.queue_delay.saturating_sub(start.elapsed()));
        match receiver.recv_timeout(wait) {
            Ok(job) => jobs.pending.push_back(QueuedJob::new(job, false)),
            Err(RecvTimeoutError::Disconnected) => break,
            Err(RecvTimeoutError::Timeout) => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn drive_live(
    session: &mut impl LiveSession,
    jobs: &mut LiveJobs,
    receiver: &Receiver<Job>,
    idle: Duration,
    config: ServingConfig,
    shared: &Shared,
    tokenizer_fingerprint: &[u8; 32],
    mut is_retiring: impl FnMut() -> bool,
) -> Result<(), FttsError> {
    let mut last_activity = Instant::now();
    loop {
        if shared.stopping.load(Ordering::Acquire) {
            for (id, active) in &mut jobs.active {
                active.cancellation.cancel();
                let _ = session.cancel(*id);
                active
                    .reply
                    .fail(FttsError::Cancelled("resident daemon is stopping".into()));
            }
            jobs.active.clear();
            jobs.refuse_pending(true);
            refuse_inbox(receiver, config, shared);
            return Ok(());
        }
        // Apply at most one text control per row before the next model quantum.
        // The acceptance receipt enters the same queue before any resulting PCM.
        apply_controls(session, jobs);
        // Release canceled rows before admitting another request, so a dead
        // client's modeled reservation cannot spuriously refuse a healthy arrival.
        let cancelled: Vec<_> = jobs
            .active
            .iter()
            .filter_map(|(id, active)| active.cancellation.is_cancelled().then_some(*id))
            .collect();
        for id in cancelled {
            if let Some(completion) = session.cancel(id) {
                complete_live(jobs, completion);
            }
        }
        let retiring = is_retiring();
        if retiring {
            jobs.refuse_pending(false);
            refuse_inbox(receiver, config, shared);
            if session.is_empty() {
                return Ok(());
            }
        } else {
            jobs.collect(receiver, config.max_connections);
            jobs.expire_pending(config.queue_timeout);
            if session.is_empty() && jobs.pending.is_empty() {
                let Some(job) = wait_job(receiver, idle, &mut last_activity, config, shared) else {
                    return Ok(());
                };
                jobs.pending.push_back(QueuedJob::new(job, false));
                continue;
            }
            if session.is_empty() {
                coalesce_initial(jobs, receiver, config, shared);
            }
            // Native admission gathers text rows and prefills both model and ICL
            // codec state synchronously. Fill an initially empty cohort, but do
            // not make active speech wait for every free slot's prefill. Refused
            // arrivals also spend this budget, so a burst of invalid requests
            // cannot postpone the next generation quantum.
            let mut admission_attempts = if session.is_empty() {
                config.max_streams
            } else {
                1
            };
            while admission_attempts > 0
                && session.stream_count() < config.max_streams
                && !jobs.pending.is_empty()
            {
                if shared.stopping.load(Ordering::Acquire) || is_retiring() {
                    break;
                }
                if jobs
                    .pending
                    .front()
                    .and_then(|row| row.retry_below)
                    .is_some_and(|count| session.stream_count() >= count)
                {
                    // Keep FIFO order and spend this quantum on the active rows.
                    break;
                }
                admission_attempts -= 1;
                jobs.admitting = jobs.pending.pop_front();
                let queued = jobs.admitting.as_mut().expect("pending live request");
                if let Some(error) = queued_error(&queued.job, queued.begun, config.queue_timeout) {
                    queued.job.reply.fail(error);
                    jobs.admitting = None;
                    continue;
                }
                if let Err(error) = validate_tokenizer(&queued.job.request, tokenizer_fingerprint) {
                    queued.job.reply.fail(error);
                    jobs.admitting = None;
                    continue;
                }
                let language = queued.job.request.synthesis.language;
                let started = Instant::now();
                let request = synth::BatchSynthesisRequest {
                    request: &queued.job.request.synthesis,
                    voice: &queued.job.request.voice,
                    seed: queued.job.request.seed,
                    cancellation: queued.job.cancellation.clone(),
                    packet_frames: usize::from(queued.job.request.packet_frames),
                };
                let start_mode = if queued.job.request.live_text {
                    UtteranceStart::Continuation
                } else {
                    UtteranceStart::Fresh
                };
                let admitted = session.try_admit(&request, start_mode, || {
                    if !queued.begun && queued.job.received.elapsed() >= config.queue_timeout {
                        return Err(queue_timeout_error());
                    }
                    begin_reply(&mut queued.job.reply, &queued.job.request)
                });
                let mut queued = jobs.admitting.take().expect("admitted live request");
                match admitted {
                    Ok(None) => {
                        queued.retry_below = Some(session.stream_count());
                        jobs.pending.push_front(queued);
                        break;
                    }
                    Ok(Some(id)) => {
                        jobs.active.insert(
                            id,
                            ActiveJob {
                                reply: queued.job.reply,
                                cancellation: queued.job.cancellation,
                                language,
                                seed: queued.job.request.seed,
                                started,
                                ttfa: None,
                                controls: queued.job.controls,
                                normalization: queued
                                    .job
                                    .request
                                    .synthesis
                                    .normalization_options
                                    .mode,
                            },
                        );
                    }
                    Err(error) => queued.job.reply.fail(error),
                }
            }
        }
        if shared.stopping.load(Ordering::Acquire) || session.is_empty() {
            continue;
        }
        let completed = session.step(&mut |id, pcm, frames| {
            let active = jobs
                .active
                .get_mut(&id)
                .ok_or_else(|| GenerationError::new("resident audio has no active request"))?;
            active
                .reply
                .packet(pcm, frames)
                .map_err(|error| GenerationError::new(error.to_string()))?;
            active.ttfa.get_or_insert_with(|| active.started.elapsed());
            Ok(())
        })?;
        for completion in completed {
            complete_live(jobs, completion);
        }
        if !jobs.active.is_empty()
            && jobs
                .active
                .keys()
                .all(|id| session.stream_status(*id) == Some(StreamStatus::AwaitingText))
        {
            // Continue ticking native stall/cancel deadlines without spinning a
            // CPU while every ongoing utterance is waiting on its caller.
            std::thread::sleep(TEXT_POLL);
        }
        last_activity = Instant::now();
    }
}

fn apply_controls(session: &mut impl LiveSession, jobs: &mut LiveJobs) {
    let mut failed = Vec::new();
    for (&id, active) in &mut jobs.active {
        if let Some(error) = active
            .controls
            .as_ref()
            .and_then(control::Inbox::take_failure)
        {
            failed.push((id, error));
            continue;
        }
        // Controls already accepted by the model have receipts in the output
        // queue. Commands only received from the socket have no acceptance yet.
        if active.cancellation.is_cancelled() {
            continue;
        }
        if !active.reply.control_ready() {
            continue;
        }
        let Some(command) = active
            .controls
            .as_ref()
            .and_then(|inbox| inbox.commands.try_recv().ok())
        else {
            continue;
        };
        if let Err(error) = apply_control(session, id, active, command) {
            failed.push((id, error));
        }
    }
    for (id, error) in failed {
        let _ = session.cancel(id);
        if let Some(mut active) = jobs.active.remove(&id) {
            active.cancellation.cancel();
            let error = active
                .controls
                .as_ref()
                .and_then(control::Inbox::take_failure)
                .unwrap_or(error);
            active.reply.fail(error);
        }
    }
}

fn apply_control(
    session: &mut impl LiveSession,
    id: StreamId,
    active: &mut ActiveJob,
    command: control::Command,
) -> Result<(), FttsError> {
    match command {
        control::Command::Append {
            sequence,
            token_ids,
        } => {
            let requested_tokens = ftts_model_qwen::prompt::prompt_text_lengths(&token_ids, None)
                .map_or(token_ids.len(), |(target, _)| target);
            let prepared = PreparedText::new(
                token_ids,
                NormalizationTrace {
                    mode: active.normalization,
                    unicode_version: ftts_model_qwen::tokenizer::unicode_version(),
                    // The router retains the caller-owned detailed trace; the wire
                    // carries only the exact token IDs that it has already prepared.
                    changes: Vec::new(),
                },
            );
            let before = session.stream_prepared_token_count(id).ok_or_else(|| {
                FttsError::Generic("resident text control has no active stream".into())
            })?;
            let result = session.append_prepared(id, &prepared);
            let after = session.stream_prepared_token_count(id).ok_or_else(|| {
                FttsError::Generic("resident text append lost its active stream".into())
            })?;
            let added = after.checked_sub(before).ok_or_else(|| {
                FttsError::Generic("resident accepted text count moved backwards".into())
            })?;
            // A final checkpoint can fail after the generator accepted the text.
            // The authoritative counter records that fact; a proposed memory
            // reservation or the method's Result alone cannot prove acceptance.
            if added > 0 || result.is_ok() {
                active.reply.control(json!({
                    "event": "text_append_accepted", "sequence": sequence, "added_tokens": added,
                }))?;
                let reported = result?;
                if reported as u64 != added {
                    return Err(FttsError::Generic(
                        "resident accepted text count disagrees with append result".into(),
                    ));
                }
            } else if let Err(error) = result {
                active.reply.control(json!({
                    "event": "text_append_rejected", "sequence": sequence,
                    "requested_tokens": requested_tokens, "exit_code": error.exit_code().as_u8(),
                    "message": error.to_string(),
                }))?;
                // Recoverable admission refusals leave this row intact. Native
                // terminal errors retire on step; the talk client can also cancel
                // after its ledger observes this explicit rejection.
            }
            Ok(())
        }
        control::Command::Finish { sequence } => {
            session.finish_text(id)?;
            active
                .reply
                .control(json!({"event": "text_finished", "sequence": sequence}))
        }
    }
}

fn complete_live(jobs: &mut LiveJobs, completion: LivePcmCompletion) {
    let Some(mut active) = jobs.active.remove(&completion.stream_id) else {
        return;
    };
    if let Some(error) = active
        .controls
        .as_ref()
        .and_then(control::Inbox::take_failure)
    {
        active.reply.fail(error);
        return;
    }
    match completion.result {
        Ok(result) => {
            if result.sample_count == 0 || result.synthesis.generated_frames == 0 {
                active.reply.fail(FttsError::Generic(
                    "the talker stopped before emitting a frame; there is no audio to write".into(),
                ));
            } else if result.sample_count != active.reply.samples() {
                active.reply.fail(FttsError::Generic(
                    "resident completion sample count disagrees with accepted packets".into(),
                ));
            } else {
                let audio = SynthesizedAudio::from_pcm_result(
                    active.language,
                    active.seed,
                    result.synthesis,
                    Vec::new(),
                    active.ttfa,
                    None,
                );
                active
                    .reply
                    .finish(successful_reply(&audio, active.reply.samples()));
            }
        }
        Err(error) => active.reply.fail(synth::engine_error(error)),
    }
}

#[cfg(test)]
mod tests;

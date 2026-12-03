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

use ftts_core::batching::{BatchSchedulerConfig, BatchingPolicy, StreamId};
use ftts_core::{
    CancellationToken, GenerationError, LivePcmCompletion, SynthesisLanguage, TtsEngine,
};
use serde_json::{Value, json};

use super::serving::{Job, ReplySink, ServingConfig, Shared};
use super::{artifact_stamp, process_math_mode, remove_state_if_ours, state_path};
use crate::error::FttsError;
use crate::synth::{
    self, LoadedModel, ModelBundle, PcmPacketSink, QwenLiveContext, SynthesizedAudio,
};

const OWNER_POLL: Duration = Duration::from_millis(100);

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
        if let Err(error) = first.reply.begin(first.request.synthesis.language) {
            first.reply.fail(error);
            continue;
        }
        let loaded = catch_unwind(AssertUnwindSafe(|| {
            let stamp = artifact_stamp(bundle);
            let engine = TtsEngine::from_process_environment().map_err(synth::engine_error)?;
            let model = LoadedModel::load(bundle)?;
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
        return if config.max_streams == 1 {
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
    if job.cancellation.is_cancelled() {
        Some(FttsError::Cancelled(
            "resident request cancelled while queued".into(),
        ))
    } else if !begun && job.received.elapsed() >= timeout {
        Some(FttsError::BudgetTimeout(
            "resident request expired while waiting for model capacity".into(),
        ))
    } else {
        None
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
        if let Err(error) = job.reply.begin(job.request.synthesis.language) {
            job.reply.fail(error);
            continue;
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
        match rendered {
            Ok(Ok(audio)) => job
                .reply
                .finish(successful_reply(&audio, job.reply.samples())),
            Ok(Err(error)) => job.reply.fail(error),
            Err(_) => job.reply.fail(owner_panic()),
        }
        last_activity = Instant::now();
    }
}

struct QueuedJob {
    job: Job,
    begun: bool,
}

struct ActiveJob {
    reply: ReplySink,
    cancellation: CancellationToken,
    language: SynthesisLanguage,
    seed: u64,
    started: Instant,
    ttfa: Option<Duration>,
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
            self.pending.push_back(QueuedJob { job, begun: false });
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
    fn admit(&mut self, request: &synth::BatchSynthesisRequest<'_>) -> Result<StreamId, FttsError>;
    fn step(
        &mut self,
        consume: &mut LivePacketCallback<'_>,
    ) -> Result<Vec<LivePcmCompletion>, FttsError>;
    fn cancel(&mut self, id: StreamId) -> Option<LivePcmCompletion>;
    fn stream_count(&self) -> usize;
    fn is_empty(&self) -> bool;
}

impl LiveSession for synth::QwenLiveSession<'_, '_> {
    fn admit(&mut self, request: &synth::BatchSynthesisRequest<'_>) -> Result<StreamId, FttsError> {
        synth::QwenLiveSession::admit(self, request)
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
    jobs.pending.push_back(QueuedJob {
        job: first,
        begun: true,
    });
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
            Ok(job) => jobs.pending.push_back(QueuedJob { job, begun: false }),
            Err(RecvTimeoutError::Disconnected) => break,
            Err(RecvTimeoutError::Timeout) => {}
        }
    }
}

fn drive_live(
    session: &mut impl LiveSession,
    jobs: &mut LiveJobs,
    receiver: &Receiver<Job>,
    idle: Duration,
    config: ServingConfig,
    shared: &Shared,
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
                jobs.pending.push_back(QueuedJob { job, begun: false });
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
                admission_attempts -= 1;
                jobs.admitting = jobs.pending.pop_front();
                let queued = jobs.admitting.as_mut().expect("pending live request");
                if let Some(error) = queued_error(&queued.job, queued.begun, config.queue_timeout) {
                    queued.job.reply.fail(error);
                    jobs.admitting = None;
                    continue;
                }
                let language = queued.job.request.synthesis.language;
                if let Err(error) = queued.job.reply.begin(language) {
                    queued.job.reply.fail(error);
                    jobs.admitting = None;
                    continue;
                }
                queued.begun = true;
                let started = Instant::now();
                let admitted = session.admit(&synth::BatchSynthesisRequest {
                    request: &queued.job.request.synthesis,
                    voice: &queued.job.request.voice,
                    seed: queued.job.request.seed,
                    cancellation: queued.job.cancellation.clone(),
                    packet_frames: usize::from(queued.job.request.packet_frames),
                });
                let mut queued = jobs.admitting.take().expect("admitted live request");
                match admitted {
                    Ok(id) => {
                        jobs.active.insert(
                            id,
                            ActiveJob {
                                reply: queued.job.reply,
                                cancellation: queued.job.cancellation,
                                language,
                                seed: queued.job.request.seed,
                                started,
                                ttfa: None,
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
        last_activity = Instant::now();
    }
}

fn complete_live(jobs: &mut LiveJobs, completion: LivePcmCompletion) {
    let Some(mut active) = jobs.active.remove(&completion.stream_id) else {
        return;
    };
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

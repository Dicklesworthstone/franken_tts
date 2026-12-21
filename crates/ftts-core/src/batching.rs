//! Continuous frame/depth batching scheduler (Phase 3D / AMD throughput architecture).
//!
//! # Architecture & Ownership Invariant (Doctrine 5)
//! Isolated per-stream TTS engines reread model weights (~1.65 GB Q8 per frame) independently
//! from RAM. On multi-core servers (e.g. AMD EPYC / Threadripper), memory bandwidth rapidly becomes
//! the primary scaling bottleneck.
//!
//! The continuous frame/depth batching scheduler provides a central coordination layer:
//! 1. Collects all streams ready for their next frame in the current scheduling quantum.
//! 2. Passes the cohort to [`FrameGenerator::next_frames`] in scheduling order.
//!    A model backend can share talker and residual-depth matrix operations across independent
//!    streams while keeping attention, KV state and sampling separate for each stream.
//! 3. Records each stream's frame, completion, text stall or failure independently.
//! 4. Exposes completed code frames for the caller's per-stream codec and packet state.
//!
//! The default generator hook executes singleton steps serially. Cohort size alone is not
//! evidence of shared weight reads or higher throughput; those require a batched model backend.
//!
//! This scheduler **is** the engine's single parallel owner — multi-stream inside ONE fan-out,
//! never $N$ concurrent fan-outs.
//!
//! # Equivalence Invariant
//! `batch == singleton` per stream in strict mode:
//! Every stream's generated token stream and audio frames are bit-for-bit, sample-for-sample
//! identical to running that stream alone in isolation.

use std::{
    cell::Cell,
    collections::{BTreeMap, VecDeque},
    sync::mpsc::Receiver,
    time::{Duration, Instant},
};

use crate::{
    CancellationToken, CodeFrame, EngineError, EngineStage, FrameGenerator, FrameStep,
    GenerationError, NormalizationTraceSummary, PreparedText, PromptGeometry, SynthesisResult,
    TtsEngine, UtteranceStart, WorkCheckpoint,
    admission::{
        AdmissionPlan, AdmissionPolicy, AdmissionRejection, MAX_CONTEXT_TOKENS, StopReason,
    },
    work::ActiveWork,
};

/// Unique identifier for an active stream in the batch scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StreamId(pub u64);

/// Operational scheduling policy governing multi-stream batching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchingPolicy {
    /// Latency-first policy: single-stream execution, zero queueing delay,
    /// minimal queue overhead, optimized for Time-To-First-Audio (TTFA).
    Latency,
    /// Throughput-first policy: continuous batching across active streams,
    /// weight-stationary scheduling, configurable cohort delay and batch size limit.
    Throughput {
        /// Maximum number of streams coalesced into one batched forward step.
        /// A zero limit falls back to one stream per quantum.
        max_batch_size: usize,
        /// Maximum duration a quantum will wait for new streams before dispatching an undersized cohort.
        queue_delay: Duration,
    },
}

impl Default for BatchingPolicy {
    fn default() -> Self {
        Self::Throughput {
            max_batch_size: 8,
            queue_delay: Duration::from_millis(5),
        }
    }
}

impl BatchingPolicy {
    /// Only runnable streams are queued. Bound allocation by the ready work,
    /// including when callers use usize::MAX to express an unlimited batch.
    pub(super) fn take_cohort(self, ready: &mut VecDeque<StreamId>) -> Vec<StreamId> {
        let limit = match self {
            Self::Latency => 1,
            Self::Throughput { max_batch_size, .. } => max_batch_size.max(1),
        };
        ready.drain(..limit.min(ready.len())).collect()
    }
}

/// Lifecycle status of an individual stream managed by the scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamStatus {
    /// Admitted and queued, waiting for initial cohort dispatch.
    Queued,
    /// Actively generating frames in scheduling cohorts.
    Active,
    /// Stalled awaiting additional streaming text.
    AwaitingText,
    /// Paused awaiting consumer drain; holds at most one decoded packet without blocking peers.
    Backpressured,
    /// Reached EOS and finalized all frames.
    Finished,
    /// Reached the admitted frame cap before observing EOS. Completed frames remain available.
    FrameCapReached,
    /// Cancelled by caller or watchdog timeout.
    Cancelled,
    /// Frame generation failed; the original error is retained for inspection.
    Failed,
}

impl StreamStatus {
    pub(super) fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Finished | Self::FrameCapReached | Self::Cancelled | Self::Failed
        )
    }

    /// Observed completion or cancellation, with truncation distinguished from EOS.
    /// Active, stalled, and failed streams have no successful generation outcome.
    #[must_use]
    pub const fn stop_reason(self) -> Option<StopReason> {
        match self {
            Self::Finished => Some(StopReason::EndOfSpeech),
            Self::FrameCapReached => Some(StopReason::FrameCapReached),
            Self::Cancelled => Some(StopReason::Cancelled),
            _ => None,
        }
    }
}

/// Per-stream resource bounds shared by both scheduling policies.
#[derive(Clone, Copy)]
pub(super) struct BatchAdmission {
    policy: AdmissionPolicy,
    geometry: PromptGeometry,
    text_tokens: u64,
    pub(super) plan: AdmissionPlan,
}

impl BatchAdmission {
    pub(super) fn reserved_policy(
        mut policy: AdmissionPolicy,
        reservation: AdmissionPlan,
    ) -> Result<AdmissionPolicy, EngineError> {
        if !reservation.fits() {
            return Err(EngineError::ResourceAdmission(
                AdmissionRejection::BudgetExceeded { plan: reservation },
            ));
        }
        policy.max_new_tokens = policy.max_new_tokens.min(reservation.predicted_max_frames);
        policy.budget_bytes = policy.budget_bytes.min(reservation.predicted_peak_bytes);
        // Shared weights and fixed rings are already spoken for. A scheduler with
        // lower defaults must not spend those reserved bytes on growing talker KV.
        policy.weights_resident_bytes = policy
            .weights_resident_bytes
            .max(reservation.weights_resident_bytes);
        policy.ring_buffer_bytes =
            policy
                .ring_buffer_bytes
                .max(reservation.bounded_state_bytes.saturating_sub(
                    crate::admission::MICRODECODER_KV_BYTES
                        + crate::admission::CODEC_DECODER_KV_BYTES,
                ));
        Ok(policy)
    }

    pub(super) fn new(
        mut policy: AdmissionPolicy,
        generator: &impl FrameGenerator,
        prepared: &PreparedText,
        start_mode: UtteranceStart,
    ) -> Result<Self, EngineError> {
        let geometry = generator
            .prompt_geometry(prepared, start_mode)
            .map_err(EngineError::Generation)?;
        if let Some(dtype) = geometry.kv_dtype {
            policy.kv_dtype = dtype;
        }
        let text_tokens = prepared.token_ids.len() as u64;
        let plan = policy
            .admit_with_text_tokens(geometry.prefill_positions, text_tokens)
            .map_err(EngineError::ResourceAdmission)?;
        Ok(Self {
            policy,
            geometry,
            text_tokens,
            plan,
        })
    }

    fn with_appended_tokens(
        mut self,
        added: u64,
        generated_frames: usize,
    ) -> Result<Self, EngineError> {
        self.text_tokens =
            self.text_tokens
                .checked_add(added)
                .ok_or(EngineError::ResourceAdmission(
                    AdmissionRejection::Overflow {
                        term: "continuation_text_tokens",
                    },
                ))?;
        if self.geometry.continuation_prefills_text {
            self.geometry.prefill_positions =
                self.geometry.prefill_positions.checked_add(added).ok_or(
                    EngineError::ResourceAdmission(AdmissionRejection::Overflow {
                        term: "continuation_prefill_positions",
                    }),
                )?;
        }
        self.plan = self
            .policy
            .admit_with_text_tokens(self.geometry.prefill_positions, self.text_tokens)
            .map_err(EngineError::ResourceAdmission)?;
        if generated_frames as u64 >= self.plan.predicted_max_frames {
            return Err(EngineError::ResourceAdmission(
                AdmissionRejection::ContinuationExceedsContext {
                    prompt_tokens: self.geometry.prefill_positions,
                    generated_frames: generated_frames as u64,
                    ceiling: MAX_CONTEXT_TOKENS,
                },
            ));
        }
        Ok(self)
    }
}

/// A control applied at a frame boundary in either batch scheduler.
pub(super) enum BatchTextUpdate<'a> {
    Append(&'a PreparedText, &'a dyn Fn() -> Result<(), EngineError>),
    Finish,
}

impl BatchTextUpdate<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply(
        self,
        generator: &mut impl FrameGenerator,
        status: &mut StreamStatus,
        failure: Option<&GenerationError>,
        admission: &mut Option<BatchAdmission>,
        generated_frames: usize,
        id: StreamId,
        ready: &mut VecDeque<StreamId>,
        validate_admission: impl FnOnce(AdmissionPlan, u64) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        if let Some(error) = failure {
            return Err(EngineError::Generation(error.clone()));
        }
        if status.is_terminal() {
            return Err(EngineError::Generation(GenerationError::new(
                "cannot update text of a terminal stream",
            )));
        }
        match self {
            Self::Append(chunk, checkpoint) => {
                let added = generator
                    .appended_text_tokens(chunk)
                    .map_err(EngineError::Generation)?;
                if added == 0 {
                    return Ok(());
                }
                let next = admission
                    .expect("scheduled streams have an admission plan")
                    .with_appended_tokens(added, generated_frames)?;
                validate_admission(next.plan, added)?;
                generator.append_text_with_checkpoint(chunk, checkpoint)?;
                *admission = Some(next);
            }
            Self::Finish => generator.finish_text().map_err(EngineError::Generation)?,
        }
        if *status == StreamStatus::AwaitingText {
            *status = StreamStatus::Active;
            ready.push_back(id);
        }
        Ok(())
    }
}

/// State tracking for a single stream within the continuous batch scheduler.
pub struct BatchedStream<G: FrameGenerator> {
    id: StreamId,
    generator: G,
    status: StreamStatus,
    failure: Option<EngineError>,
    admission: Option<BatchAdmission>,
    generated_frames: usize,
    code_frames: Vec<CodeFrame>,
    arrival_time: Instant,
    first_frame_time: Option<Instant>,
    completion_time: Option<Instant>,
}

impl<G: FrameGenerator> BatchedStream<G> {
    /// Creates a new batched stream entry around an initialized generator.
    #[must_use]
    pub fn new(id: StreamId, generator: G) -> Self {
        Self {
            id,
            generator,
            status: StreamStatus::Queued,
            failure: None,
            admission: None,
            generated_frames: 0,
            code_frames: Vec::new(),
            arrival_time: Instant::now(),
            first_frame_time: None,
            completion_time: None,
        }
    }

    /// Stream identifier.
    #[must_use]
    pub const fn id(&self) -> StreamId {
        self.id
    }

    /// Current lifecycle status.
    #[must_use]
    pub const fn status(&self) -> StreamStatus {
        self.status
    }

    /// Original frame-generation error, if the stream failed.
    #[must_use]
    pub fn error(&self) -> Option<&GenerationError> {
        match self.failure.as_ref() {
            Some(EngineError::Generation(error)) => Some(error),
            _ => None,
        }
    }

    /// Original model or checkpoint error, including cancellation and expiry.
    #[must_use]
    pub fn engine_error(&self) -> Option<&EngineError> {
        self.failure.as_ref()
    }

    /// Total frames generated so far for this stream.
    #[must_use]
    pub fn frames_emitted(&self) -> usize {
        self.generated_frames
    }

    /// The current accepted resource plan, including any continuation extensions.
    #[must_use]
    pub fn admission_plan(&self) -> Option<AdmissionPlan> {
        self.admission.map(|admission| admission.plan)
    }

    /// Reference to all code frames generated for this stream.
    #[must_use]
    pub fn code_frames(&self) -> &[CodeFrame] {
        &self.code_frames
    }

    /// Consumes and returns all completed code frames.
    #[must_use]
    pub fn take_code_frames(&mut self) -> Vec<CodeFrame> {
        std::mem::take(&mut self.code_frames)
    }

    /// Time elapsed from admission to first frame emission.
    #[must_use]
    pub fn time_to_first_frame(&self) -> Option<Duration> {
        self.first_frame_time
            .map(|t| t.duration_since(self.arrival_time))
    }

    /// Total wall-clock duration from admission to a terminal state, including failure.
    #[must_use]
    pub fn total_duration(&self) -> Option<Duration> {
        self.completion_time
            .map(|t| t.duration_since(self.arrival_time))
    }
}

/// Configuration parameters for the continuous batch scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchSchedulerConfig {
    /// Active scheduling policy (`Latency` vs `Throughput`).
    pub policy: BatchingPolicy,
    /// Maximum number of concurrently admitted streams before backpressure/rejection.
    pub max_admitted_streams: usize,
    /// Minimum time slice between quantum checks.
    pub quantum_slice: Duration,
}

impl Default for BatchSchedulerConfig {
    fn default() -> Self {
        Self {
            policy: BatchingPolicy::default(),
            max_admitted_streams: 64,
            quantum_slice: Duration::from_micros(500),
        }
    }
}

impl BatchSchedulerConfig {
    /// A first cohort can grow while a server is accepting commands. Once a
    /// frame has been dispatched, immediately resume its active speech.
    fn live_wait(
        self,
        ready: usize,
        managed: usize,
        first_ready_at: Option<Instant>,
        now: Instant,
    ) -> Duration {
        let BatchingPolicy::Throughput {
            max_batch_size,
            queue_delay,
        } = self.policy
        else {
            return Duration::ZERO;
        };
        if ready == 0 || ready >= max_batch_size || managed >= self.max_admitted_streams {
            return Duration::ZERO;
        }
        first_ready_at.map_or(Duration::ZERO, |start| {
            queue_delay.saturating_sub(now.saturating_duration_since(start))
        })
    }

    pub(super) fn receive_live_controls<S, M>(
        self,
        scheduler: &mut S,
        inbox: &Receiver<M>,
        readiness: impl Fn(&S) -> (usize, usize, Option<Instant>),
        mut apply: impl FnMut(&mut S, M),
    ) {
        // A producer flooding the inbox must not starve generation, including
        // when the caller configured an unlimited admission cap.
        for visit in 0..self.max_admitted_streams.clamp(1, 64) {
            let (ready, managed, first_ready_at) = readiness(scheduler);
            let wait = self.live_wait(ready, managed, first_ready_at, Instant::now());
            let message = if wait.is_zero() {
                if visit > 0 && ready > 0 {
                    break;
                }
                inbox.try_recv().ok()
            } else {
                // Return immediately on a matching arrival or channel close.
                // The sole scheduler owner can wake as soon as a peer arrives.
                inbox.recv_timeout(wait).ok()
            };
            let Some(message) = message else { break };
            apply(scheduler, message);
        }
    }
}

/// One complete, already-prepared request for blocking shared-model synthesis.
///
/// The generator borrows the engine's shared resident model and owns independent
/// request state. Preparation, cold embedding rows and voice conditioning remain
/// caller-owned. The batch facade starts every request with [`UtteranceStart::Fresh`].
pub struct PreparedBatchRequest<G: FrameGenerator> {
    /// The exact token IDs and normalization evidence the generator will consume.
    pub prepared: PreparedText,
    /// Request-local generator; consumed and dropped before the batch releases its lease.
    pub generator: G,
    /// Caller-owned cancellation, checked before prefill, between cohorts and around delivery.
    pub cancellation: CancellationToken,
}

struct BatchProgress {
    id: StreamId,
    cancellation: CancellationToken,
    started: Instant,
    work: ActiveWork,
    delivered_frames: Cell<u64>,
    frame_limit: u64,
    prepared_token_count: usize,
    normalization: NormalizationTraceSummary,
}

impl BatchProgress {
    fn checkpoint(&self, engine: &TtsEngine) -> Result<(), EngineError> {
        self.check_wall(engine)?;
        self.work.check(1, &engine.config)
    }

    fn check_wall(&self, engine: &TtsEngine) -> Result<(), EngineError> {
        self.cancellation.checkpoint()?;
        // Match the ordinary engine's rolling budget, including saturating an
        // unrepresentable caller-supplied duration rather than wrapping it.
        let deadline = engine
            .config
            .synthesis_frame_budget
            .checked_mul(u32::try_from(self.delivered_frames.get()).unwrap_or(u32::MAX))
            .and_then(|earned| earned.checked_add(engine.config.synthesis_stage_budget))
            .unwrap_or(Duration::MAX);
        if self.started.elapsed() > deadline {
            return Err(EngineError::BudgetExceeded(EngineStage::Synthesis));
        }
        Ok(())
    }

    fn complete(self, stop_reason: StopReason) -> SynthesisResult {
        SynthesisResult {
            stop_reason,
            frame_limit: self.frame_limit,
            utterance_start: UtteranceStart::Fresh,
            normalization: self.normalization,
            generated_frames: self.delivered_frames.get(),
            code_frames: Vec::new(),
            prepared_token_count: self.prepared_token_count,
        }
    }
}

/// Cumulative telemetry metrics from the batch scheduler.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BatchSchedulerMetrics {
    /// Total scheduling quanta evaluated.
    pub total_quanta: u64,
    /// Total frames emitted across all streams.
    pub total_frames_emitted: u64,
    /// Total stream-step evaluations attempted, including failed calls.
    pub total_stream_steps_evaluated: u64,
    /// Streams terminated by a frame-generation error.
    pub total_streams_failed: u64,
    /// Peak cohort batch size observed.
    pub peak_batch_size: usize,
    /// Sum of cohort sizes for active quanta (for computing mean batch size).
    pub sum_cohort_sizes: u64,
    /// Quanta that executed with non-empty cohorts.
    pub active_quanta: u64,
}

impl BatchSchedulerMetrics {
    /// Mean batch size across active scheduling quanta.
    #[must_use]
    pub fn mean_batch_size(&self) -> f64 {
        if self.active_quanta == 0 {
            0.0
        } else {
            self.sum_cohort_sizes as f64 / self.active_quanta as f64
        }
    }

    /// Ideal weight-read savings ratio if a backend shares every matrix read across
    /// every selected stream:
    /// $1 - \frac{1}{\text{mean batch size}}$
    ///
    /// This is a cohort-size upper bound, not a measurement of bandwidth or actual
    /// model reuse. In particular, the default serial generator hook saves no reads.
    #[must_use]
    pub fn estimated_bandwidth_savings(&self) -> f64 {
        let mean = self.mean_batch_size();
        if mean <= 1.0 { 0.0 } else { 1.0 - (1.0 / mean) }
    }
}

/// Result of stepping one quantum in the scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantumOutcome {
    /// No active streams were ready to step; scheduler was idle.
    Idle,
    /// Stepped a cohort of the given size.
    Stepped {
        cohort_size: usize,
        completed_streams: usize,
        active_remaining: usize,
    },
}

/// Central continuous frame/depth batching scheduler (Phase 3D).
///
/// Implements continuous batching where streams join and depart dynamically.
/// In each quantum, a cohort of ready streams is formed and advanced together.
pub struct ContinuousBatchScheduler<G: FrameGenerator> {
    config: BatchSchedulerConfig,
    admission_policy: AdmissionPolicy,
    streams: BTreeMap<StreamId, BatchedStream<G>>,
    ready_queue: VecDeque<StreamId>,
    next_stream_id: u64,
    metrics: BatchSchedulerMetrics,
    first_ready_at: Option<Instant>,
    last_cohort_ids: Vec<StreamId>,
}

impl<G: FrameGenerator> ContinuousBatchScheduler<G> {
    /// Creates a scheduler with the default per-stream resource limits.
    #[must_use]
    pub fn new(config: BatchSchedulerConfig) -> Self {
        Self::with_admission_policy(config, AdmissionPolicy::default())
    }

    /// Creates a scheduler with explicit per-stream memory, context, and frame limits.
    /// Socket-wide reservations remain the server admission controller's responsibility.
    #[must_use]
    pub fn with_admission_policy(
        config: BatchSchedulerConfig,
        admission_policy: AdmissionPolicy,
    ) -> Self {
        Self {
            config,
            admission_policy,
            streams: BTreeMap::new(),
            ready_queue: VecDeque::new(),
            next_stream_id: 1,
            metrics: BatchSchedulerMetrics::default(),
            first_ready_at: None,
            last_cohort_ids: Vec::new(),
        }
    }

    /// Active scheduler configuration.
    #[must_use]
    pub const fn config(&self) -> &BatchSchedulerConfig {
        &self.config
    }

    /// Telemetry metrics.
    #[must_use]
    pub const fn metrics(&self) -> &BatchSchedulerMetrics {
        &self.metrics
    }

    /// Total managed streams, including terminal streams retained until retirement.
    #[must_use]
    pub fn stream_count(&self) -> usize {
        self.streams.len()
    }

    /// Number of streams actively generating or queued for generation.
    #[must_use]
    pub fn active_stream_count(&self) -> usize {
        self.streams
            .values()
            .filter(|s| matches!(s.status, StreamStatus::Queued | StreamStatus::Active))
            .count()
    }

    /// Number of streams currently paused awaiting consumer drain.
    #[must_use]
    pub fn backpressured_stream_count(&self) -> usize {
        self.streams
            .values()
            .filter(|s| s.status == StreamStatus::Backpressured)
            .count()
    }

    /// Stream IDs that participated in the most recent scheduling quantum.
    #[must_use]
    pub fn last_cohort_ids(&self) -> &[StreamId] {
        &self.last_cohort_ids
    }

    /// Pauses an active stream awaiting consumer drain without stalling peer cohorts.
    pub fn pause_backpressured(&mut self, id: StreamId) -> bool {
        if let Some(stream) = self.streams.get_mut(&id)
            && matches!(stream.status, StreamStatus::Queued | StreamStatus::Active)
        {
            stream.status = StreamStatus::Backpressured;
            self.ready_queue.retain(|queued| *queued != id);
            return true;
        }
        false
    }

    /// Resumes a backpressured stream immediately into the ready queue without adding queue delay.
    pub fn resume_backpressured(&mut self, id: StreamId) -> bool {
        if let Some(stream) = self.streams.get_mut(&id)
            && stream.status == StreamStatus::Backpressured
        {
            stream.status = StreamStatus::Active;
            self.first_ready_at = None;
            if !self.ready_queue.contains(&id) {
                self.ready_queue.push_back(id);
            }
            return true;
        }
        false
    }

    /// Whether there are no managed streams.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.streams.is_empty()
    }

    /// Admits a new stream into the scheduler and initializes its utterance.
    ///
    /// # Errors
    /// Returns `EngineError::Busy` if the scheduler is at capacity,
    /// `EngineError::ResourceAdmission` before prefill if the request exceeds its bounds,
    /// or `EngineError::Generation` if utterance initialization fails.
    pub fn admit(
        &mut self,
        generator: G,
        prepared: &PreparedText,
        start_mode: UtteranceStart,
    ) -> Result<StreamId, EngineError> {
        self.admit_with_checkpoint(generator, prepared, start_mode, &|| Ok(()))
    }

    /// Admits a stream with cooperative cancellation and deadline checks during prefill.
    /// Failed initialization consumes neither a stream slot nor an identifier.
    pub fn admit_with_checkpoint(
        &mut self,
        generator: G,
        prepared: &PreparedText,
        start_mode: UtteranceStart,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<StreamId, EngineError> {
        self.admit_with_policy(
            generator,
            prepared,
            start_mode,
            self.admission_policy,
            checkpoint,
        )
    }

    /// Admits within a caller's existing resource reservation, such as a server ticket.
    /// Actual prompt geometry is checked before prefill. The reservation's frame cap and
    /// modeled bytes bound this stream and its continuations, together with scheduler limits.
    /// The caller retains ownership of the server ticket and releases it after retirement.
    pub fn admit_reserved(
        &mut self,
        generator: G,
        prepared: &PreparedText,
        start_mode: UtteranceStart,
        reservation: AdmissionPlan,
    ) -> Result<StreamId, EngineError> {
        self.admit_reserved_with_checkpoint(
            generator,
            prepared,
            start_mode,
            reservation,
            &|| Ok(()),
        )
    }

    /// Admits a reserved stream while checking cancellation and deadlines during prefill.
    pub fn admit_reserved_with_checkpoint(
        &mut self,
        generator: G,
        prepared: &PreparedText,
        start_mode: UtteranceStart,
        reservation: AdmissionPlan,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<StreamId, EngineError> {
        let policy = BatchAdmission::reserved_policy(self.admission_policy, reservation)?;
        self.admit_with_policy(generator, prepared, start_mode, policy, checkpoint)
    }

    pub(super) fn admit_with_policy(
        &mut self,
        mut generator: G,
        prepared: &PreparedText,
        start_mode: UtteranceStart,
        policy: AdmissionPolicy,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<StreamId, EngineError> {
        checkpoint()?;
        if self.streams.len() >= self.config.max_admitted_streams {
            return Err(EngineError::Busy);
        }

        let queued_at = self.ready_queue.is_empty().then(Instant::now);
        let admission = BatchAdmission::new(policy, &generator, prepared, start_mode)?;
        generator.begin_utterance_with_checkpoint(prepared, start_mode, checkpoint)?;
        checkpoint()?;

        let id = StreamId(self.next_stream_id);
        self.next_stream_id += 1;

        let mut stream = BatchedStream::new(id, generator);
        stream.admission = Some(admission);
        stream.status = StreamStatus::Active;
        self.streams.insert(id, stream);
        if self.ready_queue.is_empty() {
            self.first_ready_at = queued_at;
        }
        self.ready_queue.push_back(id);

        Ok(id)
    }

    /// Appends text to an active continuation stream.
    ///
    /// # Errors
    /// Rejects unknown or terminal streams before calling the generator. A failed stream
    /// returns its original generation error. Resource refusal leaves the accepted text,
    /// frame cap, and ready-queue position unchanged.
    pub fn append_text(
        &mut self,
        id: StreamId,
        prepared: &PreparedText,
    ) -> Result<(), EngineError> {
        self.update_text(id, BatchTextUpdate::Append(prepared, &|| Ok(())))
    }

    /// Marks an open continuation stream's text finished.
    ///
    /// # Errors
    /// Rejects unknown or terminal streams before calling the generator. A failed stream
    /// returns its original generation error.
    pub fn finish_text(&mut self, id: StreamId) -> Result<(), EngineError> {
        self.update_text(id, BatchTextUpdate::Finish)
    }

    fn update_text(
        &mut self,
        id: StreamId,
        update: BatchTextUpdate<'_>,
    ) -> Result<(), EngineError> {
        self.update_text_checked(id, update, |_, _| Ok(()))
    }

    /// An owner can extend aggregate admission before an append mutates model state.
    pub(super) fn append_text_checked(
        &mut self,
        id: StreamId,
        prepared: &PreparedText,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
        validate_admission: impl FnOnce(AdmissionPlan, u64) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.update_text_checked(
            id,
            BatchTextUpdate::Append(prepared, checkpoint),
            validate_admission,
        )
    }

    fn update_text_checked(
        &mut self,
        id: StreamId,
        update: BatchTextUpdate<'_>,
        validate_admission: impl FnOnce(AdmissionPlan, u64) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let stream = self
            .streams
            .get_mut(&id)
            .ok_or_else(|| EngineError::Generation(GenerationError::new("unknown stream id")))?;
        if let Some(error) = &stream.failure {
            return Err(error.clone());
        }
        let was_stalled = stream.status == StreamStatus::AwaitingText;
        update.apply(
            &mut stream.generator,
            &mut stream.status,
            None,
            &mut stream.admission,
            stream.generated_frames,
            id,
            &mut self.ready_queue,
            validate_admission,
        )?;
        if was_stalled && stream.status == StreamStatus::Active {
            // Resuming an existing utterance must never open a fresh batching window.
            self.first_ready_at = None;
        }
        Ok(())
    }

    /// Cancels an active stream, terminating further generation.
    pub fn cancel(&mut self, id: StreamId) -> bool {
        if let Some(stream) = self.streams.get_mut(&id)
            && !stream.status.is_terminal()
        {
            stream.status = StreamStatus::Cancelled;
            stream.completion_time = Some(Instant::now());
            self.ready_queue.retain(|queued| *queued != id);
            return true;
        }
        false
    }

    /// Retrieves status and progress of a specific stream.
    #[must_use]
    pub fn stream_status(&self, id: StreamId) -> Option<StreamStatus> {
        self.streams.get(&id).map(|s| s.status)
    }

    /// Retrieves the original error for a failed stream until it is retired.
    #[must_use]
    pub fn stream_error(&self, id: StreamId) -> Option<&GenerationError> {
        self.streams.get(&id).and_then(BatchedStream::error)
    }

    /// Retrieves an exact model or checkpoint error until the stream is retired.
    #[must_use]
    pub fn stream_engine_error(&self, id: StreamId) -> Option<&EngineError> {
        self.streams.get(&id).and_then(BatchedStream::engine_error)
    }

    /// Returns the accepted plan for a managed stream, including continuation extensions.
    #[must_use]
    pub fn stream_admission(&self, id: StreamId) -> Option<AdmissionPlan> {
        self.streams
            .get(&id)
            .and_then(BatchedStream::admission_plan)
    }

    /// Takes all buffered code frames, including frames emitted before a stream failed.
    pub fn take_frames(&mut self, id: StreamId) -> Option<Vec<CodeFrame>> {
        self.streams.get_mut(&id).map(|s| s.take_code_frames())
    }

    /// Removes a terminal stream, preserving its frames, admission plan, and outcome.
    pub fn retire(&mut self, id: StreamId) -> Option<BatchedStream<G>> {
        if let Some(stream) = self.streams.get(&id)
            && stream.status.is_terminal()
        {
            return self.streams.remove(&id);
        }
        None
    }

    pub(super) fn live_readiness(&self) -> (usize, usize, Option<Instant>) {
        (
            self.ready_queue.len(),
            self.streams.len(),
            self.first_ready_at,
        )
    }

    /// Drive one native live scheduling quantum with a channel of arrivals or controls.
    ///
    /// `apply` runs on the scheduler owner thread and may admit, cancel, retire,
    /// append text, or finish text. It owns routing of each command's result to
    /// its caller. Use a bounded `sync_channel` for ingress backpressure.
    ///
    /// In throughput mode, wait only for the unspent part of the first ready
    /// row's `queue_delay`, including time already spent in its prefill. A full
    /// cohort, exhausted admission slots, resumed speech, or an expired window
    /// dispatches immediately. A closed inbox flushes any ready work. Once a
    /// stream has run, later frames never pay another coalescing delay. The
    /// bound applies to waiting for arrivals; a callback or model step can take
    /// longer. Latency mode polls the inbox without waiting.
    ///
    /// An empty scheduler with no pending commands returns idle immediately.
    /// At most 64 commands are applied per quantum to prevent starvation.
    pub fn step_live<M>(
        &mut self,
        inbox: &Receiver<M>,
        apply: impl FnMut(&mut Self, M),
    ) -> Result<QuantumOutcome, EngineError> {
        self.config.receive_live_controls(
            self,
            inbox,
            |state| {
                (
                    state.ready_queue.len(),
                    state.streams.len(),
                    state.first_ready_at,
                )
            },
            apply,
        );
        self.step_quantum()
    }

    /// Executes one scheduling quantum immediately across active streams.
    ///
    /// 1. Coalesces ready streams up to `max_batch_size`.
    /// 2. Invokes the generator's cohort hook once, allowing a model backend to share
    ///    matrix operations across the selected streams.
    /// 3. Updates per-stream state (recording frames, advancing arrival times, handling EOS/stalls).
    /// 4. Updates batching telemetry.
    ///
    /// # Errors
    /// A generation error terminates only its stream. Every other member of the selected
    /// cohort still advances once, and healthy streams retain their queue order. After all
    /// cohort members and metrics are updated, returns the first generation error in cohort
    /// order. Each failed stream's error remains available through [`Self::stream_error`].
    /// Healthy streams may therefore emit frames even when this call returns an error.
    pub fn step_quantum(&mut self) -> Result<QuantumOutcome, EngineError> {
        self.step_quantum_inner(None)
    }

    /// Advances ready streams with per-request cancellation and deadline checks.
    ///
    /// The callback is keyed by the stable stream ID, even after queue rotation or
    /// late admission. Checkpoints reach the model's bounded work seams. Every row's
    /// outcome is retained before the first error is returned; errors are local to
    /// their row and remain available through [`Self::stream_engine_error`].
    pub fn step_quantum_with_checkpoints<'work>(
        &mut self,
        checkpoint: &dyn Fn(StreamId) -> WorkCheckpoint<'work>,
    ) -> Result<QuantumOutcome, EngineError> {
        self.step_quantum_inner(Some(checkpoint))
    }

    fn step_quantum_inner<'work>(
        &mut self,
        checkpoint: Option<&dyn Fn(StreamId) -> WorkCheckpoint<'work>>,
    ) -> Result<QuantumOutcome, EngineError> {
        self.metrics.total_quanta += 1;
        self.first_ready_at = None;
        self.last_cohort_ids.clear();

        let cohort = self.config.policy.take_cohort(&mut self.ready_queue);
        if cohort.is_empty() {
            return Ok(QuantumOutcome::Idle);
        }
        self.last_cohort_ids.extend_from_slice(&cohort);

        let cohort_size = cohort.len();
        self.metrics.active_quanta += 1;
        self.metrics.sum_cohort_sizes += cohort_size as u64;
        self.metrics.peak_batch_size = self.metrics.peak_batch_size.max(cohort_size);

        let mut completed_count = 0;
        let mut first_error = None;

        // Borrow the selected generators together without removing their map entries.
        // Map order is not scheduling order after rotation or a late admission.
        let mut selected: Vec<_> = self
            .streams
            .iter_mut()
            .filter_map(|(id, stream)| {
                cohort
                    .iter()
                    .position(|queued| queued == id)
                    .map(|position| (position, stream))
            })
            .collect();
        selected.sort_unstable_by_key(|(position, _)| *position);
        assert_eq!(selected.len(), cohort_size, "cohort streams must exist");

        // An incomplete backend response must terminate the omitted row explicitly,
        // rather than silently finish it or retry state that may already have advanced.
        let mut outputs = vec![
            Err(EngineError::Generation(GenerationError::new(
                "batch generator did not report a result"
            )));
            cohort_size
        ];
        {
            let mut generators: Vec<_> = selected
                .iter_mut()
                .map(|(_, stream)| &mut stream.generator)
                .collect();
            if let Some(checkpoint) = checkpoint {
                let checkpoints: Vec<_> = cohort.iter().map(|&id| checkpoint(id)).collect();
                G::next_frames_with_checkpoints(&mut generators, &checkpoints, &mut outputs);
                // Later peer work may cancel or expire an earlier successful row.
                // No output crosses the scheduler boundary until all rows return.
                // Preserve the first error for rows already interrupted or failed.
                for (&id, output) in cohort.iter().zip(&mut outputs) {
                    if output.is_ok()
                        && let Err(error) = checkpoint(id).check()
                    {
                        *output = Err(error);
                    }
                }
            } else {
                let mut unguarded = vec![
                    Err(GenerationError::new(
                        "batch generator did not report a result"
                    ));
                    cohort_size
                ];
                G::next_frames(&mut generators, &mut unguarded);
                for (output, result) in outputs.iter_mut().zip(unguarded) {
                    *output = result.map_err(EngineError::Generation);
                }
            }
        }
        self.metrics.total_stream_steps_evaluated += cohort_size as u64;

        for ((_, stream), output) in selected.into_iter().zip(outputs) {
            let id = stream.id;
            match output {
                Ok(FrameStep::Frame(frame)) => {
                    if stream.first_frame_time.is_none() {
                        stream.first_frame_time = Some(Instant::now());
                    }
                    stream.code_frames.push(frame);
                    stream.generated_frames += 1;
                    self.metrics.total_frames_emitted += 1;
                    let plan = stream.admission.expect("scheduled stream is admitted").plan;
                    if stream.generated_frames as u64 == plan.predicted_max_frames {
                        stream.status = StreamStatus::FrameCapReached;
                        stream.completion_time = Some(Instant::now());
                        completed_count += 1;
                    } else {
                        self.ready_queue.push_back(id);
                    }
                }
                Ok(FrameStep::Finished) => {
                    stream.status = StreamStatus::Finished;
                    stream.completion_time = Some(Instant::now());
                    completed_count += 1;
                }
                Ok(FrameStep::AwaitingText) => {
                    stream.status = StreamStatus::AwaitingText;
                    // Awaiting text streams leave the ready queue until appended
                }
                Err(error) => {
                    stream.status = if error == EngineError::Cancelled {
                        StreamStatus::Cancelled
                    } else {
                        self.metrics.total_streams_failed += 1;
                        StreamStatus::Failed
                    };
                    stream.completion_time = Some(Instant::now());
                    if first_error.is_none() {
                        first_error = Some(error.clone());
                    }
                    stream.failure = Some(error);
                }
            }
        }

        if let Some(error) = first_error {
            return Err(error);
        }

        let active_remaining = self.active_stream_count();

        Ok(QuantumOutcome::Stepped {
            cohort_size,
            completed_streams: completed_count,
            active_remaining,
        })
    }
}

impl TtsEngine {
    /// Synthesize a bounded batch of complete requests through one engine lease.
    ///
    /// Requests and returned results retain input order. `consume_frame` receives
    /// that original zero-based request index and ownership of one complete frame.
    /// Every frame is drained before the next quantum, so the facade retains at
    /// most one completed frame per request; it does not collect utterance output.
    /// The callback supplies blocking backpressure for the whole batch. It must
    /// return or cooperate with cancellation; the engine cannot interrupt a
    /// caller's blocking system write or an in-progress model operation.
    ///
    /// All prompt/resource plans are checked before any generator begins prefill.
    /// Aggregate admission uses the server controller's accounting: the maximum
    /// shared weight reservation once, plus each admitted request's private state.
    /// The sum must fit this engine's `admission.budget_bytes`. All generators must
    /// belong to the engine's one shared resident model; core cannot infer model
    /// identity from opaque `G`. Configure its weights/rings in the admission policy.
    /// This is the existing modeled payload bound, not a process-RSS guarantee;
    /// caller-owned input/output and unmodeled transient activations are excluded.
    ///
    /// Prefill failure, model failure, callback failure, cancellation and expiry
    /// terminate only that request. Healthy requests continue and every row gets
    /// its own result. Delivered callbacks remain the caller's partial recording
    /// after an error. Failed/cancelled generators are never retried. A reached
    /// frame cap is reported as [`StopReason::FrameCapReached`], never inferred EOS.
    /// `AwaitingText` is an error because all requests are fresh and complete.
    ///
    /// A row's rolling deadline starts before its prefill and adds the configured
    /// frame budget only after delivery. Peer prefill, queue and callback wall time
    /// count toward that deadline. A separate no-progress interval counts only
    /// work in which this row participates; unrelated peers never consume it.
    /// Cohorts dispatch immediately; `queue_delay` and
    /// `quantum_slice` do not add waits to a fully supplied batch. Like the native
    /// scheduler, this API requires working `std::time::Instant` clock support.
    ///
    /// # Errors
    /// Outer errors reject invalid/zero bounds, an oversized request count, a busy
    /// engine, or an excessive/overflowed aggregate reservation before prefill.
    /// Per-request errors are returned at that request's original index.
    pub fn synthesize_prepared_batch_to<G: FrameGenerator>(
        &self,
        requests: Vec<PreparedBatchRequest<G>>,
        config: BatchSchedulerConfig,
        mut consume_frame: impl FnMut(usize, CodeFrame) -> Result<(), GenerationError>,
    ) -> Result<Vec<Result<SynthesisResult, EngineError>>, EngineError> {
        let callback = std::cell::RefCell::new(&mut consume_frame);
        let requests = requests.into_iter().enumerate().map(|(index, request)| {
            let callback = &callback;
            (
                request,
                Ok(move |frame| callback.borrow_mut()(index, frame)),
            )
        });
        self.run_prepared_batch(requests, config, |result, _| result)
    }

    pub(super) fn run_prepared_batch<G: FrameGenerator, C: crate::pcm::FrameConsumer, R>(
        &self,
        requests: impl ExactSizeIterator<Item = (PreparedBatchRequest<G>, Result<C, EngineError>)>,
        config: BatchSchedulerConfig,
        finish: impl Fn(SynthesisResult, &C) -> R,
    ) -> Result<Vec<Result<R, EngineError>>, EngineError> {
        if config.max_admitted_streams == 0 {
            return Err(EngineError::InvalidConfiguration(
                "batch max_admitted_streams must be greater than zero",
            ));
        }
        if matches!(
            config.policy,
            BatchingPolicy::Throughput {
                max_batch_size: 0,
                ..
            }
        ) {
            return Err(EngineError::InvalidConfiguration(
                "batch max_batch_size must be greater than zero",
            ));
        }
        if requests.len() > config.max_admitted_streams {
            return Err(EngineError::InvalidConfiguration(
                "batch request count exceeds max_admitted_streams",
            ));
        }
        let _lease = self.acquire_synthesis_admission(&|_| {})?;
        // Keep owned generators in a local declared after the lease, so even
        // aggregate-preflight refusal drops them before releasing ownership.
        let pending_requests: Vec<_> = requests.collect();
        let count = pending_requests.len();
        let mut results: Vec<Option<Result<R, EngineError>>> = (0..count).map(|_| None).collect();
        let mut admissions = Vec::with_capacity(count);
        let mut shared_weights = 0_u64;
        let mut private_bytes = 0_u64;
        let overflow = || {
            EngineError::ResourceAdmission(AdmissionRejection::Overflow {
                term: "aggregate batch reservation",
            })
        };
        for (index, (request, consumer)) in pending_requests.iter().enumerate() {
            let admitted = request.cancellation.checkpoint().and_then(|()| {
                let consumer = consumer.as_ref().map_err(Clone::clone)?;
                let policy = consumer.admission_policy(self.config.admission)?;
                BatchAdmission::new(
                    policy,
                    &request.generator,
                    &request.prepared,
                    UtteranceStart::Fresh,
                )
            });
            match admitted {
                Ok(admission) => {
                    let plan = admission.plan;
                    shared_weights = shared_weights.max(plan.weights_resident_bytes);
                    let request_bytes = plan
                        .predicted_peak_bytes
                        .checked_sub(plan.weights_resident_bytes)
                        .ok_or_else(overflow)?;
                    private_bytes = private_bytes
                        .checked_add(request_bytes)
                        .ok_or_else(overflow)?;
                    admissions.push(Some(admission));
                }
                Err(error) => {
                    results[index] = Some(Err(error));
                    admissions.push(None);
                }
            }
        }
        let predicted_peak_bytes = shared_weights
            .checked_add(private_bytes)
            .ok_or_else(overflow)?;
        if predicted_peak_bytes > self.config.admission.budget_bytes {
            return Err(EngineError::BatchResourceAdmission {
                predicted_peak_bytes,
                budget_bytes: self.config.admission.budget_bytes,
            });
        }

        let mut scheduler =
            ContinuousBatchScheduler::with_admission_policy(config, self.config.admission);
        let mut live: Vec<Option<(BatchProgress, C)>> = (0..count).map(|_| None).collect();
        for (index, ((request, consumer), admission)) in
            pending_requests.into_iter().zip(admissions).enumerate()
        {
            let (Some(admission), Ok(mut consumer)) = (admission, consumer) else {
                continue;
            };
            let PreparedBatchRequest {
                prepared,
                generator,
                cancellation,
            } = request;
            if let Err(error) = cancellation.checkpoint() {
                results[index] = Some(Err(error));
                continue;
            }
            let started = Instant::now();
            let work = ActiveWork::default();
            let checkpoint = || {
                cancellation.checkpoint()?;
                if started.elapsed() > self.config.synthesis_stage_budget {
                    return Err(EngineError::BudgetExceeded(EngineStage::Synthesis));
                }
                work.check(1, &self.config)
            };
            let prefill_scope =
                WorkCheckpoint::tracked(&checkpoint, &work, &self.config, 1).scope();
            let id = match scheduler.admit_reserved_with_checkpoint(
                generator,
                &prepared,
                UtteranceStart::Fresh,
                admission.plan,
                &checkpoint,
            ) {
                Ok(id) => id,
                Err(error) => {
                    results[index] = Some(Err(error));
                    continue;
                }
            };
            drop(prefill_scope);
            let progress = BatchProgress {
                id,
                cancellation,
                started,
                work,
                delivered_frames: Cell::new(0),
                frame_limit: admission.plan.predicted_max_frames,
                prepared_token_count: prepared.token_ids.len(),
                normalization: prepared.normalization_trace.summary(),
            };
            let wall = || progress.check_wall(self);
            let control = WorkCheckpoint::tracked(&wall, &progress.work, &self.config, 1);
            let checkpoint = || control.check();
            let begin_scope = control.scope();
            if let Err(error) = checkpoint()
                .and_then(|()| consumer.begin(&checkpoint))
                .and_then(|()| checkpoint())
            {
                drop(begin_scope);
                retire_batch_request(&mut scheduler, id);
                results[index] = Some(Err(error));
            } else {
                drop(begin_scope);
                live[index] = Some((progress, consumer));
            }
        }

        while live.iter().any(Option::is_some) {
            for (index, slot) in live.iter_mut().enumerate() {
                if let Some((progress, _)) = slot.as_ref()
                    && let Err(error) = progress.checkpoint(self)
                {
                    retire_batch_request(&mut scheduler, progress.id);
                    results[index] = Some(Err(error));
                    *slot = None;
                }
            }
            if live.iter().all(Option::is_none) {
                break;
            }
            let wall_checks: Vec<_> = live
                .iter()
                .flatten()
                .map(|(progress, _)| move || progress.check_wall(self))
                .collect();
            let controls: Vec<_> = live
                .iter()
                .flatten()
                .zip(&wall_checks)
                .map(|((progress, _), wall)| {
                    (
                        progress.id,
                        WorkCheckpoint::tracked(wall, &progress.work, &self.config, 1),
                    )
                })
                .collect();
            let quantum_error = match scheduler.step_quantum_with_checkpoints(&|id| {
                controls
                    .iter()
                    .find(|(row, _)| *row == id)
                    .expect("scheduled batch row has progress")
                    .1
            }) {
                // Model and checkpoint errors are retained per row. Healthy peers
                // still advance even when the quantum returns the first failure.
                Err(_) | Ok(QuantumOutcome::Stepped { .. }) => None,
                Ok(QuantumOutcome::Idle) => Some(EngineError::Generation(GenerationError::new(
                    "fresh batch requests have no runnable scheduling work",
                ))),
            };
            drop(controls);
            drop(wall_checks);
            let mut deliveries: Vec<_> = (0..count).map(|_| None).collect();
            for (index, slot) in live.iter_mut().enumerate() {
                let Some((progress, _)) = slot.as_ref() else {
                    continue;
                };
                let outcome = (|| {
                    if let Some(error) = scheduler.stream_engine_error(progress.id) {
                        return Err(error.clone());
                    }
                    progress.checkpoint(self)?;
                    if let Some(error) = &quantum_error {
                        return Err(error.clone());
                    }
                    let frames = scheduler.take_frames(progress.id).ok_or_else(|| {
                        EngineError::Generation(GenerationError::new("batch stream disappeared"))
                    })?;
                    let reason = match scheduler.stream_status(progress.id) {
                        Some(StreamStatus::Finished) => Ok(Some(StopReason::EndOfSpeech)),
                        Some(StreamStatus::FrameCapReached) => {
                            Ok(Some(StopReason::FrameCapReached))
                        }
                        Some(
                            StreamStatus::Queued
                            | StreamStatus::Active
                            | StreamStatus::Backpressured,
                        ) => Ok(None),
                        Some(StreamStatus::Cancelled) => Err(EngineError::Cancelled),
                        Some(StreamStatus::AwaitingText) => {
                            Err(EngineError::Generation(GenerationError::new(
                                "a fresh batch request cannot await additional text",
                            )))
                        }
                        Some(StreamStatus::Failed) | None => Err(EngineError::Generation(
                            GenerationError::new("batch stream has no recorded terminal outcome"),
                        )),
                    }?;
                    Ok((frames, reason))
                })();
                match outcome {
                    Ok((frames, reason)) => {
                        // Retire terminal generation before codec work, retaining
                        // only the bounded final code packet and decoder state.
                        if reason.is_some() {
                            retire_batch_request(&mut scheduler, progress.id);
                        }
                        deliveries[index] = Some((frames, reason));
                    }
                    Err(error) => {
                        retire_batch_request(&mut scheduler, progress.id);
                        results[index] = Some(Err(error));
                        *slot = None;
                    }
                }
            }

            // Borrow each progress record separately from its consumer so a
            // concrete codec cohort can advance independent states in one call.
            // The cells expose only earned frame credits to the checkpoints.
            let mut bindings: Vec<_> = live
                .iter_mut()
                .zip(deliveries)
                .enumerate()
                .filter_map(|(index, (slot, delivery))| {
                    let (progress, consumer) = slot.as_mut()?;
                    let (frames, reason) = delivery?;
                    Some((index, &*progress, consumer, frames, reason))
                })
                .collect();
            let checkpoints: Vec<_> = bindings
                .iter()
                .map(|(_, progress, _, _, _)| {
                    let progress = *progress;
                    move || progress.check_wall(self)
                })
                .collect();
            let mut rows: Vec<_> = bindings
                .iter_mut()
                .zip(&checkpoints)
                .map(|((_, progress, consumer, frames, reason), checkpoint)| {
                    crate::pcm::ConsumerBatchRow {
                        consumer: &mut **consumer,
                        frames: std::mem::take(frames),
                        flush: reason.is_some(),
                        checkpoint: WorkCheckpoint::tracked(
                            checkpoint,
                            &progress.work,
                            &self.config,
                            1,
                        ),
                        delivered_frames: &progress.delivered_frames,
                        result: Err(EngineError::Generation(GenerationError::new(
                            "batch consumer did not report a delivery outcome",
                        ))),
                    }
                })
                .collect();
            C::consume_batch(&mut rows);
            let outcomes: Vec<_> = rows.into_iter().map(|row| row.result).collect();
            drop(checkpoints);
            let completed: Vec<_> = bindings
                .into_iter()
                .map(|(index, _, _, _, reason)| (index, reason))
                .collect();
            for ((index, reason), outcome) in completed.into_iter().zip(outcomes) {
                let (progress, consumer) = live[index]
                    .take()
                    .expect("a borrowed batch consumer must remain live");
                // A later peer callback can cancel or exhaust an earlier row,
                // including a terminal row with no output of its own. Recheck
                // still-successful work after the entire cohort has returned;
                // already-established failures retain their original outcome.
                let outcome = outcome.and_then(|()| progress.checkpoint(self));
                match outcome {
                    Ok(()) => match reason {
                        Some(reason) => {
                            results[index] = Some(Ok(finish(progress.complete(reason), &consumer)));
                        }
                        None => live[index] = Some((progress, consumer)),
                    },
                    Err(error) => {
                        retire_batch_request(&mut scheduler, progress.id);
                        results[index] = Some(Err(error));
                    }
                }
            }
        }
        Ok(results
            .into_iter()
            .map(|result| result.expect("every batch request has a terminal result"))
            .collect())
    }
}

fn retire_batch_request<G: FrameGenerator>(
    scheduler: &mut ContinuousBatchScheduler<G>,
    id: StreamId,
) {
    scheduler.cancel(id);
    let _ = scheduler.retire(id);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NormalizationMode, NormalizationTrace};

    /// Mock frame generator producing deterministic, distinct token streams per instance.
    struct MockGenerator {
        id: usize,
        total_frames: usize,
        current_frame: usize,
        stall_at_frame: Option<usize>,
        failure_at_frame: Option<usize>,
        is_finished_text: bool,
        next_calls: usize,
        append_calls: usize,
        finish_calls: usize,
        geometry: Option<PromptGeometry>,
        forbid_begin: bool,
        append_token_override: Option<u64>,
        delay_at_frame: Option<(usize, Duration)>,
    }

    impl MockGenerator {
        fn new(id: usize, total_frames: usize) -> Self {
            Self {
                id,
                total_frames,
                current_frame: 0,
                stall_at_frame: None,
                failure_at_frame: None,
                is_finished_text: true,
                next_calls: 0,
                append_calls: 0,
                finish_calls: 0,
                geometry: None,
                forbid_begin: false,
                append_token_override: None,
                delay_at_frame: None,
            }
        }

        fn with_stall(id: usize, total_frames: usize, stall_at: usize) -> Self {
            Self {
                stall_at_frame: Some(stall_at),
                is_finished_text: false,
                ..Self::new(id, total_frames)
            }
        }

        fn with_failure(id: usize, total_frames: usize, failure_at: usize) -> Self {
            Self {
                failure_at_frame: Some(failure_at),
                ..Self::new(id, total_frames)
            }
        }
    }

    impl FrameGenerator for MockGenerator {
        fn prompt_geometry(
            &self,
            prepared: &PreparedText,
            _mode: UtteranceStart,
        ) -> Result<PromptGeometry, GenerationError> {
            Ok(self.geometry.unwrap_or_else(|| {
                PromptGeometry::for_text_tokens(prepared.token_ids.len() as u64)
            }))
        }

        fn begin_utterance(
            &mut self,
            _prepared: &PreparedText,
            _mode: UtteranceStart,
        ) -> Result<(), GenerationError> {
            assert!(
                !self.forbid_begin,
                "rejected input must never reach prefill"
            );
            self.current_frame = 0;
            Ok(())
        }

        fn appended_text_tokens(&self, prepared: &PreparedText) -> Result<u64, GenerationError> {
            Ok(self
                .append_token_override
                .unwrap_or(prepared.token_ids.len() as u64))
        }

        fn append_text(&mut self, _prepared: &PreparedText) -> Result<(), GenerationError> {
            self.append_calls += 1;
            self.stall_at_frame = None;
            Ok(())
        }

        fn finish_text(&mut self) -> Result<(), GenerationError> {
            self.finish_calls += 1;
            self.is_finished_text = true;
            self.stall_at_frame = None;
            Ok(())
        }

        fn next_frame(&mut self) -> Result<FrameStep, GenerationError> {
            self.next_calls += 1;
            if let Some((frame, delay)) = self.delay_at_frame
                && self.current_frame == frame
            {
                std::thread::sleep(delay);
            }
            if self.failure_at_frame == Some(self.current_frame) {
                return Err(GenerationError::new(format!(
                    "stream {} failed at frame {}",
                    self.id, self.current_frame,
                )));
            }

            if let Some(stall) = self.stall_at_frame
                && self.current_frame == stall
                && !self.is_finished_text
            {
                return Ok(FrameStep::AwaitingText);
            }

            if self.current_frame >= self.total_frames {
                return Ok(FrameStep::Finished);
            }

            // Generate deterministic 16-code frame:
            // primary token = stream_id * 1000 + frame_idx
            // residuals = depth * 10 + frame_idx
            let mut codes = Vec::with_capacity(16);
            codes.push((self.id * 1000 + self.current_frame) as u32);
            for depth in 1..16 {
                codes.push((depth * 10 + self.current_frame) as u32);
            }

            self.current_frame += 1;
            Ok(FrameStep::Frame(CodeFrame { codes }))
        }
    }

    type CohortCalls = std::rc::Rc<std::cell::RefCell<Vec<Vec<usize>>>>;

    /// A scheduler must use this generator's cohort hook, including for one row.
    /// The inner fake supplies deterministic per-row state and injected failures.
    struct CohortGenerator {
        inner: MockGenerator,
        calls: CohortCalls,
        report_result: bool,
    }

    impl CohortGenerator {
        fn new(inner: MockGenerator, calls: &CohortCalls) -> Self {
            Self {
                inner,
                calls: std::rc::Rc::clone(calls),
                report_result: true,
            }
        }
    }

    impl FrameGenerator for CohortGenerator {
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
            panic!("scheduler bypassed the generator's cohort hook");
        }

        fn next_frames(
            generators: &mut [&mut Self],
            outputs: &mut [Result<FrameStep, GenerationError>],
        ) {
            assert_eq!(generators.len(), outputs.len());
            let ids = generators.iter().map(|g| g.inner.id).collect();
            generators[0].calls.borrow_mut().push(ids);
            for (generator, output) in generators.iter_mut().zip(outputs) {
                if generator.report_result {
                    *output = generator.inner.next_frame();
                }
            }
        }

        fn next_frames_with_checkpoints(
            generators: &mut [&mut Self],
            checkpoints: &[WorkCheckpoint<'_>],
            outputs: &mut [Result<FrameStep, EngineError>],
        ) {
            assert_eq!(generators.len(), outputs.len());
            assert_eq!(generators.len(), checkpoints.len());
            let ids = generators.iter().map(|g| g.inner.id).collect();
            generators[0].calls.borrow_mut().push(ids);
            for ((generator, checkpoint), output) in
                generators.iter_mut().zip(checkpoints).zip(outputs)
            {
                if generator.report_result {
                    let _scope = checkpoint.scope();
                    *output = generator
                        .inner
                        .next_frame_with_checkpoint(&|| checkpoint.check());
                }
            }
        }
    }

    fn cohort_scheduler(
        max_batch_size: usize,
        max_admitted_streams: usize,
    ) -> ContinuousBatchScheduler<CohortGenerator> {
        ContinuousBatchScheduler::new(BatchSchedulerConfig {
            policy: BatchingPolicy::Throughput {
                max_batch_size,
                queue_delay: Duration::ZERO,
            },
            max_admitted_streams,
            ..Default::default()
        })
    }

    fn dummy_prepared() -> PreparedText {
        PreparedText::new(
            vec![1, 2, 3],
            NormalizationTrace {
                mode: NormalizationMode::Verbatim,
                unicode_version: "16.0".to_owned(),
                changes: Vec::new(),
            },
        )
    }

    #[test]
    fn live_coalescing_uses_the_oldest_deadline_and_only_waits_for_new_work() {
        let mut config = BatchSchedulerConfig {
            max_admitted_streams: 4,
            policy: BatchingPolicy::Throughput {
                max_batch_size: 3,
                queue_delay: Duration::from_millis(5),
            },
            ..Default::default()
        };
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        assert_eq!(
            config.live_wait(1, 1, Some(start), at(0)),
            Duration::from_millis(5)
        );
        assert_eq!(
            config.live_wait(2, 2, Some(start), at(3)),
            Duration::from_millis(2)
        );
        assert!(config.live_wait(1, 1, Some(start), at(5)).is_zero());
        assert!(config.live_wait(1, 1, Some(start), at(500)).is_zero());
        assert!(config.live_wait(3, 3, Some(start), at(1)).is_zero());
        assert!(config.live_wait(1, 4, Some(start), at(1)).is_zero());
        assert!(config.live_wait(1, 1, None, at(0)).is_zero());
        assert!(config.live_wait(0, 0, None, at(0)).is_zero());
        config.policy = BatchingPolicy::Latency;
        assert!(config.live_wait(1, 1, Some(start), at(0)).is_zero());
    }

    #[test]
    fn live_dispatch_accepts_a_rendezvous_arrival_then_polls_controls_between_frames() {
        use std::sync::mpsc::sync_channel;

        let prepared = dummy_prepared();
        let mut scheduler = ContinuousBatchScheduler::new(BatchSchedulerConfig {
            max_admitted_streams: 4,
            policy: BatchingPolicy::Throughput {
                max_batch_size: 2,
                queue_delay: Duration::from_secs(5),
            },
            ..Default::default()
        });
        let first = scheduler
            .admit(MockGenerator::new(1, 2), &prepared, UtteranceStart::Fresh)
            .unwrap();
        let (sender, inbox) = sync_channel(0);
        // This sender cannot complete until the owner actually receives its command.
        let producer = std::thread::spawn(move || sender.send(2).unwrap());
        let mut second = None;
        scheduler
            .step_live(&inbox, |scheduler, id| {
                second = Some(
                    scheduler
                        .admit(MockGenerator::new(id, 2), &prepared, UtteranceStart::Fresh)
                        .unwrap(),
                );
            })
            .unwrap();
        drop(inbox);
        producer.join().unwrap();
        let second = second.unwrap();
        assert_eq!(scheduler.metrics().peak_batch_size, 2);
        assert_eq!(scheduler.take_frames(first).unwrap().len(), 1);
        assert_eq!(scheduler.take_frames(second).unwrap().len(), 1);
        assert!(scheduler.first_ready_at.is_none());

        let (sender, inbox) = sync_channel(2);
        sender.send(first).unwrap();
        scheduler
            .step_live(&inbox, |scheduler, id| assert!(scheduler.cancel(id)))
            .unwrap();
        assert_eq!(
            scheduler.stream_status(first),
            Some(StreamStatus::Cancelled)
        );
        assert_eq!(scheduler.take_frames(second).unwrap().len(), 1);

        let (sender, inbox) = sync_channel::<()>(1);
        drop(sender);
        scheduler.step_live(&inbox, |_, ()| unreachable!()).unwrap();
        assert_eq!(
            scheduler.stream_status(second),
            Some(StreamStatus::Finished)
        );
    }

    fn test_scheduler(
        max_batch_size: usize,
        max_admitted_streams: usize,
    ) -> ContinuousBatchScheduler<MockGenerator> {
        ContinuousBatchScheduler::new(BatchSchedulerConfig {
            policy: BatchingPolicy::Throughput {
                max_batch_size,
                queue_delay: Duration::ZERO,
            },
            max_admitted_streams,
            ..Default::default()
        })
    }

    fn singleton_frames(id: usize, total_frames: usize) -> Vec<CodeFrame> {
        let mut generator = MockGenerator::new(id, total_frames);
        generator
            .begin_utterance(&dummy_prepared(), UtteranceStart::Fresh)
            .unwrap();
        let mut frames = Vec::new();
        for _ in 0..total_frames {
            let FrameStep::Frame(frame) = generator.next_frame().unwrap() else {
                panic!("singleton generator ended before its expected frame count");
            };
            frames.push(frame);
        }
        assert_eq!(generator.next_frame().unwrap(), FrameStep::Finished);
        frames
    }

    #[test]
    fn cohort_hook_preserves_rotation_cancellation_and_per_stream_frame_caps() {
        let text = dummy_prepared();
        let calls = CohortCalls::default();
        let mut scheduler = ContinuousBatchScheduler::with_admission_policy(
            BatchSchedulerConfig {
                policy: BatchingPolicy::Throughput {
                    max_batch_size: 2,
                    queue_delay: Duration::ZERO,
                },
                max_admitted_streams: 3,
                ..Default::default()
            },
            AdmissionPolicy {
                max_new_tokens: 2,
                heuristic_eos_backstop: false,
                ..Default::default()
            },
        );
        let mut ids = Vec::new();
        for id in 1..=3 {
            ids.push(
                scheduler
                    .admit(
                        CohortGenerator::new(MockGenerator::new(id, 10), &calls),
                        &text,
                        UtteranceStart::Fresh,
                    )
                    .unwrap(),
            );
        }

        scheduler.step_quantum().unwrap();
        assert!(scheduler.cancel(ids[1]));
        scheduler.step_quantum().unwrap();
        scheduler.step_quantum().unwrap();
        assert_eq!(scheduler.step_quantum().unwrap(), QuantumOutcome::Idle);

        // The last-admitted row goes first in the second cohort; BTreeMap order
        // would reverse it. A cancelled or capped row never reaches another hook.
        assert_eq!(*calls.borrow(), vec![vec![1, 2], vec![3, 1], vec![3]]);
        for index in [0, 2] {
            assert_eq!(
                scheduler.stream_status(ids[index]),
                Some(StreamStatus::FrameCapReached),
            );
            assert_eq!(
                scheduler.take_frames(ids[index]).unwrap(),
                singleton_frames(index + 1, 2),
            );
        }
        assert_eq!(
            scheduler.stream_status(ids[1]),
            Some(StreamStatus::Cancelled)
        );
        assert_eq!(
            scheduler.take_frames(ids[1]).unwrap(),
            singleton_frames(2, 1)
        );
        assert_eq!(scheduler.metrics().total_stream_steps_evaluated, 5);
        assert_eq!(scheduler.metrics().total_frames_emitted, 5);
    }

    #[test]
    fn cohort_hook_errors_at_every_row_preserve_peer_progress_and_queue_order() {
        for failed_id in 1..=3 {
            let text = dummy_prepared();
            let calls = CohortCalls::default();
            let mut scheduler = cohort_scheduler(3, 4);
            let mut ids = Vec::new();
            for id in 1..=4 {
                let inner = if id == failed_id {
                    MockGenerator::with_failure(id, 2, 0)
                } else {
                    MockGenerator::new(id, 2)
                };
                ids.push(
                    scheduler
                        .admit(
                            CohortGenerator::new(inner, &calls),
                            &text,
                            UtteranceStart::Fresh,
                        )
                        .unwrap(),
                );
            }

            let error = GenerationError::new(format!("stream {failed_id} failed at frame 0"));
            assert_eq!(
                scheduler.step_quantum(),
                Err(EngineError::Generation(error.clone()))
            );
            assert_eq!(scheduler.stream_error(ids[failed_id - 1]), Some(&error));
            for id in &ids[..3] {
                assert_eq!(scheduler.streams[id].generator.inner.next_calls, 1);
            }
            assert_eq!(scheduler.streams[&ids[3]].generator.inner.next_calls, 0);
            let expected_next: Vec<_> = std::iter::once(4)
                .chain((1..=3).filter(|id| *id != failed_id))
                .collect();
            for _ in 0..4 {
                scheduler.step_quantum().unwrap();
            }
            assert_eq!(calls.borrow()[0], vec![1, 2, 3]);
            assert_eq!(calls.borrow()[1], expected_next);
            assert_eq!(scheduler.active_stream_count(), 0);
            for (index, &id) in ids.iter().enumerate() {
                if index + 1 == failed_id {
                    assert_eq!(scheduler.stream_status(id), Some(StreamStatus::Failed));
                    assert_eq!(scheduler.streams[&id].generator.inner.next_calls, 1);
                    assert!(scheduler.take_frames(id).unwrap().is_empty());
                } else {
                    assert_eq!(scheduler.stream_status(id), Some(StreamStatus::Finished));
                    assert_eq!(
                        scheduler.take_frames(id).unwrap(),
                        singleton_frames(index + 1, 2)
                    );
                }
            }
            assert_eq!(scheduler.metrics().total_streams_failed, 1);
            assert_eq!(scheduler.metrics().total_frames_emitted, 6);
        }
    }

    #[test]
    fn cohort_hook_records_finish_and_text_stall_even_when_a_peer_fails() {
        let text = dummy_prepared();
        let calls = CohortCalls::default();
        let mut scheduler = cohort_scheduler(4, 4);
        let mut ids = Vec::new();
        for (inner, mode) in [
            (MockGenerator::with_failure(1, 1, 0), UtteranceStart::Fresh),
            (MockGenerator::new(2, 0), UtteranceStart::Fresh),
            (
                MockGenerator::with_stall(3, 1, 0),
                UtteranceStart::Continuation,
            ),
            (MockGenerator::new(4, 1), UtteranceStart::Fresh),
        ] {
            ids.push(
                scheduler
                    .admit(CohortGenerator::new(inner, &calls), &text, mode)
                    .unwrap(),
            );
        }
        assert!(matches!(
            scheduler.step_quantum(),
            Err(EngineError::Generation(_))
        ));
        assert_eq!(scheduler.stream_status(ids[0]), Some(StreamStatus::Failed));
        assert_eq!(
            scheduler.stream_status(ids[1]),
            Some(StreamStatus::Finished)
        );
        assert_eq!(
            scheduler.stream_status(ids[2]),
            Some(StreamStatus::AwaitingText)
        );
        assert_eq!(scheduler.stream_status(ids[3]), Some(StreamStatus::Active));
        scheduler.step_quantum().unwrap();
        assert_eq!(scheduler.step_quantum().unwrap(), QuantumOutcome::Idle);
        assert_eq!(scheduler.streams[&ids[2]].generator.inner.next_calls, 1);

        scheduler.append_text(ids[2], &text).unwrap();
        scheduler.finish_text(ids[2]).unwrap();
        scheduler.step_quantum().unwrap();
        scheduler.step_quantum().unwrap();
        assert_eq!(scheduler.step_quantum().unwrap(), QuantumOutcome::Idle);
        assert_eq!(
            *calls.borrow(),
            vec![vec![1, 2, 3, 4], vec![4], vec![3], vec![3]]
        );
        assert_eq!(
            scheduler.take_frames(ids[2]).unwrap(),
            singleton_frames(3, 1)
        );
        assert_eq!(
            scheduler.take_frames(ids[3]).unwrap(),
            singleton_frames(4, 1)
        );
    }

    #[test]
    fn cohort_hook_missing_outcome_fails_only_the_unreported_stream() {
        let text = dummy_prepared();
        let calls = CohortCalls::default();
        let mut scheduler = cohort_scheduler(2, 2);
        let mut unreported = CohortGenerator::new(MockGenerator::new(1, 1), &calls);
        unreported.report_result = false;
        let missing = scheduler
            .admit(unreported, &text, UtteranceStart::Fresh)
            .unwrap();
        let healthy = scheduler
            .admit(
                CohortGenerator::new(MockGenerator::new(2, 1), &calls),
                &text,
                UtteranceStart::Fresh,
            )
            .unwrap();
        let error = GenerationError::new("batch generator did not report a result");
        assert_eq!(
            scheduler.step_quantum(),
            Err(EngineError::Generation(error.clone()))
        );
        assert_eq!(scheduler.stream_error(missing), Some(&error));
        assert_eq!(scheduler.stream_status(missing), Some(StreamStatus::Failed));
        scheduler.step_quantum().unwrap();
        assert_eq!(
            scheduler.stream_status(healthy),
            Some(StreamStatus::Finished)
        );
        assert_eq!(
            scheduler.take_frames(healthy).unwrap(),
            singleton_frames(2, 1)
        );
        assert_eq!(*calls.borrow(), vec![vec![1, 2], vec![2]]);
    }

    fn facade_config(max_batch_size: usize, max_admitted_streams: usize) -> BatchSchedulerConfig {
        BatchSchedulerConfig {
            policy: BatchingPolicy::Throughput {
                max_batch_size,
                queue_delay: Duration::ZERO,
            },
            max_admitted_streams,
            ..Default::default()
        }
    }

    fn facade_engine(max_frames: u64) -> TtsEngine {
        TtsEngine::new(crate::EngineConfig {
            admission: AdmissionPolicy {
                max_new_tokens: max_frames,
                heuristic_eos_backstop: false,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap()
    }

    #[test]
    fn cancelled_prefill_consumes_neither_scheduler_capacity_nor_stream_id() {
        use crate::tests::CheckpointGenerator;
        use std::sync::{Arc, atomic::AtomicBool};

        let mut scheduler = ContinuousBatchScheduler::new(facade_config(1, 1));
        let token = CancellationToken::new();
        let generator = |cancel| CheckpointGenerator {
            inner: MockGenerator::new(1, 1),
            cancel,
            delay: Duration::ZERO,
            completed: Arc::new(AtomicBool::new(false)),
        };
        let error = scheduler
            .admit_with_checkpoint(
                generator(Some(token.clone())),
                &dummy_prepared(),
                UtteranceStart::Fresh,
                &|| token.checkpoint(),
            )
            .unwrap_err();
        assert_eq!(error, EngineError::Cancelled);
        assert!(scheduler.is_empty());
        let id = scheduler
            .admit_with_checkpoint(
                generator(None),
                &dummy_prepared(),
                UtteranceStart::Fresh,
                &|| Ok(()),
            )
            .unwrap();
        assert_eq!(id, StreamId(1));
        assert_eq!(scheduler.stream_count(), 1);
    }

    #[test]
    fn finite_batch_prefill_cancellation_is_isolated_from_healthy_rows() {
        use crate::tests::CheckpointGenerator;
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };

        let engine = facade_engine(8);
        let cancelled = CancellationToken::new();
        let completed = [
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        ];
        let requests = (0..2)
            .map(|index| PreparedBatchRequest {
                prepared: dummy_prepared(),
                generator: CheckpointGenerator {
                    inner: MockGenerator::new(index, 1),
                    cancel: (index == 0).then(|| cancelled.clone()),
                    delay: Duration::ZERO,
                    completed: Arc::clone(&completed[index]),
                },
                cancellation: if index == 0 {
                    cancelled.clone()
                } else {
                    CancellationToken::new()
                },
            })
            .collect();
        let mut deliveries = Vec::new();
        let results = engine
            .synthesize_prepared_batch_to(requests, facade_config(2, 2), |index, frame| {
                deliveries.push((index, frame));
                Ok(())
            })
            .unwrap();
        assert_eq!(results[0].as_ref().unwrap_err(), &EngineError::Cancelled);
        assert_eq!(results[1].as_ref().unwrap().generated_frames, 1);
        assert_eq!(deliveries.len(), 1);
        assert_eq!(deliveries[0].0, 1);
        assert!(!completed[0].load(Ordering::Acquire));
        assert!(completed[1].load(Ordering::Acquire));
    }

    #[test]
    fn guarded_quantum_keeps_rotated_stream_identity_and_exact_deadline_errors() {
        use crate::tests::FrameCheckpointGenerator;
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };

        let mut scheduler = ContinuousBatchScheduler::new(facade_config(2, 3));
        let mut ids = Vec::new();
        let mut finished_work = Vec::new();
        for index in 0..3 {
            let completed = Arc::new(AtomicBool::new(false));
            ids.push(
                scheduler
                    .admit(
                        FrameCheckpointGenerator {
                            inner: MockGenerator::new(index + 1, 3),
                            cancel: None,
                            completed: Arc::clone(&completed),
                        },
                        &dummy_prepared(),
                        UtteranceStart::Fresh,
                    )
                    .unwrap(),
            );
            finished_work.push(completed);
        }
        let ready = || Ok(());
        scheduler
            .step_quantum_with_checkpoints(&|_| WorkCheckpoint::untracked(&ready))
            .unwrap();
        // The next cohort is [third, first], rather than map order. Fail the
        // third row at its second internal check, before its fake model advances.
        let checks = Cell::new(0);
        let expired = EngineError::BudgetExceeded(EngineStage::Synthesis);
        let check = |id| {
            if id == ids[2] {
                checks.set(checks.get() + 1);
                if checks.get() == 2 {
                    return Err(expired.clone());
                }
                if checks.get() > 2 {
                    return Err(EngineError::Cancelled);
                }
            }
            Ok(())
        };
        let row_checks: Vec<_> = ids
            .iter()
            .map(|&id| {
                let check = &check;
                move || check(id)
            })
            .collect();
        let result = scheduler.step_quantum_with_checkpoints(&|id| {
            WorkCheckpoint::untracked(&row_checks[ids.iter().position(|&row| row == id).unwrap()])
        });
        assert_eq!(result, Err(expired.clone()));
        // A later cancellation must not replace the recorded deadline failure.
        assert_eq!(checks.get(), 2);
        assert_eq!(scheduler.stream_engine_error(ids[2]), Some(&expired));
        assert_eq!(scheduler.stream_error(ids[2]), None);
        assert_eq!(scheduler.stream_status(ids[2]), Some(StreamStatus::Failed));
        assert_eq!(
            scheduler.append_text(ids[2], &dummy_prepared()),
            Err(expired.clone())
        );
        assert_eq!(scheduler.finish_text(ids[2]), Err(expired.clone()));
        assert!(scheduler.take_frames(ids[2]).unwrap().is_empty());
        assert!(!finished_work[2].load(Ordering::Acquire));
        assert_eq!(
            scheduler.take_frames(ids[0]).unwrap(),
            singleton_frames(1, 2)
        );
        assert_eq!(
            scheduler.take_frames(ids[1]).unwrap(),
            singleton_frames(2, 1)
        );
        let retired = scheduler.retire(ids[2]).unwrap();
        assert_eq!(retired.engine_error(), Some(&expired));
        assert_eq!(retired.error(), None);
        assert_eq!(scheduler.stream_engine_error(ids[2]), None);
        scheduler
            .step_quantum_with_checkpoints(&|_| WorkCheckpoint::untracked(&ready))
            .unwrap();
        assert_eq!(scheduler.metrics().total_streams_failed, 1);
    }

    #[test]
    fn prepared_batch_interrupts_one_frame_without_delivering_it_or_stopping_peers() {
        use crate::tests::FrameCheckpointGenerator;
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };

        let engine = facade_engine(4);
        let cancelled = CancellationToken::new();
        let interrupted_work = Arc::new(AtomicBool::new(false));
        let healthy_work = Arc::new(AtomicBool::new(false));
        let requests = vec![
            PreparedBatchRequest {
                prepared: dummy_prepared(),
                generator: FrameCheckpointGenerator {
                    inner: MockGenerator::new(1, 2),
                    cancel: Some(cancelled.clone()),
                    completed: Arc::clone(&interrupted_work),
                },
                cancellation: cancelled,
            },
            PreparedBatchRequest {
                prepared: dummy_prepared(),
                generator: FrameCheckpointGenerator {
                    inner: MockGenerator::new(2, 2),
                    cancel: None,
                    completed: Arc::clone(&healthy_work),
                },
                cancellation: CancellationToken::new(),
            },
        ];
        let mut delivered = Vec::new();
        let results = engine
            .synthesize_prepared_batch_to(requests, facade_config(2, 2), |index, frame| {
                delivered.push((index, frame));
                Ok(())
            })
            .unwrap();
        assert_eq!(results[0], Err(EngineError::Cancelled));
        assert_eq!(
            results[1].as_ref().unwrap().stop_reason,
            StopReason::EndOfSpeech
        );
        assert_eq!(results[1].as_ref().unwrap().generated_frames, 2);
        assert_eq!(
            delivered,
            singleton_frames(2, 2)
                .into_iter()
                .map(|frame| (1, frame))
                .collect::<Vec<_>>()
        );
        assert!(!interrupted_work.load(Ordering::Acquire));
        assert!(healthy_work.load(Ordering::Acquire));
        assert!(
            engine
                .synthesize_prepared_batch_to::<FrameCheckpointGenerator<MockGenerator>>(
                    Vec::new(),
                    facade_config(1, 1),
                    |_, _| Ok(()),
                )
                .unwrap()
                .is_empty()
        );
    }

    fn facade_request(
        inner: MockGenerator,
        calls: &CohortCalls,
    ) -> PreparedBatchRequest<CohortGenerator> {
        PreparedBatchRequest {
            prepared: dummy_prepared(),
            generator: CohortGenerator::new(inner, calls),
            cancellation: CancellationToken::new(),
        }
    }

    type DropEvidence = std::rc::Rc<std::cell::Cell<(usize, bool)>>;

    struct ObservedBatchGenerator<'a> {
        inner: CohortGenerator,
        engine: &'a TtsEngine,
        drops: DropEvidence,
        prefill_error: bool,
        prefill_delay: Duration,
        step_delay: Duration,
        cancel_after_step: Option<CancellationToken>,
    }

    impl<'a> ObservedBatchGenerator<'a> {
        fn new(
            engine: &'a TtsEngine,
            inner: MockGenerator,
            calls: &CohortCalls,
            drops: &DropEvidence,
        ) -> Self {
            Self {
                inner: CohortGenerator::new(inner, calls),
                engine,
                drops: std::rc::Rc::clone(drops),
                prefill_error: false,
                prefill_delay: Duration::ZERO,
                step_delay: Duration::ZERO,
                cancel_after_step: None,
            }
        }

        fn request(self) -> PreparedBatchRequest<Self> {
            PreparedBatchRequest {
                prepared: dummy_prepared(),
                generator: self,
                cancellation: CancellationToken::new(),
            }
        }
    }

    impl FrameGenerator for ObservedBatchGenerator<'_> {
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
            if !self.prefill_delay.is_zero() {
                std::thread::sleep(self.prefill_delay);
            }
            if self.prefill_error {
                return Err(GenerationError::new("injected prefill failure"));
            }
            self.inner.begin_utterance(prepared, mode)
        }
        fn append_text(&mut self, prepared: &PreparedText) -> Result<(), GenerationError> {
            self.inner.append_text(prepared)
        }
        fn finish_text(&mut self) -> Result<(), GenerationError> {
            self.inner.finish_text()
        }
        fn next_frame(&mut self) -> Result<FrameStep, GenerationError> {
            panic!("batch facade bypassed the cohort hook")
        }
        fn next_frames(
            generators: &mut [&mut Self],
            outputs: &mut [Result<FrameStep, GenerationError>],
        ) {
            {
                let mut inner: Vec<_> = generators.iter_mut().map(|row| &mut row.inner).collect();
                CohortGenerator::next_frames(&mut inner, outputs);
            }
            for row in generators {
                if !row.step_delay.is_zero() {
                    std::thread::sleep(row.step_delay);
                }
                if let Some(token) = row.cancel_after_step.take() {
                    token.cancel();
                }
            }
        }
        fn next_frames_with_checkpoints(
            generators: &mut [&mut Self],
            checkpoints: &[WorkCheckpoint<'_>],
            outputs: &mut [Result<FrameStep, EngineError>],
        ) {
            {
                let mut inner: Vec<_> = generators.iter_mut().map(|row| &mut row.inner).collect();
                CohortGenerator::next_frames_with_checkpoints(&mut inner, checkpoints, outputs);
            }
            for (row, checkpoint) in generators.iter_mut().zip(checkpoints) {
                let _scope = checkpoint.scope();
                if !row.step_delay.is_zero() {
                    std::thread::sleep(row.step_delay);
                }
                if let Some(token) = row.cancel_after_step.take() {
                    token.cancel();
                }
            }
        }
    }

    impl Drop for ObservedBatchGenerator<'_> {
        fn drop(&mut self) {
            let result = self.engine.synthesize_prepared_batch_to::<CohortGenerator>(
                Vec::new(),
                facade_config(1, 1),
                |_, _| Ok(()),
            );
            let (count, held) = self.drops.get();
            // Record instead of asserting in Drop: a failing unwind test should
            // report the contract violation, never double-panic and abort.
            self.drops
                .set((count + 1, held && result == Err(EngineError::Busy)));
        }
    }

    #[test]
    fn prepared_batch_callbacks_keep_original_indices_and_report_caps_without_eos() {
        let engine = facade_engine(3);
        let calls = CohortCalls::default();
        let requests = vec![
            facade_request(MockGenerator::new(1, 1), &calls),
            facade_request(MockGenerator::new(2, 10), &calls),
            facade_request(MockGenerator::new(3, 0), &calls),
        ];
        let mut output = vec![Vec::new(); 3];
        let results = engine
            .synthesize_prepared_batch_to(requests, facade_config(2, 3), |index, frame| {
                assert_eq!(
                    engine.synthesize_prepared_batch_to::<CohortGenerator>(
                        Vec::new(),
                        facade_config(1, 1),
                        |_, _| Ok(())
                    ),
                    Err(EngineError::Busy),
                    "one lease must cover every callback",
                );
                output[index].push(frame);
                Ok(())
            })
            .unwrap();
        assert_eq!(
            *calls.borrow(),
            vec![vec![1, 2], vec![3, 1], vec![2], vec![2]]
        );
        assert_eq!(output[0], singleton_frames(1, 1));
        assert_eq!(output[1], singleton_frames(2, 3));
        assert!(output[2].is_empty());
        for (index, expected) in [
            (0, StopReason::EndOfSpeech),
            (1, StopReason::FrameCapReached),
            (2, StopReason::EndOfSpeech),
        ] {
            let result = results[index].as_ref().unwrap();
            assert_eq!(result.stop_reason, expected);
            assert_eq!(result.frame_limit, 3);
            assert_eq!(result.generated_frames as usize, output[index].len());
            assert_eq!(result.prepared_token_count, 3);
            assert_eq!(result.utterance_start, UtteranceStart::Fresh);
            assert!(result.code_frames.is_empty());
        }
        assert!(
            engine
                .synthesize_prepared_batch_to::<CohortGenerator>(
                    Vec::new(),
                    facade_config(1, 1),
                    |_, _| Ok(())
                )
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn prepared_batch_isolates_model_callback_and_unexpected_text_stall_errors() {
        let engine = facade_engine(5);
        let calls = CohortCalls::default();
        let requests = vec![
            facade_request(MockGenerator::with_failure(1, 2, 0), &calls),
            facade_request(MockGenerator::new(2, 3), &calls),
            facade_request(MockGenerator::with_stall(3, 1, 0), &calls),
            facade_request(MockGenerator::new(4, 2), &calls),
        ];
        let callback_error = GenerationError::new("sink refused this stream's frame");
        let mut output = vec![Vec::new(); 4];
        let results = engine
            .synthesize_prepared_batch_to(requests, facade_config(4, 4), |index, frame| {
                if index == 1 {
                    return Err(callback_error.clone());
                }
                output[index].push(frame);
                Ok(())
            })
            .unwrap();
        assert_eq!(
            results[0],
            Err(EngineError::Generation(GenerationError::new(
                "stream 1 failed at frame 0"
            )))
        );
        assert_eq!(results[1], Err(EngineError::Generation(callback_error)));
        assert_eq!(
            results[2],
            Err(EngineError::Generation(GenerationError::new(
                "a fresh batch request cannot await additional text"
            )))
        );
        assert_eq!(
            results[3].as_ref().unwrap().stop_reason,
            StopReason::EndOfSpeech
        );
        assert_eq!(output[3], singleton_frames(4, 2));
        assert!(output[..3].iter().all(Vec::is_empty));
        assert_eq!(*calls.borrow(), vec![vec![1, 2, 3, 4], vec![4], vec![4]]);
    }

    #[test]
    fn prepared_batch_callback_cancels_an_already_capped_peer_before_delivery() {
        let engine = facade_engine(1);
        let calls = CohortCalls::default();
        let first = facade_request(MockGenerator::new(1, 10), &calls);
        let mut skipped = facade_request(MockGenerator::new(2, 10), &calls);
        skipped.generator.inner.forbid_begin = true;
        skipped.cancellation.cancel();
        let peer = facade_request(MockGenerator::new(3, 10), &calls);
        let peer_token = peer.cancellation.clone();
        let mut delivered = Vec::new();
        let results = engine
            .synthesize_prepared_batch_to(
                vec![first, skipped, peer],
                facade_config(3, 3),
                |index, frame| {
                    delivered.push((index, frame));
                    peer_token.cancel();
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(
            results[0].as_ref().unwrap().stop_reason,
            StopReason::FrameCapReached
        );
        assert_eq!(results[1], Err(EngineError::Cancelled));
        assert_eq!(results[2], Err(EngineError::Cancelled));
        assert_eq!(delivered.len(), 1);
        assert_eq!(delivered[0].0, 0);
        assert_eq!(delivered[0].1, singleton_frames(1, 1)[0]);
        assert_eq!(*calls.borrow(), vec![vec![1, 3]]);
    }

    #[test]
    fn prepared_batch_callback_cancellation_precedes_its_returned_error() {
        let engine = facade_engine(1);
        let calls = CohortCalls::default();
        let request = facade_request(MockGenerator::new(1, 2), &calls);
        let cancellation = request.cancellation.clone();
        let results = engine
            .synthesize_prepared_batch_to(vec![request], facade_config(1, 1), |_, _| {
                cancellation.cancel();
                Err(GenerationError::new("callback also returned an error"))
            })
            .unwrap();
        assert_eq!(results, vec![Err(EngineError::Cancelled)]);
        assert_eq!(*calls.borrow(), vec![vec![1]]);
    }

    #[test]
    fn prepared_batch_later_callback_cancels_earlier_empty_eos_and_delivered_cap() {
        for empty_eos in [false, true] {
            let engine = facade_engine(1);
            let calls = CohortCalls::default();
            let first = facade_request(MockGenerator::new(1, usize::from(!empty_eos)), &calls);
            let cancellation = first.cancellation.clone();
            let peer = facade_request(MockGenerator::new(2, 2), &calls);
            let mut delivered = Vec::new();
            let results = engine
                .synthesize_prepared_batch_to(
                    vec![first, peer],
                    facade_config(2, 2),
                    |index, frame| {
                        delivered.push((index, frame));
                        if index == 1 {
                            cancellation.cancel();
                        }
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(results[0], Err(EngineError::Cancelled));
            assert_eq!(
                results[1].as_ref().unwrap().stop_reason,
                StopReason::FrameCapReached
            );
            assert_eq!(delivered.len(), 1 + usize::from(!empty_eos));
            if !empty_eos {
                assert_eq!(delivered[0], (0, singleton_frames(1, 1)[0].clone()));
            }
            assert_eq!(delivered.last().unwrap().0, 1);
            assert_eq!(*calls.borrow(), vec![vec![1, 2]]);
            assert!(
                engine
                    .synthesize_prepared_batch_to::<CohortGenerator>(
                        Vec::new(),
                        facade_config(1, 1),
                        |_, _| Ok(())
                    )
                    .is_ok()
            );
        }
    }

    #[test]
    fn prepared_batch_later_callback_does_not_rewrite_established_sink_failure() {
        let engine = facade_engine(1);
        let calls = CohortCalls::default();
        let first = facade_request(MockGenerator::new(1, 2), &calls);
        let cancellation = first.cancellation.clone();
        let peer = facade_request(MockGenerator::new(2, 2), &calls);
        let failure = GenerationError::new("sink failed before the peer callback");
        let mut delivered = Vec::new();
        let results = engine
            .synthesize_prepared_batch_to(vec![first, peer], facade_config(2, 2), |index, frame| {
                if index == 0 {
                    return Err(failure.clone());
                }
                cancellation.cancel();
                delivered.push((index, frame));
                Ok(())
            })
            .unwrap();
        assert_eq!(results[0], Err(EngineError::Generation(failure)));
        assert!(results[1].is_ok());
        assert_eq!(delivered, vec![(1, singleton_frames(2, 1)[0].clone())]);
        assert_eq!(*calls.borrow(), vec![vec![1, 2]]);
    }

    #[test]
    fn prepared_batch_rejects_invalid_bounds_and_oversized_input_before_prefill() {
        let engine = facade_engine(2);
        for config in [
            facade_config(1, 0),
            facade_config(0, 2),
            facade_config(1, 1),
        ] {
            let calls = CohortCalls::default();
            let mut requests: Vec<_> = (1..=2)
                .map(|id| facade_request(MockGenerator::new(id, 1), &calls))
                .collect();
            for request in &mut requests {
                request.generator.inner.forbid_begin = true;
            }
            let result = engine.synthesize_prepared_batch_to(requests, config, |_, _| {
                panic!("refused batch emitted a frame")
            });
            assert!(matches!(result, Err(EngineError::InvalidConfiguration(_))));
            assert!(calls.borrow().is_empty());
        }
    }

    #[test]
    fn prepared_batch_zero_frames_empty_and_all_cancelled_requests_release_the_lease() {
        let engine = facade_engine(2);
        for count in [0, 2] {
            let calls = CohortCalls::default();
            let mut requests: Vec<_> = (1..=count)
                .map(|id| facade_request(MockGenerator::new(id, 1), &calls))
                .collect();
            for request in &mut requests {
                request.generator.inner.forbid_begin = true;
                request.cancellation.cancel();
            }
            let results = engine
                .synthesize_prepared_batch_to(requests, facade_config(2, 2), |_, _| {
                    panic!("cancelled batch emitted")
                })
                .unwrap();
            assert_eq!(results, vec![Err(EngineError::Cancelled); count]);
            assert!(calls.borrow().is_empty());
        }
        let zero = facade_engine(0);
        let calls = CohortCalls::default();
        let mut request = facade_request(MockGenerator::new(1, 1), &calls);
        request.generator.inner.forbid_begin = true;
        assert_eq!(
            zero.synthesize_prepared_batch_to(vec![request], facade_config(1, 1), |_, _| panic!(
                "zero-frame request emitted"
            ))
            .unwrap(),
            vec![Err(EngineError::ResourceAdmission(
                AdmissionRejection::NoFramesRequested
            ))],
        );
        assert!(
            zero.synthesize_prepared_batch_to::<CohortGenerator>(
                Vec::new(),
                facade_config(1, 1),
                |_, _| Ok(())
            )
            .is_ok()
        );
    }

    #[test]
    fn prepared_batch_admission_refusal_is_per_row_and_healthy_indices_do_not_shift() {
        let engine = facade_engine(2);
        let calls = CohortCalls::default();
        let mut rejected = MockGenerator::new(1, 1);
        rejected.forbid_begin = true;
        rejected.geometry = Some(PromptGeometry::for_text_tokens(MAX_CONTEXT_TOKENS));
        let mut delivered = Vec::new();
        let results = engine
            .synthesize_prepared_batch_to(
                vec![
                    facade_request(rejected, &calls),
                    facade_request(MockGenerator::new(2, 1), &calls),
                ],
                facade_config(2, 2),
                |index, frame| {
                    delivered.push((index, frame));
                    Ok(())
                },
            )
            .unwrap();
        assert!(matches!(
            results[0],
            Err(EngineError::ResourceAdmission(
                AdmissionRejection::PromptExceedsContext { .. }
            ))
        ));
        assert_eq!(
            results[1].as_ref().unwrap().stop_reason,
            StopReason::EndOfSpeech
        );
        assert_eq!(delivered, vec![(1, singleton_frames(2, 1)[0].clone())]);
        assert_eq!(*calls.borrow(), vec![vec![2], vec![2]]);
    }

    #[test]
    fn prepared_batch_aggregate_reserves_shared_weights_once_and_refuses_before_any_prefill() {
        let mut policy = AdmissionPolicy {
            max_new_tokens: 2,
            heuristic_eos_backstop: false,
            weights_resident_bytes: 32 * 1024 * 1024,
            ..Default::default()
        };
        let plan = policy.admit(3).unwrap();
        let total = plan.weights_resident_bytes
            + 2 * (plan.predicted_peak_bytes - plan.weights_resident_bytes);
        policy.budget_bytes = total;
        let engine = TtsEngine::new(crate::EngineConfig {
            admission: policy,
            ..Default::default()
        })
        .unwrap();
        let calls = CohortCalls::default();
        let results = engine
            .synthesize_prepared_batch_to(
                vec![
                    facade_request(MockGenerator::new(1, 1), &calls),
                    facade_request(MockGenerator::new(2, 1), &calls),
                ],
                facade_config(2, 2),
                |_, _| Ok(()),
            )
            .unwrap();
        assert!(results.iter().all(Result::is_ok));

        policy.budget_bytes -= 1;
        let engine = TtsEngine::new(crate::EngineConfig {
            admission: policy,
            ..Default::default()
        })
        .unwrap();
        let calls = CohortCalls::default();
        let drops = std::rc::Rc::new(std::cell::Cell::new((0, true)));
        let requests: Vec<_> = (1..=2)
            .map(|id| {
                let mut inner = MockGenerator::new(id, 1);
                inner.forbid_begin = true;
                ObservedBatchGenerator::new(&engine, inner, &calls, &drops).request()
            })
            .collect();
        assert_eq!(
            engine.synthesize_prepared_batch_to(requests, facade_config(2, 2), |_, _| panic!(
                "over-budget batch emitted"
            )),
            Err(EngineError::BatchResourceAdmission {
                predicted_peak_bytes: total,
                budget_bytes: total - 1
            }),
        );
        assert_eq!(
            drops.get(),
            (2, true),
            "early-return generators must drop before lease release"
        );
        assert!(calls.borrow().is_empty());
    }

    #[test]
    fn prepared_batch_aggregate_overflow_fails_closed_before_prefill() {
        let engine = TtsEngine::new(crate::EngineConfig {
            admission: AdmissionPolicy {
                max_new_tokens: 1,
                heuristic_eos_backstop: false,
                budget_bytes: u64::MAX,
                ring_buffer_bytes: u64::MAX / 2,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
        let calls = CohortCalls::default();
        let drops = std::rc::Rc::new(std::cell::Cell::new((0, true)));
        let requests: Vec<_> = (1..=2)
            .map(|id| {
                let mut inner = MockGenerator::new(id, 1);
                inner.forbid_begin = true;
                ObservedBatchGenerator::new(&engine, inner, &calls, &drops).request()
            })
            .collect();
        assert_eq!(
            engine.synthesize_prepared_batch_to(requests, facade_config(2, 2), |_, _| panic!(
                "overflowed batch emitted"
            )),
            Err(EngineError::ResourceAdmission(
                AdmissionRejection::Overflow {
                    term: "aggregate batch reservation"
                }
            )),
        );
        assert_eq!(drops.get(), (2, true));
    }

    #[test]
    fn prepared_batch_prefill_error_and_mid_cohort_cancellation_do_not_poison_peers() {
        let engine = facade_engine(3);
        let calls = CohortCalls::default();
        let drops = std::rc::Rc::new(std::cell::Cell::new((0, true)));
        let mut failed =
            ObservedBatchGenerator::new(&engine, MockGenerator::new(1, 1), &calls, &drops);
        failed.prefill_error = true;
        let mut cancelled =
            ObservedBatchGenerator::new(&engine, MockGenerator::new(2, 2), &calls, &drops)
                .request();
        cancelled.generator.cancel_after_step = Some(cancelled.cancellation.clone());
        let healthy =
            ObservedBatchGenerator::new(&engine, MockGenerator::new(3, 2), &calls, &drops);
        let mut output = Vec::new();
        let results = engine
            .synthesize_prepared_batch_to(
                vec![failed.request(), cancelled, healthy.request()],
                facade_config(3, 3),
                |index, frame| {
                    output.push((index, frame));
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(
            results[0],
            Err(EngineError::Generation(GenerationError::new(
                "injected prefill failure"
            )))
        );
        assert_eq!(results[1], Err(EngineError::Cancelled));
        assert_eq!(
            results[2].as_ref().unwrap().stop_reason,
            StopReason::EndOfSpeech
        );
        assert_eq!(
            output,
            singleton_frames(3, 2)
                .into_iter()
                .map(|frame| (2, frame))
                .collect::<Vec<_>>()
        );
        assert_eq!(drops.get(), (3, true));
        assert_eq!(*calls.borrow(), vec![vec![2, 3], vec![3], vec![3]]);
    }

    #[test]
    fn prepared_batch_fast_prefix_cannot_hide_a_generator_or_callback_stall() {
        for stalled_generator in [false, true] {
            let engine = TtsEngine::new(crate::EngineConfig {
                synthesis_stage_budget: Duration::from_secs(30),
                synthesis_frame_budget: Duration::from_millis(50),
                admission: AdmissionPolicy {
                    max_new_tokens: 400,
                    heuristic_eos_backstop: false,
                    ..Default::default()
                },
                ..Default::default()
            })
            .unwrap();
            let calls = CohortCalls::default();
            let mut slow = MockGenerator::new(1, 300);
            if stalled_generator {
                slow.delay_at_frame = Some((256, Duration::from_millis(200)));
            }
            let mut delivered = [0; 2];
            let result = engine
                .synthesize_prepared_batch_to(
                    vec![
                        facade_request(slow, &calls),
                        facade_request(MockGenerator::new(2, 300), &calls),
                    ],
                    facade_config(2, 2),
                    |index, _| {
                        delivered[index] += 1;
                        if !stalled_generator && index == 0 && delivered[0] == 257 {
                            std::thread::sleep(Duration::from_millis(200));
                        }
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(
                result[0],
                Err(EngineError::BudgetExceeded(EngineStage::Synthesis))
            );
            assert_eq!(delivered[0], if stalled_generator { 256 } else { 257 });
            assert_eq!(
                delivered[1], 300,
                "a peer's stall is not this row's active work"
            );
            assert_eq!(result[1].as_ref().unwrap().generated_frames, 300);
        }
    }

    #[test]
    fn prepared_batch_enforces_prefill_and_per_row_rolling_deadlines() {
        let engine = TtsEngine::new(crate::EngineConfig {
            synthesis_stage_budget: Duration::from_millis(100),
            synthesis_frame_budget: Duration::from_secs(1),
            admission: AdmissionPolicy {
                max_new_tokens: 3,
                heuristic_eos_backstop: false,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
        for delayed_prefill in [true, false] {
            let calls = CohortCalls::default();
            let drops = std::rc::Rc::new(std::cell::Cell::new((0, true)));
            let healthy =
                ObservedBatchGenerator::new(&engine, MockGenerator::new(1, 1), &calls, &drops);
            let mut slow =
                ObservedBatchGenerator::new(&engine, MockGenerator::new(2, 2), &calls, &drops);
            let requests = if delayed_prefill {
                slow.prefill_delay = Duration::from_millis(150);
                vec![slow.request(), healthy.request()]
            } else {
                // The first row earns a frame allowance before waiting on this
                // peer's slow first step. Only the row without that allowance expires.
                slow.step_delay = Duration::from_millis(150);
                vec![healthy.request(), slow.request()]
            };
            let healthy_index = usize::from(delayed_prefill);
            let mut delivered = Vec::new();
            let results = engine
                .synthesize_prepared_batch_to(requests, facade_config(1, 2), |index, frame| {
                    delivered.push((index, frame));
                    Ok(())
                })
                .unwrap();
            assert_eq!(
                results[1 - healthy_index],
                Err(EngineError::BudgetExceeded(EngineStage::Synthesis))
            );
            assert_eq!(
                results[healthy_index].as_ref().unwrap().stop_reason,
                StopReason::EndOfSpeech
            );
            assert_eq!(
                delivered,
                vec![(healthy_index, singleton_frames(1, 1)[0].clone())]
            );
            assert_eq!(drops.get(), (2, true));
        }
    }

    #[test]
    fn prepared_batch_late_final_callback_cannot_earn_its_way_out_of_expiry() {
        let engine = TtsEngine::new(crate::EngineConfig {
            synthesis_stage_budget: Duration::from_millis(100),
            synthesis_frame_budget: Duration::from_secs(1),
            admission: AdmissionPolicy {
                max_new_tokens: 1,
                heuristic_eos_backstop: false,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
        let calls = CohortCalls::default();
        let mut delivered = 0;
        let results = engine
            .synthesize_prepared_batch_to(
                vec![facade_request(MockGenerator::new(1, 2), &calls)],
                facade_config(1, 1),
                |_, _| {
                    delivered += 1;
                    std::thread::sleep(Duration::from_millis(150));
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(delivered, 1, "accepted partial output remains caller-owned");
        assert_eq!(
            results,
            vec![Err(EngineError::BudgetExceeded(EngineStage::Synthesis))]
        );
        assert_eq!(*calls.borrow(), vec![vec![1]]);
    }

    #[test]
    fn prepared_batch_later_callback_expires_an_earlier_empty_eos() {
        let engine = TtsEngine::new(crate::EngineConfig {
            synthesis_stage_budget: Duration::from_millis(100),
            synthesis_frame_budget: Duration::from_secs(1),
            admission: AdmissionPolicy {
                max_new_tokens: 1,
                heuristic_eos_backstop: false,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
        let calls = CohortCalls::default();
        let mut delivered = Vec::new();
        let results = engine
            .synthesize_prepared_batch_to(
                vec![
                    facade_request(MockGenerator::new(1, 0), &calls),
                    facade_request(MockGenerator::new(2, 1), &calls),
                ],
                facade_config(2, 2),
                |index, frame| {
                    assert_eq!(index, 1);
                    delivered.push(frame);
                    std::thread::sleep(Duration::from_millis(150));
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(delivered, singleton_frames(2, 1));
        assert_eq!(
            results,
            vec![Err(EngineError::BudgetExceeded(EngineStage::Synthesis)); 2]
        );
        assert_eq!(*calls.borrow(), vec![vec![1, 2]]);
    }

    #[test]
    fn prepared_batch_callback_unwind_drops_model_state_before_releasing_engine() {
        let engine = facade_engine(2);
        let calls = CohortCalls::default();
        let drops = std::rc::Rc::new(std::cell::Cell::new((0, true)));
        let generator =
            ObservedBatchGenerator::new(&engine, MockGenerator::new(1, 2), &calls, &drops);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            engine.synthesize_prepared_batch_to(
                vec![generator.request()],
                facade_config(1, 1),
                |_, _| panic!("injected consumer panic"),
            )
        }));
        assert!(outcome.is_err());
        assert_eq!(drops.get(), (1, true));
        assert!(
            engine
                .synthesize_prepared_batch_to::<CohortGenerator>(
                    Vec::new(),
                    facade_config(1, 1),
                    |_, _| Ok(())
                )
                .is_ok()
        );
    }

    #[test]
    fn resource_admission_uses_actual_geometry_and_dtype_before_prefill() {
        let text = dummy_prepared();
        let mut policy = AdmissionPolicy {
            max_new_tokens: 4,
            heuristic_eos_backstop: false,
            kv_dtype: crate::admission::KvDtype::Bf16,
            ..Default::default()
        };
        policy.budget_bytes = policy.admit(10).unwrap().predicted_peak_bytes;
        let mut scheduler = ContinuousBatchScheduler::with_admission_policy(
            BatchSchedulerConfig::default(),
            policy,
        );
        for prefill_positions in [10, 1_210, MAX_CONTEXT_TOKENS] {
            let mut generator = MockGenerator::new(1, 1);
            generator.forbid_begin = true;
            generator.geometry = Some(PromptGeometry {
                prefill_positions,
                kv_dtype: Some(crate::admission::KvDtype::F32),
                continuation_prefills_text: false,
            });
            assert!(matches!(
                scheduler.admit(generator, &text, UtteranceStart::Fresh),
                Err(EngineError::ResourceAdmission(_))
            ));
            assert!(scheduler.is_empty());
            assert_eq!(scheduler.step_quantum().unwrap(), QuantumOutcome::Idle);
        }
        let id = scheduler
            .admit(MockGenerator::new(2, 1), &text, UtteranceStart::Fresh)
            .unwrap();
        assert_eq!(id, StreamId(1), "refusals must not consume stream IDs");
        assert_eq!(
            scheduler.stream_admission(id).unwrap(),
            policy.admit(3).unwrap()
        );

        let mut zero = ContinuousBatchScheduler::with_admission_policy(
            BatchSchedulerConfig::default(),
            AdmissionPolicy {
                max_new_tokens: 0,
                ..policy
            },
        );
        let mut generator = MockGenerator::new(3, 1);
        generator.forbid_begin = true;
        assert_eq!(
            zero.admit(generator, &text, UtteranceStart::Fresh),
            Err(EngineError::ResourceAdmission(
                AdmissionRejection::NoFramesRequested
            ))
        );
    }

    #[test]
    fn admitted_frame_cap_stops_runaway_streams_after_output_is_drained() {
        let mut scheduler = ContinuousBatchScheduler::with_admission_policy(
            BatchSchedulerConfig::default(),
            AdmissionPolicy {
                max_new_tokens: 3,
                ..Default::default()
            },
        );
        let text = dummy_prepared();
        let long = scheduler
            .admit(MockGenerator::new(1, 99), &text, UtteranceStart::Fresh)
            .unwrap();
        let short = scheduler
            .admit(MockGenerator::new(2, 1), &text, UtteranceStart::Fresh)
            .unwrap();
        let mut frames = Vec::new();
        for _ in 0..3 {
            scheduler.step_quantum().unwrap();
            frames.extend(scheduler.take_frames(long).unwrap());
        }
        assert_eq!(frames, singleton_frames(1, 3));
        assert_eq!(
            scheduler.stream_status(long),
            Some(StreamStatus::FrameCapReached)
        );
        assert_eq!(scheduler.stream_status(short), Some(StreamStatus::Finished));
        assert_eq!(
            StreamStatus::FrameCapReached.stop_reason(),
            Some(StopReason::FrameCapReached)
        );
        assert_eq!(scheduler.streams[&long].generator.next_calls, 3);
        assert_eq!(scheduler.step_quantum().unwrap(), QuantumOutcome::Idle);
        assert!(scheduler.append_text(long, &text).is_err());
        assert!(!scheduler.cancel(long));
        let retired = scheduler.retire(long).unwrap();
        assert_eq!(retired.frames_emitted(), 3);
        assert!(retired.code_frames().is_empty());
        assert!(retired.total_duration().is_some());
        assert_eq!(retired.admission_plan().unwrap().predicted_max_frames, 3);
    }

    #[test]
    fn continuation_readmission_updates_only_accepted_text_and_resumes_once() {
        let mut text = dummy_prepared();
        text.token_ids.truncate(1);
        let mut policy = AdmissionPolicy::default();
        policy.budget_bytes = policy
            .admit_with_text_tokens(10, 3)
            .unwrap()
            .predicted_peak_bytes;
        let mut scheduler = ContinuousBatchScheduler::with_admission_policy(
            BatchSchedulerConfig::default(),
            policy,
        );
        let mut generator = MockGenerator::with_stall(1, 5, 0);
        generator.geometry = Some(PromptGeometry {
            prefill_positions: 10,
            kv_dtype: Some(crate::admission::KvDtype::F32),
            continuation_prefills_text: false,
        });
        let id = scheduler
            .admit(generator, &text, UtteranceStart::Continuation)
            .unwrap();
        scheduler.step_quantum().unwrap();
        let initial = scheduler.stream_admission(id).unwrap();
        assert_eq!(initial.predicted_max_frames, 68);

        let rejected = dummy_prepared();
        assert!(matches!(
            scheduler.append_text(id, &rejected),
            Err(EngineError::ResourceAdmission(_))
        ));
        assert_eq!(
            scheduler.stream_status(id),
            Some(StreamStatus::AwaitingText)
        );
        assert_eq!(scheduler.stream_admission(id), Some(initial));
        assert_eq!(scheduler.streams[&id].generator.append_calls, 0);
        assert_eq!(scheduler.step_quantum().unwrap(), QuantumOutcome::Idle);

        let mut accepted = dummy_prepared();
        accepted.token_ids.truncate(2);
        scheduler.append_text(id, &accepted).unwrap();
        assert_eq!(
            scheduler.stream_admission(id).unwrap(),
            policy.admit_with_text_tokens(10, 3).unwrap()
        );
        assert_eq!(scheduler.ready_queue, VecDeque::from([id]));
        scheduler
            .streams
            .get_mut(&id)
            .unwrap()
            .generator
            .append_token_override = Some(u64::MAX);
        assert!(matches!(
            scheduler.append_text(id, &accepted),
            Err(EngineError::ResourceAdmission(
                AdmissionRejection::Overflow { .. }
            ))
        ));
        assert_eq!(scheduler.ready_queue, VecDeque::from([id]));
        assert_eq!(scheduler.streams[&id].generator.append_calls, 1);
        scheduler.step_quantum().unwrap();
        assert_eq!(scheduler.take_frames(id).unwrap(), singleton_frames(1, 1));
    }

    #[test]
    fn continuation_cannot_replace_context_already_used_by_delivered_frames() {
        let text = dummy_prepared();
        let mut scheduler = ContinuousBatchScheduler::with_admission_policy(
            BatchSchedulerConfig::default(),
            AdmissionPolicy {
                budget_bytes: u64::MAX,
                max_new_tokens: 6,
                ..Default::default()
            },
        );
        let mut generator = MockGenerator::new(1, 99);
        generator.geometry = Some(PromptGeometry::for_text_tokens(MAX_CONTEXT_TOKENS - 6));
        let id = scheduler
            .admit(generator, &text, UtteranceStart::Continuation)
            .unwrap();
        for _ in 0..4 {
            scheduler.step_quantum().unwrap();
            scheduler.take_frames(id).unwrap();
        }
        assert!(matches!(
            scheduler.append_text(id, &text),
            Err(EngineError::ResourceAdmission(
                AdmissionRejection::ContinuationExceedsContext {
                    generated_frames: 4,
                    ..
                }
            ))
        ));
        assert_eq!(
            scheduler.stream_admission(id).unwrap().predicted_max_frames,
            6
        );
        assert_eq!(scheduler.streams[&id].generator.append_calls, 0);
        let mut one = text;
        one.token_ids.truncate(1);
        scheduler.append_text(id, &one).unwrap();
        scheduler.step_quantum().unwrap();
        assert_eq!(
            scheduler.stream_status(id),
            Some(StreamStatus::FrameCapReached)
        );
        assert_eq!(scheduler.retire(id).unwrap().frames_emitted(), 5);
    }

    #[test]
    fn batch_equals_singleton_strict_parity() {
        let text = dummy_prepared();

        // 1. Run stream 1 in singleton mode
        let mut solo_gen_1 = MockGenerator::new(1, 5);
        solo_gen_1
            .begin_utterance(&text, UtteranceStart::Fresh)
            .unwrap();
        let mut solo_frames_1 = Vec::new();
        while let FrameStep::Frame(f) = solo_gen_1.next_frame().unwrap() {
            solo_frames_1.push(f);
        }

        // 2. Run stream 2 in singleton mode
        let mut solo_gen_2 = MockGenerator::new(2, 7);
        solo_gen_2
            .begin_utterance(&text, UtteranceStart::Fresh)
            .unwrap();
        let mut solo_frames_2 = Vec::new();
        while let FrameStep::Frame(f) = solo_gen_2.next_frame().unwrap() {
            solo_frames_2.push(f);
        }

        // 3. Run both streams together under Throughput continuous batching
        let config = BatchSchedulerConfig {
            policy: BatchingPolicy::Throughput {
                max_batch_size: 4,
                queue_delay: Duration::from_millis(1),
            },
            max_admitted_streams: 16,
            quantum_slice: Duration::from_micros(100),
        };
        let mut scheduler = ContinuousBatchScheduler::new(config);

        let id1 = scheduler
            .admit(MockGenerator::new(1, 5), &text, UtteranceStart::Fresh)
            .unwrap();
        let id2 = scheduler
            .admit(MockGenerator::new(2, 7), &text, UtteranceStart::Fresh)
            .unwrap();

        // Step until both streams finish
        while scheduler.active_stream_count() > 0 {
            scheduler.step_quantum().unwrap();
        }

        let batched_frames_1 = scheduler.take_frames(id1).unwrap();
        let batched_frames_2 = scheduler.take_frames(id2).unwrap();

        // Metamorphic Invariant: batch == singleton per stream bit-for-bit!
        assert_eq!(
            batched_frames_1, solo_frames_1,
            "stream 1 in batch must match solo execution token-for-token"
        );
        assert_eq!(
            batched_frames_2, solo_frames_2,
            "stream 2 in batch must match solo execution token-for-token"
        );

        // Verify metrics
        let metrics = scheduler.metrics();
        assert_eq!(metrics.peak_batch_size, 2);
        assert!(metrics.mean_batch_size() >= 1.0);
        assert!(metrics.estimated_bandwidth_savings() > 0.0);
    }

    #[test]
    fn extreme_batch_limits_schedule_exactly_the_available_work() {
        let text = dummy_prepared();
        for (limit, expected_size) in [(0, 1), (usize::MAX, 2)] {
            let mut scheduler = test_scheduler(limit, 2);
            assert_eq!(scheduler.step_quantum().unwrap(), QuantumOutcome::Idle);
            let [a, b] = [1, 2].map(|id| {
                scheduler
                    .admit(MockGenerator::new(id, 1), &text, UtteranceStart::Fresh)
                    .unwrap()
            });
            assert!(matches!(
                scheduler.step_quantum().unwrap(),
                QuantumOutcome::Stepped { cohort_size, .. } if cohort_size == expected_size
            ));
            assert_eq!(scheduler.take_frames(a).unwrap(), singleton_frames(1, 1));
            // Singleton fallback must give the second stream the next turn.
            scheduler.step_quantum().unwrap();
            assert_eq!(scheduler.take_frames(b).unwrap(), singleton_frames(2, 1));
        }
    }

    #[test]
    fn dynamic_stream_arrival_and_ragged_exit() {
        let text = dummy_prepared();
        let config = BatchSchedulerConfig {
            policy: BatchingPolicy::Throughput {
                max_batch_size: 4,
                queue_delay: Duration::ZERO,
            },
            ..Default::default()
        };
        let mut scheduler = ContinuousBatchScheduler::new(config);

        // Stream 1 arrives at t=0 (length 3 frames)
        let id1 = scheduler
            .admit(MockGenerator::new(1, 3), &text, UtteranceStart::Fresh)
            .unwrap();

        // Step 2 quanta: stream 1 has 1 frame left
        scheduler.step_quantum().unwrap();
        scheduler.step_quantum().unwrap();
        assert_eq!(scheduler.streams[&id1].frames_emitted(), 2);

        // Stream 2 arrives dynamically at t=2 (length 4 frames)
        let id2 = scheduler
            .admit(MockGenerator::new(2, 4), &text, UtteranceStart::Fresh)
            .unwrap();

        // Next quantum steps both streams (cohort size = 2):
        // stream 1 emits its 3rd frame; stream 2 emits its 1st frame
        match scheduler.step_quantum().unwrap() {
            QuantumOutcome::Stepped { cohort_size, .. } => {
                assert_eq!(cohort_size, 2, "cohort must batch streams 1 and 2 together");
            }
            QuantumOutcome::Idle => panic!("expected active quantum"),
        }
        assert_eq!(scheduler.streams[&id1].frames_emitted(), 3);
        assert_eq!(scheduler.streams[&id2].frames_emitted(), 1);

        // Next quantum: stream 1 reaches Finished, while stream 2 emits its 2nd frame
        scheduler.step_quantum().unwrap();
        assert_eq!(scheduler.stream_status(id1), Some(StreamStatus::Finished));
        assert_eq!(scheduler.stream_status(id2), Some(StreamStatus::Active));

        // Step remaining quanta until stream 2 finishes
        while scheduler.active_stream_count() > 0 {
            scheduler.step_quantum().unwrap();
        }

        assert_eq!(scheduler.stream_status(id2), Some(StreamStatus::Finished));
        assert_eq!(scheduler.streams[&id1].frames_emitted(), 3);
        assert_eq!(scheduler.streams[&id2].frames_emitted(), 4);
    }

    #[test]
    fn stream_continuation_stall_and_resume() {
        let text = dummy_prepared();
        let config = BatchSchedulerConfig::default();
        let mut scheduler = ContinuousBatchScheduler::new(config);

        // Stream stalls at frame 2 awaiting text
        let id = scheduler
            .admit(
                MockGenerator::with_stall(10, 4, 2),
                &text,
                UtteranceStart::Fresh,
            )
            .unwrap();

        // Step frames 0 and 1
        scheduler.step_quantum().unwrap();
        scheduler.step_quantum().unwrap();
        assert_eq!(scheduler.streams[&id].frames_emitted(), 2);

        // Step frame 2: encounters stall -> AwaitingText
        scheduler.step_quantum().unwrap();
        assert_eq!(
            scheduler.stream_status(id),
            Some(StreamStatus::AwaitingText)
        );
        assert_eq!(scheduler.active_stream_count(), 0);

        // Idle step does nothing
        let outcome = scheduler.step_quantum().unwrap();
        assert_eq!(outcome, QuantumOutcome::Idle);

        let mut empty = text.clone();
        empty.token_ids.clear();
        scheduler.append_text(id, &empty).unwrap();
        assert_eq!(scheduler.step_quantum().unwrap(), QuantumOutcome::Idle);
        assert_eq!(scheduler.streams[&id].generator.append_calls, 0);

        // Append text resumes the stream
        scheduler.append_text(id, &text).unwrap();
        scheduler.finish_text(id).unwrap();
        assert_eq!(scheduler.stream_status(id), Some(StreamStatus::Active));

        // Step remaining frames to completion
        while scheduler.active_stream_count() > 0 {
            scheduler.step_quantum().unwrap();
        }

        assert_eq!(scheduler.stream_status(id), Some(StreamStatus::Finished));
        assert_eq!(scheduler.streams[&id].frames_emitted(), 4);
    }

    #[test]
    fn cancellation_terminates_stream_without_affecting_peers() {
        let text = dummy_prepared();
        let config = BatchSchedulerConfig::default();
        let mut scheduler = ContinuousBatchScheduler::new(config);

        let id1 = scheduler
            .admit(MockGenerator::new(1, 10), &text, UtteranceStart::Fresh)
            .unwrap();
        let id2 = scheduler
            .admit(MockGenerator::new(2, 5), &text, UtteranceStart::Fresh)
            .unwrap();

        scheduler.step_quantum().unwrap();

        // Cancel stream 1
        assert!(scheduler.cancel(id1));
        assert_eq!(scheduler.stream_status(id1), Some(StreamStatus::Cancelled));

        // Stream 2 finishes normally
        while scheduler.active_stream_count() > 0 {
            scheduler.step_quantum().unwrap();
        }

        assert_eq!(scheduler.stream_status(id2), Some(StreamStatus::Finished));
        assert_eq!(scheduler.streams[&id2].frames_emitted(), 5);
    }

    #[test]
    fn latency_policy_forces_batch_size_one() {
        let text = dummy_prepared();
        let config = BatchSchedulerConfig {
            policy: BatchingPolicy::Latency,
            ..Default::default()
        };
        let mut scheduler = ContinuousBatchScheduler::new(config);

        let _id1 = scheduler
            .admit(MockGenerator::new(1, 3), &text, UtteranceStart::Fresh)
            .unwrap();
        let _id2 = scheduler
            .admit(MockGenerator::new(2, 3), &text, UtteranceStart::Fresh)
            .unwrap();

        // Under Latency policy, cohort size is strictly 1
        let outcome = scheduler.step_quantum().unwrap();
        match outcome {
            QuantumOutcome::Stepped { cohort_size, .. } => {
                assert_eq!(
                    cohort_size, 1,
                    "Latency policy must strictly step 1 stream at a time"
                );
            }
            _ => panic!("expected stepped"),
        }
    }

    #[test]
    fn failures_at_every_cohort_position_preserve_peers_and_queue_order() {
        for failed_index in 0..3 {
            let text = dummy_prepared();
            let mut scheduler = test_scheduler(3, 4);
            let mut ids = Vec::new();
            for generator_id in 1..=4 {
                let generator = if generator_id == failed_index + 1 {
                    MockGenerator::with_failure(generator_id, 3, 0)
                } else {
                    MockGenerator::new(generator_id, 3)
                };
                ids.push(
                    scheduler
                        .admit(generator, &text, UtteranceStart::Fresh)
                        .unwrap(),
                );
            }
            let failed_id = ids[failed_index];
            let error =
                GenerationError::new(format!("stream {} failed at frame 0", failed_index + 1,));

            assert_eq!(
                scheduler.step_quantum(),
                Err(EngineError::Generation(error.clone())),
            );
            assert_eq!(
                scheduler.stream_status(failed_id),
                Some(StreamStatus::Failed)
            );
            assert_eq!(scheduler.stream_error(failed_id), Some(&error));
            assert_eq!(scheduler.active_stream_count(), 3);
            for id in &ids[..3] {
                assert_eq!(scheduler.streams[id].generator.next_calls, 1);
            }
            assert_eq!(scheduler.streams[&ids[3]].generator.next_calls, 0);

            // The peer outside the selected cohort keeps its place ahead of survivors.
            let mut expected_ready = vec![ids[3]];
            expected_ready.extend(ids[..3].iter().copied().filter(|id| *id != failed_id));
            assert_eq!(
                scheduler.ready_queue.iter().copied().collect::<Vec<_>>(),
                expected_ready,
            );

            // A fixed bound makes a stranded Active peer fail instead of hanging.
            for _ in 0..4 {
                assert!(matches!(
                    scheduler.step_quantum().unwrap(),
                    QuantumOutcome::Stepped { .. },
                ));
            }
            assert_eq!(scheduler.active_stream_count(), 0);
            assert_eq!(scheduler.step_quantum().unwrap(), QuantumOutcome::Idle);
            assert_eq!(scheduler.streams[&failed_id].generator.next_calls, 1);
            for (index, &id) in ids.iter().enumerate() {
                if id != failed_id {
                    assert_eq!(scheduler.stream_status(id), Some(StreamStatus::Finished));
                    assert_eq!(scheduler.stream_error(id), None);
                    assert_eq!(
                        scheduler.take_frames(id).unwrap(),
                        singleton_frames(index + 1, 3)
                    );
                }
            }
            assert_eq!(
                *scheduler.metrics(),
                BatchSchedulerMetrics {
                    total_quanta: 6,
                    total_frames_emitted: 9,
                    total_stream_steps_evaluated: 13,
                    total_streams_failed: 1,
                    peak_batch_size: 3,
                    sum_cohort_sizes: 13,
                    active_quanta: 5,
                },
            );
        }
    }

    #[test]
    fn failures_in_later_quanta_do_not_strand_waiting_peers() {
        let text = dummy_prepared();
        let mut scheduler = test_scheduler(2, 4);
        let first = scheduler
            .admit(
                MockGenerator::with_failure(1, 3, 0),
                &text,
                UtteranceStart::Fresh,
            )
            .unwrap();
        let healthy = scheduler
            .admit(MockGenerator::new(2, 3), &text, UtteranceStart::Fresh)
            .unwrap();
        let later = scheduler
            .admit(
                MockGenerator::with_failure(3, 3, 1),
                &text,
                UtteranceStart::Fresh,
            )
            .unwrap();
        let waiting = scheduler
            .admit(MockGenerator::new(4, 2), &text, UtteranceStart::Fresh)
            .unwrap();
        let first_error = GenerationError::new("stream 1 failed at frame 0");
        let later_error = GenerationError::new("stream 3 failed at frame 1");

        assert_eq!(
            scheduler.step_quantum(),
            Err(EngineError::Generation(first_error.clone())),
        );
        assert_eq!(
            scheduler.ready_queue.iter().copied().collect::<Vec<_>>(),
            vec![later, waiting, healthy],
        );
        scheduler.step_quantum().unwrap();
        assert_eq!(
            scheduler.step_quantum(),
            Err(EngineError::Generation(later_error.clone())),
        );
        assert_eq!(
            scheduler.ready_queue.iter().copied().collect::<Vec<_>>(),
            vec![waiting, healthy],
        );
        for _ in 0..2 {
            scheduler.step_quantum().unwrap();
        }

        assert_eq!(scheduler.active_stream_count(), 0);
        assert_eq!(scheduler.step_quantum().unwrap(), QuantumOutcome::Idle);
        assert_eq!(
            scheduler.take_frames(healthy).unwrap(),
            singleton_frames(2, 3)
        );
        assert_eq!(
            scheduler.take_frames(waiting).unwrap(),
            singleton_frames(4, 2)
        );
        assert_eq!(
            scheduler.take_frames(later).unwrap(),
            singleton_frames(3, 1)
        );
        assert!(scheduler.take_frames(first).unwrap().is_empty());
        assert_eq!(scheduler.stream_error(first), Some(&first_error));
        assert_eq!(scheduler.stream_error(later), Some(&later_error));
        assert_eq!(scheduler.streams[&first].generator.next_calls, 1);
        assert_eq!(scheduler.streams[&later].generator.next_calls, 2);
        assert_eq!(scheduler.metrics().total_stream_steps_evaluated, 10);
        assert_eq!(scheduler.metrics().total_frames_emitted, 6);
        assert_eq!(scheduler.metrics().total_streams_failed, 2);
        assert_eq!(scheduler.metrics().sum_cohort_sizes, 10);
    }

    #[test]
    fn multiple_failures_are_retained_and_first_error_follows_queue_order() {
        let text = dummy_prepared();
        let mut scheduler = test_scheduler(3, 4);
        let first = scheduler
            .admit(
                MockGenerator::with_failure(1, 3, 1),
                &text,
                UtteranceStart::Fresh,
            )
            .unwrap();
        let second = scheduler
            .admit(
                MockGenerator::with_failure(2, 3, 1),
                &text,
                UtteranceStart::Fresh,
            )
            .unwrap();
        let healthy = scheduler
            .admit(MockGenerator::new(3, 2), &text, UtteranceStart::Fresh)
            .unwrap();
        let newest = scheduler
            .admit(
                MockGenerator::with_failure(4, 3, 0),
                &text,
                UtteranceStart::Fresh,
            )
            .unwrap();

        scheduler.step_quantum().unwrap();
        // Rotation puts the highest ID first: returning BTreeMap order would be wrong.
        assert_eq!(
            scheduler.ready_queue.iter().copied().collect::<Vec<_>>(),
            vec![newest, first, second, healthy],
        );
        assert_eq!(
            scheduler.step_quantum(),
            Err(EngineError::Generation(GenerationError::new(
                "stream 4 failed at frame 0",
            ))),
        );
        for (id, message, calls) in [
            (first, "stream 1 failed at frame 1", 2),
            (second, "stream 2 failed at frame 1", 2),
            (newest, "stream 4 failed at frame 0", 1),
        ] {
            assert_eq!(scheduler.stream_status(id), Some(StreamStatus::Failed));
            assert_eq!(
                scheduler.stream_error(id),
                Some(&GenerationError::new(message))
            );
            assert_eq!(scheduler.streams[&id].generator.next_calls, calls);
        }
        assert_eq!(
            scheduler.ready_queue.iter().copied().collect::<Vec<_>>(),
            vec![healthy],
        );
        for _ in 0..2 {
            scheduler.step_quantum().unwrap();
        }
        assert_eq!(scheduler.active_stream_count(), 0);
        assert_eq!(
            scheduler.take_frames(healthy).unwrap(),
            singleton_frames(3, 2)
        );
        assert_eq!(
            scheduler.take_frames(first).unwrap(),
            singleton_frames(1, 1)
        );
        assert_eq!(
            scheduler.take_frames(second).unwrap(),
            singleton_frames(2, 1)
        );
        assert!(scheduler.take_frames(newest).unwrap().is_empty());
        assert_eq!(scheduler.metrics().total_stream_steps_evaluated, 8);
        assert_eq!(scheduler.metrics().total_frames_emitted, 4);
        assert_eq!(scheduler.metrics().total_streams_failed, 3);
    }

    #[test]
    fn failed_cohort_still_records_completion_and_awaiting_text() {
        let text = dummy_prepared();
        let mut scheduler = test_scheduler(4, 4);
        let failed = scheduler
            .admit(
                MockGenerator::with_failure(1, 3, 0),
                &text,
                UtteranceStart::Fresh,
            )
            .unwrap();
        let finished = scheduler
            .admit(MockGenerator::new(2, 0), &text, UtteranceStart::Fresh)
            .unwrap();
        let awaiting = scheduler
            .admit(
                MockGenerator::with_stall(3, 1, 0),
                &text,
                UtteranceStart::Continuation,
            )
            .unwrap();
        let healthy = scheduler
            .admit(MockGenerator::new(4, 1), &text, UtteranceStart::Fresh)
            .unwrap();

        assert_eq!(
            scheduler.step_quantum(),
            Err(EngineError::Generation(GenerationError::new(
                "stream 1 failed at frame 0",
            ))),
        );
        assert_eq!(scheduler.stream_status(failed), Some(StreamStatus::Failed));
        assert_eq!(
            scheduler.stream_status(finished),
            Some(StreamStatus::Finished)
        );
        assert!(scheduler.streams[&finished].total_duration().is_some());
        assert_eq!(
            scheduler.stream_status(awaiting),
            Some(StreamStatus::AwaitingText)
        );
        assert_eq!(scheduler.streams[&awaiting].total_duration(), None);
        assert_eq!(scheduler.active_stream_count(), 1);
        scheduler.step_quantum().unwrap();
        assert_eq!(scheduler.step_quantum().unwrap(), QuantumOutcome::Idle);

        scheduler.finish_text(awaiting).unwrap();
        for _ in 0..2 {
            scheduler.step_quantum().unwrap();
        }
        assert_eq!(
            scheduler.stream_status(awaiting),
            Some(StreamStatus::Finished)
        );
        assert_eq!(
            scheduler.stream_status(healthy),
            Some(StreamStatus::Finished)
        );
        assert_eq!(
            scheduler.take_frames(awaiting).unwrap(),
            singleton_frames(3, 1)
        );
        assert_eq!(
            scheduler.take_frames(healthy).unwrap(),
            singleton_frames(4, 1)
        );
        assert_eq!(scheduler.streams[&failed].generator.next_calls, 1);
        assert_eq!(scheduler.metrics().total_stream_steps_evaluated, 7);
        assert_eq!(scheduler.metrics().total_frames_emitted, 2);
        assert_eq!(scheduler.metrics().total_streams_failed, 1);
    }

    #[test]
    fn failed_stream_retains_partial_output_and_releases_capacity_on_retirement() {
        let text = dummy_prepared();
        let mut scheduler = test_scheduler(2, 2);
        let failed = scheduler
            .admit(
                MockGenerator::with_failure(1, 3, 1),
                &text,
                UtteranceStart::Fresh,
            )
            .unwrap();
        let healthy = scheduler
            .admit(MockGenerator::new(2, 3), &text, UtteranceStart::Fresh)
            .unwrap();
        let error = GenerationError::new("stream 1 failed at frame 1");

        scheduler.step_quantum().unwrap();
        assert_eq!(
            scheduler.step_quantum(),
            Err(EngineError::Generation(error.clone())),
        );
        let completion_time = scheduler.streams[&failed].completion_time;
        assert!(completion_time.is_some());
        assert!(scheduler.streams[&failed].time_to_first_frame().is_some());
        assert_eq!(
            scheduler.append_text(failed, &text),
            Err(EngineError::Generation(error.clone())),
        );
        assert_eq!(
            scheduler.finish_text(failed),
            Err(EngineError::Generation(error.clone())),
        );
        assert!(!scheduler.cancel(failed));
        assert_eq!(scheduler.stream_status(failed), Some(StreamStatus::Failed));
        assert_eq!(scheduler.stream_error(failed), Some(&error));
        assert_eq!(scheduler.streams[&failed].completion_time, completion_time);
        assert_eq!(scheduler.streams[&failed].generator.append_calls, 0);
        assert_eq!(scheduler.streams[&failed].generator.finish_calls, 0);
        assert_eq!(
            scheduler.admit(MockGenerator::new(3, 1), &text, UtteranceStart::Fresh),
            Err(EngineError::Busy),
        );

        let mut retired = scheduler.retire(failed).unwrap();
        assert_eq!(retired.status(), StreamStatus::Failed);
        assert_eq!(retired.error(), Some(&error));
        assert!(retired.total_duration().is_some());
        assert_eq!(retired.completion_time, completion_time);
        assert_eq!(retired.generator.next_calls, 2);
        assert_eq!(retired.take_code_frames(), singleton_frames(1, 1));
        assert_eq!(scheduler.stream_status(failed), None);
        assert_eq!(scheduler.stream_error(failed), None);
        assert!(scheduler.retire(failed).is_none());

        let replacement = scheduler
            .admit(MockGenerator::new(3, 1), &text, UtteranceStart::Fresh)
            .unwrap();
        assert_ne!(replacement, failed);
        for _ in 0..2 {
            scheduler.step_quantum().unwrap();
        }
        assert_eq!(scheduler.active_stream_count(), 0);
        assert_eq!(
            scheduler.take_frames(healthy).unwrap(),
            singleton_frames(2, 3)
        );
        assert_eq!(
            scheduler.take_frames(replacement).unwrap(),
            singleton_frames(3, 1)
        );
        assert_eq!(scheduler.metrics().total_stream_steps_evaluated, 8);
        assert_eq!(scheduler.metrics().total_frames_emitted, 5);
        assert_eq!(scheduler.metrics().total_streams_failed, 1);
    }

    #[test]
    fn finished_and_cancelled_streams_reject_text_without_touching_generators() {
        let text = dummy_prepared();
        let mut scheduler = test_scheduler(2, 2);
        let finished = scheduler
            .admit(MockGenerator::new(1, 0), &text, UtteranceStart::Fresh)
            .unwrap();
        let cancelled = scheduler
            .admit(MockGenerator::new(2, 3), &text, UtteranceStart::Fresh)
            .unwrap();
        assert!(scheduler.cancel(cancelled));
        scheduler.step_quantum().unwrap();

        for (id, status) in [
            (finished, StreamStatus::Finished),
            (cancelled, StreamStatus::Cancelled),
        ] {
            let completion_time = scheduler.streams[&id].completion_time;
            assert!(matches!(
                scheduler.append_text(id, &text),
                Err(EngineError::Generation(_)),
            ));
            assert!(matches!(
                scheduler.finish_text(id),
                Err(EngineError::Generation(_)),
            ));
            assert!(!scheduler.cancel(id));
            assert_eq!(scheduler.stream_status(id), Some(status));
            assert_eq!(scheduler.stream_error(id), None);
            assert_eq!(scheduler.streams[&id].completion_time, completion_time);
            assert_eq!(scheduler.streams[&id].generator.append_calls, 0);
            assert_eq!(scheduler.streams[&id].generator.finish_calls, 0);
        }
        assert_eq!(scheduler.streams[&finished].generator.next_calls, 1);
        assert_eq!(scheduler.streams[&cancelled].generator.next_calls, 0);
        assert_eq!(scheduler.step_quantum().unwrap(), QuantumOutcome::Idle);
        assert_eq!(scheduler.metrics().total_streams_failed, 0);
    }
}

//! Ragged FrankenMTP x Continuous Batching joint scheduler (Phase 3D / AMD throughput).
//!
//! # Problem Statement
//! Under speculative decoding (FrankenMTP), concurrent streams reject at different residual depths,
//! causing depth-synchronized batching to become *ragged*:
//! - Stream A accepts all 15 residuals ($L_A = 15$) in a single causal block-verify pass.
//! - Stream B accepts 7 residuals ($L_B = 7$) and requires 8 sequential repair steps.
//! - Stream C accepts 0 residuals ($L_C = 0$) and requires all 15 steps.
//!
//! If managed naively, speculative streams would either stall waiting for the slowest repair stream,
//! or break batching into tiny single-stream operations that destroy memory read amortization.
//!
//! # Dual-Lane Architecture (The Winning Design)
//! The scheduler divides execution into two coordinated lanes per quantum:
//! 1. **Block-Verify Lane (Lane 1)**:
//!    All active streams simultaneously draft candidate residuals and execute the causal
//!    block-verification pass together with full cohort batch size $M_{verify}$.
//!    Streams with $L_i = 15$ (full acceptance) finish their frame immediately and queue for codec packets.
//! 2. **Sequential-Repair Lane (Lane 2)**:
//!    Streams with $L_i < 15$ migrate into the Sequential-Repair Lane.
//!    The repair lane steps depth-by-depth ($d = \min(L_i)..15$) across only the sub-cohort
//!    active at depth $d$, contracting the active cohort as streams reach depth 15.
//! 3. **Deterministic Fallback**:
//!    Streams with speculation disabled (or demoted via AF-3) bypass Lane 1 and execute
//!    directly in Lane 2.
//!
//! # Equivalence Invariant
//! Regardless of cohort composition, acceptance rates, or ragged repair depths, each stream's
//! emitted token sequence is **bit-for-bit identical** to running that stream in isolated sequential decode.

use std::{
    collections::{BTreeMap, VecDeque},
    sync::mpsc::Receiver,
    time::Instant,
};

use crate::{
    CodeFrame, EngineError, FrameGenerator, GenerationError, PreparedText, UtteranceStart,
    admission::{AdmissionPlan, AdmissionPolicy},
    batching::{BatchAdmission, BatchSchedulerConfig, BatchTextUpdate, StreamId, StreamStatus},
};

/// Outcome of a speculative draft-and-verify step for one stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpeculativeStepOutcome {
    /// Full speculative acceptance: all 15 residual depths verified successfully.
    FullAccept(CodeFrame),
    /// Partial acceptance of `accepted_depth` codes, with `accepted_depth` in `0..16`.
    /// This is the next code index to repair: 0 is the primary, 15 the final residual.
    /// A complete 16-code frame must use `FullAccept` instead.
    PartialAccept {
        accepted_codes: Vec<u32>,
        accepted_depth: usize,
    },
    /// Generator is finished (EOS reached).
    Finished,
    /// Stream is stalled awaiting text.
    AwaitingText,
}

/// Extended generator trait supporting FrankenMTP speculative block verification.
pub trait SpeculativeFrameGenerator: FrameGenerator {
    /// Returns true if all frames for the utterance have been completed.
    fn is_finished(&self) -> bool;

    /// Attempts a speculative block draft and causal verification pass.
    ///
    /// If speculation is disabled or demoted, implementations can return `PartialAccept` with
    /// `accepted_depth = 0` to route directly to sequential repair.
    fn step_speculative_block(&mut self) -> Result<SpeculativeStepOutcome, GenerationError>;

    /// Advances one sequential repair step at code index `depth` in `0..16`.
    /// Index 0 is the primary code; index 15 must return the completed frame.
    fn step_repair_depth(
        &mut self,
        depth: usize,
        partial_codes: &mut Vec<u32>,
    ) -> Result<Option<CodeFrame>, GenerationError>;
}

/// Execution lane assignment for an active stream within a quantum.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamLane {
    /// Ready for the speculative block-verify lane.
    BlockVerify,
    /// Migrated to sequential-repair lane with partial codes and starting depth.
    SequentialRepair {
        partial_codes: Vec<u32>,
        next_depth: usize,
    },
    /// Completed this frame's generation.
    FrameComplete(CodeFrame),
}

/// State tracking for a stream in the ragged joint scheduler.
pub struct RaggedStream<G: SpeculativeFrameGenerator> {
    id: StreamId,
    generator: G,
    status: StreamStatus,
    failure: Option<GenerationError>,
    admission: Option<BatchAdmission>,
    generated_frames: usize,
    lane: StreamLane,
    code_frames: Vec<CodeFrame>,
    speculation_enabled: bool,
    full_accept_count: u64,
    repair_step_count: u64,
}

impl<G: SpeculativeFrameGenerator> RaggedStream<G> {
    /// Creates a new ragged stream state.
    #[must_use]
    pub fn new(id: StreamId, generator: G, speculation_enabled: bool) -> Self {
        Self {
            id,
            generator,
            status: StreamStatus::Queued,
            failure: None,
            admission: None,
            generated_frames: 0,
            lane: StreamLane::BlockVerify,
            code_frames: Vec::new(),
            speculation_enabled,
            full_accept_count: 0,
            repair_step_count: 0,
        }
    }

    /// Stream ID.
    #[must_use]
    pub const fn id(&self) -> StreamId {
        self.id
    }

    /// Stream lifecycle status.
    #[must_use]
    pub const fn status(&self) -> StreamStatus {
        self.status
    }

    /// The original generation failure, if this stream terminated unsuccessfully.
    #[must_use]
    pub fn error(&self) -> Option<&GenerationError> {
        self.failure.as_ref()
    }

    fn fail(&mut self, error: GenerationError) {
        self.status = StreamStatus::Failed;
        self.failure = Some(error);
        // Incomplete repair output is unusable; retain only completed frames.
        self.lane = StreamLane::BlockVerify;
    }

    /// Number of code frames emitted.
    #[must_use]
    pub fn frames_emitted(&self) -> usize {
        self.generated_frames
    }

    /// The current accepted resource plan, including any continuation extensions.
    #[must_use]
    pub fn admission_plan(&self) -> Option<AdmissionPlan> {
        self.admission.map(|admission| admission.plan)
    }

    fn record_frame(&mut self, frame: CodeFrame) {
        self.code_frames.push(frame);
        self.generated_frames += 1;
        self.lane = StreamLane::BlockVerify;
        let plan = self.admission.expect("scheduled stream is admitted").plan;
        if self.generated_frames as u64 == plan.predicted_max_frames {
            self.status = StreamStatus::FrameCapReached;
        }
    }

    /// Reference to completed code frames.
    #[must_use]
    pub fn code_frames(&self) -> &[CodeFrame] {
        &self.code_frames
    }

    /// Consumes and returns all completed code frames.
    #[must_use]
    pub fn take_code_frames(&mut self) -> Vec<CodeFrame> {
        std::mem::take(&mut self.code_frames)
    }
}

/// Joint scheduler telemetry metrics.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RaggedSchedulerMetrics {
    /// Total scheduling quanta executed.
    pub total_quanta: u64,
    /// Total frames completed.
    pub total_frames_completed: u64,
    /// Total frames resolved via Lane 1 (speculative full-accept in 1 block step).
    pub lane1_full_accepts: u64,
    /// Total frames sent to Lane 2 (including frames that fail during repair).
    pub lane2_repair_frames: u64,
    /// Total repair depth-steps attempted in Lane 2, including failed steps.
    pub total_repair_steps: u64,
    /// Total streams terminated by a generation failure in either lane.
    pub total_streams_failed: u64,
    /// Peak cohort size.
    pub peak_cohort_size: usize,
}

impl RaggedSchedulerMetrics {
    /// Fraction of frames resolved entirely in Lane 1 without any sequential repair steps.
    #[must_use]
    pub fn full_accept_rate(&self) -> f64 {
        if self.total_frames_completed == 0 {
            0.0
        } else {
            self.lane1_full_accepts as f64 / self.total_frames_completed as f64
        }
    }

    /// Mean attempted repair steps per completed frame, including failed work.
    #[must_use]
    pub fn mean_repair_steps_per_frame(&self) -> f64 {
        if self.total_frames_completed == 0 {
            0.0
        } else {
            self.total_repair_steps as f64 / self.total_frames_completed as f64
        }
    }
}

/// Ragged FrankenMTP x Continuous Batching joint scheduler (Dual-Lane).
pub struct RaggedBatchScheduler<G: SpeculativeFrameGenerator> {
    config: BatchSchedulerConfig,
    admission_policy: AdmissionPolicy,
    streams: BTreeMap<StreamId, RaggedStream<G>>,
    ready_queue: VecDeque<StreamId>,
    next_stream_id: u64,
    metrics: RaggedSchedulerMetrics,
    first_ready_at: Option<Instant>,
}

impl<G: SpeculativeFrameGenerator> RaggedBatchScheduler<G> {
    /// Creates a dual-lane scheduler with the default per-stream resource limits.
    #[must_use]
    pub fn new(config: BatchSchedulerConfig) -> Self {
        Self::with_admission_policy(config, AdmissionPolicy::default())
    }

    /// Creates a scheduler with explicit per-stream memory, context, and frame limits.
    /// Both speculative verification and sequential repair obey the same admitted cap.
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
            metrics: RaggedSchedulerMetrics::default(),
            first_ready_at: None,
        }
    }

    /// Active metrics.
    #[must_use]
    pub const fn metrics(&self) -> &RaggedSchedulerMetrics {
        &self.metrics
    }

    /// Number of streams currently active or queued.
    #[must_use]
    pub fn active_stream_count(&self) -> usize {
        self.streams
            .values()
            .filter(|s| matches!(s.status, StreamStatus::Queued | StreamStatus::Active))
            .count()
    }

    /// Admits a new stream with optional speculative decoding.
    /// Resource checks use the generator's actual prompt geometry before prefill.
    pub fn admit(
        &mut self,
        generator: G,
        prepared: &PreparedText,
        start_mode: UtteranceStart,
        speculation_enabled: bool,
    ) -> Result<StreamId, EngineError> {
        self.admit_with_checkpoint(
            generator,
            prepared,
            start_mode,
            speculation_enabled,
            &|| Ok(()),
        )
    }

    /// Admits a stream with cooperative cancellation and deadline checks during prefill.
    pub fn admit_with_checkpoint(
        &mut self,
        generator: G,
        prepared: &PreparedText,
        start_mode: UtteranceStart,
        speculation_enabled: bool,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<StreamId, EngineError> {
        self.admit_with_policy(
            generator,
            prepared,
            start_mode,
            speculation_enabled,
            self.admission_policy,
            checkpoint,
        )
    }

    /// Admits within a caller's existing resource reservation, such as a server ticket.
    /// Actual prompt geometry is checked before prefill. Verification, repair, and subsequent
    /// text appends remain within both the reservation and the scheduler's own resource limits.
    /// The caller owns the server ticket and releases it after retiring the stream.
    pub fn admit_reserved(
        &mut self,
        generator: G,
        prepared: &PreparedText,
        start_mode: UtteranceStart,
        speculation_enabled: bool,
        reservation: AdmissionPlan,
    ) -> Result<StreamId, EngineError> {
        self.admit_reserved_with_checkpoint(
            generator,
            prepared,
            start_mode,
            speculation_enabled,
            reservation,
            &|| Ok(()),
        )
    }

    /// Admits a reserved stream with checkpoints during initialization.
    #[allow(clippy::too_many_arguments)]
    pub fn admit_reserved_with_checkpoint(
        &mut self,
        generator: G,
        prepared: &PreparedText,
        start_mode: UtteranceStart,
        speculation_enabled: bool,
        reservation: AdmissionPlan,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<StreamId, EngineError> {
        let policy = BatchAdmission::reserved_policy(self.admission_policy, reservation)?;
        self.admit_with_policy(
            generator,
            prepared,
            start_mode,
            speculation_enabled,
            policy,
            checkpoint,
        )
    }

    fn admit_with_policy(
        &mut self,
        mut generator: G,
        prepared: &PreparedText,
        start_mode: UtteranceStart,
        speculation_enabled: bool,
        policy: AdmissionPolicy,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<StreamId, EngineError> {
        checkpoint()?;
        if self.streams.len() >= self.config.max_admitted_streams {
            return Err(EngineError::Busy);
        }

        // Immediate dual-lane scheduling also supports clockless Wasm guests.
        // Live ingress is a native API and timestamps the first admission only.
        let queued_at =
            (!cfg!(target_family = "wasm") && self.ready_queue.is_empty()).then(Instant::now);
        let admission = BatchAdmission::new(policy, &generator, prepared, start_mode)?;
        generator.begin_utterance_with_checkpoint(prepared, start_mode, checkpoint)?;
        checkpoint()?;

        let id = StreamId(self.next_stream_id);
        self.next_stream_id += 1;

        let mut stream = RaggedStream::new(id, generator, speculation_enabled);
        stream.admission = Some(admission);
        stream.status = StreamStatus::Active;
        self.streams.insert(id, stream);
        if self.ready_queue.is_empty() {
            self.first_ready_at = queued_at;
        }
        self.ready_queue.push_back(id);

        Ok(id)
    }

    /// Appends prepared continuation text. New speech input resumes a stalled stream.
    /// Resource refusal leaves its accepted text, cap, and queue position unchanged.
    pub fn append_text(
        &mut self,
        id: StreamId,
        prepared: &PreparedText,
    ) -> Result<(), EngineError> {
        self.update_text(id, BatchTextUpdate::Append(prepared, &|| Ok(())))
    }

    /// Marks continuation text complete and schedules a stalled stream to reach EOS.
    pub fn finish_text(&mut self, id: StreamId) -> Result<(), EngineError> {
        self.update_text(id, BatchTextUpdate::Finish)
    }

    fn update_text(
        &mut self,
        id: StreamId,
        update: BatchTextUpdate<'_>,
    ) -> Result<(), EngineError> {
        let stream = self
            .streams
            .get_mut(&id)
            .ok_or_else(|| EngineError::Generation(GenerationError::new("unknown stream id")))?;
        let was_stalled = stream.status == StreamStatus::AwaitingText;
        update.apply(
            &mut stream.generator,
            &mut stream.status,
            stream.failure.as_ref(),
            &mut stream.admission,
            stream.generated_frames,
            id,
            &mut self.ready_queue,
            |_, _| Ok(()),
        )?;
        if was_stalled && stream.status == StreamStatus::Active {
            // Resuming an existing utterance must never open a fresh batching window.
            self.first_ready_at = None;
        }
        Ok(())
    }

    /// Cancels a runnable or text-stalled stream while retaining its completed frames.
    pub fn cancel(&mut self, id: StreamId) -> bool {
        if let Some(stream) = self.streams.get_mut(&id)
            && !stream.status.is_terminal()
        {
            stream.status = StreamStatus::Cancelled;
            self.ready_queue.retain(|queued| *queued != id);
            return true;
        }
        false
    }

    /// Retrieves the lifecycle status of a stream, including terminal failures.
    #[must_use]
    pub fn stream_status(&self, id: StreamId) -> Option<StreamStatus> {
        self.streams.get(&id).map(|stream| stream.status)
    }

    /// Retrieves the original failure for a failed stream until it is retired.
    #[must_use]
    pub fn stream_error(&self, id: StreamId) -> Option<&GenerationError> {
        self.streams.get(&id).and_then(RaggedStream::error)
    }

    /// Returns the accepted plan for a managed stream, including continuation extensions.
    #[must_use]
    pub fn stream_admission(&self, id: StreamId) -> Option<AdmissionPlan> {
        self.streams.get(&id).and_then(RaggedStream::admission_plan)
    }

    /// Takes completed frames for a stream, including frames emitted before failure.
    pub fn take_frames(&mut self, id: StreamId) -> Option<Vec<CodeFrame>> {
        self.streams.get_mut(&id).map(|s| s.take_code_frames())
    }

    /// Removes a terminal stream and releases its admission slot.
    /// The returned stream retains its frames, admission plan, and outcome.
    pub fn retire(&mut self, id: StreamId) -> Option<RaggedStream<G>> {
        if let Some(stream) = self.streams.get(&id)
            && stream.status.is_terminal()
        {
            return self.streams.remove(&id);
        }
        None
    }

    /// Drive a native live dual-lane cohort with the same bounded ingress and first-frame
    /// coalescing policy as [`ContinuousBatchScheduler::step_live`](crate::batching::ContinuousBatchScheduler::step_live).
    pub fn step_live<M>(
        &mut self,
        inbox: &Receiver<M>,
        apply: impl FnMut(&mut Self, M),
    ) -> Result<usize, EngineError> {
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

    /// Steps one quantum immediately using the dual-lane architecture.
    ///
    /// Phase 1: Lane 1 (Block-Verify Lane) executes batched speculative verification.
    /// Full-accept frames finish immediately.
    /// Streams with an incomplete code prefix migrate to Lane 2.
    ///
    /// Phase 2: Lane 2 (Sequential-Repair Lane) dynamically steps only the sub-cohort
    /// of streams requiring repair at each remaining depth.
    ///
    /// A generator error terminates only that stream. Both lanes finish processing
    /// the selected cohort before the first error is returned; successful frames
    /// remain available through `take_frames`, and each failure through `stream_error`.
    /// Failed generators are never retried and can be removed with `retire`.
    /// Out-of-range partial acceptance and an unfinished final repair depth also
    /// fail the stream rather than leaving it active without queued work.
    pub fn step_quantum(&mut self) -> Result<usize, EngineError> {
        self.metrics.total_quanta += 1;
        self.first_ready_at = None;
        let cohort = self.config.policy.take_cohort(&mut self.ready_queue);
        if cohort.is_empty() {
            return Ok(0);
        }

        let cohort_size = cohort.len();
        self.metrics.peak_cohort_size = self.metrics.peak_cohort_size.max(cohort_size);

        // --- PHASE 1: Lane 1 (Block-Verify Lane) ---
        let mut repair_cohort = Vec::new();
        let mut finished_in_lane1 = Vec::new();
        let mut first_error = None;

        for &id in &cohort {
            let stream = self.streams.get_mut(&id).expect("stream exists");

            if stream.generator.is_finished() {
                stream.status = StreamStatus::Finished;
                continue;
            }

            if !stream.speculation_enabled {
                stream.lane = StreamLane::SequentialRepair {
                    partial_codes: Vec::new(),
                    next_depth: 0,
                };
                repair_cohort.push(id);
                continue;
            }

            match stream.generator.step_speculative_block() {
                Ok(SpeculativeStepOutcome::FullAccept(frame)) => {
                    stream.record_frame(frame);
                    stream.full_accept_count += 1;
                    self.metrics.lane1_full_accepts += 1;
                    self.metrics.total_frames_completed += 1;
                    finished_in_lane1.push(id);
                }
                Ok(SpeculativeStepOutcome::PartialAccept { accepted_depth, .. })
                    if accepted_depth >= 16 =>
                {
                    let error = GenerationError::new(format!(
                        "partial acceptance depth {accepted_depth} is outside repair depths 0..16"
                    ));
                    stream.fail(error.clone());
                    self.metrics.total_streams_failed += 1;
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                }
                Ok(SpeculativeStepOutcome::PartialAccept {
                    accepted_codes,
                    accepted_depth,
                }) => {
                    stream.lane = StreamLane::SequentialRepair {
                        partial_codes: accepted_codes,
                        next_depth: accepted_depth,
                    };
                    repair_cohort.push(id);
                }
                Ok(SpeculativeStepOutcome::Finished) => {
                    stream.status = StreamStatus::Finished;
                }
                Ok(SpeculativeStepOutcome::AwaitingText) => {
                    stream.status = StreamStatus::AwaitingText;
                }
                Err(error) => {
                    stream.fail(error.clone());
                    self.metrics.total_streams_failed += 1;
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                }
            }
        }

        // Re-enqueue Lane 1 finished streams for their next frame in future quanta
        for id in finished_in_lane1 {
            let stream = self.streams.get_mut(&id).expect("stream exists");
            if stream.status == StreamStatus::Active {
                stream.lane = StreamLane::BlockVerify;
                self.ready_queue.push_back(id);
            }
        }

        // --- PHASE 2: Lane 2 (Sequential-Repair Lane) ---
        // For streams needing repair, iterate depth by depth (up to 16 total codes: 1 primary + 15 residuals).
        if !repair_cohort.is_empty() {
            self.metrics.lane2_repair_frames += repair_cohort.len() as u64;

            // In each quantum, complete the repair loop for this frame across active repair streams
            for depth in 0..16 {
                let mut still_repairing = false;

                for &id in &repair_cohort {
                    let stream = self.streams.get_mut(&id).expect("stream exists");

                    if let StreamLane::SequentialRepair {
                        ref mut partial_codes,
                        ref mut next_depth,
                    } = stream.lane
                    {
                        if *next_depth <= depth {
                            self.metrics.total_repair_steps += 1;
                            stream.repair_step_count += 1;

                            match stream
                                .generator
                                .step_repair_depth(*next_depth, partial_codes)
                            {
                                Ok(Some(completed_frame)) => {
                                    stream.record_frame(completed_frame);
                                    self.metrics.total_frames_completed += 1;
                                    if stream.status == StreamStatus::Active {
                                        self.ready_queue.push_back(id);
                                    }
                                }
                                Ok(None) if *next_depth == 15 => {
                                    let error = GenerationError::new(
                                        "sequential repair did not complete its frame at depth 15",
                                    );
                                    stream.fail(error.clone());
                                    self.metrics.total_streams_failed += 1;
                                    if first_error.is_none() {
                                        first_error = Some(error);
                                    }
                                }
                                Ok(None) => {
                                    *next_depth += 1;
                                    still_repairing = true;
                                }
                                Err(error) => {
                                    stream.fail(error.clone());
                                    self.metrics.total_streams_failed += 1;
                                    if first_error.is_none() {
                                        first_error = Some(error);
                                    }
                                }
                            }
                        } else {
                            still_repairing = true;
                        }
                    }
                }

                if !still_repairing {
                    break;
                }
            }
        }

        match first_error {
            Some(error) => Err(EngineError::Generation(error)),
            None => Ok(cohort_size),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FrameStep, NormalizationMode, NormalizationTrace, batching::BatchingPolicy};
    use std::time::Duration;

    /// Synthetic generator with configurable speculative acceptance depth per frame.
    struct ConfigurableSpecGenerator {
        id: usize,
        total_frames: usize,
        current_frame: usize,
        speculative_accept_depths: Vec<usize>,
        /// When present, wait for more speech input at this frame.
        text_limit: Option<usize>,
        geometry: Option<crate::PromptGeometry>,
        forbid_begin: bool,
        append_calls: usize,
    }

    impl ConfigurableSpecGenerator {
        fn new(id: usize, total_frames: usize, spec_depths: Vec<usize>) -> Self {
            Self {
                id,
                total_frames,
                current_frame: 0,
                speculative_accept_depths: spec_depths,
                text_limit: None,
                geometry: None,
                forbid_begin: false,
                append_calls: 0,
            }
        }
    }

    impl FrameGenerator for ConfigurableSpecGenerator {
        fn prompt_geometry(
            &self,
            prepared: &PreparedText,
            _mode: UtteranceStart,
        ) -> Result<crate::PromptGeometry, GenerationError> {
            Ok(self.geometry.unwrap_or_else(|| {
                crate::PromptGeometry::for_text_tokens(prepared.token_ids.len() as u64)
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
            // Simulate a tokenizer that wraps chunks with a structural token.
            Ok(prepared.token_ids.len().saturating_sub(1) as u64)
        }

        fn append_text(&mut self, prepared: &PreparedText) -> Result<(), GenerationError> {
            let added = self.appended_text_tokens(prepared)? as usize;
            assert!(added > 0, "a wrapper alone must never reach the generator");
            self.append_calls += 1;
            if let Some(limit) = &mut self.text_limit {
                *limit += added;
            }
            Ok(())
        }

        fn finish_text(&mut self) -> Result<(), GenerationError> {
            self.text_limit = None;
            Ok(())
        }

        fn next_frame(&mut self) -> Result<FrameStep, GenerationError> {
            if self.current_frame >= self.total_frames {
                return Ok(FrameStep::Finished);
            }
            // Sequential authoritative frame: primary code + 15 residuals
            let mut codes = Vec::with_capacity(16);
            codes.push((self.id * 1000 + self.current_frame) as u32);
            for d in 1..16 {
                codes.push((d * 10 + self.current_frame) as u32);
            }
            self.current_frame += 1;
            Ok(FrameStep::Frame(CodeFrame { codes }))
        }
    }

    impl SpeculativeFrameGenerator for ConfigurableSpecGenerator {
        fn is_finished(&self) -> bool {
            self.current_frame >= self.total_frames
        }

        fn step_speculative_block(&mut self) -> Result<SpeculativeStepOutcome, GenerationError> {
            if self.is_finished() {
                return Ok(SpeculativeStepOutcome::Finished);
            }

            if self.text_limit == Some(self.current_frame) {
                return Ok(SpeculativeStepOutcome::AwaitingText);
            }
            let accept_depth = self
                .speculative_accept_depths
                .get(self.current_frame)
                .copied()
                .unwrap_or(16);

            if accept_depth >= 16 {
                // Full speculative accept
                let mut codes = Vec::with_capacity(16);
                codes.push((self.id * 1000 + self.current_frame) as u32);
                for d in 1..16 {
                    codes.push((d * 10 + self.current_frame) as u32);
                }
                self.current_frame += 1;
                Ok(SpeculativeStepOutcome::FullAccept(CodeFrame { codes }))
            } else {
                // Partial accept up to accept_depth
                let mut accepted = Vec::with_capacity(16);
                if accept_depth > 0 {
                    accepted.push((self.id * 1000 + self.current_frame) as u32);
                }
                for d in 1..accept_depth {
                    accepted.push((d * 10 + self.current_frame) as u32);
                }
                Ok(SpeculativeStepOutcome::PartialAccept {
                    accepted_codes: accepted,
                    accepted_depth: accept_depth,
                })
            }
        }

        fn step_repair_depth(
            &mut self,
            depth: usize,
            partial_codes: &mut Vec<u32>,
        ) -> Result<Option<CodeFrame>, GenerationError> {
            if depth == 0 {
                partial_codes.push((self.id * 1000 + self.current_frame) as u32);
            } else {
                partial_codes.push((depth * 10 + self.current_frame) as u32);
            }

            if partial_codes.len() == 16 {
                self.current_frame += 1;
                Ok(Some(CodeFrame {
                    codes: std::mem::take(partial_codes),
                }))
            } else {
                Ok(None)
            }
        }
    }

    #[test]
    fn interrupted_prefill_leaves_ragged_capacity_and_ids_available() {
        let mut scheduler = RaggedBatchScheduler::new(BatchSchedulerConfig {
            max_admitted_streams: 1,
            ..Default::default()
        });
        let calls = std::cell::Cell::new(0);
        let error = scheduler
            .admit_with_checkpoint(
                ConfigurableSpecGenerator::new(1, 2, Vec::new()),
                &sample_prep(),
                UtteranceStart::Fresh,
                false,
                &|| {
                    let next = calls.get() + 1;
                    calls.set(next);
                    if next == 3 {
                        Err(EngineError::Cancelled)
                    } else {
                        Ok(())
                    }
                },
            )
            .unwrap_err();
        assert_eq!(error, EngineError::Cancelled);
        assert_eq!(calls.get(), 3, "the post-prefill checkpoint must run");
        assert!(scheduler.streams.is_empty());
        let id = scheduler
            .admit(
                ConfigurableSpecGenerator::new(2, 2, Vec::new()),
                &sample_prep(),
                UtteranceStart::Fresh,
                false,
            )
            .unwrap();
        assert_eq!(id, StreamId(1));
    }

    #[test]
    fn live_ragged_dispatch_uses_pending_arrivals_and_flushes_closed_ingress() {
        use std::sync::mpsc::sync_channel;

        let prepared = sample_prep();
        let mut scheduler = RaggedBatchScheduler::new(BatchSchedulerConfig {
            policy: BatchingPolicy::Throughput {
                max_batch_size: 3,
                queue_delay: Duration::from_secs(5),
            },
            ..Default::default()
        });
        let (sender, inbox) = sync_channel(2);
        sender.send(1).unwrap();
        sender.send(2).unwrap();
        drop(sender);
        let mut ids = Vec::new();
        let stepped = scheduler
            .step_live(&inbox, |scheduler, row| {
                let id = scheduler
                    .admit(
                        ConfigurableSpecGenerator::new(row, 1, vec![16]),
                        &prepared,
                        UtteranceStart::Fresh,
                        true,
                    )
                    .unwrap();
                ids.push(id);
            })
            .unwrap();
        assert_eq!(stepped, 2);
        for id in ids {
            assert_eq!(scheduler.take_frames(id).unwrap().len(), 1);
        }
        assert_eq!(scheduler.metrics().peak_cohort_size, 2);
    }

    fn sample_prep() -> PreparedText {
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
    fn ragged_resource_refusal_precedes_prefill_and_leaves_capacity_available() {
        let mut policy = AdmissionPolicy {
            max_new_tokens: 4,
            kv_dtype: crate::admission::KvDtype::Bf16,
            ..Default::default()
        };
        policy.budget_bytes = policy.admit(10).unwrap().predicted_peak_bytes;
        let mut scheduler =
            RaggedBatchScheduler::with_admission_policy(fault_test_config(2, 1), policy);
        for speculation_enabled in [true, false] {
            let mut generator = ConfigurableSpecGenerator::new(1, 1, vec![16]);
            generator.forbid_begin = true;
            generator.geometry = Some(crate::PromptGeometry {
                prefill_positions: 10,
                kv_dtype: Some(crate::admission::KvDtype::F32),
                continuation_prefills_text: false,
            });
            assert!(matches!(
                scheduler.admit(
                    generator,
                    &sample_prep(),
                    UtteranceStart::Fresh,
                    speculation_enabled
                ),
                Err(EngineError::ResourceAdmission(_))
            ));
            assert_eq!(scheduler.step_quantum().unwrap(), 0);
        }
        let id = scheduler
            .admit(
                ConfigurableSpecGenerator::new(2, 1, vec![16]),
                &sample_prep(),
                UtteranceStart::Fresh,
                true,
            )
            .unwrap();
        assert_eq!(id, StreamId(1));
        assert_eq!(
            scheduler.stream_admission(id),
            Some(policy.admit(3).unwrap())
        );

        let mut zero = RaggedBatchScheduler::with_admission_policy(
            fault_test_config(1, 1),
            AdmissionPolicy {
                max_new_tokens: 0,
                ..policy
            },
        );
        let mut generator = ConfigurableSpecGenerator::new(3, 1, vec![16]);
        generator.forbid_begin = true;
        assert_eq!(
            zero.admit(generator, &sample_prep(), UtteranceStart::Fresh, true),
            Err(EngineError::ResourceAdmission(
                crate::admission::AdmissionRejection::NoFramesRequested
            ))
        );
    }

    #[test]
    fn ragged_caps_all_execution_lanes_after_output_is_drained() {
        let mut scheduler = RaggedBatchScheduler::with_admission_policy(
            fault_test_config(4, 4),
            AdmissionPolicy {
                max_new_tokens: 2,
                ..Default::default()
            },
        );
        let ids: Vec<_> = [(16, true), (8, true), (0, false)]
            .into_iter()
            .enumerate()
            .map(|(n, (depth, enabled))| {
                scheduler
                    .admit(
                        ConfigurableSpecGenerator::new(n, 99, vec![depth; 2]),
                        &sample_prep(),
                        UtteranceStart::Fresh,
                        enabled,
                    )
                    .unwrap()
            })
            .collect();
        let short = scheduler
            .admit(
                ConfigurableSpecGenerator::new(4, 1, vec![16]),
                &sample_prep(),
                UtteranceStart::Fresh,
                true,
            )
            .unwrap();
        let mut output = vec![Vec::new(); ids.len()];
        for _ in 0..2 {
            scheduler.step_quantum().unwrap();
            for (n, id) in ids.iter().enumerate() {
                output[n].extend(scheduler.take_frames(*id).unwrap());
            }
        }
        assert_eq!(scheduler.stream_status(short), Some(StreamStatus::Finished));
        for (n, id) in ids.into_iter().enumerate() {
            assert_eq!(output[n], sequential_frames(n, 2));
            assert_eq!(
                scheduler.stream_status(id),
                Some(StreamStatus::FrameCapReached)
            );
            assert!(scheduler.finish_text(id).is_err());
            let retired = scheduler.retire(id).unwrap();
            assert_eq!(retired.frames_emitted(), 2);
            assert!(retired.code_frames().is_empty());
            assert_eq!(retired.admission_plan().unwrap().predicted_max_frames, 2);
        }
        assert_eq!(scheduler.step_quantum().unwrap(), 0);
        assert_eq!(scheduler.metrics().total_frames_completed, 7);
        assert_eq!(scheduler.metrics().total_repair_steps, 48);
    }

    #[test]
    fn ragged_reservation_and_scheduler_caps_both_constrain_each_lane() {
        for (reserved_cap, scheduler_cap) in [(1, 5), (5, 2)] {
            for enabled in [true, false] {
                let reservation = AdmissionPolicy {
                    max_new_tokens: reserved_cap,
                    ..Default::default()
                }
                .admit(3)
                .unwrap();
                let mut scheduler = RaggedBatchScheduler::with_admission_policy(
                    fault_test_config(1, 1),
                    AdmissionPolicy {
                        max_new_tokens: scheduler_cap,
                        ..Default::default()
                    },
                );
                let id = scheduler
                    .admit_reserved(
                        ConfigurableSpecGenerator::new(1, 99, vec![16; 5]),
                        &sample_prep(),
                        UtteranceStart::Fresh,
                        enabled,
                        reservation,
                    )
                    .unwrap();
                let cap = reserved_cap.min(scheduler_cap);
                for _ in 0..cap {
                    scheduler.step_quantum().unwrap();
                }
                assert_eq!(scheduler.step_quantum().unwrap(), 0);
                assert_eq!(
                    scheduler.stream_status(id),
                    Some(StreamStatus::FrameCapReached)
                );
                let stream = scheduler.retire(id).unwrap();
                assert_eq!(stream.code_frames(), sequential_frames(1, cap as usize));
                assert!(
                    stream.admission_plan().unwrap().predicted_peak_bytes
                        <= reservation.predicted_peak_bytes
                );
            }
        }
    }

    #[test]
    fn ragged_stalled_continuation_resumes_only_after_successful_readmission() {
        let mut policy = AdmissionPolicy::default();
        policy.budget_bytes = policy
            .admit_with_text_tokens(10, 5)
            .unwrap()
            .predicted_peak_bytes;
        let mut scheduler =
            RaggedBatchScheduler::with_admission_policy(fault_test_config(2, 2), policy);
        let mut generator = ConfigurableSpecGenerator::new(1, 5, vec![16, 8]);
        generator.text_limit = Some(1);
        generator.geometry = Some(crate::PromptGeometry {
            prefill_positions: 10,
            kv_dtype: Some(crate::admission::KvDtype::F32),
            continuation_prefills_text: false,
        });
        let id = scheduler
            .admit(
                generator,
                &sample_prep(),
                UtteranceStart::Continuation,
                true,
            )
            .unwrap();
        scheduler.step_quantum().unwrap();
        scheduler.take_frames(id).unwrap();
        scheduler.step_quantum().unwrap();
        let initial = scheduler.stream_admission(id).unwrap();
        assert_eq!(initial.predicted_max_frames, 76);
        let mut rejected = sample_prep();
        rejected.token_ids.push(4);
        assert!(matches!(
            scheduler.append_text(id, &rejected),
            Err(EngineError::ResourceAdmission(_))
        ));
        assert_eq!(scheduler.streams[&id].generator.append_calls, 0);
        assert_eq!(scheduler.stream_admission(id), Some(initial));
        assert_eq!(
            scheduler.stream_status(id),
            Some(StreamStatus::AwaitingText)
        );
        assert_eq!(scheduler.step_quantum().unwrap(), 0);

        scheduler.append_text(id, &sample_prep()).unwrap();
        assert_eq!(
            scheduler.stream_admission(id).unwrap(),
            policy.admit_with_text_tokens(10, 5).unwrap()
        );
        assert_eq!(scheduler.ready_queue, VecDeque::from([id]));
        scheduler.step_quantum().unwrap();
        assert_eq!(
            scheduler.take_frames(id).unwrap(),
            sequential_frames(1, 2)[1..]
        );
        assert_eq!(scheduler.streams[&id].frames_emitted(), 2);
    }

    #[test]
    fn ragged_continuation_preserves_context_for_generated_frames() {
        let mut scheduler = RaggedBatchScheduler::with_admission_policy(
            fault_test_config(1, 1),
            AdmissionPolicy {
                budget_bytes: u64::MAX,
                max_new_tokens: 6,
                ..Default::default()
            },
        );
        let mut generator = ConfigurableSpecGenerator::new(1, 99, vec![8; 5]);
        generator.geometry = Some(crate::PromptGeometry::for_text_tokens(
            crate::admission::MAX_CONTEXT_TOKENS - 6,
        ));
        let id = scheduler
            .admit(
                generator,
                &sample_prep(),
                UtteranceStart::Continuation,
                true,
            )
            .unwrap();
        for _ in 0..4 {
            scheduler.step_quantum().unwrap();
            scheduler.take_frames(id).unwrap();
        }
        assert!(matches!(
            scheduler.append_text(id, &sample_prep()),
            Err(EngineError::ResourceAdmission(
                crate::admission::AdmissionRejection::ContinuationExceedsContext {
                    generated_frames: 4,
                    ..
                }
            ))
        ));
        assert_eq!(scheduler.streams[&id].generator.append_calls, 0);
        let mut accepted = sample_prep();
        accepted.token_ids.truncate(2);
        scheduler.append_text(id, &accepted).unwrap();
        scheduler.step_quantum().unwrap();
        assert_eq!(
            scheduler.stream_status(id),
            Some(StreamStatus::FrameCapReached)
        );
        assert_eq!(scheduler.retire(id).unwrap().frames_emitted(), 5);
    }

    #[test]
    fn stalled_streams_resume_once_on_speech_or_finish_and_can_cancel_between_frames() {
        let text = sample_prep();
        let mut scheduler = RaggedBatchScheduler::new(fault_test_config(3, 3));
        let [resume, finish, cancel] = [0, 1, 2].map(|n| {
            let mut generator = ConfigurableSpecGenerator::new(n, 4, vec![16, 8, 1, 16]);
            generator.text_limit = Some(1);
            scheduler
                .admit(generator, &text, UtteranceStart::Continuation, true)
                .unwrap()
        });
        scheduler.step_quantum().unwrap();
        scheduler.step_quantum().unwrap();
        assert_eq!(scheduler.active_stream_count(), 0);

        let mut wrappers = text.clone();
        wrappers.token_ids.truncate(1);
        scheduler.append_text(resume, &wrappers).unwrap();
        assert_eq!(scheduler.step_quantum().unwrap(), 0);
        assert_eq!(
            scheduler.stream_status(resume),
            Some(StreamStatus::AwaitingText)
        );
        assert!(scheduler.cancel(cancel));
        assert!(!scheduler.cancel(cancel));
        assert!(scheduler.finish_text(cancel).is_err());
        assert_eq!(
            scheduler.retire(cancel).unwrap().code_frames(),
            sequential_frames(2, 1)
        );

        scheduler.finish_text(finish).unwrap();
        scheduler.append_text(resume, &text).unwrap();
        assert_eq!(scheduler.ready_queue, VecDeque::from([finish, resume]));
        scheduler.step_quantum().unwrap();
        scheduler.step_quantum().unwrap();
        scheduler.step_quantum().unwrap();
        assert_eq!(
            scheduler.stream_status(resume),
            Some(StreamStatus::AwaitingText)
        );
        assert_eq!(
            scheduler.take_frames(resume).unwrap(),
            sequential_frames(0, 3)
        );
        scheduler.finish_text(resume).unwrap();
        scheduler.step_quantum().unwrap();
        scheduler.step_quantum().unwrap();
        assert_eq!(
            scheduler.stream_status(finish),
            Some(StreamStatus::Finished)
        );
        assert_eq!(
            scheduler.take_frames(finish).unwrap(),
            sequential_frames(1, 4)
        );
        assert_eq!(
            scheduler.stream_status(resume),
            Some(StreamStatus::Finished)
        );
        assert_eq!(
            scheduler.take_frames(resume).unwrap(),
            sequential_frames(0, 4)[3..]
        );

        let next = scheduler
            .admit(
                ConfigurableSpecGenerator::new(4, 1, vec![]),
                &text,
                UtteranceStart::Fresh,
                true,
            )
            .unwrap();
        assert!(scheduler.cancel(next));
        assert!(scheduler.ready_queue.is_empty());
    }

    #[test]
    fn ragged_dual_lane_preserves_strict_singleton_bit_exactness() {
        let prep = sample_prep();

        // Stream A: full accepts all frames (depth 16)
        // Stream B: ragged partial accepts (frame 0: depth 8, frame 1: depth 16, frame 2: depth 2)
        // Stream C: speculation off (runs purely in Lane 2 repair)
        let spec_a = vec![16, 16, 16];
        let spec_b = vec![8, 16, 2];
        let spec_c = vec![0, 0, 0];

        // 1. Authoritative solo sequential reference outputs
        let mut solo_ref_a = Vec::new();
        let mut gen_a = ConfigurableSpecGenerator::new(1, 3, spec_a.clone());
        gen_a.begin_utterance(&prep, UtteranceStart::Fresh).unwrap();
        while let FrameStep::Frame(f) = gen_a.next_frame().unwrap() {
            solo_ref_a.push(f);
        }

        let mut solo_ref_b = Vec::new();
        let mut gen_b = ConfigurableSpecGenerator::new(2, 3, spec_b.clone());
        gen_b.begin_utterance(&prep, UtteranceStart::Fresh).unwrap();
        while let FrameStep::Frame(f) = gen_b.next_frame().unwrap() {
            solo_ref_b.push(f);
        }

        let mut solo_ref_c = Vec::new();
        let mut gen_c = ConfigurableSpecGenerator::new(3, 3, spec_c.clone());
        gen_c.begin_utterance(&prep, UtteranceStart::Fresh).unwrap();
        while let FrameStep::Frame(f) = gen_c.next_frame().unwrap() {
            solo_ref_c.push(f);
        }

        // 2. Run all three streams together in RaggedBatchScheduler
        let config = BatchSchedulerConfig {
            policy: BatchingPolicy::Throughput {
                max_batch_size: 4,
                queue_delay: Duration::ZERO,
            },
            max_admitted_streams: 8,
            quantum_slice: Duration::from_micros(10),
        };
        let mut scheduler = RaggedBatchScheduler::new(config);

        let id_a = scheduler
            .admit(
                ConfigurableSpecGenerator::new(1, 3, spec_a),
                &prep,
                UtteranceStart::Fresh,
                true, // speculation enabled
            )
            .unwrap();

        let id_b = scheduler
            .admit(
                ConfigurableSpecGenerator::new(2, 3, spec_b),
                &prep,
                UtteranceStart::Fresh,
                true, // speculation enabled (ragged depths)
            )
            .unwrap();

        let id_c = scheduler
            .admit(
                ConfigurableSpecGenerator::new(3, 3, spec_c),
                &prep,
                UtteranceStart::Fresh,
                false, // speculation disabled (Lane 2 pure sequential fallback)
            )
            .unwrap();

        while scheduler.active_stream_count() > 0 {
            scheduler.step_quantum().unwrap();
        }

        let batched_a = scheduler.take_frames(id_a).unwrap();
        let batched_b = scheduler.take_frames(id_b).unwrap();
        let batched_c = scheduler.take_frames(id_c).unwrap();

        // Metamorphic Invariant: Bit-for-bit exactness under ragged speculation!
        assert_eq!(
            batched_a, solo_ref_a,
            "Stream A (Lane 1 fast-path) must match solo sequential decode bit-for-bit"
        );
        assert_eq!(
            batched_b, solo_ref_b,
            "Stream B (Ragged Lane 1 + Lane 2 repair) must match solo sequential decode bit-for-bit"
        );
        assert_eq!(
            batched_c, solo_ref_c,
            "Stream C (Lane 2 pure sequential fallback) must match solo sequential decode bit-for-bit"
        );

        let metrics = scheduler.metrics();
        assert_eq!(metrics.total_frames_completed, 9);
        assert!(metrics.lane1_full_accepts > 0);
        assert!(metrics.lane2_repair_frames > 0);
        assert!(metrics.total_repair_steps > 0);
    }

    #[test]
    fn ab_benchmark_dual_lane_speculation_vs_pure_sequential() {
        let prep = sample_prep();
        let num_streams = 8;
        let frames_per_stream = 10;

        // Realistic acceptance mix (from 3A alpha):
        // 60% full-accept (depth 16), 30% partial-accept (depth 8-12), 10% low-accept (depth 2-4)
        let spec_patterns: Vec<Vec<usize>> = (0..num_streams)
            .map(|s| {
                (0..frames_per_stream)
                    .map(|f| match (s + f) % 10 {
                        0..=5 => 16, // full accept in 1 block step
                        6..=8 => 10, // partial accept
                        _ => 3,      // low accept
                    })
                    .collect()
            })
            .collect();

        // 1. Benchmark Condition A: Dual-Lane with speculation enabled
        let config = BatchSchedulerConfig {
            policy: BatchingPolicy::Throughput {
                max_batch_size: num_streams,
                queue_delay: Duration::ZERO,
            },
            max_admitted_streams: 32,
            quantum_slice: Duration::from_micros(10),
        };
        let mut sched_a = RaggedBatchScheduler::new(config);

        for (s, pattern) in spec_patterns.iter().enumerate().take(num_streams) {
            let generator_inst =
                ConfigurableSpecGenerator::new(s, frames_per_stream, pattern.clone());
            sched_a
                .admit(generator_inst, &prep, UtteranceStart::Fresh, true)
                .unwrap();
        }

        while sched_a.active_stream_count() > 0 {
            sched_a.step_quantum().unwrap();
        }
        let metrics_a = *sched_a.metrics();

        // 2. Benchmark Condition B: Pure sequential batching (speculation disabled)
        let mut sched_b = RaggedBatchScheduler::new(config);

        for (s, pattern) in spec_patterns.iter().enumerate().take(num_streams) {
            let generator_inst =
                ConfigurableSpecGenerator::new(s, frames_per_stream, pattern.clone());
            sched_b
                .admit(generator_inst, &prep, UtteranceStart::Fresh, false)
                .unwrap();
        }

        while sched_b.active_stream_count() > 0 {
            sched_b.step_quantum().unwrap();
        }
        let metrics_b = *sched_b.metrics();

        // Total frames completed is equal across both conditions
        assert_eq!(
            metrics_a.total_frames_completed,
            (num_streams * frames_per_stream) as u64
        );
        assert_eq!(
            metrics_b.total_frames_completed,
            (num_streams * frames_per_stream) as u64
        );

        // Dual-Lane speculation resolves majority of frames in Lane 1
        assert!(
            metrics_a.full_accept_rate() >= 0.50,
            "full accept rate should be >= 50%"
        );
        assert_eq!(
            metrics_b.lane1_full_accepts, 0,
            "Condition B has 0 speculation"
        );

        // Dual-Lane achieves massive reduction in sequential repair steps:
        // Pure sequential evaluated 16 steps/frame * 80 frames = 1280 steps
        // Speculative dual-lane skips ~60% of steps completely
        assert!(metrics_a.total_repair_steps < metrics_b.total_repair_steps);
        let step_reduction =
            1.0 - (metrics_a.total_repair_steps as f64 / metrics_b.total_repair_steps as f64);
        assert!(
            step_reduction >= 0.50,
            "Dual-lane should eliminate at least 50% of sequential repair steps (got {:.1}%)",
            step_reduction * 100.0
        );

        println!(
            "Ragged Dual-Lane A/B Benchmark Results (N={} streams, {} frames/stream):\n\
             - Condition A (Dual-Lane Speculation): {} total repair steps, {:.1}% full accept rate\n\
             - Condition B (Pure Sequential):      {} total repair steps, {:.1}% full accept rate\n\
             - Sequential Step Reduction:          {:.1}%\n\
             - Lane 1 Full Accepts:                {}/{}",
            num_streams,
            frames_per_stream,
            metrics_a.total_repair_steps,
            metrics_a.full_accept_rate() * 100.0,
            metrics_b.total_repair_steps,
            metrics_b.full_accept_rate() * 100.0,
            step_reduction * 100.0,
            metrics_a.lane1_full_accepts,
            metrics_a.total_frames_completed,
        );
    }
    #[derive(Clone, Copy)]
    enum FailurePoint {
        Verify(usize),
        Repair { frame: usize, depth: usize },
        InvalidPartialDepth(usize),
        IncompleteRepair,
    }

    /// Fails at a chosen frame/depth and rejects every subsequent generator call.
    struct FaultingSpecGenerator {
        inner: ConfigurableSpecGenerator,
        failure: Option<FailurePoint>,
        message: &'static str,
        failed: bool,
        verify_calls: usize,
        repair_calls: Vec<(usize, usize)>,
    }

    impl FaultingSpecGenerator {
        fn new(
            id: usize,
            frames: usize,
            depths: Vec<usize>,
            failure: Option<FailurePoint>,
            message: &'static str,
        ) -> Self {
            Self {
                inner: ConfigurableSpecGenerator::new(id, frames, depths),
                failure,
                message,
                failed: false,
                verify_calls: 0,
                repair_calls: Vec::new(),
            }
        }
    }

    impl FrameGenerator for FaultingSpecGenerator {
        fn begin_utterance(
            &mut self,
            prepared: &PreparedText,
            mode: UtteranceStart,
        ) -> Result<(), GenerationError> {
            self.inner.begin_utterance(prepared, mode)
        }

        fn append_text(&mut self, prepared: &PreparedText) -> Result<(), GenerationError> {
            assert!(!self.failed, "failed generator must never be retried");
            self.inner.append_text(prepared)
        }

        fn finish_text(&mut self) -> Result<(), GenerationError> {
            assert!(!self.failed, "failed generator must never be retried");
            self.inner.finish_text()
        }

        fn next_frame(&mut self) -> Result<FrameStep, GenerationError> {
            assert!(!self.failed, "failed generator must never be retried");
            self.inner.next_frame()
        }
    }

    impl SpeculativeFrameGenerator for FaultingSpecGenerator {
        fn is_finished(&self) -> bool {
            assert!(!self.failed, "failed generator must never be retried");
            self.inner.is_finished()
        }

        fn step_speculative_block(&mut self) -> Result<SpeculativeStepOutcome, GenerationError> {
            assert!(!self.failed, "failed generator must never be retried");
            self.verify_calls += 1;
            if let Some(FailurePoint::InvalidPartialDepth(accepted_depth)) = self.failure {
                self.failed = true;
                return Ok(SpeculativeStepOutcome::PartialAccept {
                    accepted_codes: Vec::new(),
                    accepted_depth,
                });
            }
            if matches!(
                self.failure,
                Some(FailurePoint::Verify(frame)) if frame == self.inner.current_frame
            ) {
                self.failed = true;
                return Err(GenerationError::new(self.message));
            }
            self.inner.step_speculative_block()
        }

        fn step_repair_depth(
            &mut self,
            depth: usize,
            partial_codes: &mut Vec<u32>,
        ) -> Result<Option<CodeFrame>, GenerationError> {
            assert!(!self.failed, "failed generator must never be retried");
            self.repair_calls.push((self.inner.current_frame, depth));
            if matches!(
                self.failure,
                Some(FailurePoint::Repair { frame, depth: failed_depth })
                    if frame == self.inner.current_frame && failed_depth == depth
            ) {
                // Errors may arrive after mutating scratch. This must never become output.
                partial_codes.push(u32::MAX);
                self.failed = true;
                return Err(GenerationError::new(self.message));
            }
            if matches!(self.failure, Some(FailurePoint::IncompleteRepair)) && depth == 15 {
                partial_codes.push(u32::MAX);
                self.failed = true;
                return Ok(None);
            }
            self.inner.step_repair_depth(depth, partial_codes)
        }
    }

    fn fault_test_config(
        max_batch_size: usize,
        max_admitted_streams: usize,
    ) -> BatchSchedulerConfig {
        BatchSchedulerConfig {
            policy: BatchingPolicy::Throughput {
                max_batch_size,
                queue_delay: Duration::ZERO,
            },
            max_admitted_streams,
            quantum_slice: Duration::ZERO,
        }
    }

    fn sequential_frames(id: usize, frames: usize) -> Vec<CodeFrame> {
        let mut generator = ConfigurableSpecGenerator::new(id, frames, Vec::new());
        generator
            .begin_utterance(&sample_prep(), UtteranceStart::Fresh)
            .unwrap();
        let mut output = Vec::new();
        for _ in 0..frames {
            let FrameStep::Frame(frame) = generator.next_frame().unwrap() else {
                panic!("sequential reference ended before its configured frame count");
            };
            output.push(frame);
        }
        assert!(matches!(
            generator.next_frame().unwrap(),
            FrameStep::Finished
        ));
        output
    }

    fn finish_healthy(scheduler: &mut RaggedBatchScheduler<FaultingSpecGenerator>) {
        // A lost ready-queue entry must fail a bounded assertion, not hang the suite.
        for _ in 0..16 {
            if scheduler.active_stream_count() == 0 {
                return;
            }
            scheduler.step_quantum().unwrap();
        }
        assert_eq!(
            scheduler.active_stream_count(),
            0,
            "healthy streams stranded"
        );
    }

    #[test]
    fn verify_error_preserves_both_lanes_and_waiting_queue_order() {
        let prep = sample_prep();
        let mut scheduler = RaggedBatchScheduler::new(fault_test_config(3, 4));
        let full = scheduler
            .admit(
                FaultingSpecGenerator::new(1, 2, vec![16; 2], None, ""),
                &prep,
                UtteranceStart::Fresh,
                true,
            )
            .unwrap();
        let failed = scheduler
            .admit(
                FaultingSpecGenerator::new(
                    2,
                    1,
                    vec![16],
                    Some(FailurePoint::Verify(0)),
                    "verify failed",
                ),
                &prep,
                UtteranceStart::Fresh,
                true,
            )
            .unwrap();
        let repair = scheduler
            .admit(
                FaultingSpecGenerator::new(3, 2, vec![8; 2], None, ""),
                &prep,
                UtteranceStart::Fresh,
                true,
            )
            .unwrap();
        let waiting = scheduler
            .admit(
                FaultingSpecGenerator::new(4, 1, vec![16], None, ""),
                &prep,
                UtteranceStart::Fresh,
                true,
            )
            .unwrap();

        assert!(scheduler.retire(full).is_none());
        let Err(EngineError::Generation(error)) = scheduler.step_quantum() else {
            panic!("the original verify failure must be returned");
        };
        assert_eq!(error, GenerationError::new("verify failed"));
        assert_eq!(scheduler.stream_status(failed), Some(StreamStatus::Failed));
        assert_eq!(scheduler.stream_error(failed), Some(&error));
        assert_eq!(
            scheduler.streams[&full].code_frames(),
            sequential_frames(1, 1)
        );
        assert_eq!(
            scheduler.streams[&repair].code_frames(),
            sequential_frames(3, 1)
        );
        assert!(scheduler.streams[&waiting].code_frames().is_empty());
        assert_eq!(
            scheduler.ready_queue,
            VecDeque::from([waiting, full, repair]),
            "waiting work stays ahead of Lane 1 completions, then repaired frames"
        );
        assert_eq!(
            *scheduler.metrics(),
            RaggedSchedulerMetrics {
                total_quanta: 1,
                total_frames_completed: 2,
                lane1_full_accepts: 1,
                lane2_repair_frames: 1,
                total_repair_steps: 8,
                total_streams_failed: 1,
                peak_cohort_size: 3,
            }
        );

        finish_healthy(&mut scheduler);
        assert_eq!(
            scheduler.take_frames(full).unwrap(),
            sequential_frames(1, 2)
        );
        assert_eq!(
            scheduler.take_frames(repair).unwrap(),
            sequential_frames(3, 2)
        );
        assert_eq!(
            scheduler.take_frames(waiting).unwrap(),
            sequential_frames(4, 1)
        );
        assert!(scheduler.take_frames(failed).unwrap().is_empty());
        assert_eq!(scheduler.streams[&failed].generator.verify_calls, 1);
        assert_eq!(scheduler.metrics().total_frames_completed, 5);
        assert_eq!(scheduler.metrics().lane1_full_accepts, 3);
        assert_eq!(scheduler.metrics().lane2_repair_frames, 2);
        assert_eq!(scheduler.metrics().total_repair_steps, 16);
        assert_eq!(scheduler.metrics().total_streams_failed, 1);
        assert_eq!(scheduler.stream_status(full), Some(StreamStatus::Finished));
        assert!(scheduler.retire(full).is_some());
        assert!(scheduler.stream_status(full).is_none());
    }

    #[test]
    fn early_and_late_repair_errors_preserve_frames_and_release_capacity() {
        let prep = sample_prep();
        for failure_depth in [0, 15] {
            for speculation_enabled in [false, true] {
                let mut scheduler = RaggedBatchScheduler::new(fault_test_config(3, 3));
                let failed = scheduler
                    .admit(
                        FaultingSpecGenerator::new(
                            10,
                            3,
                            vec![0; 3],
                            Some(FailurePoint::Repair {
                                frame: 1,
                                depth: failure_depth,
                            }),
                            "repair failed",
                        ),
                        &prep,
                        UtteranceStart::Fresh,
                        speculation_enabled,
                    )
                    .unwrap();
                let repair = scheduler
                    .admit(
                        FaultingSpecGenerator::new(11, 2, vec![0; 2], None, ""),
                        &prep,
                        UtteranceStart::Fresh,
                        false,
                    )
                    .unwrap();
                let full = scheduler
                    .admit(
                        FaultingSpecGenerator::new(12, 2, vec![16; 2], None, ""),
                        &prep,
                        UtteranceStart::Fresh,
                        true,
                    )
                    .unwrap();

                assert_eq!(scheduler.step_quantum().unwrap(), 3);
                let Err(EngineError::Generation(error)) = scheduler.step_quantum() else {
                    panic!("repair error at depth {failure_depth} must be returned");
                };
                assert_eq!(error, GenerationError::new("repair failed"));
                assert_eq!(scheduler.stream_status(failed), Some(StreamStatus::Failed));
                assert_eq!(scheduler.stream_error(failed), Some(&error));
                assert!(matches!(
                    scheduler.streams[&failed].lane,
                    StreamLane::BlockVerify
                ));
                assert_eq!(
                    scheduler.streams[&failed].code_frames(),
                    sequential_frames(10, 1),
                    "completed frames survive; mutated partial repair output is discarded"
                );
                assert_eq!(
                    scheduler.streams[&repair].code_frames(),
                    sequential_frames(11, 2)
                );
                assert_eq!(
                    scheduler.streams[&full].code_frames(),
                    sequential_frames(12, 2)
                );
                assert_eq!(scheduler.ready_queue, VecDeque::from([full, repair]));
                assert_eq!(scheduler.active_stream_count(), 2);
                assert_eq!(scheduler.metrics().total_quanta, 2);
                assert_eq!(scheduler.metrics().total_frames_completed, 5);
                assert_eq!(scheduler.metrics().lane1_full_accepts, 2);
                assert_eq!(scheduler.metrics().lane2_repair_frames, 4);
                assert_eq!(
                    scheduler.metrics().total_repair_steps,
                    49 + failure_depth as u64
                );
                assert_eq!(scheduler.metrics().total_streams_failed, 1);
                assert!(matches!(
                    scheduler.admit(
                        FaultingSpecGenerator::new(13, 1, vec![16], None, ""),
                        &prep,
                        UtteranceStart::Fresh,
                        true,
                    ),
                    Err(EngineError::Busy)
                ));

                let mut retired = scheduler.retire(failed).unwrap();
                assert_eq!(retired.id(), failed);
                assert_eq!(retired.status(), StreamStatus::Failed);
                assert_eq!(retired.error(), Some(&error));
                assert_eq!(retired.frames_emitted(), 1);
                assert_eq!(retired.take_code_frames(), sequential_frames(10, 1));
                assert!(retired.code_frames().is_empty());
                assert_eq!(retired.generator.repair_calls.len(), 17 + failure_depth);
                assert_eq!(
                    retired.generator.verify_calls,
                    if speculation_enabled { 2 } else { 0 }
                );
                assert!(scheduler.stream_status(failed).is_none());
                assert!(scheduler.stream_error(failed).is_none());
                assert!(scheduler.retire(failed).is_none());
                assert!(scheduler.retire(repair).is_none());

                let replacement = scheduler
                    .admit(
                        FaultingSpecGenerator::new(13, 1, vec![16], None, ""),
                        &prep,
                        UtteranceStart::Fresh,
                        true,
                    )
                    .unwrap();
                assert_eq!(scheduler.active_stream_count(), 3);
                finish_healthy(&mut scheduler);
                assert_eq!(
                    scheduler.take_frames(repair).unwrap(),
                    sequential_frames(11, 2)
                );
                assert_eq!(
                    scheduler.take_frames(full).unwrap(),
                    sequential_frames(12, 2)
                );
                assert_eq!(
                    scheduler.take_frames(replacement).unwrap(),
                    sequential_frames(13, 1)
                );
                assert_eq!(scheduler.metrics().total_frames_completed, 6);
                assert_eq!(scheduler.metrics().total_streams_failed, 1);
            }
        }
    }

    #[test]
    fn multiple_lane_errors_retain_each_failure_and_return_first_verify_error() {
        let prep = sample_prep();
        let mut scheduler = RaggedBatchScheduler::new(fault_test_config(6, 6));
        // A repair failure has the lowest ID, but verify errors execute first.
        let cases = [
            (
                20,
                0,
                Some(FailurePoint::Repair {
                    frame: 0,
                    depth: 15,
                }),
                "late repair",
            ),
            (21, 16, None, ""),
            (22, 16, Some(FailurePoint::Verify(0)), "first verify"),
            (23, 16, Some(FailurePoint::Verify(0)), "second verify"),
            (
                24,
                0,
                Some(FailurePoint::Repair { frame: 0, depth: 0 }),
                "early repair",
            ),
            (25, 0, None, ""),
        ];
        let mut ids = Vec::new();
        for (id, depth, failure, message) in cases {
            ids.push(
                scheduler
                    .admit(
                        FaultingSpecGenerator::new(id, 2, vec![depth; 2], failure, message),
                        &prep,
                        UtteranceStart::Fresh,
                        true,
                    )
                    .unwrap(),
            );
        }

        let Err(EngineError::Generation(error)) = scheduler.step_quantum() else {
            panic!("one original generation error must be returned");
        };
        assert_eq!(error, GenerationError::new("first verify"));
        for (index, message) in [
            (0, "late repair"),
            (2, "first verify"),
            (3, "second verify"),
            (4, "early repair"),
        ] {
            assert_eq!(
                scheduler.stream_status(ids[index]),
                Some(StreamStatus::Failed)
            );
            assert_eq!(
                scheduler.stream_error(ids[index]),
                Some(&GenerationError::new(message))
            );
            assert!(scheduler.streams[&ids[index]].code_frames().is_empty());
        }
        assert_eq!(scheduler.ready_queue, VecDeque::from([ids[1], ids[5]]));
        assert_eq!(scheduler.active_stream_count(), 2);
        assert_eq!(scheduler.metrics().total_streams_failed, 4);
        assert_eq!(scheduler.metrics().total_frames_completed, 2);
        assert_eq!(scheduler.metrics().lane1_full_accepts, 1);
        assert_eq!(scheduler.metrics().lane2_repair_frames, 3);
        assert_eq!(scheduler.metrics().total_repair_steps, 33);
        assert_eq!(scheduler.metrics().peak_cohort_size, 6);

        // Surviving generators must produce exactly one next frame, with no retries.
        assert_eq!(scheduler.step_quantum().unwrap(), 2);
        assert_eq!(
            scheduler.streams[&ids[1]].code_frames(),
            sequential_frames(21, 2)
        );
        assert_eq!(
            scheduler.streams[&ids[5]].code_frames(),
            sequential_frames(25, 2)
        );
        finish_healthy(&mut scheduler);
        assert_eq!(scheduler.metrics().total_frames_completed, 4);
        assert_eq!(scheduler.metrics().total_streams_failed, 4);
        assert_eq!(scheduler.metrics().total_repair_steps, 49);
        for id in ids {
            assert!(scheduler.retire(id).is_some());
        }
        assert!(scheduler.streams.is_empty());
        assert!(scheduler.ready_queue.is_empty());
    }

    #[test]
    fn multiple_repair_errors_return_first_executed_depth_not_lowest_stream_id() {
        let prep = sample_prep();
        let mut scheduler = RaggedBatchScheduler::new(fault_test_config(2, 2));
        let late = scheduler
            .admit(
                FaultingSpecGenerator::new(
                    30,
                    1,
                    vec![0],
                    Some(FailurePoint::Repair {
                        frame: 0,
                        depth: 15,
                    }),
                    "late repair",
                ),
                &prep,
                UtteranceStart::Fresh,
                true,
            )
            .unwrap();
        let early = scheduler
            .admit(
                FaultingSpecGenerator::new(
                    31,
                    1,
                    vec![0],
                    Some(FailurePoint::Repair { frame: 0, depth: 0 }),
                    "early repair",
                ),
                &prep,
                UtteranceStart::Fresh,
                true,
            )
            .unwrap();

        let Err(EngineError::Generation(error)) = scheduler.step_quantum() else {
            panic!("the earliest executed repair error must be returned");
        };
        assert_eq!(error, GenerationError::new("early repair"));
        assert_eq!(scheduler.stream_error(early), Some(&error));
        assert_eq!(
            scheduler.stream_error(late),
            Some(&GenerationError::new("late repair"))
        );
        assert_eq!(scheduler.active_stream_count(), 0);
        assert!(scheduler.ready_queue.is_empty());
        assert_eq!(scheduler.metrics().total_streams_failed, 2);
        assert_eq!(scheduler.metrics().total_frames_completed, 0);
        assert_eq!(scheduler.metrics().lane1_full_accepts, 0);
        assert_eq!(scheduler.metrics().lane2_repair_frames, 2);
        assert_eq!(scheduler.metrics().total_repair_steps, 17);
        assert_eq!(scheduler.metrics().full_accept_rate(), 0.0);
        assert_eq!(scheduler.metrics().mean_repair_steps_per_frame(), 0.0);
        assert_eq!(scheduler.step_quantum().unwrap(), 0);
        assert_eq!(scheduler.metrics().total_streams_failed, 2);
        assert!(scheduler.retire(late).is_some());
        assert!(scheduler.retire(early).is_some());
    }

    #[test]
    fn invalid_partial_depth_and_incomplete_final_repair_fail_without_stranding_peers() {
        let prep = sample_prep();
        for (failure, failed_repair_steps) in [
            (FailurePoint::InvalidPartialDepth(16), 0),
            (FailurePoint::InvalidPartialDepth(usize::MAX), 0),
            (FailurePoint::IncompleteRepair, 16),
        ] {
            let mut scheduler = RaggedBatchScheduler::new(fault_test_config(3, 3));
            let full = scheduler
                .admit(
                    FaultingSpecGenerator::new(40, 2, vec![16; 2], None, ""),
                    &prep,
                    UtteranceStart::Fresh,
                    true,
                )
                .unwrap();
            let failed = scheduler
                .admit(
                    FaultingSpecGenerator::new(41, 1, vec![0], Some(failure), ""),
                    &prep,
                    UtteranceStart::Fresh,
                    true,
                )
                .unwrap();
            let repair = scheduler
                .admit(
                    // Depth 15 is valid and still requires its final code.
                    FaultingSpecGenerator::new(42, 2, vec![15; 2], None, ""),
                    &prep,
                    UtteranceStart::Fresh,
                    true,
                )
                .unwrap();

            let Err(EngineError::Generation(error)) = scheduler.step_quantum() else {
                panic!("invalid generator progress must become a terminal error");
            };
            let expected = match failure {
                FailurePoint::InvalidPartialDepth(depth) => GenerationError::new(format!(
                    "partial acceptance depth {depth} is outside repair depths 0..16"
                )),
                FailurePoint::IncompleteRepair => {
                    GenerationError::new("sequential repair did not complete its frame at depth 15")
                }
                _ => unreachable!(),
            };
            assert_eq!(error, expected);
            assert_eq!(scheduler.stream_error(failed), Some(&expected));
            assert_eq!(scheduler.stream_status(failed), Some(StreamStatus::Failed));
            assert!(scheduler.streams[&failed].code_frames().is_empty());
            assert!(matches!(
                scheduler.streams[&failed].lane,
                StreamLane::BlockVerify
            ));
            assert_eq!(scheduler.ready_queue, VecDeque::from([full, repair]));
            assert_eq!(
                scheduler.streams[&full].code_frames(),
                sequential_frames(40, 1)
            );
            assert_eq!(
                scheduler.streams[&repair].code_frames(),
                sequential_frames(42, 1)
            );
            assert_eq!(scheduler.metrics().total_frames_completed, 2);
            assert_eq!(scheduler.metrics().total_streams_failed, 1);
            assert_eq!(
                scheduler.metrics().total_repair_steps,
                1 + failed_repair_steps
            );
            assert_eq!(
                scheduler.metrics().lane2_repair_frames,
                if failed_repair_steps == 0 { 1 } else { 2 }
            );
            finish_healthy(&mut scheduler);
            assert_eq!(
                scheduler.take_frames(full).unwrap(),
                sequential_frames(40, 2)
            );
            assert_eq!(
                scheduler.take_frames(repair).unwrap(),
                sequential_frames(42, 2)
            );
            assert_eq!(scheduler.streams[&failed].generator.verify_calls, 1);
            assert_eq!(
                scheduler.streams[&failed].generator.repair_calls.len() as u64,
                failed_repair_steps
            );
            assert_eq!(scheduler.metrics().total_frames_completed, 4);
            assert_eq!(scheduler.metrics().total_streams_failed, 1);
            assert!(scheduler.retire(failed).is_some());
        }
    }
}

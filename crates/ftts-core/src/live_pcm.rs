//! Caller-driven, continuously admitted PCM synthesis under one engine lease.
//!
//! A session owns each request's generator, decoder and bounded packet buffers.
//! Admit requests as they arrive, then step ready requests through both cohort
//! hooks. No worker or transport thread is created. Callbacks and model checkpoints
//! must cooperate with cancellation; a blocked callback also blocks other requests.
//!
//! Completed requests are returned and retired on each step, so neither finished
//! audio nor a lifetime history of results accumulates. Dropping the session ends
//! every begun decoder and drops its generators before releasing engine ownership.
//! The modeled memory reservation includes declared codec scratch, but remains
//! subject to the same configured-weight/activation limits as ordinary synthesis.

use std::{
    cell::Cell,
    collections::BTreeMap,
    sync::mpsc::Receiver,
    time::{Duration, Instant},
};

use crate::{
    CancellationToken, CodeFrame, CodecDecoder, CodecPacket, EngineConfig, EngineError,
    EngineStage, FrameGenerator, GenerationError, NormalizationTraceSummary, PcmSynthesisResult,
    PreparedText, SynthesisAdmission, SynthesisResult, TtsEngine, UtteranceStart, WorkCheckpoint,
    admission::{AdmissionPlan, AdmissionRejection, StopReason},
    audio::{SAMPLE_RATE_HZ, SAMPLES_PER_FRAME},
    batching::{
        BatchAdmission, BatchSchedulerConfig, BatchSchedulerMetrics, BatchingPolicy,
        ContinuousBatchScheduler, StreamId, StreamStatus,
    },
    pcm::PacketLayout,
    work::ActiveWork,
};

/// One owned request admitted to a live PCM session.
///
/// Model weights may be borrowed and shared. Every request must own independent
/// generator/decoder state. ICL generators and decoders must use matching reference
/// codes. Fresh includes all text now; Continuation accepts later text controls.
pub struct LivePcmRequest<G: FrameGenerator, D: CodecDecoder> {
    pub prepared: PreparedText,
    pub generator: G,
    pub decoder: D,
    pub cancellation: CancellationToken,
    pub packet_frames: usize,
    pub start_mode: UtteranceStart,
}

/// Non-blocking outcome returned by a live PCM consumer under bounded backpressure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LivePcmDeliveryOutcome {
    /// Consumer accepted the packet; stream may immediately generate its next packet.
    Accepted,
    /// Consumer queue is currently full; retain this one decoded packet and pause ONLY this
    /// stream's generator while healthy peers continue unobstructed.
    Backpressured,
}

/// Per-stream stage latency, playback underrun, and RTF telemetry captured from admission
/// through first playable audio and terminal completion.
///
/// Explicit RTF convention: `rtf = total_wall_time / audio_duration` (lower is faster; `< 1.0`
/// means faster than real time).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LivePcmStreamTelemetry {
    /// Time waited between caller enqueue timestamp and session admission start.
    pub queue_time: Duration,
    /// Time spent in prompt prefill and decoder initialization during admission.
    pub prefill_time: Duration,
    /// Attributed wall time spent generating acoustic token frames in cohort steps.
    pub token_generation_time: Duration,
    /// Attributed wall time spent in streaming codec packet decode.
    pub codec_time: Duration,
    /// Wall time this stream spent paused awaiting consumer drain (backpressure).
    pub backpressure_wait_time: Duration,
    /// Wall time spent inside the caller's PCM delivery callback.
    pub delivery_time: Duration,
    /// Elapsed wall time from caller enqueue timestamp to delivery of the first playable packet.
    pub first_audio_latency: Option<Duration>,
    /// Total elapsed wall time from caller enqueue timestamp to retirement.
    pub total_wall_time: Duration,
    /// Total playable mono 24 kHz audio duration delivered to the consumer.
    pub audio_duration: Duration,
    /// Count of subsequent packets delivered after the prior audio's 24 kHz playout deadline.
    pub underrun_count: u64,
    /// Largest single playback-deadline overrun observed on this stream.
    pub max_underrun_stall: Duration,
    /// Cumulative playback-deadline overrun duration observed on this stream.
    pub total_underrun_stall: Duration,
    /// Number of quanta on which this stream observed consumer backpressure.
    pub backpressure_events: u64,
    /// Frame count carried by packet #0 (first playable packet), if any packet was delivered.
    pub first_packet_frames: Option<usize>,
}

impl LivePcmStreamTelemetry {
    /// Real-time factor (`total_wall_time / audio_duration`; `< 1.0` is faster than real time).
    #[must_use]
    pub fn rtf(&self) -> Option<f64> {
        let audio_secs = self.audio_duration.as_secs_f64();
        if audio_secs > 0.0 {
            Some(self.total_wall_time.as_secs_f64() / audio_secs)
        } else {
            None
        }
    }

    /// Real-time speed multiple (`audio_duration / total_wall_time`; `> 1.0` is faster than real time).
    #[must_use]
    pub fn realtime_x(&self) -> Option<f64> {
        let wall_secs = self.total_wall_time.as_secs_f64();
        if wall_secs > 0.0 {
            Some(self.audio_duration.as_secs_f64() / wall_secs)
        } else {
            None
        }
    }
}

/// A retired request paired with its complete per-stream stage telemetry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LivePcmTelemetryCompletion {
    pub completion: LivePcmCompletion,
    pub telemetry: LivePcmStreamTelemetry,
}

/// A retired request, including delivery evidence even when its outcome is an error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LivePcmCompletion {
    pub stream_id: StreamId,
    pub result: Result<PcmSynthesisResult, EngineError>,
    /// Packets whose callback returned success, including before later cancellation.
    pub packet_count: u64,
    /// Native-rate mono samples accepted by successful callbacks.
    pub sample_count: u64,
}

/// Caller-owned live scheduling state, holding the engine's single-inference lease.
///
/// Drive this value from one owner. Cancellation is observed when it is driven or
/// at a decoder checkpoint. Active wall time between calls counts toward the
/// rolling synthesis budget; waiting for continuation text is excluded. The text
/// no-progress interval counts only this row's model, codec and callback work;
/// unrelated peer operations do not consume it. The text
/// stall timeout closes the text stream on the next step and lets the model reach
/// EOS. Initial, final and text-stall partial packets are delivered without padding.
///
/// If caller or backend code unwinds during model work, further work is refused:
/// drop the session to release its state and lease. No output is reused after a
/// failed, cancelled or unwound request.
pub struct LivePcmSession<'engine, G: FrameGenerator, D: CodecDecoder> {
    // Field order is deliberate: decoder cleanup and generator drops precede the lease.
    rows: BTreeMap<StreamId, LiveRow<D>>,
    scheduler: ContinuousBatchScheduler<G>,
    engine: &'engine TtsEngine,
    poisoned: bool,
    _lease: SynthesisAdmission,
}

impl TtsEngine {
    /// Acquire exclusive engine ownership for a caller-driven live PCM session.
    pub fn live_pcm_session<G: FrameGenerator, D: CodecDecoder>(
        &self,
        config: BatchSchedulerConfig,
    ) -> Result<LivePcmSession<'_, G, D>, EngineError> {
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
        let lease = self.acquire_synthesis_admission(&|_| {})?;
        Ok(LivePcmSession {
            rows: BTreeMap::new(),
            scheduler: ContinuousBatchScheduler::with_admission_policy(
                config,
                self.config.admission,
            ),
            engine: self,
            poisoned: false,
            _lease: lease,
        })
    }
}

impl<G: FrameGenerator, D: CodecDecoder> LivePcmSession<'_, G, D> {
    /// Admit one request, checking aggregate memory before prefill or decoder begin.
    ///
    /// Capacity/resource refusal does not change existing requests. Rejected owned
    /// inputs are dropped before this call returns; the session keeps its lease.
    pub fn admit(&mut self, request: LivePcmRequest<G, D>) -> Result<StreamId, EngineError> {
        self.admit_scheduled(request, Instant::now(), None)
    }

    /// Admit one request with an explicit enqueue timestamp (for queue-wait instrumentation) and
    /// an optional `initial_packet_frames` override (`1..=request.packet_frames`) that flushes
    /// packet #0 early and ramps with a two-step warmup (`initial -> initial -> 2*initial -> ... ->
    /// packet_frames`) for lower Time-To-First-Audio without starving packet #1's playout runway
    /// under heavy multi-stream concurrency.
    ///
    /// Because the streaming codec is bit-identical across all packet schedules, ramping packet
    /// sizes changes zero PCM sample bits while reducing first-audio latency and avoiding post-
    /// packet-0 underruns.
    pub fn admit_scheduled(
        &mut self,
        request: LivePcmRequest<G, D>,
        enqueued_at: Instant,
        initial_packet_frames: Option<usize>,
    ) -> Result<StreamId, EngineError> {
        self.ensure_usable()?;
        self.poisoned = true;
        let result = self.admit_inner(request, enqueued_at, initial_packet_frames);
        self.poisoned = false;
        result
    }

    fn admit_inner(
        &mut self,
        request: LivePcmRequest<G, D>,
        enqueued_at: Instant,
        initial_packet_frames: Option<usize>,
    ) -> Result<StreamId, EngineError> {
        let admit_started = Instant::now();
        if self.rows.len() >= self.scheduler.config().max_admitted_streams {
            return Err(EngineError::Busy);
        }
        request.cancellation.checkpoint()?;
        let layout = PacketLayout::new(&request.decoder, request.packet_frames)?
            .with_cohort_scratch(&request.decoder, request.packet_frames)?;
        let initial_frames = match initial_packet_frames {
            None => request.packet_frames,
            Some(frames) if frames >= 1 && frames <= request.packet_frames => frames,
            Some(_) => {
                return Err(EngineError::InvalidConfiguration(
                    "initial_packet_frames must be in 1..=packet_frames",
                ));
            }
        };
        let mut policy = self.engine.config.admission;
        policy.ring_buffer_bytes = policy
            .ring_buffer_bytes
            .checked_add(layout.buffer_bytes)
            .ok_or_else(reservation_overflow)?;
        let plan = BatchAdmission::new(
            policy,
            &request.generator,
            &request.prepared,
            request.start_mode,
        )?
        .plan;
        require_aggregate(
            self.rows.values().map(|row| row.plan).chain([plan]),
            self.engine.config.admission.budget_bytes,
        )?;
        let queue_time = admit_started.saturating_duration_since(enqueued_at);
        let mut row = LiveRow {
            progress: LiveProgress {
                cancellation: request.cancellation,
                enqueued_at,
                started: admit_started,
                work: ActiveWork::default(),
                stalled_total: Duration::ZERO,
                waiting_since: None,
                stall_started: None,
                backpressure_total: Duration::ZERO,
                backpressure_since: None,
                frame_credits: Cell::new(0),
                start_mode: request.start_mode,
                normalization: request.prepared.normalization_trace.summary(),
                token_count: request.prepared.token_ids.len() as u64,
            },
            packet: OwnedPacket::new(
                request.decoder,
                request.packet_frames,
                initial_frames,
                layout,
            ),
            telemetry: LivePcmStreamTelemetry {
                queue_time,
                ..LivePcmStreamTelemetry::default()
            },
            first_audio_delivered_at: None,
            plan,
            text_finished: request.start_mode == UtteranceStart::Fresh,
            terminal: None,
            pending_error: None,
            pending_credit: 0,
            flush: false,
        };
        let prefill_started = Instant::now();
        let wall = || row.progress.check_wall(&self.engine.config);
        let work = WorkCheckpoint::tracked(&wall, &row.progress.work, &self.engine.config, 1);
        let checkpoint = || work.check();
        let scope = work.scope();
        let id = self.scheduler.admit_with_policy(
            request.generator,
            &request.prepared,
            request.start_mode,
            policy,
            &checkpoint,
        )?;
        let initialized = checkpoint()
            .and_then(|()| row.packet.begin(&checkpoint))
            .and_then(|()| checkpoint());
        drop(scope);
        row.telemetry.prefill_time = prefill_started.elapsed();
        if let Err(error) = initialized {
            row.packet.end();
            self.scheduler.cancel(id);
            drop(self.scheduler.retire(id));
            return Err(error);
        }
        self.rows.insert(id, row);
        Ok(id)
    }

    /// Extend an open text stream after both per-stream and aggregate re-admission.
    ///
    /// A resource rejection leaves accepted text, packet state, queue position and
    /// deadlines unchanged, so the caller may retry a smaller chunk. Empty chunks
    /// do not reset the text stall timeout. A model error is terminal on the next step.
    /// The completion's normalization summary retains the initial policy and Unicode
    /// version; accepted chunks add their rule names and change counts. Callers own
    /// consistency of preparation across chunks; rejected chunks add no evidence.
    pub fn append_text(
        &mut self,
        id: StreamId,
        prepared: &PreparedText,
    ) -> Result<(), EngineError> {
        self.ensure_usable()?;
        self.poisoned = true;
        let result = self.append_text_inner(id, prepared);
        self.poisoned = false;
        result
    }

    fn append_text_inner(
        &mut self,
        id: StreamId,
        prepared: &PreparedText,
    ) -> Result<(), EngineError> {
        let row = self.rows.get_mut(&id).ok_or_else(unknown_stream)?;
        if let Some(error) = &row.pending_error {
            return Err(error.clone());
        }
        if row.text_finished {
            return Err(live_error(
                "cannot append text after the text stream is finished",
            ));
        }
        row.progress.checkpoint(&self.engine.config)?;
        // Text projection/admission is CPU work, even when input arrived during a stall.
        row.progress.pause_wait();
        let rows = &self.rows;
        let budget = self.engine.config.admission.budget_bytes;
        let mut accepted = None;
        let config = &self.engine.config;
        let progress = &rows.get(&id).expect("live row remains admitted").progress;
        let wall = || progress.check_wall(config);
        let work = WorkCheckpoint::tracked(&wall, &progress.work, config, 1);
        let checkpoint = || work.check();
        let scope = work.scope();
        let result =
            self.scheduler
                .append_text_checked(id, prepared, &checkpoint, |plan, added| {
                    require_aggregate(
                        rows.iter()
                            .filter(|(other, _)| **other != id)
                            .map(|(_, row)| row.plan)
                            .chain([plan]),
                        budget,
                    )?;
                    accepted = Some((plan, added));
                    Ok(())
                });
        drop(scope);
        let row = self.rows.get_mut(&id).expect("live row remains admitted");
        if let Some((plan, added)) = accepted {
            // A failing model append may already have allocated state. Keep its
            // proposed reservation until that terminal request is retired.
            row.plan = plan;
            if result.is_ok() {
                row.progress.token_count = row.progress.token_count.saturating_add(added);
            }
        }
        if result.is_ok() {
            // Only accepted chunks contribute normalization evidence. Keep the
            // initial policy/version and accumulate the text-free rule summary;
            // a refused append must not change the eventual receipt.
            let normalization = &mut row.progress.normalization;
            normalization.change_count = normalization
                .change_count
                .saturating_add(prepared.normalization_trace.changes.len());
            for change in &prepared.normalization_trace.changes {
                if !normalization.rules.iter().any(|rule| rule == change.rule) {
                    normalization.rules.push(change.rule.to_owned());
                }
            }
            normalization.rules.sort_unstable();
        }
        if self.scheduler.stream_status(id) == Some(StreamStatus::AwaitingText) {
            row.progress.continue_wait();
        } else {
            row.progress.stop_stall();
        }
        let result = result.and_then(|()| row.progress.checkpoint(&self.engine.config));
        if let Err(error @ (EngineError::Generation(_) | EngineError::BudgetExceeded(_))) = &result
        {
            row.pending_error = Some(error.clone());
        }
        result
    }

    /// Finish an open continuation's text. Repeated or Fresh controls are refused.
    pub fn finish_text(&mut self, id: StreamId) -> Result<(), EngineError> {
        self.ensure_usable()?;
        self.poisoned = true;
        let result = self.finish_text_inner(id);
        self.poisoned = false;
        result
    }

    fn finish_text_inner(&mut self, id: StreamId) -> Result<(), EngineError> {
        let row = self.rows.get_mut(&id).ok_or_else(unknown_stream)?;
        if let Some(error) = &row.pending_error {
            return Err(error.clone());
        }
        row.progress.checkpoint(&self.engine.config)?;
        if row.text_finished {
            return Err(live_error("the text stream is already finished"));
        }
        row.progress.pause_wait();
        let wall = || row.progress.check_wall(&self.engine.config);
        let work = WorkCheckpoint::tracked(&wall, &row.progress.work, &self.engine.config, 1);
        let scope = work.scope();
        let result = self.scheduler.finish_text(id);
        drop(scope);
        if result.is_ok() {
            row.text_finished = true;
            row.progress.stop_stall();
        } else {
            row.progress.continue_wait();
        }
        let result = result.and_then(|()| row.progress.checkpoint(&self.engine.config));
        if let Err(error) = &result {
            row.pending_error = Some(error.clone());
        }
        result
    }

    /// Cancel and retire one request immediately on the owner thread.
    ///
    /// This does not cancel its caller-supplied token, which may also be shared
    /// with other requests. Buffered, undelivered PCM is discarded.
    pub fn cancel(&mut self, id: StreamId) -> Option<LivePcmCompletion> {
        self.cancel_with_telemetry(id).map(|item| item.completion)
    }

    /// Cancel and retire one request immediately, returning both its completion receipt and
    /// partial stage telemetry captured up to cancellation.
    pub fn cancel_with_telemetry(&mut self, id: StreamId) -> Option<LivePcmTelemetryCompletion> {
        if !self.rows.contains_key(&id) {
            return None;
        }
        let was_poisoned = self.poisoned;
        self.poisoned = true;
        let result = self.retire_with_telemetry(id, Err(EngineError::Cancelled));
        self.poisoned = was_poisoned;
        Some(result)
    }

    /// Advance one ready generation cohort and its full/final/text-stall codec packets.
    ///
    /// Each callback receives a stable stream ID and native 24 kHz mono samples.
    /// Row failures and cancellation do not stop healthy peers. Check every
    /// completion, including the explicit FrameCapReached success outcome.
    pub fn step(
        &mut self,
        mut consume_pcm: impl FnMut(StreamId, &[f32], usize) -> Result<(), GenerationError>,
    ) -> Result<Vec<LivePcmCompletion>, EngineError> {
        let completed = self.step_with_backpressure(|id, pcm, frames| {
            consume_pcm(id, pcm, frames).map(|()| LivePcmDeliveryOutcome::Accepted)
        })?;
        Ok(completed.into_iter().map(|item| item.completion).collect())
    }

    /// Advance one ready generation cohort with non-blocking per-stream backpressure isolation
    /// and full per-stream stage telemetry.
    ///
    /// Returning [`LivePcmDeliveryOutcome::Backpressured`] retains that stream's single decoded
    /// packet without blocking or stalling healthy peer streams. The paused stream's generator is
    /// skipped until a subsequent step returns [`LivePcmDeliveryOutcome::Accepted`] or the stream
    /// is cancelled.
    pub fn step_with_backpressure(
        &mut self,
        mut consume_pcm: impl FnMut(
            StreamId,
            &[f32],
            usize,
        ) -> Result<LivePcmDeliveryOutcome, GenerationError>,
    ) -> Result<Vec<LivePcmTelemetryCompletion>, EngineError> {
        self.ensure_usable()?;
        self.poisoned = true;
        let completed = self.step_inner(&mut consume_pcm);
        self.poisoned = false;
        Ok(completed)
    }

    /// Apply bounded arrivals/controls and advance one PCM scheduling quantum.
    ///
    /// The apply callback runs on this same owner and may admit requests or apply
    /// text/cancel controls, routing their results to its callers. Use a bounded
    /// sync_channel. Initial cohorts wait only for the remaining queue delay;
    /// active speech and resumed text never pay that delay again. At most 64
    /// controls run per quantum. This method does not park an empty session
    /// indefinitely; the caller owns its event loop and shutdown.
    pub fn step_live<M>(
        &mut self,
        inbox: &Receiver<M>,
        apply: impl FnMut(&mut Self, M),
        consume_pcm: impl FnMut(StreamId, &[f32], usize) -> Result<(), GenerationError>,
    ) -> Result<Vec<LivePcmCompletion>, EngineError> {
        self.ensure_usable()?;
        let config = *self.scheduler.config();
        config.receive_live_controls(
            self,
            inbox,
            |session| session.scheduler.live_readiness(),
            apply,
        );
        self.step(consume_pcm)
    }

    /// Number of admitted requests; finished bookkeeping is not retained.
    #[must_use]
    pub fn stream_count(&self) -> usize {
        self.rows.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    #[must_use]
    pub fn stream_status(&self, id: StreamId) -> Option<StreamStatus> {
        self.scheduler.stream_status(id)
    }

    /// Snapshot current stage telemetry for an active or backpressured stream.
    #[must_use]
    pub fn stream_telemetry(&self, id: StreamId) -> Option<LivePcmStreamTelemetry> {
        self.rows.get(&id).map(LiveRow::telemetry_snapshot)
    }

    /// Count of streams currently paused awaiting consumer drain.
    #[must_use]
    pub fn backpressured_stream_count(&self) -> usize {
        self.rows
            .values()
            .filter(|row| row.packet.pending_pcm)
            .count()
    }

    /// Check whether an admitted continuation can accept another text control.
    ///
    /// Callers may use this before expensive text preparation. It observes the
    /// authoritative text state, including automatic stall-timeout finish and
    /// pending model failures. It does not reserve or mutate state: append and
    /// finish repeat their checks before applying the proposed control.
    pub fn check_text_input(&self, id: StreamId) -> Result<(), EngineError> {
        self.ensure_usable()?;
        let row = self.rows.get(&id).ok_or_else(unknown_stream)?;
        if let Some(error) = &row.pending_error {
            return Err(error.clone());
        }
        row.progress.checkpoint(&self.engine.config)?;
        if row.text_finished {
            return Err(live_error("the text stream is already finished"));
        }
        Ok(())
    }

    #[must_use]
    pub fn stream_admission(&self, id: StreamId) -> Option<AdmissionPlan> {
        self.rows.get(&id).map(|row| row.plan)
    }

    /// Initial prepared tokens plus continuation tokens accepted by the generator.
    ///
    /// Unlike a proposed memory reservation, this count advances only after a
    /// successful model append. It remains observable if the following checkpoint
    /// reports cancellation or expiry, so transports can acknowledge accepted text
    /// before reporting that terminal outcome. Retired streams return `None`.
    #[must_use]
    pub fn stream_prepared_token_count(&self, id: StreamId) -> Option<u64> {
        self.rows.get(&id).map(|row| row.progress.token_count)
    }

    /// Current shared-weight-plus-private-state reservation, not measured process RSS.
    #[must_use]
    pub fn reserved_memory_bytes(&self) -> u64 {
        aggregate_bytes(self.rows.values().map(|row| row.plan))
            .expect("admitted reservations cannot overflow")
    }

    #[must_use]
    pub fn metrics(&self) -> &BatchSchedulerMetrics {
        self.scheduler.metrics()
    }

    fn ensure_usable(&self) -> Result<(), EngineError> {
        if self.poisoned {
            Err(live_error(
                "live PCM session unwound during work; drop it before retrying",
            ))
        } else {
            Ok(())
        }
    }

    fn step_inner(
        &mut self,
        consume_pcm: &mut impl FnMut(
            StreamId,
            &[f32],
            usize,
        ) -> Result<LivePcmDeliveryOutcome, GenerationError>,
    ) -> Vec<LivePcmTelemetryCompletion> {
        let mut completed = Vec::new();
        let ids: Vec<_> = self.rows.keys().copied().collect();
        for id in ids {
            let row = self.rows.get_mut(&id).expect("listed live row");
            let error = row
                .pending_error
                .take()
                .or_else(|| row.progress.checkpoint(&self.engine.config).err());
            if let Some(error) = error {
                completed.push(self.retire_with_telemetry(id, Err(error)));
                continue;
            }
            if row.packet.pending_pcm {
                let deliver_start = Instant::now();
                let outcome = consume_pcm(id, &row.packet.pcm, row.packet.buffered_frames)
                    .map_err(EngineError::Generation);
                row.telemetry.delivery_time = row
                    .telemetry
                    .delivery_time
                    .saturating_add(deliver_start.elapsed());
                match outcome {
                    Ok(LivePcmDeliveryOutcome::Accepted) => {
                        row.stop_backpressure();
                        row.record_packet_accepted(row.packet.buffered_frames);
                        row.packet.packet_count += 1;
                        row.packet.sample_count += row.packet.pcm.len() as u64;
                        row.packet.codes.clear();
                        row.packet.pcm.clear();
                        row.packet.buffered_frames = 0;
                        row.packet.pending_pcm = false;
                        row.progress
                            .frame_credits
                            .set(row.progress.frame_credits.get() + row.pending_credit);
                        row.pending_credit = 0;
                        let post_check = row.progress.checkpoint(&self.engine.config);
                        if let Err(error) = post_check {
                            completed.push(self.retire_with_telemetry(id, Err(error)));
                        } else if let Some(reason) = row.terminal {
                            completed.push(self.retire_with_telemetry(id, Ok(reason)));
                        } else {
                            let _ = self.scheduler.resume_backpressured(id);
                        }
                    }
                    Ok(LivePcmDeliveryOutcome::Backpressured) => {
                        row.telemetry.backpressure_events =
                            row.telemetry.backpressure_events.saturating_add(1);
                        if let Err(error) = row.progress.checkpoint(&self.engine.config) {
                            completed.push(self.retire_with_telemetry(id, Err(error)));
                        }
                    }
                    Err(error) => {
                        let final_err = row
                            .progress
                            .checkpoint(&self.engine.config)
                            .err()
                            .unwrap_or(error);
                        completed.push(self.retire_with_telemetry(id, Err(final_err)));
                    }
                }
                continue;
            }
            if row
                .progress
                .stall_started
                .is_some_and(|start| start.elapsed() >= self.engine.config.text_stall_timeout)
                && let Err(error) = self.finish_text_inner(id)
            {
                completed.push(self.retire_with_telemetry(id, Err(error)));
            }
        }
        if self.rows.is_empty() {
            return completed;
        }
        // The scheduler records model and checkpoint failures per row before
        // returning. A failed or cancelled request cannot terminate healthy peers.
        let config = &self.engine.config;
        let wall_checks: Vec<_> = self
            .rows
            .values()
            .map(|row| move || row.progress.check_wall(config))
            .collect();
        let controls: Vec<_> = self
            .rows
            .iter()
            .zip(&wall_checks)
            .map(|((&id, row), wall)| {
                (
                    id,
                    WorkCheckpoint::tracked(wall, &row.progress.work, config, 1),
                )
            })
            .collect();
        let gen_start = Instant::now();
        let _ = self.scheduler.step_quantum_with_checkpoints(&|id| {
            controls
                .iter()
                .find(|(row, _)| *row == id)
                .expect("scheduled row has a progress clock")
                .1
        });
        let gen_elapsed = gen_start.elapsed();
        drop(controls);
        drop(wall_checks);
        let cohort_ids: Vec<StreamId> = self.scheduler.last_cohort_ids().to_vec();
        if !cohort_ids.is_empty() {
            let share_nanos = gen_elapsed.as_nanos() / (cohort_ids.len() as u128);
            let share = Duration::from_nanos(u64::try_from(share_nanos).unwrap_or(u64::MAX));
            for id in cohort_ids {
                if let Some(row) = self.rows.get_mut(&id) {
                    row.telemetry.token_generation_time =
                        row.telemetry.token_generation_time.saturating_add(share);
                }
            }
        }
        for (&id, row) in &mut self.rows {
            if row.packet.pending_pcm {
                continue;
            }
            row.pending_credit = 0;
            row.flush = false;
            row.pending_error = (|| {
                if let Some(error) = self.scheduler.stream_engine_error(id) {
                    return Err(error.clone());
                }
                row.progress.checkpoint(&self.engine.config)?;
                let frames = self.scheduler.take_frames(id).ok_or_else(unknown_stream)?;
                for frame in frames {
                    let wall = || row.progress.check_wall(&self.engine.config);
                    let work =
                        WorkCheckpoint::tracked(&wall, &row.progress.work, &self.engine.config, 1);
                    let _scope = work.scope();
                    row.packet.buffer(frame)?;
                    work.check()?;
                    if row.packet.buffered_frames == row.packet.target_packet_frames() {
                        row.pending_credit += 1;
                    } else {
                        work.record_progress()?;
                        row.progress
                            .frame_credits
                            .set(row.progress.frame_credits.get() + 1);
                    }
                }
                match self.scheduler.stream_status(id) {
                    Some(StreamStatus::Finished) => row.terminal = Some(StopReason::EndOfSpeech),
                    Some(StreamStatus::FrameCapReached) => {
                        row.terminal = Some(StopReason::FrameCapReached);
                    }
                    Some(StreamStatus::AwaitingText) if row.text_finished => {
                        return Err(live_error(
                            "generator is waiting for text after finish_text",
                        ));
                    }
                    Some(StreamStatus::AwaitingText) => row.flush = true,
                    Some(
                        StreamStatus::Active | StreamStatus::Queued | StreamStatus::Backpressured,
                    ) => {}
                    Some(StreamStatus::Cancelled) => return Err(EngineError::Cancelled),
                    Some(StreamStatus::Failed) | None => {
                        return Err(live_error("live stream has no recorded terminal outcome"));
                    }
                }
                row.flush |= row.terminal.is_some();
                row.progress.checkpoint(&self.engine.config)
            })()
            .err();
        }

        // Split each row's progress and decoder borrows for typed cohort dispatch.
        let mut bindings: Vec<_> = self
            .rows
            .iter_mut()
            .filter(|(_, row)| row.pending_error.is_none() && !row.packet.pending_pcm)
            .map(|(&id, row)| {
                (
                    id,
                    &row.progress,
                    &mut row.packet,
                    row.flush,
                    row.pending_credit,
                )
            })
            .collect();
        let checkpoints: Vec<_> = bindings
            .iter()
            .map(|(_, progress, _, _, _)| {
                let progress = *progress;
                let config = &self.engine.config;
                move || progress.check_wall(config)
            })
            .collect();
        let mut indices = Vec::new();
        let mut packets = Vec::new();
        for (index, ((_, progress, packet, flush, _), checkpoint)) in
            bindings.iter_mut().zip(&checkpoints).enumerate()
        {
            let packet = &mut **packet;
            if packet.buffered_frames == 0
                || (!*flush && packet.buffered_frames != packet.target_packet_frames())
            {
                continue;
            }
            packet.pcm.clear();
            indices.push(index);
            packets.push(CodecPacket {
                decoder: &mut packet.decoder,
                codes: &packet.codes,
                frames: packet.buffered_frames,
                output: &mut packet.pcm,
                checkpoint: WorkCheckpoint::tracked(
                    checkpoint,
                    &progress.work,
                    &self.engine.config,
                    packet.buffered_frames,
                ),
            });
        }
        let mut decoded = vec![
            Err(live_error(
                "codec batch hook did not report a packet outcome"
            ));
            packets.len()
        ];
        let codec_elapsed = if !packets.is_empty() {
            let start = Instant::now();
            D::decode_packets(&mut packets, &mut decoded);
            start.elapsed()
        } else {
            Duration::ZERO
        };
        let decoded_count = packets.len();
        drop(packets);
        let mut outcomes: Vec<Option<Result<(), EngineError>>> =
            (0..bindings.len()).map(|_| None).collect();
        for (index, outcome) in indices.into_iter().zip(decoded) {
            outcomes[index] = Some(outcome);
        }
        let deliveries: Vec<_> = bindings
            .iter_mut()
            .zip(&checkpoints)
            .zip(outcomes)
            .map(
                |(((id, progress, packet, _, credits), checkpoint), decoded)| {
                    let had_decoded = decoded.is_some();
                    let mut delivery_elapsed = Duration::ZERO;
                    let mut accepted_frames: Option<usize> = None;
                    let mut backpressured = false;
                    let result = (|| {
                        let work = WorkCheckpoint::tracked(
                            checkpoint,
                            &progress.work,
                            &self.engine.config,
                            packet.buffered_frames,
                        );
                        work.check()?;
                        if let Some(decoded) = decoded {
                            decoded?;
                            let _scope = work.scope();
                            packet.validate_pcm()?;
                            work.check()?;
                            let deliver_start = Instant::now();
                            let delivered = consume_pcm(*id, &packet.pcm, packet.buffered_frames)
                                .map_err(EngineError::Generation);
                            delivery_elapsed = deliver_start.elapsed();
                            match delivered {
                                Ok(LivePcmDeliveryOutcome::Accepted) => {
                                    accepted_frames = Some(packet.buffered_frames);
                                    // Accepted audio remains caller-owned even when
                                    // cancellation or expiry prevents more work.
                                    packet.packet_count += 1;
                                    packet.sample_count += packet.pcm.len() as u64;
                                    packet.codes.clear();
                                    packet.buffered_frames = 0;
                                    work.check()?;
                                    work.record_progress()?;
                                    progress
                                        .frame_credits
                                        .set(progress.frame_credits.get() + *credits);
                                }
                                Ok(LivePcmDeliveryOutcome::Backpressured) => {
                                    packet.pending_pcm = true;
                                    backpressured = true;
                                    work.check()?;
                                }
                                Err(error) => {
                                    // Check failed callbacks too: cancellation or expiry
                                    // wins over a racing sink error, before any time credit.
                                    work.check()?;
                                    return Err(error);
                                }
                            }
                        }
                        Ok(())
                    })();
                    (
                        *id,
                        had_decoded,
                        delivery_elapsed,
                        accepted_frames,
                        backpressured,
                        result,
                    )
                },
            )
            .collect();
        drop(checkpoints);
        drop(bindings);
        let codec_share = if decoded_count > 0 {
            let share_nanos = codec_elapsed.as_nanos() / (decoded_count as u128);
            Duration::from_nanos(u64::try_from(share_nanos).unwrap_or(u64::MAX))
        } else {
            Duration::ZERO
        };
        for (id, had_decoded, delivery_elapsed, accepted_frames, backpressured, result) in
            deliveries
        {
            if let Some(row) = self.rows.get_mut(&id) {
                if had_decoded {
                    row.telemetry.codec_time = row.telemetry.codec_time.saturating_add(codec_share);
                }
                row.telemetry.delivery_time =
                    row.telemetry.delivery_time.saturating_add(delivery_elapsed);
                if let Some(frames) = accepted_frames {
                    // `sample_count` was already incremented for this packet; subtract it to get
                    // the playable audio emitted prior to this packet's delivery.
                    let prev_samples = row
                        .packet
                        .sample_count
                        .saturating_sub((frames * SAMPLES_PER_FRAME) as u64);
                    row.record_packet_accepted_with_prior(frames, prev_samples);
                    row.pending_credit = 0;
                }
                if backpressured {
                    row.start_backpressure();
                    row.telemetry.backpressure_events =
                        row.telemetry.backpressure_events.saturating_add(1);
                    let _ = self.scheduler.pause_backpressured(id);
                }
                if let Err(error) = result {
                    row.pending_error = Some(error);
                }
            }
        }
        let ids: Vec<_> = self.rows.keys().copied().collect();
        for id in ids {
            let row = self.rows.get_mut(&id).expect("listed live row");
            // Later callbacks may cancel or exhaust an earlier row, including
            // an empty EOS or a buffered partial that had no callback of its own.
            let error = row
                .pending_error
                .take()
                .or_else(|| row.progress.checkpoint(&self.engine.config).err());
            if let Some(error) = error {
                completed.push(self.retire_with_telemetry(id, Err(error)));
            } else if !row.packet.pending_pcm
                && let Some(reason) = row.terminal
            {
                completed.push(self.retire_with_telemetry(id, Ok(reason)));
            } else if !row.packet.pending_pcm
                && self.scheduler.stream_status(id) == Some(StreamStatus::AwaitingText)
            {
                // Codec work and callbacks preceded the excluded wait.
                row.progress.start_stall();
            }
        }
        completed
    }

    fn retire_with_telemetry(
        &mut self,
        id: StreamId,
        outcome: Result<StopReason, EngineError>,
    ) -> LivePcmTelemetryCompletion {
        // Keep the reservation visible until request-local model state is gone.
        let retiring_row = self.rows.get_mut(&id).expect("retiring live row");
        retiring_row.stop_backpressure();
        retiring_row.packet.end();
        self.scheduler.cancel(id);
        drop(self.scheduler.retire(id));
        let row = self.rows.remove(&id).expect("retiring live row");
        let packet_count = row.packet.packet_count;
        let sample_count = row.packet.sample_count;
        let telemetry = row.telemetry_snapshot();
        let result = outcome.map(|stop_reason| PcmSynthesisResult {
            synthesis: SynthesisResult {
                stop_reason,
                frame_limit: row.plan.predicted_max_frames,
                utterance_start: row.progress.start_mode,
                normalization: row.progress.normalization.clone(),
                generated_frames: row.progress.frame_credits.get(),
                code_frames: Vec::new(),
                prepared_token_count: usize::try_from(row.progress.token_count)
                    .unwrap_or(usize::MAX),
            },
            packet_count,
            sample_count,
        });
        drop(row);
        LivePcmTelemetryCompletion {
            completion: LivePcmCompletion {
                stream_id: id,
                result,
                packet_count,
                sample_count,
            },
            telemetry,
        }
    }
}

fn aggregate_bytes(plans: impl IntoIterator<Item = AdmissionPlan>) -> Result<u64, EngineError> {
    let mut shared = 0_u64;
    let mut private = 0_u64;
    for plan in plans {
        shared = shared.max(plan.weights_resident_bytes);
        let bytes = plan
            .predicted_peak_bytes
            .checked_sub(plan.weights_resident_bytes)
            .ok_or_else(reservation_overflow)?;
        private = private
            .checked_add(bytes)
            .ok_or_else(reservation_overflow)?;
    }
    shared.checked_add(private).ok_or_else(reservation_overflow)
}

fn require_aggregate(
    plans: impl IntoIterator<Item = AdmissionPlan>,
    budget_bytes: u64,
) -> Result<(), EngineError> {
    let predicted_peak_bytes = aggregate_bytes(plans)?;
    if predicted_peak_bytes > budget_bytes {
        Err(EngineError::BatchResourceAdmission {
            predicted_peak_bytes,
            budget_bytes,
        })
    } else {
        Ok(())
    }
}

fn reservation_overflow() -> EngineError {
    EngineError::ResourceAdmission(AdmissionRejection::Overflow {
        term: "aggregate live PCM reservation",
    })
}

fn live_error(message: impl Into<String>) -> EngineError {
    EngineError::Generation(GenerationError::new(message))
}

fn unknown_stream() -> EngineError {
    live_error("unknown live PCM stream id")
}

struct LiveProgress {
    cancellation: CancellationToken,
    enqueued_at: Instant,
    started: Instant,
    work: ActiveWork,
    stalled_total: Duration,
    waiting_since: Option<Instant>,
    stall_started: Option<Instant>,
    backpressure_total: Duration,
    backpressure_since: Option<Instant>,
    frame_credits: Cell<u64>,
    start_mode: UtteranceStart,
    normalization: NormalizationTraceSummary,
    token_count: u64,
}

impl LiveProgress {
    fn checkpoint(&self, config: &EngineConfig) -> Result<(), EngineError> {
        self.check_wall(config)?;
        self.work.check(1, config)
    }

    fn check_wall(&self, config: &EngineConfig) -> Result<(), EngineError> {
        self.cancellation.checkpoint()?;
        let earned = config
            .synthesis_frame_budget
            .checked_mul(u32::try_from(self.frame_credits.get()).unwrap_or(u32::MAX))
            .and_then(|duration| duration.checked_add(config.synthesis_stage_budget))
            .unwrap_or(Duration::MAX);
        let excluded = self
            .stalled_total
            .saturating_add(
                self.waiting_since
                    .map_or(Duration::ZERO, |start| start.elapsed()),
            )
            .saturating_add(self.backpressure_total)
            .saturating_add(
                self.backpressure_since
                    .map_or(Duration::ZERO, |start| start.elapsed()),
            );
        if self.started.elapsed().saturating_sub(excluded) > earned {
            return Err(EngineError::BudgetExceeded(EngineStage::Synthesis));
        }
        Ok(())
    }

    fn pause_wait(&mut self) {
        if let Some(start) = self.waiting_since.take() {
            self.stalled_total = self.stalled_total.saturating_add(start.elapsed());
        }
    }

    fn continue_wait(&mut self) {
        if self.stall_started.is_some() {
            self.waiting_since = Some(Instant::now());
        }
    }

    fn stop_stall(&mut self) {
        self.pause_wait();
        self.stall_started = None;
    }

    fn start_stall(&mut self) {
        let now = Instant::now();
        self.stall_started.get_or_insert(now);
        self.waiting_since.get_or_insert(now);
    }
}

struct LiveRow<D: CodecDecoder> {
    progress: LiveProgress,
    packet: OwnedPacket<D>,
    telemetry: LivePcmStreamTelemetry,
    first_audio_delivered_at: Option<Instant>,
    plan: AdmissionPlan,
    text_finished: bool,
    terminal: Option<StopReason>,
    pending_error: Option<EngineError>,
    pending_credit: u64,
    flush: bool,
}

impl<D: CodecDecoder> LiveRow<D> {
    fn start_backpressure(&mut self) {
        self.progress
            .backpressure_since
            .get_or_insert_with(Instant::now);
    }

    fn stop_backpressure(&mut self) {
        if let Some(start) = self.progress.backpressure_since.take() {
            let elapsed = start.elapsed();
            self.progress.backpressure_total =
                self.progress.backpressure_total.saturating_add(elapsed);
            self.telemetry.backpressure_wait_time = self
                .telemetry
                .backpressure_wait_time
                .saturating_add(elapsed);
        }
    }

    fn record_packet_accepted(&mut self, frames: usize) {
        let prior_samples = self.packet.sample_count;
        self.record_packet_accepted_with_prior(frames, prior_samples);
    }

    fn record_packet_accepted_with_prior(&mut self, frames: usize, prior_samples: u64) {
        let now = Instant::now();
        if self.first_audio_delivered_at.is_none() {
            self.first_audio_delivered_at = Some(now);
            self.telemetry.first_audio_latency =
                Some(now.saturating_duration_since(self.progress.enqueued_at));
            self.telemetry.first_packet_frames = Some(frames);
            return;
        }
        let first_at = self.first_audio_delivered_at.expect("checked present");
        let elapsed_since_first = now
            .saturating_duration_since(first_at)
            .saturating_sub(self.telemetry.backpressure_wait_time);
        let prior_playout =
            Duration::from_secs_f64(prior_samples as f64 / f64::from(SAMPLE_RATE_HZ));
        if elapsed_since_first > prior_playout {
            let stall = elapsed_since_first.saturating_sub(prior_playout);
            self.telemetry.underrun_count = self.telemetry.underrun_count.saturating_add(1);
            self.telemetry.total_underrun_stall =
                self.telemetry.total_underrun_stall.saturating_add(stall);
            self.telemetry.max_underrun_stall = self.telemetry.max_underrun_stall.max(stall);
        }
    }

    fn telemetry_snapshot(&self) -> LivePcmStreamTelemetry {
        let mut snap = self.telemetry;
        if let Some(start) = self.progress.backpressure_since {
            snap.backpressure_wait_time =
                snap.backpressure_wait_time.saturating_add(start.elapsed());
        }
        snap.total_wall_time = Instant::now().saturating_duration_since(self.progress.enqueued_at);
        snap.audio_duration =
            Duration::from_secs_f64(self.packet.sample_count as f64 / f64::from(SAMPLE_RATE_HZ));
        snap
    }
}

struct OwnedPacket<D: CodecDecoder> {
    decoder: D,
    layout: PacketLayout,
    packet_frames: usize,
    initial_packet_frames: usize,
    codes: Vec<u32>,
    pcm: Vec<f32>,
    buffered_frames: usize,
    pending_pcm: bool,
    packet_count: u64,
    sample_count: u64,
    begun: bool,
}

impl<D: CodecDecoder> OwnedPacket<D> {
    fn new(
        decoder: D,
        packet_frames: usize,
        initial_packet_frames: usize,
        layout: PacketLayout,
    ) -> Self {
        Self {
            decoder,
            layout,
            packet_frames,
            initial_packet_frames,
            codes: Vec::new(),
            pcm: Vec::new(),
            buffered_frames: 0,
            pending_pcm: false,
            packet_count: 0,
            sample_count: 0,
            begun: false,
        }
    }

    fn target_packet_frames(&self) -> usize {
        if self.initial_packet_frames >= self.packet_frames {
            return self.packet_frames;
        }
        // Two-step warmup geometric packet ramp (e.g. 1 -> 1 -> 2 -> 4) delivers packet #0 with
        // minimal first-audio latency, keeps packet #1 at the same 1-frame size so its synthesis
        // finishes well inside packet #0's 80 ms playout runway even under heavy multi-stream CPU
        // contention, and then doubles cleanly up to steady-state `packet_frames`.
        let shift = u32::try_from(self.packet_count.saturating_sub(1).min(16)).unwrap_or(16);
        self.initial_packet_frames
            .saturating_mul(1_usize.checked_shl(shift).unwrap_or(usize::MAX))
            .min(self.packet_frames)
    }

    fn begin(
        &mut self,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.codes
            .try_reserve_exact(self.layout.code_capacity)
            .map_err(|error| live_error(format!("cannot allocate codec packet: {error}")))?;
        self.pcm
            .try_reserve_exact(self.layout.sample_capacity)
            .map_err(|error| live_error(format!("cannot allocate PCM packet: {error}")))?;
        self.begun = true;
        self.decoder.begin_utterance(checkpoint)
    }

    fn buffer(&mut self, frame: CodeFrame) -> Result<(), EngineError> {
        if frame.codes.len() != self.layout.code_groups {
            return Err(live_error(format!(
                "generated frame contains {} codes; codec requires {}",
                frame.codes.len(),
                self.layout.code_groups,
            )));
        }
        if self.buffered_frames == self.packet_frames {
            return Err(live_error(
                "a ready codec packet must be decoded before buffering another frame",
            ));
        }
        self.codes.extend_from_slice(&frame.codes);
        self.buffered_frames += 1;
        Ok(())
    }

    fn validate_pcm(&self) -> Result<(), EngineError> {
        let expected = self.buffered_frames * SAMPLES_PER_FRAME;
        if self.pcm.len() != expected {
            return Err(live_error(format!(
                "codec returned {} samples for {} frames; expected {expected}",
                self.pcm.len(),
                self.buffered_frames,
            )));
        }
        if let Some(index) = self.pcm.iter().position(|sample| !sample.is_finite()) {
            return Err(live_error(format!(
                "codec returned a non-finite sample at packet index {index}"
            )));
        }
        Ok(())
    }

    fn end(&mut self) {
        if std::mem::take(&mut self.begun) {
            self.decoder.end_utterance();
        }
    }
}

impl<D: CodecDecoder> Drop for OwnedPacket<D> {
    fn drop(&mut self) {
        self.end();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FrameStep, NormalizationMode, NormalizationTrace};
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    };

    #[derive(Default)]
    struct Trace {
        begins: AtomicUsize,
        appends: AtomicUsize,
        finishes: AtomicUsize,
        decoder_begins: AtomicUsize,
        decoder_ends: AtomicUsize,
        generation_cohorts: Mutex<Vec<usize>>,
        codec_cohorts: Mutex<Vec<usize>>,
        cleanup: Mutex<Vec<&'static str>>,
    }

    struct Generator {
        trace: Arc<Trace>,
        base: u32,
        next: usize,
        total: usize,
        finished: bool,
        fail_at: Option<usize>,
        fail_append: bool,
        cancel_during_append: Option<CancellationToken>,
        finish_tail: usize,
        audit_engine: Option<Arc<TtsEngine>>,
        delay_at: Option<(usize, Duration)>,
        append_prepare_delay: Duration,
    }

    impl FrameGenerator for Generator {
        fn appended_text_tokens(&self, prepared: &PreparedText) -> Result<u64, GenerationError> {
            std::thread::sleep(self.append_prepare_delay);
            Ok(prepared.token_ids.len() as u64)
        }

        fn begin_utterance(
            &mut self,
            prepared: &PreparedText,
            mode: UtteranceStart,
        ) -> Result<(), GenerationError> {
            self.trace.begins.fetch_add(1, Ordering::Relaxed);
            self.total = prepared.token_ids.len();
            self.finished = mode == UtteranceStart::Fresh;
            Ok(())
        }

        fn append_text(&mut self, prepared: &PreparedText) -> Result<(), GenerationError> {
            self.trace.appends.fetch_add(1, Ordering::Relaxed);
            self.total += prepared.token_ids.len();
            if self.fail_append {
                Err(GenerationError::new("append failed after mutation"))
            } else {
                Ok(())
            }
        }

        fn append_text_with_checkpoint(
            &mut self,
            prepared: &PreparedText,
            checkpoint: &dyn Fn() -> Result<(), EngineError>,
        ) -> Result<(), EngineError> {
            if let Some(token) = &self.cancel_during_append {
                token.cancel();
            }
            checkpoint()?;
            self.append_text(prepared).map_err(EngineError::Generation)
        }

        fn finish_text(&mut self) -> Result<(), GenerationError> {
            self.trace.finishes.fetch_add(1, Ordering::Relaxed);
            self.total += self.finish_tail;
            self.finished = true;
            Ok(())
        }

        fn next_frame(&mut self) -> Result<FrameStep, GenerationError> {
            if let Some((frame, delay)) = self.delay_at
                && self.next == frame
            {
                std::thread::sleep(delay);
            }
            if self.fail_at == Some(self.next) {
                return Err(GenerationError::new("generator failed"));
            }
            if self.next < self.total {
                let code = self.base + self.next as u32;
                self.next += 1;
                Ok(FrameStep::Frame(CodeFrame { codes: vec![code] }))
            } else if self.finished {
                Ok(FrameStep::Finished)
            } else {
                Ok(FrameStep::AwaitingText)
            }
        }

        fn next_frames(
            generators: &mut [&mut Self],
            outputs: &mut [Result<FrameStep, GenerationError>],
        ) {
            if let Some(first) = generators.first() {
                first
                    .trace
                    .generation_cohorts
                    .lock()
                    .unwrap()
                    .push(generators.len());
            }
            for (generator, output) in generators.iter_mut().zip(outputs) {
                *output = generator.next_frame();
            }
        }

        fn next_frames_with_checkpoints(
            generators: &mut [&mut Self],
            checkpoints: &[WorkCheckpoint<'_>],
            outputs: &mut [Result<FrameStep, EngineError>],
        ) {
            if let Some(first) = generators.first() {
                first
                    .trace
                    .generation_cohorts
                    .lock()
                    .unwrap()
                    .push(generators.len());
            }
            for ((generator, checkpoint), output) in
                generators.iter_mut().zip(checkpoints).zip(outputs)
            {
                let _scope = checkpoint.scope();
                *output = generator.next_frame_with_checkpoint(&|| checkpoint.check());
            }
        }
    }

    impl Drop for Generator {
        fn drop(&mut self) {
            if let Some(engine) = &self.audit_engine {
                assert!(matches!(
                    engine.acquire_synthesis_admission(&|_| {}),
                    Err(EngineError::Busy)
                ));
            }
            self.trace.cleanup.lock().unwrap().push("generator");
        }
    }

    struct Decoder {
        trace: Arc<Trace>,
        scratch: u64,
        cohort_scratch: u64,
        fail_begin: bool,
        omit_output: bool,
        non_finite: bool,
        audit_engine: Option<Arc<TtsEngine>>,
        delay: Duration,
    }

    impl CodecDecoder for Decoder {
        fn codes_per_frame(&self) -> usize {
            1
        }
        fn packet_scratch_bytes(&self, _: usize) -> u64 {
            self.scratch
        }
        fn batch_packet_scratch_bytes(&self, _: usize) -> u64 {
            self.cohort_scratch
        }

        fn begin_utterance(
            &mut self,
            checkpoint: &dyn Fn() -> Result<(), EngineError>,
        ) -> Result<(), EngineError> {
            self.trace.decoder_begins.fetch_add(1, Ordering::Relaxed);
            checkpoint()?;
            if self.fail_begin {
                Err(live_error("decoder begin failed"))
            } else {
                Ok(())
            }
        }

        fn decode_packet(
            &mut self,
            codes: &[u32],
            frames: usize,
            output: &mut Vec<f32>,
            checkpoint: &dyn Fn() -> Result<(), EngineError>,
        ) -> Result<(), EngineError> {
            checkpoint()?;
            assert_eq!(codes.len(), frames);
            std::thread::sleep(self.delay);
            output.clear();
            for &code in codes {
                output.extend(std::iter::repeat_n(code as f32, SAMPLES_PER_FRAME));
            }
            if self.non_finite {
                output[0] = f32::NAN;
            }
            checkpoint()
        }

        fn decode_packets(
            packets: &mut [CodecPacket<'_, Self>],
            outputs: &mut [Result<(), EngineError>],
        ) {
            if let Some(first) = packets.first() {
                first
                    .decoder
                    .trace
                    .codec_cohorts
                    .lock()
                    .unwrap()
                    .push(packets.len());
            }
            for (packet, output) in packets.iter_mut().zip(outputs) {
                if !packet.decoder.omit_output {
                    let _scope = packet.checkpoint.scope();
                    *output = packet.decoder.decode_packet(
                        packet.codes,
                        packet.frames,
                        packet.output,
                        &|| packet.checkpoint.check(),
                    );
                }
            }
        }

        fn end_utterance(&mut self) {
            if let Some(engine) = &self.audit_engine {
                assert!(matches!(
                    engine.acquire_synthesis_admission(&|_| {}),
                    Err(EngineError::Busy)
                ));
            }
            self.trace.decoder_ends.fetch_add(1, Ordering::Relaxed);
            self.trace.cleanup.lock().unwrap().push("decoder");
        }
    }

    fn prepared(tokens: usize) -> PreparedText {
        PreparedText::new(
            vec![7; tokens],
            NormalizationTrace {
                mode: NormalizationMode::Verbatim,
                unicode_version: "fixture".to_owned(),
                changes: Vec::new(),
            },
        )
    }

    fn request(
        base: u32,
        tokens: usize,
        packet_frames: usize,
        mode: UtteranceStart,
        trace: &Arc<Trace>,
    ) -> LivePcmRequest<Generator, Decoder> {
        LivePcmRequest {
            prepared: prepared(tokens),
            generator: Generator {
                trace: Arc::clone(trace),
                base,
                next: 0,
                total: 0,
                finished: false,
                fail_at: None,
                fail_append: false,
                cancel_during_append: None,
                finish_tail: 0,
                audit_engine: None,
                delay_at: None,
                append_prepare_delay: Duration::ZERO,
            },
            decoder: Decoder {
                trace: Arc::clone(trace),
                scratch: 4096,
                cohort_scratch: 8192,
                fail_begin: false,
                omit_output: false,
                non_finite: false,
                audit_engine: None,
                delay: Duration::ZERO,
            },
            cancellation: CancellationToken::new(),
            packet_frames,
            start_mode: mode,
        }
    }

    fn config() -> EngineConfig {
        EngineConfig {
            synthesis_stage_budget: Duration::from_secs(30),
            synthesis_frame_budget: Duration::from_secs(1),
            admission: crate::admission::AdmissionPolicy {
                max_new_tokens: 8,
                heuristic_eos_backstop: false,
                weights_resident_bytes: 1024,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn scheduler_config() -> BatchSchedulerConfig {
        BatchSchedulerConfig {
            policy: BatchingPolicy::Throughput {
                max_batch_size: 8,
                queue_delay: Duration::ZERO,
            },
            max_admitted_streams: 8,
            ..Default::default()
        }
    }

    #[test]
    fn live_text_wait_is_excluded_but_append_preparation_is_active_work() {
        for slow_preparation in [false, true] {
            let mut config = config();
            config.synthesis_frame_budget = Duration::from_millis(50);
            let engine = TtsEngine::new(config).unwrap();
            let trace = Arc::new(Trace::default());
            let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
            let mut row = request(0, 1, 1, UtteranceStart::Continuation, &trace);
            if slow_preparation {
                row.generator.append_prepare_delay = Duration::from_millis(200);
            }
            let id = session.admit(row).unwrap();
            assert!(session.step(|_, _, _| Ok(())).unwrap().is_empty());
            assert!(session.step(|_, _, _| Ok(())).unwrap().is_empty());
            assert_eq!(session.stream_status(id), Some(StreamStatus::AwaitingText));
            std::thread::sleep(Duration::from_millis(150));
            let appended = session.append_text(id, &prepared(1));
            if slow_preparation {
                assert_eq!(
                    appended,
                    Err(EngineError::BudgetExceeded(EngineStage::Synthesis))
                );
                let done = session
                    .step(|_, _, _| panic!("expired append must not emit audio"))
                    .unwrap();
                assert_eq!(done.len(), 1);
                assert_eq!(
                    done[0].result,
                    Err(EngineError::BudgetExceeded(EngineStage::Synthesis))
                );
                assert_eq!(done[0].packet_count, 1);
            } else {
                appended.unwrap();
                session.finish_text(id).unwrap();
                assert!(session.step(|_, _, _| Ok(())).unwrap().is_empty());
                let done = session.step(|_, _, _| Ok(())).unwrap();
                assert_eq!(
                    done[0].result.as_ref().unwrap().synthesis.generated_frames,
                    2
                );
            }
        }
    }

    #[test]
    fn live_fast_prefix_cannot_hide_a_late_generator_stall() {
        let mut config = config();
        config.synthesis_frame_budget = Duration::from_millis(50);
        config.admission.max_new_tokens = 400;
        let engine = TtsEngine::new(config).unwrap();
        let trace = Arc::new(Trace::default());
        let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
        let mut stalled = request(0, 300, 1, UtteranceStart::Fresh, &trace);
        stalled.generator.delay_at = Some((256, Duration::from_millis(200)));
        let stalled = session.admit(stalled).unwrap();
        let healthy = session
            .admit(request(1000, 300, 1, UtteranceStart::Fresh, &trace))
            .unwrap();
        let mut done = Vec::new();
        for _ in 0..302 {
            done.extend(session.step(|_, _, _| Ok(())).unwrap());
        }
        let stopped = done.iter().find(|row| row.stream_id == stalled).unwrap();
        assert_eq!(
            stopped.result,
            Err(EngineError::BudgetExceeded(EngineStage::Synthesis))
        );
        assert_eq!(stopped.packet_count, 256);
        assert_eq!(
            done.iter()
                .find(|row| row.stream_id == healthy)
                .unwrap()
                .result
                .as_ref()
                .unwrap()
                .synthesis
                .generated_frames,
            300
        );
    }

    #[test]
    fn live_ragged_codec_and_callback_work_excludes_peers_and_checks_final_partial() {
        for delayed_codec in [false, true] {
            for late_partial in [false, true] {
                let mut config = config();
                config.synthesis_frame_budget = Duration::from_millis(20);
                config.admission.max_new_tokens = 64;
                let engine = TtsEngine::new(config).unwrap();
                let trace = Arc::new(Trace::default());
                let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
                let delay = Duration::from_millis(if late_partial { 200 } else { 80 });
                let mut large = request(0, 23, 16, UtteranceStart::Fresh, &trace);
                if delayed_codec {
                    large.decoder.delay = delay;
                }
                let large = session.admit(large).unwrap();
                let peer = session
                    .admit(request(1000, 23, 1, UtteranceStart::Fresh, &trace))
                    .unwrap();
                let mut done = Vec::new();
                let mut shapes = Vec::new();
                for _ in 0..25 {
                    done.extend(
                        session
                            .step(|id, _, frames| {
                                if id == large {
                                    shapes.push(frames);
                                    if !delayed_codec {
                                        std::thread::sleep(delay);
                                    }
                                }
                                Ok(())
                            })
                            .unwrap(),
                    );
                }
                let peer = done.iter().find(|row| row.stream_id == peer).unwrap();
                assert_eq!(peer.result.as_ref().unwrap().synthesis.generated_frames, 23);
                let large = done.iter().find(|row| row.stream_id == large).unwrap();
                if late_partial {
                    assert_eq!(
                        large.result,
                        Err(EngineError::BudgetExceeded(EngineStage::Synthesis))
                    );
                    assert_eq!(large.packet_count, if delayed_codec { 1 } else { 2 });
                    assert_eq!(shapes, if delayed_codec { vec![16] } else { vec![16, 7] });
                } else {
                    assert_eq!(
                        large.result.as_ref().unwrap().synthesis.generated_frames,
                        23
                    );
                    assert_eq!(shapes, [16, 7]);
                }
            }
        }
    }

    fn plan(config: &EngineConfig, request: &LivePcmRequest<Generator, Decoder>) -> AdmissionPlan {
        let layout = PacketLayout::new(&request.decoder, request.packet_frames)
            .unwrap()
            .with_cohort_scratch(&request.decoder, request.packet_frames)
            .unwrap();
        let mut policy = config.admission;
        policy.ring_buffer_bytes += layout.buffer_bytes;
        BatchAdmission::new(
            policy,
            &request.generator,
            &request.prepared,
            request.start_mode,
        )
        .unwrap()
        .plan
    }

    fn expected(base: u32, frames: usize) -> Vec<f32> {
        (0..frames)
            .flat_map(|frame| std::iter::repeat_n((base + frame as u32) as f32, SAMPLES_PER_FRAME))
            .collect()
    }

    #[test]
    fn live_prefill_cancellation_releases_capacity_without_starting_the_decoder() {
        use crate::tests::CheckpointGenerator;
        use std::sync::atomic::AtomicBool;

        let trace = Arc::new(Trace::default());
        let engine = TtsEngine::new(config()).unwrap();
        let mut session = engine
            .live_pcm_session(BatchSchedulerConfig {
                max_admitted_streams: 1,
                ..scheduler_config()
            })
            .unwrap();
        let completed = Arc::new(AtomicBool::new(false));
        let wrap = |request: LivePcmRequest<Generator, Decoder>, cancel| LivePcmRequest {
            prepared: request.prepared,
            generator: CheckpointGenerator {
                inner: request.generator,
                cancel,
                delay: Duration::ZERO,
                completed: Arc::clone(&completed),
            },
            decoder: request.decoder,
            cancellation: request.cancellation,
            packet_frames: request.packet_frames,
            start_mode: request.start_mode,
        };
        let cancelled = request(10, 1, 1, UtteranceStart::Fresh, &trace);
        let token = cancelled.cancellation.clone();
        assert_eq!(
            session.admit(wrap(cancelled, Some(token))),
            Err(EngineError::Cancelled)
        );
        assert!(session.is_empty());
        assert_eq!(session.reserved_memory_bytes(), 0);
        assert_eq!(trace.decoder_begins.load(Ordering::Relaxed), 0);
        assert!(!completed.load(Ordering::Acquire));

        let id = session
            .admit(wrap(request(50, 1, 1, UtteranceStart::Fresh, &trace), None))
            .unwrap();
        assert_eq!(id, StreamId(1));
        let mut audio = Vec::new();
        let mut done = Vec::new();
        for _ in 0..4 {
            done.extend(
                session
                    .step(&mut |row, pcm: &[f32], _| {
                        assert_eq!(row, id);
                        audio.extend_from_slice(pcm);
                        Ok(())
                    })
                    .unwrap(),
            );
            if session.is_empty() {
                break;
            }
        }
        assert!(session.is_empty());
        assert_eq!(done.len(), 1);
        assert_eq!(
            done[0].result.as_ref().unwrap().synthesis.generated_frames,
            1
        );
        assert_eq!(audio, expected(50, 1));
        assert_eq!(trace.decoder_begins.load(Ordering::Relaxed), 1);
        assert!(completed.load(Ordering::Acquire));
    }

    #[test]
    fn live_frame_cancellation_retires_only_its_row_and_releases_capacity() {
        use crate::tests::FrameCheckpointGenerator;
        use std::sync::atomic::AtomicBool;

        let trace = Arc::new(Trace::default());
        let engine = TtsEngine::new(config()).unwrap();
        let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
        let interrupted_work = Arc::new(AtomicBool::new(false));
        let healthy_work = Arc::new(AtomicBool::new(false));
        let wrap = |row: LivePcmRequest<Generator, Decoder>, cancel, completed| LivePcmRequest {
            prepared: row.prepared,
            generator: FrameCheckpointGenerator {
                inner: row.generator,
                cancel,
                completed,
            },
            decoder: row.decoder,
            cancellation: row.cancellation,
            packet_frames: row.packet_frames,
            start_mode: row.start_mode,
        };
        let bad = request(10, 3, 1, UtteranceStart::Fresh, &trace);
        let cancellation = bad.cancellation.clone();
        let bad_id = session
            .admit(wrap(bad, Some(cancellation), Arc::clone(&interrupted_work)))
            .unwrap();
        let good_id = session
            .admit(wrap(
                request(50, 2, 1, UtteranceStart::Fresh, &trace),
                None,
                Arc::clone(&healthy_work),
            ))
            .unwrap();
        let before = session.reserved_memory_bytes();
        let mut samples = Vec::new();
        let completed = session
            .step(|id, pcm, _| {
                assert_eq!(id, good_id);
                samples.extend_from_slice(pcm);
                Ok(())
            })
            .unwrap();
        assert_eq!(completed.len(), 1);
        assert_eq!(completed[0].stream_id, bad_id);
        assert_eq!(completed[0].result, Err(EngineError::Cancelled));
        assert_eq!(completed[0].packet_count, 0);
        assert_eq!(completed[0].sample_count, 0);
        assert!(!interrupted_work.load(Ordering::Acquire));
        assert!(healthy_work.load(Ordering::Acquire));
        assert_eq!(session.stream_count(), 1);
        assert!(session.reserved_memory_bytes() < before);
        assert_eq!(trace.decoder_ends.load(Ordering::Relaxed), 1);
        let mut done = Vec::new();
        for _ in 0..3 {
            done.extend(
                session
                    .step(|id, pcm, _| {
                        assert_eq!(id, good_id);
                        samples.extend_from_slice(pcm);
                        Ok(())
                    })
                    .unwrap(),
            );
            if session.is_empty() {
                break;
            }
        }
        assert!(session.is_empty());
        assert_eq!(done.len(), 1);
        assert_eq!(
            done[0].result.as_ref().unwrap().synthesis.generated_frames,
            2
        );
        assert_eq!(samples, expected(50, 2));
        assert_eq!(trace.decoder_ends.load(Ordering::Relaxed), 2);
        assert_eq!(session.reserved_memory_bytes(), 0);

        // The same held session may admit fresh speech after the interruption.
        session
            .admit(wrap(
                request(90, 1, 1, UtteranceStart::Fresh, &trace),
                None,
                Arc::new(AtomicBool::new(false)),
            ))
            .unwrap();
        let mut fresh = Vec::new();
        for _ in 0..3 {
            session
                .step(|_, pcm, _| {
                    fresh.extend_from_slice(pcm);
                    Ok(())
                })
                .unwrap();
            if session.is_empty() {
                break;
            }
        }
        assert_eq!(fresh, expected(90, 1));
        assert!(session.is_empty());
    }

    #[test]
    fn live_arrivals_departures_and_ragged_packets_preserve_each_stream() {
        let trace = Arc::new(Trace::default());
        let engine = TtsEngine::new(config()).unwrap();
        let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
        let a = session
            .admit(request(10, 5, 2, UtteranceStart::Fresh, &trace))
            .unwrap();
        let mut audio: BTreeMap<StreamId, Vec<f32>> = BTreeMap::new();
        let mut consume = |id, pcm: &[f32], _| {
            audio.entry(id).or_default().extend_from_slice(pcm);
            Ok(())
        };
        assert!(session.step(&mut consume).unwrap().is_empty());
        let b = session
            .admit(request(50, 1, 1, UtteranceStart::Fresh, &trace))
            .unwrap();
        assert!(session.step(&mut consume).unwrap().is_empty());
        let mut done = session.step(&mut consume).unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].stream_id, b);
        assert_eq!(session.stream_status(b), None);
        let c = session
            .admit(request(80, 2, 4, UtteranceStart::Fresh, &trace))
            .unwrap();
        for _ in 0..16 {
            done.extend(session.step(&mut consume).unwrap());
            if session.is_empty() {
                break;
            }
        }
        assert!(session.is_empty());
        assert_eq!(session.reserved_memory_bytes(), 0);
        assert_eq!(audio[&a], expected(10, 5));
        assert_eq!(audio[&b], expected(50, 1));
        assert_eq!(audio[&c], expected(80, 2));
        for completion in &done {
            let result = completion.result.as_ref().unwrap();
            assert_eq!(result.synthesis.stop_reason, StopReason::EndOfSpeech);
            assert_eq!(
                result.sample_count,
                result.synthesis.generated_frames * SAMPLES_PER_FRAME as u64
            );
        }
        assert_eq!(done.len(), 3);
        assert!(trace.generation_cohorts.lock().unwrap().contains(&2));
        assert!(trace.codec_cohorts.lock().unwrap().contains(&2));
        assert_eq!(trace.decoder_ends.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn live_admission_charges_both_scratch_classes_before_work_and_reuses_retired_capacity() {
        let trace = Arc::new(Trace::default());
        let mut config = config();
        let row = request(1, 1, 2, UtteranceStart::Fresh, &trace);
        let one = plan(&config, &row);
        config.admission.budget_bytes = aggregate_bytes([one, one]).unwrap();
        let engine = TtsEngine::new(config).unwrap();
        let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
        let first = session.admit(row).unwrap();
        session
            .admit(request(2, 1, 2, UtteranceStart::Fresh, &trace))
            .unwrap();
        assert!(matches!(
            session.admit(request(3, 1, 2, UtteranceStart::Fresh, &trace)),
            Err(EngineError::BatchResourceAdmission { .. })
        ));
        assert_eq!(trace.begins.load(Ordering::Relaxed), 2);
        assert_eq!(trace.decoder_begins.load(Ordering::Relaxed), 2);
        let cancelled = session.cancel(first).unwrap();
        assert_eq!(cancelled.result, Err(EngineError::Cancelled));
        assert_eq!(trace.decoder_ends.load(Ordering::Relaxed), 1);
        session
            .admit(request(4, 1, 2, UtteranceStart::Fresh, &trace))
            .unwrap();
        assert_eq!(session.stream_count(), 2);
        assert!(matches!(
            session.admit(request(5, 1, 0, UtteranceStart::Fresh, &trace)),
            Err(EngineError::InvalidConfiguration(_))
        ));
        assert_eq!(trace.begins.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn continuation_growth_checks_aggregate_before_mutation_and_keeps_failed_allocations_reserved()
    {
        let trace = Arc::new(Trace::default());
        let mut config = config();
        let first = request(10, 1, 1, UtteranceStart::Continuation, &trace);
        let second = request(30, 1, 1, UtteranceStart::Fresh, &trace);
        let one = plan(&config, &first);
        let token_bytes =
            crate::admission::TALKER_KV_VALUES_PER_TOKEN * config.admission.kv_dtype.size_bytes();
        config.admission.budget_bytes = aggregate_bytes([one, one]).unwrap() + 2 * token_bytes;
        let engine = TtsEngine::new(config).unwrap();
        let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
        let a = session.admit(first).unwrap();
        let b = session.admit(second).unwrap();
        let before = session.stream_admission(a).unwrap();
        let bytes = session.reserved_memory_bytes();
        assert!(matches!(
            session.append_text(a, &prepared(4)),
            Err(EngineError::BatchResourceAdmission { .. })
        ));
        assert_eq!(trace.appends.load(Ordering::Relaxed), 0);
        assert_eq!(session.stream_admission(a).unwrap(), before);
        assert_eq!(session.reserved_memory_bytes(), bytes);
        session.append_text(a, &prepared(1)).unwrap();
        assert_eq!(trace.appends.load(Ordering::Relaxed), 1);
        assert_eq!(session.reserved_memory_bytes(), bytes + token_bytes);
        assert!(session.append_text(b, &prepared(1)).is_err());
        assert!(session.finish_text(b).is_err());
        session.cancel(a).unwrap();
        session.cancel(b).unwrap();

        let mut broken = request(50, 1, 1, UtteranceStart::Continuation, &trace);
        broken.generator.fail_append = true;
        let broken_id = session.admit(broken).unwrap();
        let bytes = session.reserved_memory_bytes();
        let error = session.append_text(broken_id, &prepared(2)).unwrap_err();
        assert_eq!(session.reserved_memory_bytes(), bytes + 2 * token_bytes);
        assert_eq!(
            session.append_text(broken_id, &prepared(1)),
            Err(error.clone())
        );
        let done = session
            .step(|_, _, _| panic!("failed append must emit no PCM"))
            .unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].result, Err(error));
        assert_eq!(session.reserved_memory_bytes(), 0);
    }

    #[test]
    fn interrupted_live_append_does_not_acknowledge_text_or_block_a_peer() {
        let trace = Arc::new(Trace::default());
        let engine = TtsEngine::new(config()).unwrap();
        let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
        let mut request_a = request(10, 1, 1, UtteranceStart::Continuation, &trace);
        request_a.generator.cancel_during_append = Some(request_a.cancellation.clone());
        let a = session.admit(request_a).unwrap();
        let b = session
            .admit(request(30, 1, 1, UtteranceStart::Fresh, &trace))
            .unwrap();

        assert_eq!(
            session.append_text(a, &prepared(2)),
            Err(EngineError::Cancelled)
        );
        assert_eq!(session.stream_prepared_token_count(a), Some(1));
        assert_eq!(trace.appends.load(Ordering::Relaxed), 0);
        let done = session
            .step(|id, pcm, _| {
                assert_eq!(id, b);
                assert_eq!(pcm, expected(30, 1));
                Ok(())
            })
            .unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].stream_id, a);
        assert_eq!(done[0].result, Err(EngineError::Cancelled));
        let done = session
            .step(|_, _, _| panic!("peer should finish"))
            .unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].stream_id, b);
        assert!(done[0].result.is_ok());
    }

    #[test]
    fn text_input_checks_preserve_closed_cancelled_expired_and_failed_rows() {
        let trace = Arc::new(Trace::default());
        let engine = TtsEngine::new(config()).unwrap();
        let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
        let fresh = session
            .admit(request(10, 1, 1, UtteranceStart::Fresh, &trace))
            .unwrap();
        let finished = session
            .admit(request(20, 1, 1, UtteranceStart::Continuation, &trace))
            .unwrap();
        session.check_text_input(finished).unwrap();
        session.finish_text(finished).unwrap();
        let cancelled_request = request(30, 1, 1, UtteranceStart::Continuation, &trace);
        let cancellation = cancelled_request.cancellation.clone();
        let cancelled = session.admit(cancelled_request).unwrap();
        cancellation.cancel();
        let expired = session
            .admit(request(40, 1, 1, UtteranceStart::Continuation, &trace))
            .unwrap();
        session.rows.get_mut(&expired).unwrap().progress.started -= Duration::from_secs(120);
        let mut broken_request = request(50, 1, 1, UtteranceStart::Continuation, &trace);
        broken_request.generator.fail_append = true;
        let broken = session.admit(broken_request).unwrap();
        let failure = session.append_text(broken, &prepared(1)).unwrap_err();
        let ids = [fresh, finished, cancelled, expired, broken];
        let before: Vec<_> = ids
            .iter()
            .map(|&id| (session.stream_status(id), session.stream_admission(id)))
            .collect();
        let reserved = session.reserved_memory_bytes();
        for _ in 0..2 {
            assert!(session.check_text_input(fresh).is_err());
            assert!(session.check_text_input(finished).is_err());
            assert_eq!(
                session.check_text_input(cancelled),
                Err(EngineError::Cancelled)
            );
            assert_eq!(
                session.check_text_input(expired),
                Err(EngineError::BudgetExceeded(EngineStage::Synthesis))
            );
            assert_eq!(session.check_text_input(broken), Err(failure.clone()));
        }
        let after: Vec<_> = ids
            .iter()
            .map(|&id| (session.stream_status(id), session.stream_admission(id)))
            .collect();
        assert_eq!(after, before);
        assert_eq!(session.reserved_memory_bytes(), reserved);
        assert_eq!(session.stream_count(), ids.len());
        assert_eq!(trace.appends.load(Ordering::Relaxed), 1);
        assert_eq!(trace.finishes.load(Ordering::Relaxed), 1);
        assert_eq!(trace.decoder_ends.load(Ordering::Relaxed), 0);

        session.cancel(fresh).unwrap();
        assert!(session.check_text_input(fresh).is_err());
        let done = session
            .step(|id, pcm, _| {
                assert_eq!(id, finished);
                assert_eq!(pcm, expected(20, 1));
                Ok(())
            })
            .unwrap();
        assert_eq!(done.len(), 3);
        for (id, error) in [
            (cancelled, EngineError::Cancelled),
            (expired, EngineError::BudgetExceeded(EngineStage::Synthesis)),
            (broken, failure),
        ] {
            let result = done.iter().find(|row| row.stream_id == id).unwrap();
            assert_eq!(result.result, Err(error));
            assert_eq!(result.sample_count, 0);
        }
        let done = session.step(|_, _, _| panic!("only EOS remains")).unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].stream_id, finished);
        assert!(done[0].result.is_ok());
        assert!(session.is_empty());
    }

    #[test]
    fn text_input_check_observes_stall_finish_before_audio_has_completed() {
        let trace = Arc::new(Trace::default());
        let mut config = config();
        config.text_stall_timeout = Duration::from_secs(2);
        let engine = TtsEngine::new(config).unwrap();
        let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
        let mut row = request(10, 1, 1, UtteranceStart::Continuation, &trace);
        // A real model can keep generating after terminal text EOS becomes reachable.
        row.generator.finish_tail = 1;
        let id = session.admit(row).unwrap();
        let mut audio = Vec::new();
        assert!(
            session
                .step(|_, pcm, _| {
                    audio.extend_from_slice(pcm);
                    Ok(())
                })
                .unwrap()
                .is_empty()
        );
        assert!(
            session
                .step(|_, _, _| panic!("text stall has no additional audio"))
                .unwrap()
                .is_empty()
        );
        assert_eq!(session.stream_status(id), Some(StreamStatus::AwaitingText));
        let waited = Duration::from_secs(120);
        {
            let progress = &mut session.rows.get_mut(&id).unwrap().progress;
            progress.started -= waited;
            progress.stall_started = Some(Instant::now() - waited);
            progress.waiting_since = Some(Instant::now() - waited);
        }
        // The read-only check cannot itself finish text or reset the stall clock.
        let waiting_since = session.rows[&id].progress.waiting_since;
        session.check_text_input(id).unwrap();
        assert_eq!(session.rows[&id].progress.waiting_since, waiting_since);
        assert_eq!(trace.finishes.load(Ordering::Relaxed), 0);
        assert!(
            session
                .step(|row, pcm, _| {
                    assert_eq!(row, id);
                    audio.extend_from_slice(pcm);
                    Ok(())
                })
                .unwrap()
                .is_empty()
        );
        assert_eq!(session.stream_status(id), Some(StreamStatus::Active));
        assert_eq!(session.stream_count(), 1);
        assert!(session.check_text_input(id).is_err());
        assert!(session.append_text(id, &prepared(1)).is_err());
        assert!(session.finish_text(id).is_err());
        assert_eq!(trace.appends.load(Ordering::Relaxed), 0);
        assert_eq!(trace.finishes.load(Ordering::Relaxed), 1);
        let done = session.step(|_, _, _| panic!("only EOS remains")).unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].stream_id, id);
        assert_eq!(
            done[0].result.as_ref().unwrap().synthesis.stop_reason,
            StopReason::EndOfSpeech
        );
        assert_eq!(done[0].sample_count, 2 * SAMPLES_PER_FRAME as u64);
        assert_eq!(audio, expected(10, 2));
    }

    #[test]
    fn continuation_receipt_accumulates_only_accepted_normalization_evidence() {
        let trace = Arc::new(Trace::default());
        let mut config = config();
        let change = |rule| crate::NormalizationChange {
            rule,
            before: "private input".to_owned(),
            after: "private output".to_owned(),
        };
        let mut first = request(10, 1, 1, UtteranceStart::Continuation, &trace);
        first.prepared.normalization_trace.mode = NormalizationMode::LocaleAware;
        first.prepared.normalization_trace.changes = vec![change("z_rule")];
        let one = plan(&config, &first);
        let token_bytes =
            crate::admission::TALKER_KV_VALUES_PER_TOKEN * config.admission.kv_dtype.size_bytes();
        config.admission.budget_bytes = aggregate_bytes([one, one]).unwrap() + 2 * token_bytes;
        let engine = TtsEngine::new(config).unwrap();
        let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
        let id = session.admit(first).unwrap();
        let peer = session
            .admit(request(30, 1, 1, UtteranceStart::Fresh, &trace))
            .unwrap();
        let before = session.rows[&id].progress.normalization.clone();
        let reservation = session.stream_admission(id);
        let mut refused = prepared(4);
        refused.normalization_trace.changes = vec![change("refused_rule")];
        assert!(matches!(
            session.append_text(id, &refused),
            Err(EngineError::BatchResourceAdmission { .. })
        ));
        assert_eq!(session.rows[&id].progress.normalization, before);
        assert_eq!(session.stream_admission(id), reservation);
        session.check_text_input(id).unwrap();
        let mut accepted = prepared(1);
        accepted.normalization_trace.mode = NormalizationMode::LocaleAware;
        accepted.normalization_trace.changes = vec![change("a_rule"), change("z_rule")];
        session.append_text(id, &accepted).unwrap();
        session.cancel(peer).unwrap();
        session.finish_text(id).unwrap();
        let mut audio = Vec::new();
        let mut done = Vec::new();
        for _ in 0..4 {
            done.extend(
                session
                    .step(|row, pcm, _| {
                        assert_eq!(row, id);
                        audio.extend_from_slice(pcm);
                        Ok(())
                    })
                    .unwrap(),
            );
            if session.is_empty() {
                break;
            }
        }
        assert!(session.is_empty());
        assert_eq!(done.len(), 1);
        let synthesis = &done[0].result.as_ref().unwrap().synthesis;
        assert_eq!(synthesis.normalization.mode, NormalizationMode::LocaleAware);
        assert_eq!(synthesis.normalization.unicode_version, "fixture");
        assert_eq!(synthesis.normalization.rules, ["a_rule", "z_rule"]);
        assert_eq!(synthesis.normalization.change_count, 3);
        assert_eq!(synthesis.prepared_token_count, 2);
        assert_eq!(trace.appends.load(Ordering::Relaxed), 1);
        assert_eq!(audio, expected(10, 2));
    }

    #[test]
    fn continuation_flushes_before_waiting_and_stall_timeout_closes_text_once() {
        let trace = Arc::new(Trace::default());
        let mut config = config();
        config.text_stall_timeout = Duration::from_secs(2);
        let engine = TtsEngine::new(config).unwrap();
        let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
        let id = session
            .admit(request(10, 1, 4, UtteranceStart::Continuation, &trace))
            .unwrap();
        let mut audio = Vec::new();
        assert!(
            session
                .step(|_, _, _| panic!("partial frame must remain buffered"))
                .unwrap()
                .is_empty()
        );
        assert!(
            session
                .step(|row, pcm, frames| {
                    assert_eq!(row, id);
                    assert_eq!(frames, 1);
                    audio.extend_from_slice(pcm);
                    Ok(())
                })
                .unwrap()
                .is_empty()
        );
        assert_eq!(audio, expected(10, 1));
        assert_eq!(session.stream_status(id), Some(StreamStatus::AwaitingText));
        // Model a long caller wait without slowing the test or excluding model work.
        let waited = Duration::from_secs(120);
        {
            let progress = &mut session.rows.get_mut(&id).unwrap().progress;
            progress.started -= waited;
            progress.stall_started = Some(Instant::now() - waited);
            progress.waiting_since = Some(Instant::now() - waited);
        }
        session.append_text(id, &prepared(0)).unwrap();
        let done = session
            .step(|_, _, _| panic!("EOS has no more PCM"))
            .unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!(
            done[0].result.as_ref().unwrap().synthesis.stop_reason,
            StopReason::EndOfSpeech
        );
        assert_eq!(trace.finishes.load(Ordering::Relaxed), 1);
        assert_eq!(done[0].sample_count, SAMPLES_PER_FRAME as u64);
    }

    #[test]
    fn resumed_text_and_explicit_finish_preserve_audio_while_peer_reaches_frame_cap() {
        let trace = Arc::new(Trace::default());
        let engine = TtsEngine::new(config()).unwrap();
        let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
        let a = session
            .admit(request(10, 1, 3, UtteranceStart::Continuation, &trace))
            .unwrap();
        let mut audio: BTreeMap<StreamId, Vec<f32>> = BTreeMap::new();
        let mut consume = |id, pcm: &[f32], _| {
            audio.entry(id).or_default().extend_from_slice(pcm);
            Ok(())
        };
        assert!(session.step(&mut consume).unwrap().is_empty());
        assert!(session.step(&mut consume).unwrap().is_empty());
        assert_eq!(session.stream_status(a), Some(StreamStatus::AwaitingText));
        let b = session
            .admit(request(50, 10, 3, UtteranceStart::Fresh, &trace))
            .unwrap();
        session.append_text(a, &prepared(2)).unwrap();
        assert_eq!(session.stream_status(a), Some(StreamStatus::Active));
        session.finish_text(a).unwrap();
        assert!(session.append_text(a, &prepared(1)).is_err());
        assert!(session.finish_text(a).is_err());
        let mut done = Vec::new();
        for _ in 0..16 {
            done.extend(session.step(&mut consume).unwrap());
            if session.is_empty() {
                break;
            }
        }
        assert!(session.is_empty());
        assert_eq!(audio[&a], expected(10, 3));
        assert_eq!(audio[&b], expected(50, 8));
        let continued = done.iter().find(|result| result.stream_id == a).unwrap();
        let result = continued.result.as_ref().unwrap();
        assert_eq!(result.synthesis.stop_reason, StopReason::EndOfSpeech);
        assert_eq!(result.synthesis.prepared_token_count, 3);
        assert_eq!(result.synthesis.generated_frames, 3);
        assert_eq!(result.sample_count, 3 * SAMPLES_PER_FRAME as u64);
        let capped = done.iter().find(|result| result.stream_id == b).unwrap();
        let result = capped.result.as_ref().unwrap();
        assert_eq!(result.synthesis.stop_reason, StopReason::FrameCapReached);
        assert_eq!(result.synthesis.generated_frames, 8);
        assert_eq!(result.sample_count, 8 * SAMPLES_PER_FRAME as u64);
        assert_eq!(trace.appends.load(Ordering::Relaxed), 1);
        assert_eq!(trace.finishes.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn later_callback_cancellation_overrides_earlier_empty_eos_and_buffered_partial() {
        for empty_eos in [false, true] {
            let trace = Arc::new(Trace::default());
            let engine = TtsEngine::new(config()).unwrap();
            let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
            let earlier = request(
                10,
                usize::from(!empty_eos),
                4,
                UtteranceStart::Fresh,
                &trace,
            );
            let cancel_earlier = earlier.cancellation.clone();
            let a = session.admit(earlier).unwrap();
            let b = session
                .admit(request(50, 1, 1, UtteranceStart::Fresh, &trace))
                .unwrap();
            let done = session
                .step(|id, _, _| {
                    assert_eq!(id, b);
                    cancel_earlier.cancel();
                    Ok(())
                })
                .unwrap();
            assert_eq!(done.len(), 1);
            assert_eq!(done[0].stream_id, a);
            assert_eq!(done[0].result, Err(EngineError::Cancelled));
            assert_eq!(done[0].sample_count, 0);
            let done = session
                .step(|_, _, _| panic!("peer only needs EOS"))
                .unwrap();
            assert!(done[0].result.is_ok());
            assert!(session.is_empty());
        }
    }

    #[test]
    fn callback_cancellation_precedes_sink_errors_and_preserves_only_accepted_audio() {
        for packet_frames in [1, 4] {
            for accept_audio in [false, true] {
                let trace = Arc::new(Trace::default());
                let engine = TtsEngine::new(config()).unwrap();
                let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
                let first = request(10, 1, packet_frames, UtteranceStart::Fresh, &trace);
                let cancellation = first.cancellation.clone();
                let a = session.admit(first).unwrap();
                let b = session
                    .admit(request(50, 1, 1, UtteranceStart::Fresh, &trace))
                    .unwrap();
                let mut calls = 0;
                let mut accepted = Vec::new();
                let mut peer_audio = Vec::new();
                let mut done = Vec::new();
                for _ in 0..4 {
                    done.extend(
                        session
                            .step(|id, pcm, frames| {
                                assert_eq!(frames, 1);
                                if id == a {
                                    calls += 1;
                                    cancellation.cancel();
                                    if !accept_audio {
                                        return Err(GenerationError::new(
                                            "sink failed while cancelling",
                                        ));
                                    }
                                    accepted.extend_from_slice(pcm);
                                } else {
                                    assert_eq!(id, b);
                                    peer_audio.extend_from_slice(pcm);
                                }
                                Ok(())
                            })
                            .unwrap(),
                    );
                    if session.is_empty() {
                        break;
                    }
                }
                assert!(session.is_empty());
                assert_eq!(session.reserved_memory_bytes(), 0);
                assert_eq!(calls, 1, "cancelled output is never retried");
                assert_eq!(done.len(), 2);
                let cancelled = done.iter().find(|row| row.stream_id == a).unwrap();
                assert_eq!(cancelled.result, Err(EngineError::Cancelled));
                assert_eq!(cancelled.packet_count, u64::from(accept_audio));
                assert_eq!(cancelled.sample_count, accepted.len() as u64);
                assert_eq!(
                    accepted.len(),
                    usize::from(accept_audio) * SAMPLES_PER_FRAME
                );
                let peer = done.iter().find(|row| row.stream_id == b).unwrap();
                assert!(peer.result.is_ok());
                assert_eq!(peer_audio, expected(50, 1));
                assert_eq!(trace.decoder_ends.load(Ordering::Relaxed), 2);
                drop(session);
                engine
                    .live_pcm_session::<Generator, Decoder>(scheduler_config())
                    .unwrap();
            }
        }
    }

    #[test]
    fn failed_pcm_callback_cannot_hide_expiry_or_claim_delivery() {
        let trace = Arc::new(Trace::default());
        let mut config = config();
        config.synthesis_stage_budget = Duration::from_millis(100);
        let engine = TtsEngine::new(config).unwrap();
        let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
        let id = session
            .admit(request(10, 1, 1, UtteranceStart::Fresh, &trace))
            .unwrap();
        let mut calls = 0;
        let done = session
            .step(|row, pcm, _| {
                assert_eq!(row, id);
                assert_eq!(pcm, expected(10, 1));
                calls += 1;
                std::thread::sleep(Duration::from_millis(150));
                Err(GenerationError::new("sink failed after the deadline"))
            })
            .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(done.len(), 1);
        assert_eq!(
            done[0].result,
            Err(EngineError::BudgetExceeded(EngineStage::Synthesis))
        );
        assert_eq!(done[0].packet_count, 0);
        assert_eq!(done[0].sample_count, 0);
        assert!(session.is_empty());
        assert_eq!(session.reserved_memory_bytes(), 0);
        assert_eq!(trace.decoder_ends.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn explicit_cancel_does_not_cancel_shared_tokens_and_sink_failures_leave_peers_running() {
        let trace = Arc::new(Trace::default());
        let engine = TtsEngine::new(config()).unwrap();
        let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
        let first = request(10, 3, 1, UtteranceStart::Fresh, &trace);
        let shared = first.cancellation.clone();
        let a = session.admit(first).unwrap();
        let mut second = request(30, 2, 1, UtteranceStart::Fresh, &trace);
        second.cancellation = shared.clone();
        let b = session.admit(second).unwrap();
        assert_eq!(
            session.cancel(a).unwrap().result,
            Err(EngineError::Cancelled)
        );
        shared.checkpoint().unwrap();
        let c = session
            .admit(request(50, 2, 1, UtteranceStart::Fresh, &trace))
            .unwrap();
        let mut audio = Vec::new();
        let done = session
            .step(|id, pcm, _| {
                if id == b {
                    return Err(GenerationError::new("sink failed"));
                }
                assert_eq!(id, c);
                // The earlier sink failure was already established when its
                // callback returned; a later peer must not rewrite that error.
                shared.cancel();
                audio.extend_from_slice(pcm);
                Ok(())
            })
            .unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].stream_id, b);
        assert_eq!(
            done[0].result,
            Err(EngineError::Generation(GenerationError::new("sink failed")))
        );
        assert_eq!(done[0].sample_count, 0);
        for _ in 0..4 {
            session
                .step(|id, pcm, _| {
                    assert_eq!(id, c);
                    audio.extend_from_slice(pcm);
                    Ok(())
                })
                .unwrap();
            if session.is_empty() {
                break;
            }
        }
        assert!(session.is_empty());
        assert_eq!(audio, expected(50, 2));
    }

    #[test]
    fn malformed_missing_codec_outputs_and_generator_failures_are_isolated() {
        let trace = Arc::new(Trace::default());
        let engine = TtsEngine::new(config()).unwrap();
        let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
        let good = session
            .admit(request(10, 1, 1, UtteranceStart::Fresh, &trace))
            .unwrap();
        let mut nan = request(20, 1, 1, UtteranceStart::Fresh, &trace);
        nan.decoder.non_finite = true;
        session.admit(nan).unwrap();
        let mut missing = request(30, 1, 1, UtteranceStart::Fresh, &trace);
        missing.decoder.omit_output = true;
        session.admit(missing).unwrap();
        let mut failure = request(40, 1, 1, UtteranceStart::Fresh, &trace);
        failure.generator.fail_at = Some(0);
        session.admit(failure).unwrap();
        let done = session
            .step(|id, pcm, _| {
                assert_eq!(id, good);
                assert_eq!(pcm, expected(10, 1));
                Ok(())
            })
            .unwrap();
        assert_eq!(done.len(), 3);
        assert!(
            done.iter()
                .all(|row| row.result.is_err() && row.sample_count == 0)
        );
        assert_eq!(session.stream_count(), 1);
        let done = session
            .step(|_, _, _| panic!("good stream only needs EOS"))
            .unwrap();
        assert_eq!(done[0].stream_id, good);
        assert!(done[0].result.is_ok());
    }

    #[test]
    fn failed_begin_and_unwind_end_owned_state_before_releasing_engine_ownership() {
        let trace = Arc::new(Trace::default());
        let engine = Arc::new(TtsEngine::new(config()).unwrap());
        let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
        let mut broken = request(10, 1, 1, UtteranceStart::Fresh, &trace);
        broken.decoder.fail_begin = true;
        broken.decoder.audit_engine = Some(Arc::clone(&engine));
        broken.generator.audit_engine = Some(Arc::clone(&engine));
        assert!(session.admit(broken).is_err());
        assert_eq!(trace.decoder_ends.load(Ordering::Relaxed), 1);
        assert!(session.is_empty());
        for base in [20, 30] {
            let mut row = request(base, 2, 1, UtteranceStart::Fresh, &trace);
            row.decoder.audit_engine = Some(Arc::clone(&engine));
            row.generator.audit_engine = Some(Arc::clone(&engine));
            session.admit(row).unwrap();
        }
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            session.step(|_, _, _| panic!("consumer unwind"))
        }));
        assert!(unwind.is_err());
        assert!(
            session
                .step(|_, _, _| panic!("poisoned session must not run"))
                .is_err()
        );
        assert!(matches!(
            engine.live_pcm_session::<Generator, Decoder>(scheduler_config()),
            Err(EngineError::Busy)
        ));
        drop(session);
        assert_eq!(trace.decoder_ends.load(Ordering::Relaxed), 3);
        let cleanup = trace.cleanup.lock().unwrap();
        assert_eq!(
            cleanup.as_slice(),
            [
                "decoder",
                "generator",
                "decoder",
                "decoder",
                "generator",
                "generator"
            ]
        );
        drop(cleanup);
        engine
            .live_pcm_session::<Generator, Decoder>(scheduler_config())
            .unwrap();
    }

    #[test]
    fn live_control_channel_coalesces_arrivals_and_shutdown_flushes_without_waiting() {
        let trace = Arc::new(Trace::default());
        let engine = TtsEngine::new(config()).unwrap();
        let mut config = scheduler_config();
        config.policy = BatchingPolicy::Throughput {
            max_batch_size: 2,
            queue_delay: Duration::from_secs(60),
        };
        let mut session = engine.live_pcm_session(config).unwrap();
        let (sender, inbox) = mpsc::sync_channel(2);
        sender
            .send(request(10, 1, 1, UtteranceStart::Fresh, &trace))
            .unwrap();
        sender
            .send(request(20, 1, 1, UtteranceStart::Fresh, &trace))
            .unwrap();
        drop(sender);
        let mut ids = Vec::new();
        let mut packets = Vec::new();
        assert!(
            session
                .step_live(
                    &inbox,
                    |session, request| {
                        ids.push(session.admit(request).unwrap());
                    },
                    |id, pcm, _| {
                        packets.push((id, pcm.to_vec()));
                        Ok(())
                    }
                )
                .unwrap()
                .is_empty()
        );
        assert_eq!(ids.len(), 2);
        assert_eq!(packets.len(), 2);
        assert_eq!(trace.generation_cohorts.lock().unwrap().as_slice(), [2]);
        let done = session
            .step_live(
                &inbox,
                |_, _| panic!("closed inbox"),
                |_, _, _| panic!("EOS emits no packets"),
            )
            .unwrap();
        assert_eq!(done.len(), 2);
        assert!(session.is_empty());
        assert!(
            session
                .step_live(
                    &inbox,
                    |_, _| panic!("closed inbox"),
                    |_, _, _| { panic!("empty session") }
                )
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn backpressure_isolates_slow_consumer_without_stalling_healthy_peers_or_losing_pcm() {
        let trace = Arc::new(Trace::default());
        let engine = TtsEngine::new(config()).unwrap();
        let mut session = engine.live_pcm_session(scheduler_config()).unwrap();

        let enqueued = Instant::now();
        let slow = session
            .admit_scheduled(
                request(10, 6, 2, UtteranceStart::Fresh, &trace),
                enqueued,
                Some(1),
            )
            .unwrap();
        let fast = session
            .admit_scheduled(
                request(20, 6, 2, UtteranceStart::Fresh, &trace),
                enqueued,
                Some(1),
            )
            .unwrap();

        let mut slow_rejections_remaining = 4_usize;
        let mut slow_pcm = Vec::new();
        let mut fast_pcm = Vec::new();
        let mut fast_finished_before_slow = false;
        let mut completions = BTreeMap::new();

        while !session.is_empty() {
            let done = session
                .step_with_backpressure(|id, pcm, _frames| {
                    if id == slow {
                        if slow_rejections_remaining > 0 {
                            slow_rejections_remaining -= 1;
                            return Ok(LivePcmDeliveryOutcome::Backpressured);
                        }
                        slow_pcm.extend_from_slice(pcm);
                        Ok(LivePcmDeliveryOutcome::Accepted)
                    } else {
                        fast_pcm.extend_from_slice(pcm);
                        Ok(LivePcmDeliveryOutcome::Accepted)
                    }
                })
                .unwrap();
            for item in done {
                if item.completion.stream_id == fast && !completions.contains_key(&slow) {
                    fast_finished_before_slow = true;
                }
                completions.insert(item.completion.stream_id, item);
            }
        }

        assert!(
            fast_finished_before_slow,
            "healthy peer must complete without waiting on backpressured slow consumer"
        );
        let slow_done = &completions[&slow];
        let fast_done = &completions[&fast];
        assert!(slow_done.completion.result.is_ok());
        assert!(fast_done.completion.result.is_ok());
        assert_eq!(slow_pcm.len(), 6 * SAMPLES_PER_FRAME);
        assert_eq!(fast_pcm.len(), 6 * SAMPLES_PER_FRAME);
        assert_eq!(slow_done.telemetry.first_packet_frames, Some(1));
        assert_eq!(fast_done.telemetry.first_packet_frames, Some(1));
        assert!(slow_done.telemetry.backpressure_events >= 4);
        assert_eq!(fast_done.telemetry.backpressure_events, 0);
        assert!(slow_done.telemetry.first_audio_latency.is_some());
        assert!(fast_done.telemetry.first_audio_latency.is_some());
        assert!(fast_done.telemetry.rtf().is_some());
    }

    #[test]
    fn backpressured_stream_cancellation_retires_cleanly_with_partial_telemetry() {
        let trace = Arc::new(Trace::default());
        let engine = TtsEngine::new(config()).unwrap();
        let mut session = engine.live_pcm_session(scheduler_config()).unwrap();

        let slow_req = request(10, 6, 1, UtteranceStart::Fresh, &trace);
        let slow_cancel = slow_req.cancellation.clone();
        let slow = session
            .admit_scheduled(slow_req, Instant::now(), Some(1))
            .unwrap();
        let peer = session
            .admit_scheduled(
                request(20, 4, 1, UtteranceStart::Fresh, &trace),
                Instant::now(),
                Some(1),
            )
            .unwrap();

        // Step 1: accept peer, backpressure slow.
        let done = session
            .step_with_backpressure(|id, _, _| {
                if id == slow {
                    Ok(LivePcmDeliveryOutcome::Backpressured)
                } else {
                    Ok(LivePcmDeliveryOutcome::Accepted)
                }
            })
            .unwrap();
        assert!(done.is_empty());
        assert_eq!(session.backpressured_stream_count(), 1);
        assert_eq!(
            session.stream_status(slow),
            Some(StreamStatus::Backpressured)
        );

        // Cancel slow while paused -> next step retires slow as Cancelled and keeps peer healthy.
        slow_cancel.cancel();
        let mut slow_cancelled = false;
        let mut peer_completed = false;
        while !session.is_empty() {
            let done = session
                .step_with_backpressure(|_, _, _| Ok(LivePcmDeliveryOutcome::Accepted))
                .unwrap();
            for item in done {
                if item.completion.stream_id == slow {
                    assert_eq!(item.completion.result, Err(EngineError::Cancelled));
                    assert!(item.telemetry.backpressure_events >= 1);
                    slow_cancelled = true;
                } else if item.completion.stream_id == peer {
                    assert!(item.completion.result.is_ok());
                    peer_completed = true;
                }
            }
        }
        assert!(slow_cancelled);
        assert!(peer_completed);
        assert_eq!(session.backpressured_stream_count(), 0);
    }

    #[test]
    fn geometric_packet_ramp_emits_1_2_4_schedule_without_changing_pcm() {
        let trace = Arc::new(Trace::default());
        let mut engine_cfg = config();
        engine_cfg.admission.max_new_tokens = 16;
        let engine = TtsEngine::new(engine_cfg).unwrap();
        let mut session = engine.live_pcm_session(scheduler_config()).unwrap();
        let id = session
            .admit_scheduled(
                request(30, 11, 4, UtteranceStart::Fresh, &trace),
                Instant::now(),
                Some(1),
            )
            .unwrap();
        let mut packet_sizes = Vec::new();
        let mut ramped_pcm = Vec::new();
        while !session.is_empty() {
            let _ = session
                .step_with_backpressure(|sid, pcm, frames| {
                    assert_eq!(sid, id);
                    packet_sizes.push(frames);
                    ramped_pcm.extend_from_slice(pcm);
                    Ok(LivePcmDeliveryOutcome::Accepted)
                })
                .unwrap();
        }
        assert_eq!(packet_sizes, vec![1, 1, 2, 4, 3]);
        assert_eq!(ramped_pcm.len(), 11 * SAMPLES_PER_FRAME);
        drop(session);

        // Verify the two-step warmup ramp produces bit-identical PCM to uniform packet_frames=4.
        let mut uniform_session = engine.live_pcm_session(scheduler_config()).unwrap();
        let uniform_id = uniform_session
            .admit_scheduled(
                request(30, 11, 4, UtteranceStart::Fresh, &trace),
                Instant::now(),
                None,
            )
            .unwrap();
        let mut uniform_pcm = Vec::new();
        while !uniform_session.is_empty() {
            let _ = uniform_session
                .step_with_backpressure(|sid, pcm, _frames| {
                    assert_eq!(sid, uniform_id);
                    uniform_pcm.extend_from_slice(pcm);
                    Ok(LivePcmDeliveryOutcome::Accepted)
                })
                .unwrap();
        }
        assert_eq!(ramped_pcm.len(), uniform_pcm.len());
        for (a, b) in ramped_pcm.iter().zip(uniform_pcm.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}

use super::super::{
    LiveRequest,
    serving::{Outbound, ReplyReceiver},
};
use super::*;
use crate::synth::VoiceConditioning;
use ftts_core::{
    CodeFrame, CodecDecoder, CodecPacket, EngineConfig, EngineError, EngineStage, FrameGenerator,
    FrameStep, LivePcmRequest, LivePcmSession, NormalizationMode, NormalizationTrace,
    NormalizationTraceSummary, PcmSynthesisResult, PreparedText, SynthesisRequest, SynthesisResult,
    UtteranceStart,
    admission::{AdmissionPolicy, StopReason},
    audio::SAMPLES_PER_FRAME,
};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::mpsc::{self, TryRecvError};
use std::thread::{self, ThreadId};

fn job(text: &str, age: Duration) -> (Job, ReplyReceiver) {
    job_with_packet(text, age, 2)
}

fn job_with_packet(text: &str, age: Duration, packet_frames: u8) -> (Job, ReplyReceiver) {
    let cancellation = CancellationToken::new();
    let (reply, receiver) = ReplySink::channel(packet_frames, cancellation.clone());
    (
        Job {
            request: LiveRequest {
                synthesis: SynthesisRequest::new(text).with_language(SynthesisLanguage::French),
                voice: VoiceConditioning::XVector(vec![0.5]),
                seed: 27,
                packet_frames,
                cancel_on_disconnect: true,
                talk: false,
                live_text: false,
                tokenizer_sha256: None,
                control_prefix: Vec::new(),
            },
            reply,
            cancellation,
            received: Instant::now().checked_sub(age).unwrap(),
            controls: None,
        },
        receiver,
    )
}

fn activate(mut job: Job) -> ActiveJob {
    let language = job.request.synthesis.language;
    begin_reply(&mut job.reply, &job.request).unwrap();
    ActiveJob {
        reply: job.reply,
        cancellation: job.cancellation,
        language,
        seed: job.request.seed,
        started: Instant::now(),
        ttfa: Some(Duration::from_millis(17)),
        controls: job.controls,
        normalization: job.request.synthesis.normalization_options.mode,
    }
}

fn completed(id: u64, frames: u64, reason: StopReason) -> LivePcmCompletion {
    let sample_count = frames * SAMPLES_PER_FRAME as u64;
    LivePcmCompletion {
        stream_id: StreamId(id),
        result: Ok(PcmSynthesisResult {
            synthesis: SynthesisResult {
                stop_reason: reason,
                frame_limit: if reason == StopReason::FrameCapReached {
                    frames
                } else {
                    frames + 4
                },
                utterance_start: UtteranceStart::Fresh,
                normalization: NormalizationTraceSummary {
                    mode: NormalizationMode::Verbatim,
                    unicode_version: "test".into(),
                    rules: Vec::new(),
                    change_count: 0,
                },
                generated_frames: frames,
                code_frames: Vec::new(),
                prepared_token_count: 19,
            },
            packet_count: 1,
            sample_count,
        }),
        packet_count: 1,
        sample_count,
    }
}

fn terminal(receiver: &ReplyReceiver) -> Value {
    let response = receiver.terminal.try_recv().unwrap();
    assert!(matches!(
        receiver.terminal.try_recv(),
        Err(TryRecvError::Disconnected)
    ));
    response
}

fn drained_packets(receiver: &ReplyReceiver) -> Vec<Outbound> {
    let packets = receiver.packets.try_iter().collect();
    assert!(matches!(
        receiver.packets.try_recv(),
        Err(TryRecvError::Disconnected)
    ));
    packets
}

#[test]
fn expired_and_cancelled_queued_jobs_release_their_writers_without_displacing_healthy_work() {
    let (cancelled, cancelled_reply) = job("cancelled", Duration::ZERO);
    cancelled.cancellation.cancel();
    let (expired, expired_reply) = job("expired", Duration::from_secs(120));
    let (healthy, healthy_reply) = job("healthy", Duration::ZERO);
    let (mut begun, begun_reply) = job("cold model is loading", Duration::from_secs(120));
    begun.reply.begin(begun.request.synthesis.language).unwrap();
    let mut jobs = LiveJobs {
        pending: VecDeque::from([
            QueuedJob::new(cancelled, false),
            QueuedJob {
                retry_below: Some(1),
                ..QueuedJob::new(expired, false)
            },
            QueuedJob::new(healthy, false),
            QueuedJob::new(begun, true),
        ]),
        ..Default::default()
    };

    jobs.expire_pending(Duration::from_secs(60));
    assert_eq!(
        jobs.pending
            .iter()
            .map(|queued| queued.job.request.synthesis.text.as_str())
            .collect::<Vec<_>>(),
        ["healthy", "cold model is loading"]
    );
    assert_eq!(terminal(&cancelled_reply)["exit_code"], 6);
    assert_eq!(terminal(&expired_reply)["exit_code"], 5);
    assert!(drained_packets(&cancelled_reply).is_empty());
    assert!(drained_packets(&expired_reply).is_empty());
    assert!(matches!(
        healthy_reply.terminal.try_recv(),
        Err(TryRecvError::Empty)
    ));
    assert!(matches!(
        begun_reply.packets.try_recv(),
        Ok(Outbound::Begin {
            language: SynthesisLanguage::French,
            live_text: None
        })
    ));

    // Beginning a cold load removes only the queue deadline, never cancellation.
    jobs.pending[1].job.cancellation.cancel();
    jobs.expire_pending(Duration::from_secs(60));
    assert_eq!(jobs.pending.len(), 1);
    assert!(!jobs.pending[0].job.cancellation.is_cancelled());
    assert_eq!(terminal(&begun_reply)["exit_code"], 6);
    assert!(drained_packets(&begun_reply).is_empty());
}

#[test]
fn collection_bounds_pending_and_active_jobs_without_consuming_excess_arrivals() {
    let (running, _running_reply) = job("running", Duration::ZERO);
    let mut jobs = LiveJobs::default();
    jobs.active.insert(StreamId(1), activate(running));
    let (inbox, receiver) = mpsc::sync_channel(4);
    let mut replies = Vec::new();
    for text in ["first", "second", "third", "fourth"] {
        let (queued, reply) = job(text, Duration::ZERO);
        inbox.send(queued).unwrap();
        replies.push(reply);
    }
    drop(inbox);

    jobs.collect(&receiver, 3);
    assert_eq!(jobs.pending.len(), 2);
    assert_eq!(jobs.pending[0].job.request.synthesis.text, "first");
    assert_eq!(jobs.pending[1].job.request.synthesis.text, "second");
    // A freed slot admits the next FIFO arrival, without draining and dropping it.
    refuse_retiring(jobs.pending.pop_front().unwrap().job);
    jobs.collect(&receiver, 3);
    assert_eq!(jobs.active.len() + jobs.pending.len(), 3);
    assert_eq!(jobs.pending[0].job.request.synthesis.text, "second");
    assert_eq!(jobs.pending[1].job.request.synthesis.text, "third");
    let remaining = receiver.try_recv().unwrap();
    assert_eq!(remaining.request.synthesis.text, "fourth");
    assert_eq!(terminal(&replies[0])["kind"], "stale");
}

#[test]
fn retirement_refuses_pending_requests_but_preserves_admitted_rows_until_completion() {
    let (running, running_reply) = job("running", Duration::ZERO);
    let running_cancel = running.cancellation.clone();
    let (pending, pending_reply) = job("pending", Duration::ZERO);
    let (admitting, admitting_reply) = job("admitting", Duration::ZERO);
    let mut jobs = LiveJobs {
        pending: VecDeque::from([QueuedJob::new(pending, false)]),
        admitting: Some(QueuedJob::new(admitting, false)),
        active: BTreeMap::from([(StreamId(7), activate(running))]),
    };

    jobs.refuse_pending(false);
    assert!(jobs.pending.is_empty());
    assert!(jobs.admitting.is_none());
    assert_eq!(jobs.active.len(), 1);
    assert!(!running_cancel.is_cancelled());
    for reply in [&pending_reply, &admitting_reply] {
        assert_eq!(terminal(reply)["kind"], "stale");
        assert!(drained_packets(reply).is_empty());
    }
    assert!(matches!(
        running_reply.terminal.try_recv(),
        Err(TryRecvError::Empty)
    ));

    let pcm = vec![0.25; SAMPLES_PER_FRAME];
    jobs.active
        .get_mut(&StreamId(7))
        .unwrap()
        .reply
        .packet(&pcm, 1)
        .unwrap();
    complete_live(&mut jobs, completed(7, 1, StopReason::EndOfSpeech));
    assert!(jobs.active.is_empty());
    assert!(!running_cancel.is_cancelled());
    assert_eq!(terminal(&running_reply)["ok"], true);
    assert_eq!(drained_packets(&running_reply).len(), 2);
}

#[test]
fn live_completions_preserve_frame_caps_typed_errors_and_one_terminal_per_stream() {
    let (capped, capped_reply) = job("capped", Duration::ZERO);
    let (peer, peer_reply) = job("peer", Duration::ZERO);
    let peer_cancel = peer.cancellation.clone();
    let mut jobs = LiveJobs {
        active: BTreeMap::from([
            (StreamId(10), activate(capped)),
            (StreamId(11), activate(peer)),
        ]),
        ..Default::default()
    };
    let pcm = vec![0.5; 2 * SAMPLES_PER_FRAME];
    jobs.active
        .get_mut(&StreamId(10))
        .unwrap()
        .reply
        .packet(&pcm, 2)
        .unwrap();
    let completion = completed(10, 2, StopReason::FrameCapReached);
    complete_live(&mut jobs, completion.clone());
    complete_live(&mut jobs, completion);

    let response = terminal(&capped_reply);
    assert_eq!(response["ok"], true);
    assert_eq!(response["language"], "french");
    assert_eq!(response["math_mode"], process_math_mode());
    assert_eq!(response["frames"], 2);
    assert_eq!(response["frame_limit"], 2);
    assert_eq!(response["stop_reason"], "frame_cap_reached");
    assert_eq!(response["samples"], 2 * SAMPLES_PER_FRAME);
    assert_eq!(response["prepared_token_count"], 19);
    assert_eq!(response["ttfa_ms"], 17);
    let packets = drained_packets(&capped_reply);
    assert_eq!(packets.len(), 2);
    assert!(matches!(&packets[1], Outbound::Packet { pcm: actual, frames: 2 } if actual == &pcm));
    assert_eq!(jobs.active.len(), 1);
    assert!(!peer_cancel.is_cancelled());

    complete_live(
        &mut jobs,
        LivePcmCompletion {
            stream_id: StreamId(11),
            result: Err(EngineError::BudgetExceeded(EngineStage::Synthesis)),
            packet_count: 0,
            sample_count: 0,
        },
    );
    let response = terminal(&peer_reply);
    assert_eq!(response["ok"], false);
    assert_eq!(response["kind"], "synthesis");
    assert_eq!(response["exit_code"], 5);
    assert_eq!(drained_packets(&peer_reply).len(), 1);
    assert!(jobs.active.is_empty());
}

#[test]
fn saturated_output_keeps_its_budget_error_and_does_not_cancel_a_healthy_stream() {
    let (slow, slow_reply) = job("slow consumer", Duration::ZERO);
    let slow_cancel = slow.cancellation.clone();
    let (healthy, healthy_reply) = job("healthy consumer", Duration::ZERO);
    let healthy_cancel = healthy.cancellation.clone();
    let mut jobs = LiveJobs {
        active: BTreeMap::from([
            (StreamId(20), activate(slow)),
            (StreamId(21), activate(healthy)),
        ]),
        ..Default::default()
    };
    let pcm = vec![-0.25; SAMPLES_PER_FRAME];
    let mut accepted = 0;
    let mut saturated = false;
    for _ in 0..16 {
        match jobs
            .active
            .get_mut(&StreamId(20))
            .unwrap()
            .reply
            .packet(&pcm, 1)
        {
            Ok(()) => accepted += 1,
            Err(FttsError::BudgetTimeout(_)) => {
                saturated = true;
                break;
            }
            Err(error) => panic!("unexpected queue error: {error}"),
        }
    }
    assert!(saturated);
    assert!(accepted > 0);
    assert!(slow_cancel.is_cancelled());
    assert!(!healthy_cancel.is_cancelled());

    // Core can observe the cancellation first; the sink must retain the cause.
    complete_live(
        &mut jobs,
        LivePcmCompletion {
            stream_id: StreamId(20),
            result: Err(EngineError::Cancelled),
            packet_count: accepted as u64,
            sample_count: (accepted * SAMPLES_PER_FRAME) as u64,
        },
    );
    let response = terminal(&slow_reply);
    assert_eq!(response["exit_code"], 5);
    assert!(
        response["message"]
            .as_str()
            .unwrap()
            .contains("output queue is full")
    );
    assert_eq!(drained_packets(&slow_reply).len(), accepted + 1);
    assert_eq!(jobs.active.len(), 1);

    jobs.active
        .get_mut(&StreamId(21))
        .unwrap()
        .reply
        .packet(&pcm, 1)
        .unwrap();
    complete_live(&mut jobs, completed(21, 1, StopReason::EndOfSpeech));
    let response = terminal(&healthy_reply);
    assert_eq!(response["ok"], true);
    assert_eq!(response["samples"], SAMPLES_PER_FRAME);
    assert!(!healthy_cancel.is_cancelled());
    let packets = drained_packets(&healthy_reply);
    assert_eq!(packets.len(), 2);
    assert!(matches!(&packets[1], Outbound::Packet { pcm: actual, frames: 1 } if actual == &pcm));
    assert!(jobs.active.is_empty());
}

struct ToyTrace {
    owner: ThreadId,
    begun: RefCell<Vec<u32>>,
    ended: RefCell<Vec<u32>>,
    generation_cohort: Cell<usize>,
    codec_cohort: Cell<usize>,
}

impl ToyTrace {
    fn new() -> Self {
        Self {
            owner: thread::current().id(),
            begun: RefCell::new(Vec::new()),
            ended: RefCell::new(Vec::new()),
            generation_cohort: Cell::new(0),
            codec_cohort: Cell::new(0),
        }
    }

    fn check_owner(&self) {
        assert_eq!(thread::current().id(), self.owner);
    }
}

struct ToyGenerator {
    trace: Rc<ToyTrace>,
    base: u32,
    next: usize,
    total: usize,
    open: bool,
    cancel_on_append: Option<CancellationToken>,
}

impl FrameGenerator for ToyGenerator {
    fn begin_utterance(
        &mut self,
        prepared: &PreparedText,
        mode: UtteranceStart,
    ) -> Result<(), GenerationError> {
        self.trace.check_owner();
        self.open = mode == UtteranceStart::Continuation;
        self.total = prepared.token_ids.len();
        self.trace.begun.borrow_mut().push(self.base);
        Ok(())
    }

    fn append_text(&mut self, prepared: &PreparedText) -> Result<(), GenerationError> {
        self.trace.check_owner();
        assert!(self.open);
        self.total += prepared.token_ids.len();
        if let Some(cancellation) = &self.cancel_on_append {
            cancellation.cancel();
        }
        Ok(())
    }

    fn finish_text(&mut self) -> Result<(), GenerationError> {
        self.trace.check_owner();
        assert!(self.open);
        self.open = false;
        Ok(())
    }

    fn next_frame(&mut self) -> Result<FrameStep, GenerationError> {
        self.trace.check_owner();
        if self.next == self.total {
            return Ok(if self.open {
                FrameStep::AwaitingText
            } else {
                FrameStep::Finished
            });
        }
        let code = self.base + self.next as u32;
        self.next += 1;
        Ok(FrameStep::Frame(CodeFrame { codes: vec![code] }))
    }

    fn next_frames(
        generators: &mut [&mut Self],
        outputs: &mut [Result<FrameStep, GenerationError>],
    ) {
        if let Some(first) = generators.first() {
            first.trace.check_owner();
            first
                .trace
                .generation_cohort
                .set(first.trace.generation_cohort.get().max(generators.len()));
        }
        for (generator, output) in generators.iter_mut().zip(outputs) {
            *output = generator.next_frame();
        }
    }

    fn next_frames_with_checkpoints(
        generators: &mut [&mut Self],
        checkpoints: &[ftts_core::WorkCheckpoint<'_>],
        outputs: &mut [Result<FrameStep, EngineError>],
    ) {
        if let Some(first) = generators.first() {
            first.trace.check_owner();
            first
                .trace
                .generation_cohort
                .set(first.trace.generation_cohort.get().max(generators.len()));
        }
        for ((generator, checkpoint), output) in generators.iter_mut().zip(checkpoints).zip(outputs)
        {
            let _scope = checkpoint.scope();
            *output = generator.next_frame_with_checkpoint(&|| checkpoint.check());
        }
    }
}

struct ToyDecoder {
    trace: Rc<ToyTrace>,
    base: u32,
}

impl CodecDecoder for ToyDecoder {
    fn codes_per_frame(&self) -> usize {
        self.trace.check_owner();
        1
    }

    fn begin_utterance(
        &mut self,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.trace.check_owner();
        checkpoint()
    }

    fn decode_packet(
        &mut self,
        codes: &[u32],
        frames: usize,
        output: &mut Vec<f32>,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.trace.check_owner();
        checkpoint()?;
        assert_eq!(codes.len(), frames);
        output.clear();
        for &code in codes {
            output.extend(std::iter::repeat_n(code as f32, SAMPLES_PER_FRAME));
        }
        checkpoint()
    }

    fn decode_packets(
        packets: &mut [CodecPacket<'_, Self>],
        outputs: &mut [Result<(), EngineError>],
    ) {
        if let Some(first) = packets.first() {
            first.decoder.trace.check_owner();
            first
                .decoder
                .trace
                .codec_cohort
                .set(first.decoder.trace.codec_cohort.get().max(packets.len()));
        }
        for (packet, output) in packets.iter_mut().zip(outputs) {
            let _scope = packet.checkpoint.scope();
            *output =
                packet
                    .decoder
                    .decode_packet(packet.codes, packet.frames, packet.output, &|| {
                        packet.checkpoint.check()
                    });
        }
    }

    fn end_utterance(&mut self) {
        self.trace.check_owner();
        self.trace.ended.borrow_mut().push(self.base);
    }
}

/// Only the model adapter is replaced: the production owner loop, core lease,
/// live scheduler, admission, codec packets, cancellation and reply queues are real.
struct ToySession<'a> {
    inner: LivePcmSession<'a, ToyGenerator, ToyDecoder>,
    trace: Rc<ToyTrace>,
    injection: Option<(mpsc::SyncSender<Job>, Vec<Job>)>,
    cancel_after_step: Option<(usize, CancellationToken)>,
    steps: usize,
    admission_steps: Vec<usize>,
    admitted: Vec<(StreamId, u32, usize)>,
    completion_order: Vec<StreamId>,
    // Models transient aggregate memory pressure in the native preflight.
    memory_slots: usize,
    control_injection: Option<(usize, control::Sender, Vec<control::Command>)>,
    cancel_on_append: Option<CancellationToken>,
}

impl<'a> ToySession<'a> {
    fn new(engine: &'a TtsEngine, streams: usize) -> Self {
        Self {
            inner: engine
                .live_pcm_session(BatchSchedulerConfig {
                    max_admitted_streams: streams,
                    policy: BatchingPolicy::Throughput {
                        max_batch_size: streams,
                        queue_delay: Duration::ZERO,
                    },
                    ..Default::default()
                })
                .unwrap(),
            trace: Rc::new(ToyTrace::new()),
            injection: None,
            cancel_after_step: None,
            steps: 0,
            admission_steps: Vec::new(),
            admitted: Vec::new(),
            completion_order: Vec::new(),
            memory_slots: streams,
            control_injection: None,
            cancel_on_append: None,
        }
    }
}

impl LiveSession for ToySession<'_> {
    fn try_admit(
        &mut self,
        request: &synth::BatchSynthesisRequest<'_>,
        start_mode: UtteranceStart,
        before_prefill: impl FnOnce() -> Result<(), FttsError>,
    ) -> Result<Option<StreamId>, FttsError> {
        self.trace.check_owner();
        self.admission_steps.push(self.steps);
        if self.inner.stream_count() >= self.memory_slots {
            return Ok(None);
        }
        before_prefill()?;
        let base = u32::try_from(request.seed).unwrap();
        let previous_rows = self.inner.stream_count();
        let id = self
            .inner
            .admit(LivePcmRequest {
                prepared: PreparedText::new(
                    vec![base; request.request.text.parse().unwrap()],
                    NormalizationTrace {
                        mode: NormalizationMode::Verbatim,
                        unicode_version: "fixture".into(),
                        changes: Vec::new(),
                    },
                ),
                generator: ToyGenerator {
                    trace: Rc::clone(&self.trace),
                    base,
                    next: 0,
                    total: 0,
                    open: false,
                    cancel_on_append: self.cancel_on_append.clone(),
                },
                decoder: ToyDecoder {
                    trace: Rc::clone(&self.trace),
                    base,
                },
                cancellation: request.cancellation.clone(),
                packet_frames: request.packet_frames,
                start_mode,
            })
            .map_err(synth::engine_error)?;
        self.admitted.push((id, base, previous_rows));
        Ok(Some(id))
    }

    fn append_prepared(
        &mut self,
        id: StreamId,
        prepared: &PreparedText,
    ) -> Result<usize, FttsError> {
        self.inner
            .append_text(id, prepared)
            .map_err(synth::engine_error)?;
        Ok(prepared.token_ids.len())
    }

    fn finish_text(&mut self, id: StreamId) -> Result<(), FttsError> {
        self.inner.finish_text(id).map_err(synth::engine_error)
    }

    fn stream_prepared_token_count(&self, id: StreamId) -> Option<u64> {
        self.inner.stream_prepared_token_count(id)
    }

    fn stream_status(&self, id: StreamId) -> Option<StreamStatus> {
        self.inner.stream_status(id)
    }

    fn step(
        &mut self,
        consume: &mut LivePacketCallback<'_>,
    ) -> Result<Vec<LivePcmCompletion>, FttsError> {
        self.trace.check_owner();
        self.steps += 1;
        let mut delivered = false;
        let completed = self
            .inner
            .step(|id, pcm, frames| {
                self.trace.check_owner();
                consume(id, pcm, frames)?;
                delivered = true;
                Ok(())
            })
            .map_err(synth::engine_error)?;
        self.completion_order
            .extend(completed.iter().map(|row| row.stream_id));
        if delivered && let Some((inbox, arriving)) = self.injection.take() {
            assert!(
                !self.inner.is_empty(),
                "late arrival must overlap the first request"
            );
            for job in arriving {
                inbox.try_send(job).unwrap();
            }
            // Drop the last sender while rows remain active: they must still drain.
        }
        if self
            .cancel_after_step
            .as_ref()
            .is_some_and(|(step, _)| *step == self.steps)
        {
            self.cancel_after_step.take().unwrap().1.cancel();
        }
        if self
            .control_injection
            .as_ref()
            .is_some_and(|(step, _, _)| *step == self.steps)
        {
            let (_, sender, commands) = self.control_injection.take().unwrap();
            for command in commands {
                sender.command(command).unwrap();
            }
        }
        Ok(completed)
    }

    fn cancel(&mut self, id: StreamId) -> Option<LivePcmCompletion> {
        self.trace.check_owner();
        let completed = self.inner.cancel(id);
        if let Some(row) = &completed {
            self.completion_order.push(row.stream_id);
        }
        completed
    }

    fn stream_count(&self) -> usize {
        self.inner.stream_count()
    }
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}

fn toy_engine() -> TtsEngine {
    TtsEngine::new(EngineConfig {
        synthesis_stage_budget: Duration::from_secs(30),
        synthesis_frame_budget: Duration::from_secs(1),
        admission: AdmissionPolicy {
            budget_bytes: 128 * 1024 * 1024,
            max_new_tokens: 32,
            heuristic_eos_backstop: false,
            weights_resident_bytes: 1024,
            ..Default::default()
        },
        ..Default::default()
    })
    .unwrap()
}

fn toy_serving_config(streams: usize) -> ServingConfig {
    ServingConfig {
        max_streams: streams,
        max_connections: 4,
        queue_delay: Duration::ZERO,
        queue_timeout: Duration::from_secs(60),
    }
}

fn accepted_pcm(receiver: &ReplyReceiver) -> Vec<f32> {
    drained_packets(receiver)
        .into_iter()
        .flat_map(|packet| match packet {
            Outbound::Begin { .. } | Outbound::Control(_) => Vec::new(),
            Outbound::Packet { pcm, frames } => {
                assert_eq!(pcm.len(), frames * SAMPLES_PER_FRAME);
                pcm
            }
        })
        .collect()
}

fn expected_pcm(base: u32, frames: usize) -> Vec<f32> {
    (0..frames)
        .flat_map(|frame| std::iter::repeat_n((base + frame as u32) as f32, SAMPLES_PER_FRAME))
        .collect()
}

#[test]
fn real_live_scheduler_admits_late_arrivals_and_drains_after_the_input_channel_closes() {
    let engine = toy_engine();
    let mut session = ToySession::new(&engine, 2);
    let (mut first, first_reply) = job("8", Duration::ZERO);
    first.request.seed = 10;
    let (mut later, later_reply) = job("2", Duration::ZERO);
    later.request.seed = 50;
    let (inbox, receiver) = mpsc::sync_channel(4);
    session.injection = Some((inbox, vec![later]));
    let mut jobs = LiveJobs {
        pending: VecDeque::from([QueuedJob::new(first, false)]),
        ..Default::default()
    };
    drive_live(
        &mut session,
        &mut jobs,
        &receiver,
        Duration::ZERO,
        toy_serving_config(2),
        &Shared::default(),
        &[0; 32],
        || false,
    )
    .unwrap();

    assert_eq!(session.admitted.len(), 2);
    assert_eq!(
        session.admitted[1].2, 1,
        "later request joins an active row"
    );
    assert_eq!(
        session.completion_order,
        [session.admitted[1].0, session.admitted[0].0]
    );
    assert!(session.trace.generation_cohort.get() >= 2);
    assert!(session.trace.codec_cohort.get() >= 2);
    assert_eq!(*session.trace.begun.borrow(), [10, 50]);
    assert_eq!(session.trace.ended.borrow().len(), 2);
    assert_eq!(accepted_pcm(&first_reply), expected_pcm(10, 8));
    assert_eq!(accepted_pcm(&later_reply), expected_pcm(50, 2));
    assert_eq!(terminal(&first_reply)["stop_reason"], "end_of_speech");
    assert_eq!(terminal(&later_reply)["frames"], 2);
    assert!(jobs.active.is_empty());
    assert!(session.inner.is_empty());
    assert_eq!(session.inner.reserved_memory_bytes(), 0);
}

#[test]
fn real_live_scheduler_isolates_cancelled_and_saturated_rows_while_a_peer_finishes() {
    let engine = toy_engine();
    let mut session = ToySession::new(&engine, 3);
    let (mut slow, slow_reply) = job_with_packet("20", Duration::ZERO, 1);
    slow.request.seed = 100;
    let slow_cancel = slow.cancellation.clone();
    let (mut healthy, healthy_reply) = job("12", Duration::ZERO);
    healthy.request.seed = 200;
    let healthy_cancel = healthy.cancellation.clone();
    let (mut cancelled, cancelled_reply) = job("20", Duration::ZERO);
    cancelled.request.seed = 300;
    session.cancel_after_step = Some((2, cancelled.cancellation.clone()));
    let (inbox, receiver) = mpsc::sync_channel(4);
    drop(inbox);
    let mut jobs = LiveJobs {
        pending: [slow, healthy, cancelled]
            .into_iter()
            .map(|job| QueuedJob::new(job, false))
            .collect(),
        ..Default::default()
    };
    drive_live(
        &mut session,
        &mut jobs,
        &receiver,
        Duration::ZERO,
        toy_serving_config(3),
        &Shared::default(),
        &[0; 32],
        || false,
    )
    .unwrap();

    assert!(slow_cancel.is_cancelled());
    assert!(!healthy_cancel.is_cancelled());
    assert_eq!(terminal(&slow_reply)["exit_code"], 5);
    assert_eq!(terminal(&cancelled_reply)["exit_code"], 6);
    let healthy_result = terminal(&healthy_reply);
    assert_eq!(healthy_result["ok"], true);
    assert_eq!(healthy_result["frames"], 12);
    assert_eq!(healthy_result["stop_reason"], "end_of_speech");
    assert_eq!(accepted_pcm(&healthy_reply), expected_pcm(200, 12));
    assert_eq!(accepted_pcm(&cancelled_reply), expected_pcm(300, 2));
    let slow_pcm = accepted_pcm(&slow_reply);
    assert!(!slow_pcm.is_empty());
    assert!(slow_pcm.len() < 20 * SAMPLES_PER_FRAME);
    assert_eq!(
        slow_pcm,
        expected_pcm(100, slow_pcm.len() / SAMPLES_PER_FRAME)
    );
    assert_eq!(
        session.completion_order.last(),
        Some(&session.admitted[1].0)
    );
    assert_eq!(session.trace.generation_cohort.get(), 3);
    assert_eq!(session.admission_steps, [0, 0, 0]);
    assert_eq!(session.trace.ended.borrow().len(), 3);
    assert!(jobs.active.is_empty());
    assert_eq!(session.inner.reserved_memory_bytes(), 0);
}

#[test]
fn active_audio_advances_between_prefills_from_a_full_arrival_burst() {
    let engine = toy_engine();
    let mut session = ToySession::new(&engine, 32);
    let (mut first, first_reply) = job_with_packet("24", Duration::ZERO, 4);
    first.request.seed = 10;
    let mut arrivals = Vec::new();
    let mut replies = Vec::new();
    for seed in 50..81 {
        let (mut arriving, reply) = job("2", Duration::ZERO);
        arriving.request.seed = seed;
        arrivals.push(arriving);
        replies.push((seed as u32, reply));
    }
    let (inbox, receiver) = mpsc::sync_channel(32);
    session.injection = Some((inbox, arrivals));
    let mut jobs = LiveJobs {
        pending: VecDeque::from([QueuedJob::new(first, false)]),
        ..Default::default()
    };
    drive_live(
        &mut session,
        &mut jobs,
        &receiver,
        Duration::ZERO,
        ServingConfig {
            max_connections: 32,
            ..toy_serving_config(32)
        },
        &Shared::default(),
        &[0; 32],
        || false,
    )
    .unwrap();

    assert_eq!(session.admitted.len(), 32);
    assert_eq!(session.admission_steps.len(), 32);
    assert_eq!(session.admission_steps[0], 0);
    assert_eq!(session.admission_steps[1], 4);
    assert!(
        session.admission_steps[1..]
            .windows(2)
            .all(|steps| steps[0] < steps[1]),
        "every late prefill must leave an audio quantum before the next arrival"
    );
    assert!(session.trace.generation_cohort.get() >= 2);
    assert!(session.trace.codec_cohort.get() >= 2);
    assert_eq!(accepted_pcm(&first_reply), expected_pcm(10, 24));
    assert_eq!(terminal(&first_reply)["ok"], true);
    for (seed, reply) in replies {
        assert_eq!(accepted_pcm(&reply), expected_pcm(seed, 2));
        assert_eq!(terminal(&reply)["ok"], true);
    }
    assert_eq!(session.trace.ended.borrow().len(), 32);
    assert!(jobs.active.is_empty());
    assert!(jobs.pending.is_empty());
    assert_eq!(session.inner.reserved_memory_bytes(), 0);
}

#[test]
fn refused_arrivals_spend_the_active_quantum_admission_budget() {
    let engine = toy_engine();
    let mut session = ToySession::new(&engine, 4);
    let (mut first, first_reply) = job("12", Duration::ZERO);
    first.request.seed = 10;
    let mut arrivals = Vec::new();
    let mut refused_replies = Vec::new();
    for seed in 100..103 {
        // The real core rejects this prompt before generator/codec initialization.
        let (mut refused, reply) = job("32768", Duration::ZERO);
        refused.request.seed = seed;
        arrivals.push(refused);
        refused_replies.push(reply);
    }
    let (mut healthy, healthy_reply) = job("2", Duration::ZERO);
    healthy.request.seed = 50;
    arrivals.push(healthy);
    let (inbox, receiver) = mpsc::sync_channel(8);
    session.injection = Some((inbox, arrivals));
    let mut jobs = LiveJobs {
        pending: VecDeque::from([QueuedJob::new(first, false)]),
        ..Default::default()
    };
    drive_live(
        &mut session,
        &mut jobs,
        &receiver,
        Duration::ZERO,
        ServingConfig {
            max_connections: 8,
            ..toy_serving_config(4)
        },
        &Shared::default(),
        &[0; 32],
        || false,
    )
    .unwrap();

    assert_eq!(session.admission_steps, [0, 2, 3, 4, 5]);
    assert_eq!(*session.trace.begun.borrow(), [10, 50]);
    assert_eq!(session.trace.ended.borrow().len(), 2);
    assert_eq!(accepted_pcm(&first_reply), expected_pcm(10, 12));
    assert_eq!(terminal(&first_reply)["ok"], true);
    assert_eq!(accepted_pcm(&healthy_reply), expected_pcm(50, 2));
    assert_eq!(terminal(&healthy_reply)["ok"], true);
    for reply in refused_replies {
        assert!(accepted_pcm(&reply).is_empty());
        assert_eq!(terminal(&reply)["exit_code"], 5);
    }
    assert!(jobs.active.is_empty());
    assert!(jobs.pending.is_empty());
    assert_eq!(session.inner.reserved_memory_bytes(), 0);
}

fn talk_job(text: &str, live_text: bool) -> (Job, ReplyReceiver, control::Sender) {
    let (mut job, reply) = job_with_packet(text, Duration::ZERO, 1);
    let (sender, inbox) = control::channel();
    job.request.talk = true;
    job.request.live_text = live_text;
    job.request.tokenizer_sha256 = Some("00".repeat(32));
    job.reply.mark_talk();
    job.controls = Some(inbox);
    (job, reply, sender)
}

#[test]
fn memory_deferred_finite_and_ongoing_requests_resume_in_fifo_order_after_retirement() {
    let engine = toy_engine();
    let mut session = ToySession::new(&engine, 3);
    session.memory_slots = 1;
    let (mut first, first_reply) = job("6", Duration::ZERO);
    first.request.seed = 10;
    let (mut ongoing, ongoing_reply, controls) = talk_job("2", true);
    ongoing.request.seed = 50;
    controls
        .command(control::Command::Finish { sequence: 1 })
        .unwrap();
    let (mut last, last_reply) = job("3", Duration::ZERO);
    last.request.seed = 90;
    let (inbox, receiver) = mpsc::sync_channel(3);
    for job in [first, ongoing, last] {
        inbox.send(job).unwrap();
    }
    drop(inbox);

    drive_live(
        &mut session,
        &mut LiveJobs::default(),
        &receiver,
        Duration::ZERO,
        toy_serving_config(3),
        &Shared::default(),
        &[0; 32],
        || false,
    )
    .unwrap();

    assert_eq!(*session.trace.begun.borrow(), [10, 50, 90]);
    // Each waiting head is tried once under pressure and once after retirement.
    assert_eq!(session.admission_steps.len(), 5);
    assert_eq!(&session.admission_steps[..2], &[0, 0]);
    assert!(session.admission_steps[2] >= 6);
    assert_eq!(session.admission_steps[2], session.admission_steps[3]);
    assert!(session.admission_steps[4] > session.admission_steps[3]);
    assert_eq!(terminal(&first_reply)["ok"], true);
    assert_eq!(accepted_pcm(&first_reply), expected_pcm(10, 6));
    assert_eq!(terminal(&ongoing_reply)["utterance_start"], "continuation");
    assert_eq!(accepted_pcm(&ongoing_reply), expected_pcm(50, 2));
    assert_eq!(terminal(&last_reply)["ok"], true);
    assert_eq!(accepted_pcm(&last_reply), expected_pcm(90, 3));
    assert_eq!(session.inner.reserved_memory_bytes(), 0);
}

#[test]
fn cancellation_of_a_deferred_request_sends_no_begin_and_unblocks_its_successor() {
    let engine = toy_engine();
    let mut session = ToySession::new(&engine, 3);
    session.memory_slots = 1;
    let (first, first_reply) = job("6", Duration::ZERO);
    let (waiting, waiting_reply) = job("3", Duration::ZERO);
    session.cancel_after_step = Some((1, waiting.cancellation.clone()));
    let (later, later_reply) = job("2", Duration::ZERO);
    let (inbox, receiver) = mpsc::sync_channel(3);
    for job in [first, waiting, later] {
        inbox.send(job).unwrap();
    }
    drop(inbox);

    drive_live(
        &mut session,
        &mut LiveJobs::default(),
        &receiver,
        Duration::ZERO,
        toy_serving_config(3),
        &Shared::default(),
        &[0; 32],
        || false,
    )
    .unwrap();

    assert_eq!(terminal(&waiting_reply)["exit_code"], 6);
    assert!(drained_packets(&waiting_reply).is_empty());
    assert_eq!(&session.admission_steps[..3], &[0, 0, 1]);
    assert_eq!(session.admission_steps.len(), 4);
    assert_eq!(terminal(&first_reply)["ok"], true);
    assert_eq!(accepted_pcm(&first_reply), expected_pcm(27, 6));
    assert_eq!(terminal(&later_reply)["ok"], true);
    assert_eq!(accepted_pcm(&later_reply), expected_pcm(27, 2));
}

#[test]
fn ongoing_text_resumes_the_same_native_row_and_receipts_precede_its_audio() {
    for streams in [1, 2] {
        let engine = toy_engine();
        let mut session = ToySession::new(&engine, streams);
        let (mut ongoing, ongoing_reply, controls) = talk_job("1", true);
        ongoing.request.seed = 10;
        session.control_injection = Some((
            2,
            controls,
            vec![
                control::Command::Append {
                    sequence: 1,
                    token_ids: vec![11, 12, 13],
                },
                control::Command::Finish { sequence: 2 },
            ],
        ));
        let (mut peer, peer_reply) = job("3", Duration::ZERO);
        peer.request.seed = 50;
        let (inbox, receiver) = mpsc::sync_channel(4);
        if streams > 1 {
            inbox.send(peer).unwrap();
        }
        drop(inbox);
        let mut jobs = LiveJobs {
            pending: VecDeque::from([QueuedJob::new(ongoing, false)]),
            ..Default::default()
        };
        drive_live(
            &mut session,
            &mut jobs,
            &receiver,
            Duration::ZERO,
            toy_serving_config(streams),
            &Shared::default(),
            &[0; 32],
            || false,
        )
        .unwrap();
        let response = terminal(&ongoing_reply);
        assert_eq!(response["ok"], true);
        assert_eq!(response["utterance_start"], "continuation");
        assert_eq!(response["prepared_token_count"], 4);
        assert_eq!(response["accepted_append_tokens"], 3);
        assert_eq!(response["frames"], 4);
        let packets = drained_packets(&ongoing_reply);
        assert!(matches!(
            packets.first(),
            Some(Outbound::Begin {
                live_text: Some(true),
                ..
            })
        ));
        assert!(
            matches!(&packets[1], Outbound::Packet {pcm, frames:1} if pcm == &expected_pcm(10,1))
        );
        assert!(
            matches!(&packets[2], Outbound::Control(receipt) if receipt["event"] == "text_append_accepted" && receipt["sequence"] == 1 && receipt["added_tokens"] == 3)
        );
        let actual: Vec<_> = packets
            .iter()
            .filter_map(|packet| match packet {
                Outbound::Packet { pcm, .. } => Some(pcm.as_slice()),
                _ => None,
            })
            .flatten()
            .copied()
            .collect();
        assert_eq!(actual, expected_pcm(10, 4));
        assert!(packets.iter().any(|packet| matches!(packet, Outbound::Control(receipt) if receipt["event"] == "text_finished" && receipt["sequence"] == 2)));
        assert_eq!(
            session
                .trace
                .begun
                .borrow()
                .iter()
                .filter(|&&base| base == 10)
                .count(),
            1,
            "append must not prefill a fresh utterance"
        );
        if streams > 1 {
            assert_eq!(terminal(&peer_reply)["ok"], true);
            assert_eq!(accepted_pcm(&peer_reply), expected_pcm(50, 3));
        }
        assert!(jobs.active.is_empty());
        assert_eq!(session.inner.reserved_memory_bytes(), 0);
    }
}

#[test]
fn text_rejection_is_acknowledged_without_losing_prior_audio_or_another_row() {
    let engine = toy_engine();
    let mut session = ToySession::new(&engine, 2);
    let (ongoing, ongoing_reply, controls) = talk_job("1", true);
    session.control_injection = Some((
        2,
        controls,
        vec![
            control::Command::Append {
                sequence: 1,
                token_ids: vec![1; 32768],
            },
            control::Command::Finish { sequence: 2 },
        ],
    ));
    let (peer, peer_reply) = job("3", Duration::ZERO);
    let (inbox, receiver) = mpsc::sync_channel(2);
    inbox.send(peer).unwrap();
    drop(inbox);
    let mut jobs = LiveJobs {
        pending: VecDeque::from([QueuedJob::new(ongoing, false)]),
        ..Default::default()
    };
    drive_live(
        &mut session,
        &mut jobs,
        &receiver,
        Duration::ZERO,
        toy_serving_config(2),
        &Shared::default(),
        &[0; 32],
        || false,
    )
    .unwrap();
    assert_eq!(terminal(&ongoing_reply)["prepared_token_count"], 1);
    let packets = drained_packets(&ongoing_reply);
    assert!(packets.iter().any(|packet| matches!(packet, Outbound::Control(receipt) if receipt["event"] == "text_append_rejected" && receipt["requested_tokens"] == 32768 && receipt["exit_code"] == 5)));
    assert!(packets.iter().any(
        |packet| matches!(packet, Outbound::Control(receipt) if receipt["event"] == "text_finished")
    ));
    assert!(!packets.iter().any(|packet| matches!(packet, Outbound::Control(receipt) if receipt["event"] == "text_append_accepted")));
    assert_eq!(terminal(&peer_reply)["ok"], true);
    assert_eq!(accepted_pcm(&peer_reply), expected_pcm(27, 3));
    assert_eq!(session.inner.reserved_memory_bytes(), 0);
}

#[test]
fn late_native_cancellation_preserves_the_accepted_text_ack_before_terminal() {
    let engine = toy_engine();
    let mut session = ToySession::new(&engine, 2);
    let (ongoing, ongoing_reply, controls) = talk_job("2", true);
    session.cancel_on_append = Some(ongoing.cancellation.clone());
    session.control_injection = Some((
        1,
        controls,
        vec![control::Command::Append {
            sequence: 1,
            token_ids: vec![1, 2, 3],
        }],
    ));
    let (peer, peer_reply) = job("3", Duration::ZERO);
    let (inbox, receiver) = mpsc::sync_channel(2);
    inbox.send(peer).unwrap();
    drop(inbox);
    let mut jobs = LiveJobs {
        pending: VecDeque::from([QueuedJob::new(ongoing, false)]),
        ..Default::default()
    };
    drive_live(
        &mut session,
        &mut jobs,
        &receiver,
        Duration::ZERO,
        toy_serving_config(2),
        &Shared::default(),
        &[0; 32],
        || false,
    )
    .unwrap();
    let cancelled = terminal(&ongoing_reply);
    assert_eq!(cancelled["exit_code"], 6);
    assert_eq!(cancelled["accepted_append_tokens"], 3);
    let packets = drained_packets(&ongoing_reply);
    assert_eq!(packets.len(), 3);
    assert!(matches!(&packets[1], Outbound::Packet { frames: 1, .. }));
    assert!(
        matches!(&packets[2], Outbound::Control(receipt) if receipt["event"] == "text_append_accepted" && receipt["added_tokens"] == 3)
    );
    assert_eq!(terminal(&peer_reply)["ok"], true);
    assert_eq!(accepted_pcm(&peer_reply), expected_pcm(27, 3));
    assert!(jobs.active.is_empty());
    assert_eq!(session.inner.reserved_memory_bytes(), 0);
}

#[test]
fn tokenizer_mismatch_and_control_failure_are_refused_before_native_admission() {
    let engine = toy_engine();
    let mut session = ToySession::new(&engine, 2);
    let (mut mismatched, mismatched_reply, _controls) = talk_job("1", true);
    mismatched.request.tokenizer_sha256 = Some("ff".repeat(32));
    let (broken, broken_reply, broken_controls) = talk_job("1", true);
    broken_controls.fail(
        FttsError::Input("invalid control fixture".into()),
        &broken.cancellation,
    );
    let (healthy, healthy_reply) = job("2", Duration::ZERO);
    let (inbox, receiver) = mpsc::sync_channel(3);
    drop(inbox);
    let mut jobs = LiveJobs {
        pending: [mismatched, broken, healthy]
            .into_iter()
            .map(|job| QueuedJob::new(job, false))
            .collect(),
        ..Default::default()
    };
    drive_live(
        &mut session,
        &mut jobs,
        &receiver,
        Duration::ZERO,
        toy_serving_config(2),
        &Shared::default(),
        &[0; 32],
        || false,
    )
    .unwrap();
    assert_eq!(terminal(&mismatched_reply)["exit_code"], 4);
    assert_eq!(terminal(&broken_reply)["exit_code"], 4);
    assert!(drained_packets(&mismatched_reply).is_empty());
    assert!(drained_packets(&broken_reply).is_empty());
    assert_eq!(session.admitted.len(), 1);
    assert_eq!(terminal(&healthy_reply)["ok"], true);
    assert_eq!(accepted_pcm(&healthy_reply), expected_pcm(27, 2));
}

#[test]
fn saturated_audio_waits_for_a_receipt_slot_before_accepting_more_text() {
    let engine = toy_engine();
    let mut session = ToySession::new(&engine, 1);
    let (job, reply, controls) = talk_job("1", true);
    let id = session
        .try_admit(
            &synth::BatchSynthesisRequest {
                request: &job.request.synthesis,
                voice: &job.request.voice,
                seed: job.request.seed,
                cancellation: job.cancellation.clone(),
                packet_frames: 1,
            },
            UtteranceStart::Continuation,
            || Ok(()),
        )
        .unwrap()
        .unwrap();
    let mut active = activate(job);
    while active.reply.control_ready() {
        active
            .reply
            .packet(&vec![0.0; SAMPLES_PER_FRAME], 1)
            .unwrap();
    }
    controls
        .command(control::Command::Append {
            sequence: 1,
            token_ids: vec![2, 3],
        })
        .unwrap();
    let mut jobs = LiveJobs {
        active: BTreeMap::from([(id, active)]),
        ..Default::default()
    };
    apply_controls(&mut session, &mut jobs);
    assert_eq!(session.stream_prepared_token_count(id), Some(1));
    assert!(!jobs.active[&id].cancellation.is_cancelled());
    assert!(matches!(
        reply.packets.try_recv(),
        Ok(Outbound::Begin { .. })
    ));
    apply_controls(&mut session, &mut jobs);
    assert_eq!(session.stream_prepared_token_count(id), Some(3));
    let packets: Vec<_> = reply.packets.try_iter().collect();
    assert!(
        matches!(packets.last(),Some(Outbound::Control(receipt)) if receipt["event"] == "text_append_accepted" && receipt["added_tokens"] == 2)
    );
    assert!(session.cancel(id).is_some());
}

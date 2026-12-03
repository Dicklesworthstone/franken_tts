//! Dynamic native Qwen requests under one engine lease and one compute owner.
//!
//! The context holds only borrowed weight descriptors and an empty text table.
//! Each admitted generator owns its sparse text rows; each ICL decoder owns its
//! reference codes. Retiring a request releases these inputs with its KV and
//! codec state, without keeping a history or leaking a request-lifetime borrow.

use ftts_core::admission::{AdmissionPlan, AdmissionPolicy, AdmissionRejection};
use ftts_core::batching::{BatchSchedulerConfig, BatchSchedulerMetrics, StreamId, StreamStatus};
use ftts_core::{LivePcmCompletion, LivePcmRequest, LivePcmSession};
use ftts_model_qwen::microdecoder::LayerWeights;
use ftts_model_qwen::streaming::QwenStreamingDecoder;

use super::*;

/// Shared descriptors for dynamically arriving requests on one loaded model.
///
/// Keep the context outside the session it creates. Construction does not gather
/// text rows, initialize the shared int8 route, or allocate per-request KV state.
pub struct QwenLiveContext<'model> {
    model: &'model LoadedModel,
    microdecoder_layers: Vec<LayerWeights<'model>>,
    microdecoder_heads: Vec<&'model [f32]>,
    empty_text: TextEmbeddingTable,
}

impl<'model> QwenLiveContext<'model> {
    #[must_use]
    pub fn new(model: &'model LoadedModel) -> Self {
        Self {
            model,
            microdecoder_layers: model.talker.microdecoder_layer_weights(),
            microdecoder_heads: model.talker.microdecoder_head_slices(),
            empty_text: TextEmbeddingTable::empty(),
        }
    }

    /// Acquire the engine's exclusive inference lease for a live owner loop.
    ///
    /// # Errors
    /// Returns invalid-configuration or busy-engine errors before any request starts.
    pub fn session<'context>(
        &'context self,
        engine: &'context TtsEngine,
        config: BatchSchedulerConfig,
    ) -> Result<QwenLiveSession<'context, 'model>, FttsError> {
        validate_batch_config(0, config)?;
        let inner = engine.live_pcm_session(config).map_err(engine_error)?;
        Ok(QwenLiveSession {
            context: self,
            inner,
            policy: engine.admission_policy(),
            max_streams: config.max_admitted_streams,
        })
    }
}

/// Dynamically admitted native synthesis with independent request state.
///
/// The caller owns arrival queueing and transport threads. Drive this session
/// from one compute owner. PCM callbacks must return promptly: a blocked callback
/// would block its peers. A callback failure retires only the affected request.
/// Each step returns and removes completed requests, including failed/cancelled
/// ones, so finished audio and result histories do not accumulate here.
///
/// Reservations bound configured model payloads, packet buffers and owned ICL
/// reference storage. They are not process-RSS measurements; sparse-row allocator
/// capacity, model temporaries and caller-owned transport queues remain subject
/// to their own bounded/configured policies.
pub struct QwenLiveSession<'context, 'model> {
    context: &'context QwenLiveContext<'model>,
    inner: LivePcmSession<'context, QwenGenerator<'context>, QwenStreamingDecoder<'context>>,
    policy: AdmissionPolicy,
    max_streams: usize,
}

impl<'context, 'model> QwenLiveSession<'context, 'model> {
    /// Inspect one arrival's inference reservation before allocating transport output.
    ///
    /// This returns the same per-stream plan used at admission, including owned
    /// ICL reference capacity. It does not reserve capacity or include existing
    /// streams or caller-retained PCM. A buffered owner must combine those costs
    /// before admission; `admit` repeats the aggregate inference check.
    pub fn admission_plan(
        &self,
        row: &BatchSynthesisRequest<'_>,
    ) -> Result<AdmissionPlan, FttsError> {
        let model = self.context.model;
        prepare_live_text(
            &model.tokenizer,
            row,
            self.policy,
            self.max_streams,
            LiveReservation::default(),
            |frames| model.codec.batch_packet_scratch_bytes(frames),
        )
        .map(|plan| plan.admission)
    }

    /// Admit a fresh x-vector or transcript-backed ICL utterance.
    ///
    /// Input references are needed only for this call. The live row owns every
    /// request-specific value needed after admission, including its cancellation
    /// token. Capacity and aggregate-memory checks run before cold-row gathering,
    /// prompt projection, int8 initialization or generator construction. Core
    /// admission repeats the reservation before prefill and decoder initialization.
    ///
    /// # Errors
    /// Refuses invalid/cancelled input, exhausted capacity, or insufficient modeled
    /// memory without changing existing requests. Model preparation failures affect
    /// only this proposed request.
    pub fn admit(&mut self, row: &BatchSynthesisRequest<'_>) -> Result<StreamId, FttsError> {
        let context: &'context QwenLiveContext<'model> = self.context;
        let model = context.model;
        let current = LiveReservation {
            streams: self.inner.stream_count(),
            bytes: self.inner.reserved_memory_bytes(),
        };
        let mut plan = prepare_live_text(
            &model.tokenizer,
            row,
            self.policy,
            self.max_streams,
            current,
            |frames| model.codec.batch_packet_scratch_bytes(frames),
        )?;
        row.cancellation.checkpoint().map_err(engine_error)?;
        let reference_ids = plan
            .wrapped_reference
            .as_ref()
            .map(|(ids, _)| ftts_model_qwen::prompt::reference_text_ids(ids))
            .transpose()
            .map_err(|error| FttsError::Input(error.to_string()))?
            .unwrap_or_default();
        let ids = TalkerCheckpoint::utterance_text_ids_with_reference(
            &plan.prepared.token_ids,
            reference_ids,
        );
        let table = model
            .talker
            .gather_text_rows(&ids)
            .map_err(checkpoint_error)?;
        row.cancellation.checkpoint().map_err(engine_error)?;
        let prompt = prepare_voice_prompt(
            model,
            &table,
            row.voice,
            row.request.language,
            plan.wrapped_reference.take(),
            None,
        )?;
        let tts_eos = prompt_eos(model, &table, None);
        row.cancellation.checkpoint().map_err(engine_error)?;
        let weights = model.talker.microdecoder_weights(
            &context.microdecoder_layers,
            model.talker.residual_embedding_source(),
            &context.microdecoder_heads,
        );
        let (ids, rows) = table.into_parts();
        let generator = prompt_generator(
            model,
            &context.empty_text,
            weights,
            prompt.mode,
            prompt.header,
            tts_eos,
            prompt.reference,
            row.seed,
        )
        .with_owned_text_rows(ids, rows)
        .map_err(|error| engine_error(EngineError::Generation(error)))?;
        let reference_codes = (!row.voice.is_xvector()).then_some(plan.reference_codes);
        let decoder =
            QwenStreamingDecoder::new_owned(&model.codec, reference_codes).map_err(engine_error)?;
        self.inner
            .admit(LivePcmRequest {
                prepared: plan.prepared,
                generator,
                decoder,
                cancellation: row.cancellation.clone(),
                packet_frames: row.packet_frames,
                start_mode: UtteranceStart::Fresh,
            })
            .map_err(engine_error)
    }

    /// Advance one shared generation/codec cohort and retire its completed rows.
    ///
    /// Returned completions retain core error classes and delivered sample counts.
    /// A successful result must still be checked for `FrameCapReached` truncation.
    /// The caller controls when to wait for new arrivals; this method never waits
    /// for a future request to fill an incomplete cohort.
    ///
    /// # Errors
    /// Returns an error if a previous unwind poisoned this session. Ordinary row
    /// failures are isolated in the returned completions.
    pub fn step(
        &mut self,
        consume_pcm: impl FnMut(StreamId, &[f32], usize) -> Result<(), GenerationError>,
    ) -> Result<Vec<LivePcmCompletion>, FttsError> {
        self.inner.step(consume_pcm).map_err(engine_error)
    }

    /// Retire one request immediately, discarding buffered undelivered PCM.
    pub fn cancel(&mut self, id: StreamId) -> Option<LivePcmCompletion> {
        self.inner.cancel(id)
    }

    #[must_use]
    pub fn stream_count(&self) -> usize {
        self.inner.stream_count()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[must_use]
    pub fn stream_status(&self, id: StreamId) -> Option<StreamStatus> {
        self.inner.stream_status(id)
    }

    #[must_use]
    pub fn stream_admission(&self, id: StreamId) -> Option<AdmissionPlan> {
        self.inner.stream_admission(id)
    }

    /// Current configured payload reservation, with shared weights counted once.
    #[must_use]
    pub fn reserved_memory_bytes(&self) -> u64 {
        self.inner.reserved_memory_bytes()
    }

    #[must_use]
    pub fn metrics(&self) -> &BatchSchedulerMetrics {
        self.inner.metrics()
    }
}

#[derive(Clone, Copy, Default)]
struct LiveReservation {
    streams: usize,
    bytes: u64,
}

fn reservation_overflow(term: &'static str) -> FttsError {
    engine_error(EngineError::ResourceAdmission(
        AdmissionRejection::Overflow { term },
    ))
}

fn add_owned_reference(plan: &mut AdmissionPlan, capacity: usize) -> Result<(), FttsError> {
    let bytes = (capacity as u64)
        .checked_mul(size_of::<u32>() as u64)
        .ok_or_else(|| reservation_overflow("owned live ICL reference"))?;
    let bounded = plan
        .bounded_state_bytes
        .checked_add(bytes)
        .ok_or_else(|| reservation_overflow("owned live ICL reference"))?;
    let total = plan
        .predicted_peak_bytes
        .checked_add(bytes)
        .ok_or_else(|| reservation_overflow("owned live ICL reference"))?;
    plan.bounded_state_bytes = bounded;
    plan.predicted_peak_bytes = total;
    if !plan.fits() {
        return Err(engine_error(EngineError::ResourceAdmission(
            AdmissionRejection::BudgetExceeded { plan: *plan },
        )));
    }
    Ok(())
}

fn require_live_memory(
    current: LiveReservation,
    plan: &AdmissionPlan,
    budget_bytes: u64,
) -> Result<u64, FttsError> {
    // Every row uses this session's immutable engine policy. Existing nonempty
    // reservations therefore already contain the same shared-weight charge.
    let private = plan
        .predicted_peak_bytes
        .checked_sub(plan.weights_resident_bytes)
        .ok_or_else(|| reservation_overflow("live private reservation"))?;
    let shared = if current.streams == 0 {
        plan.weights_resident_bytes
    } else {
        0
    };
    let predicted_peak_bytes = current
        .bytes
        .checked_add(private)
        .and_then(|bytes| bytes.checked_add(shared))
        .ok_or_else(|| reservation_overflow("aggregate live reservation"))?;
    if predicted_peak_bytes > budget_bytes {
        return Err(engine_error(EngineError::BatchResourceAdmission {
            predicted_peak_bytes,
            budget_bytes,
        }));
    }
    Ok(predicted_peak_bytes)
}

fn prepare_live_text(
    tokenizer: &QwenTokenizer,
    row: &BatchSynthesisRequest<'_>,
    policy: AdmissionPolicy,
    max_streams: usize,
    current: LiveReservation,
    codec_scratch_bytes: impl FnOnce(usize) -> u64,
) -> Result<BatchTextPlan, FttsError> {
    row.cancellation.checkpoint().map_err(engine_error)?;
    if current.streams >= max_streams {
        return Err(engine_error(EngineError::Busy));
    }
    // Validate before asking codec geometry to size a potentially hostile packet.
    codec_packet_code_capacity(row.packet_frames)?;
    let mut plan = prepare_batch_text(
        tokenizer,
        row,
        policy,
        codec_scratch_bytes(row.packet_frames),
    )?;
    // The finite-batch facade borrows these codes; a live decoder owns them and
    // reports their exact allocation capacity in its packet scratch reservation.
    add_owned_reference(&mut plan.admission, plan.reference_codes.capacity())?;
    require_live_memory(current, &plan.admission, policy.budget_bytes)?;
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer() -> QwenTokenizer {
        QwenTokenizer::from_files(
            TokenizerFiles {
                vocab_json: r#"{"a":0,"b":1,"Ġ":2,"Ċ":198}"#,
                merges_txt: "#version: 0.2\n",
                tokenizer_config_json: r#"{"added_tokens_decoder":{"151644":{"content":"<|im_start|>"},"151645":{"content":"<|im_end|>"},"77091":{"content":"assistant"}}}"#,
            },
            ftts_model_qwen::tokenizer::TokenizerRegex::Official,
        ).unwrap()
    }

    fn policy() -> AdmissionPolicy {
        AdmissionPolicy {
            max_new_tokens: 8,
            heuristic_eos_backstop: false,
            weights_resident_bytes: 1_000_000,
            ..Default::default()
        }
    }

    #[test]
    fn live_admission_counts_shared_weights_once_and_reuses_retired_capacity() {
        let tokenizer = tokenizer();
        let request = SynthesisRequest::new("ab");
        let voice = VoiceConditioning::XVector(vec![0.25; TALKER_HIDDEN]);
        let row = BatchSynthesisRequest {
            request: &request,
            voice: &voice,
            seed: 7,
            cancellation: CancellationToken::new(),
            packet_frames: 2,
        };
        let first = prepare_live_text(
            &tokenizer,
            &row,
            policy(),
            2,
            LiveReservation::default(),
            |_| 4096,
        )
        .unwrap()
        .admission;
        let exact = first.predicted_peak_bytes * 2 - first.weights_resident_bytes;
        let current = LiveReservation {
            streams: 1,
            bytes: first.predicted_peak_bytes,
        };
        let bounded = AdmissionPolicy {
            budget_bytes: exact,
            ..policy()
        };
        let second = prepare_live_text(&tokenizer, &row, bounded, 2, current, |_| 4096)
            .unwrap()
            .admission;
        assert_eq!(require_live_memory(current, &second, exact).unwrap(), exact);
        assert!(matches!(
            prepare_live_text(
                &tokenizer,
                &row,
                AdmissionPolicy {
                    budget_bytes: exact - 1,
                    ..bounded
                },
                2,
                current,
                |_| 4096,
            ),
            Err(FttsError::BudgetTimeout(_))
        ));
        // Once the core session retires the prior row, its reservation is gone.
        assert!(
            prepare_live_text(
                &tokenizer,
                &row,
                AdmissionPolicy {
                    budget_bytes: first.predicted_peak_bytes,
                    ..bounded
                },
                2,
                LiveReservation::default(),
                |_| 4096,
            )
            .is_ok()
        );
    }

    #[test]
    fn live_icl_preflight_reserves_the_owned_reference_before_model_setup() {
        let tokenizer = tokenizer();
        let request = SynthesisRequest::new("a");
        let voice = VoiceConditioning::Icl {
            transcript: "ab".into(),
            codec_codes: vec![0; 3 * 16],
            embedding: vec![0.25; TALKER_HIDDEN],
        };
        let row = BatchSynthesisRequest {
            request: &request,
            voice: &voice,
            seed: 91,
            cancellation: CancellationToken::new(),
            packet_frames: 4,
        };
        let borrowed = prepare_batch_text(&tokenizer, &row, policy(), 4096).unwrap();
        let extra = borrowed.reference_codes.capacity() as u64 * size_of::<u32>() as u64;
        assert!(extra > 0);
        let owned = prepare_live_text(
            &tokenizer,
            &row,
            policy(),
            2,
            LiveReservation::default(),
            |_| 4096,
        )
        .unwrap();
        assert_eq!(owned.prepared, borrowed.prepared);
        assert_eq!(owned.wrapped_reference, borrowed.wrapped_reference);
        assert_eq!(owned.reference_codes, borrowed.reference_codes);
        assert_eq!(
            owned.admission.predicted_max_frames,
            borrowed.admission.predicted_max_frames
        );
        assert_eq!(
            owned.admission.bounded_state_bytes,
            borrowed.admission.bounded_state_bytes + extra
        );
        assert_eq!(
            owned.admission.predicted_peak_bytes,
            borrowed.admission.predicted_peak_bytes + extra
        );
        assert!(matches!(
            prepare_live_text(
                &tokenizer,
                &row,
                AdmissionPolicy {
                    budget_bytes: borrowed.admission.predicted_peak_bytes,
                    ..policy()
                },
                2,
                LiveReservation::default(),
                |_| 4096,
            ),
            Err(FttsError::BudgetTimeout(_))
        ));
    }

    #[test]
    fn live_capacity_cancellation_and_invalid_cadence_refuse_before_codec_geometry() {
        let tokenizer = tokenizer();
        let request = SynthesisRequest::new("a");
        let voice = VoiceConditioning::XVector(vec![0.25; TALKER_HIDDEN]);
        let mut row = BatchSynthesisRequest {
            request: &request,
            voice: &voice,
            seed: 0,
            cancellation: CancellationToken::new(),
            packet_frames: 1,
        };
        let occupied = LiveReservation {
            streams: 2,
            bytes: 0,
        };
        let error = prepare_live_text(&tokenizer, &row, policy(), 2, occupied, |_| {
            panic!("capacity refusal must precede codec work")
        })
        .err()
        .unwrap();
        assert!(matches!(error, FttsError::Generic(_)));
        for packet_frames in [0, MAX_CODEC_PACKET_FRAMES + 1, usize::MAX] {
            row.packet_frames = packet_frames;
            assert!(
                prepare_live_text(
                    &tokenizer,
                    &row,
                    policy(),
                    2,
                    LiveReservation::default(),
                    |_| { panic!("invalid cadence must precede codec work") },
                )
                .is_err()
            );
        }
        row.cancellation.cancel();
        assert!(matches!(
            prepare_live_text(&tokenizer, &row, policy(), 2, occupied, |_| {
                panic!("cancellation must precede codec work")
            }),
            Err(FttsError::Cancelled(_))
        ));
    }

    #[test]
    fn live_reservations_refuse_arithmetic_overflow_and_inconsistent_private_costs() {
        let mut plan = policy().admit(4).unwrap();
        assert!(matches!(
            require_live_memory(
                LiveReservation {
                    streams: 1,
                    bytes: u64::MAX
                },
                &plan,
                u64::MAX
            ),
            Err(FttsError::BudgetTimeout(_))
        ));
        plan.predicted_peak_bytes = plan.weights_resident_bytes - 1;
        assert!(matches!(
            require_live_memory(LiveReservation::default(), &plan, u64::MAX),
            Err(FttsError::BudgetTimeout(_))
        ));
        plan.predicted_peak_bytes = u64::MAX;
        plan.budget_bytes = u64::MAX;
        assert!(matches!(
            add_owned_reference(&mut plan, 1),
            Err(FttsError::BudgetTimeout(_))
        ));
    }
}

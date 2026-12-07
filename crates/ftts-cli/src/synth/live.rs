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
use std::collections::BTreeMap;

use super::*;

/// Maximum UTF-8 input and normalized output bytes in one live text chunk.
///
/// This bounds preparation before tokenizer allocation. The core independently
/// limits cumulative tokens and modeled state across all active streams.
pub const MAX_LIVE_TEXT_CHUNK_BYTES: usize = 65_536;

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
            text_inputs: LiveTextInputs::default(),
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
    text_inputs: LiveTextInputs,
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
        self.admission_plan_for_start(row, UtteranceStart::Fresh)
    }

    /// Inspect a continuation's exact initial reservation without starting it.
    ///
    /// ICL requires enough initial target text to fill its reference-aligned
    /// prefill. A short prefix is refused before checkpoint rows or codec state
    /// are gathered; retain it at the caller until more stable text is available.
    pub fn continuation_admission_plan(
        &self,
        row: &BatchSynthesisRequest<'_>,
    ) -> Result<AdmissionPlan, FttsError> {
        self.admission_plan_for_start(row, UtteranceStart::Continuation)
    }

    fn admission_plan_for_start(
        &self,
        row: &BatchSynthesisRequest<'_>,
        start_mode: UtteranceStart,
    ) -> Result<AdmissionPlan, FttsError> {
        let model = self.context.model;
        prepare_live_text(
            &model.tokenizer,
            row,
            start_mode,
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
        self.admit_with_start(row, UtteranceStart::Fresh)
    }

    /// Admit a fresh utterance when the session has enough available capacity.
    ///
    /// `None` means the request fits on its own but must wait for an existing
    /// stream to retire. No model state is allocated in that case. Invalid
    /// input, cancellation, and requests exceeding the standalone memory budget
    /// still return errors, so a queue never waits for an impossible request.
    /// Retry after a completion releases capacity, rather than after every frame.
    pub fn try_admit(
        &mut self,
        row: &BatchSynthesisRequest<'_>,
    ) -> Result<Option<StreamId>, FttsError> {
        self.try_admit_with_start(row, UtteranceStart::Fresh, || Ok(()))
    }

    /// Check standalone and aggregate capacity before signaling the transport to
    /// begin. The callback runs once, immediately before expensive model setup,
    /// and never runs for a deferred request or a failed preflight.
    pub(crate) fn try_admit_with_start(
        &mut self,
        row: &BatchSynthesisRequest<'_>,
        start_mode: UtteranceStart,
        before_prefill: impl FnOnce() -> Result<(), FttsError>,
    ) -> Result<Option<StreamId>, FttsError> {
        let model = self.context.model;
        let current = LiveReservation {
            streams: self.inner.stream_count(),
            bytes: self.inner.reserved_memory_bytes(),
        };
        let Some(plan) = prepare_live_text_when_available(
            &model.tokenizer,
            row,
            start_mode,
            self.policy,
            self.max_streams,
            current,
            |frames| model.codec.batch_packet_scratch_bytes(frames),
        )?
        else {
            return Ok(None);
        };
        before_prefill()?;
        self.admit_prepared(row, start_mode, plan).map(Some)
    }

    /// Admit the first stable text chunk of an open x-vector or ICL utterance.
    ///
    /// Later chunks use the initial normalization mode and pronunciation lexicon;
    /// voice, target language and seed stay fixed in the admitted model state.
    /// Byte-offset language spans are refused because their offsets belong to
    /// one text buffer and cannot safely be reused on later chunks.
    ///
    /// Supply complete stable clauses/token boundaries. Arbitrary LLM byte
    /// fragments need caller buffering: normalization, pronunciation rules and
    /// BPE can cross a chunk boundary. Accepted text is never retokenized. Exact
    /// chunked-versus-whole parity requires identical concatenated token IDs.
    /// Call [`Self::finish_text`] after the final append to release terminal EOS.
    ///
    /// Both input and normalized output are bounded by [`MAX_LIVE_TEXT_CHUNK_BYTES`].
    /// The core additionally checks cumulative text and aggregate memory before
    /// every initial or appended model allocation.
    pub fn admit_continuation(
        &mut self,
        row: &BatchSynthesisRequest<'_>,
    ) -> Result<StreamId, FttsError> {
        self.admit_with_start(row, UtteranceStart::Continuation)
    }

    fn admit_with_start(
        &mut self,
        row: &BatchSynthesisRequest<'_>,
        start_mode: UtteranceStart,
    ) -> Result<StreamId, FttsError> {
        let context: &'context QwenLiveContext<'model> = self.context;
        let model = context.model;
        let current = LiveReservation {
            streams: self.inner.stream_count(),
            bytes: self.inner.reserved_memory_bytes(),
        };
        let plan = prepare_live_text(
            &model.tokenizer,
            row,
            start_mode,
            self.policy,
            self.max_streams,
            current,
            |frames| model.codec.batch_packet_scratch_bytes(frames),
        )?;
        self.admit_prepared(row, start_mode, plan)
    }

    fn admit_prepared(
        &mut self,
        row: &BatchSynthesisRequest<'_>,
        start_mode: UtteranceStart,
        mut plan: BatchTextPlan,
    ) -> Result<StreamId, FttsError> {
        let context: &'context QwenLiveContext<'model> = self.context;
        let model = context.model;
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
        let id = self
            .inner
            .admit(LivePcmRequest {
                prepared: plan.prepared,
                generator,
                decoder,
                cancellation: row.cancellation.clone(),
                packet_frames: row.packet_frames,
                start_mode,
            })
            .map_err(engine_error)?;
        if start_mode == UtteranceStart::Continuation {
            self.text_inputs
                .register(id, row.request.normalization_options.clone());
        }
        Ok(id)
    }

    /// Append one stable chunk using this continuation's captured text policy.
    ///
    /// Unknown, fresh, finished, failed or cancelled streams are refused before
    /// normalization/tokenization. An admission refusal preserves the accepted
    /// prefix and may be retried with a smaller chunk. A model failure is terminal
    /// for this row and is reported by the next [`Self::step`]; peers continue.
    /// Empty chunks do not finish text or reset the text-stall timeout.
    ///
    /// Native normalization/tokenization is bounded by chunk bytes. For a row
    /// waiting for text, this preparation still falls inside the core's excluded
    /// text-wait interval; projection and cold-row gathering are charged once
    /// core append begins. This byte bound is not a wall-clock deadline.
    pub fn append_text(&mut self, id: StreamId, text: &str) -> Result<(), FttsError> {
        let tokenizer = &self.context.model.tokenizer;
        self.text_inputs
            .append(&mut self.inner, id, |normalization| {
                let raw = prepare_continuation_chunk(tokenizer, text, normalization)?;
                Ok(PreparedText::new(
                    TalkerCheckpoint::wrap_target_ids(&raw.token_ids),
                    raw.normalization_trace,
                ))
            })
    }

    /// Append the exact wrapped token IDs prepared by the local talk router.
    ///
    /// The authenticated resident transport uses this to preserve the router's
    /// stable token boundaries and literal pronunciation output. No normalization
    /// or tokenization is repeated. Validation precedes model row gathering, and
    /// the core repeats cumulative/aggregate admission before changing the stream.
    /// The returned count excludes the assistant wrapper; an empty body is a no-op.
    pub(crate) fn append_prepared(
        &mut self,
        id: StreamId,
        prepared: &PreparedText,
    ) -> Result<usize, FttsError> {
        self.text_inputs
            .append_prepared(&mut self.inner, id, prepared)
    }

    /// Close a continuation's text exactly once, allowing its natural EOS.
    ///
    /// The core also closes text after its configured stall timeout. A later
    /// append or finish observes that authoritative state and is refused.
    pub fn finish_text(&mut self, id: StreamId) -> Result<(), FttsError> {
        self.inner.check_text_input(id).map_err(engine_error)?;
        self.inner.finish_text(id).map_err(engine_error)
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
        self.text_inputs.step(&mut self.inner, consume_pcm)
    }

    /// Retire one request immediately, discarding buffered undelivered PCM.
    pub fn cancel(&mut self, id: StreamId) -> Option<LivePcmCompletion> {
        self.text_inputs.cancel(&mut self.inner, id)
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

    /// Exact accepted text count, including the initial assistant wrapper.
    ///
    /// A post-append cancellation/deadline error can follow a successful model
    /// append. Transport owners compare this count around the call to acknowledge
    /// accepted text without confusing it with a failed append's reserved memory.
    #[must_use]
    pub fn stream_prepared_token_count(&self, id: StreamId) -> Option<u64> {
        self.inner.stream_prepared_token_count(id)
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

/// Only admitted continuations retain a text policy; fresh requests keep their
/// existing state footprint. The core is authoritative for finish/failure state,
/// including timeout-driven finishes that happen during a scheduling step.
#[derive(Default)]
struct LiveTextInputs {
    streams: BTreeMap<StreamId, NormalizationOptions>,
}

impl LiveTextInputs {
    fn register(&mut self, id: StreamId, normalization: NormalizationOptions) {
        self.streams.insert(id, normalization);
    }

    fn append<G: FrameGenerator, D: ftts_core::CodecDecoder>(
        &self,
        inner: &mut LivePcmSession<'_, G, D>,
        id: StreamId,
        prepare: impl FnOnce(&NormalizationOptions) -> Result<PreparedText, FttsError>,
    ) -> Result<(), FttsError> {
        let normalization = self.check_input(inner, id)?;
        let prepared = prepare(normalization);
        // Preparation can observe cancellation or consume an active row's
        // rolling deadline. Preserve those causes even if tokenization failed.
        // AwaitingText preparation remains excluded as caller-side text wait.
        inner.check_text_input(id).map_err(engine_error)?;
        let prepared = prepared?;
        // The core repeats per-stream and aggregate admission before projection,
        // gathering new sparse rows or changing accepted text.
        inner.append_text(id, &prepared).map_err(engine_error)
    }

    fn append_prepared<G: FrameGenerator, D: ftts_core::CodecDecoder>(
        &self,
        inner: &mut LivePcmSession<'_, G, D>,
        id: StreamId,
        prepared: &PreparedText,
    ) -> Result<usize, FttsError> {
        self.check_input(inner, id)?;
        let count = prepared_continuation_tokens(prepared);
        // Cancellation/deadline changes during validation remain authoritative,
        // including when the supplied token buffer is malformed.
        inner.check_text_input(id).map_err(engine_error)?;
        let count = count?;
        inner.append_text(id, prepared).map_err(engine_error)?;
        Ok(count)
    }

    fn check_input<G: FrameGenerator, D: ftts_core::CodecDecoder>(
        &self,
        inner: &LivePcmSession<'_, G, D>,
        id: StreamId,
    ) -> Result<&NormalizationOptions, FttsError> {
        inner.check_text_input(id).map_err(engine_error)?;
        self.streams.get(&id).ok_or_else(|| {
            FttsError::Usage("stream was not admitted as a native text continuation".into())
        })
    }

    fn step<G: FrameGenerator, D: ftts_core::CodecDecoder>(
        &mut self,
        inner: &mut LivePcmSession<'_, G, D>,
        consume_pcm: impl FnMut(StreamId, &[f32], usize) -> Result<(), GenerationError>,
    ) -> Result<Vec<LivePcmCompletion>, FttsError> {
        let completed = inner.step(consume_pcm).map_err(engine_error)?;
        self.retire(&completed);
        Ok(completed)
    }

    fn cancel<G: FrameGenerator, D: ftts_core::CodecDecoder>(
        &mut self,
        inner: &mut LivePcmSession<'_, G, D>,
        id: StreamId,
    ) -> Option<LivePcmCompletion> {
        let completed = inner.cancel(id);
        self.streams.remove(&id);
        completed
    }

    fn retire(&mut self, completed: &[LivePcmCompletion]) {
        for completion in completed {
            self.streams.remove(&completion.stream_id);
        }
    }
}

fn prepared_continuation_tokens(prepared: &PreparedText) -> Result<usize, FttsError> {
    // This delegates to the model's exact target-wrapper validator without
    // allocating a second token buffer. Keep wrapper knowledge in the model.
    let (count, _) = ftts_model_qwen::prompt::prompt_text_lengths(&prepared.token_ids, None)
        .map_err(|error| FttsError::Input(format!("invalid prepared live text chunk: {error}")))?;
    let limit = ftts_core::admission::MAX_CONTEXT_TOKENS as usize;
    if count > limit {
        return Err(FttsError::Input(format!(
            "prepared live text chunk exceeds {limit} target tokens"
        )));
    }
    if let Some(id) = prepared
        .token_ids
        .iter()
        .find(|&&id| id as usize >= ftts_model_qwen::checkpoint::TEXT_VOCAB)
    {
        return Err(FttsError::Input(format!(
            "prepared live text chunk contains token {id} outside the text vocabulary"
        )));
    }
    Ok(count)
}

pub(super) fn prepare_continuation_chunk(
    tokenizer: &QwenTokenizer,
    text: &str,
    normalization: &NormalizationOptions,
) -> Result<PreparedText, FttsError> {
    if text.len() > MAX_LIVE_TEXT_CHUNK_BYTES {
        return Err(FttsError::Input(format!(
            "live text chunk exceeds {MAX_LIVE_TEXT_CHUNK_BYTES} UTF-8 bytes"
        )));
    }
    if !normalization.language_spans.is_empty() {
        return Err(FttsError::Input(
            "live text continuations cannot reuse byte-offset language spans; use a fixed target language and global pronunciation entries".into(),
        ));
    }
    let normalized = ftts_model_qwen::tokenizer::normalize_text_bounded(
        text,
        normalization,
        MAX_LIVE_TEXT_CHUNK_BYTES,
    )
    .map_err(|error| FttsError::Input(format!("text preparation failed: {error}")))?;
    // Literal pronunciation replacements must not be normalized a second time.
    let token_ids = tokenizer
        .encode_normalized(&normalized.text)
        .map_err(|error| FttsError::Input(format!("text preparation failed: {error}")))?;
    Ok(PreparedText::new(token_ids, normalized.trace))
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

fn live_memory_bytes(current: LiveReservation, plan: &AdmissionPlan) -> Result<u64, FttsError> {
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
    current
        .bytes
        .checked_add(private)
        .and_then(|bytes| bytes.checked_add(shared))
        .ok_or_else(|| reservation_overflow("aggregate live reservation"))
}

fn require_live_memory(
    current: LiveReservation,
    plan: &AdmissionPlan,
    budget_bytes: u64,
) -> Result<u64, FttsError> {
    let predicted_peak_bytes = live_memory_bytes(current, plan)?;
    if predicted_peak_bytes > budget_bytes {
        return Err(engine_error(EngineError::BatchResourceAdmission {
            predicted_peak_bytes,
            budget_bytes,
        }));
    }
    Ok(predicted_peak_bytes)
}

fn prepare_live_text_when_available(
    tokenizer: &QwenTokenizer,
    row: &BatchSynthesisRequest<'_>,
    start_mode: UtteranceStart,
    policy: AdmissionPolicy,
    max_streams: usize,
    current: LiveReservation,
    codec_scratch_bytes: impl FnOnce(usize) -> u64,
) -> Result<Option<BatchTextPlan>, FttsError> {
    // Validate against an empty session first. An impossible request must fail
    // even while other streams occupy the session, rather than stall its queue.
    let plan = prepare_live_text(
        tokenizer,
        row,
        start_mode,
        policy,
        max_streams,
        LiveReservation::default(),
        codec_scratch_bytes,
    )?;
    row.cancellation.checkpoint().map_err(engine_error)?;
    if current.streams >= max_streams
        || live_memory_bytes(current, &plan.admission)? > policy.budget_bytes
    {
        return Ok(None);
    }
    Ok(Some(plan))
}

fn prepare_live_text(
    tokenizer: &QwenTokenizer,
    row: &BatchSynthesisRequest<'_>,
    start_mode: UtteranceStart,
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
    let mut plan = prepare_batch_text_for_start(
        tokenizer,
        row,
        policy,
        codec_scratch_bytes(row.packet_frames),
        start_mode,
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
            UtteranceStart::Fresh,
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
        let second = prepare_live_text(
            &tokenizer,
            &row,
            UtteranceStart::Fresh,
            bounded,
            2,
            current,
            |_| 4096,
        )
        .unwrap()
        .admission;
        assert_eq!(require_live_memory(current, &second, exact).unwrap(), exact);
        assert!(matches!(
            prepare_live_text(
                &tokenizer,
                &row,
                UtteranceStart::Fresh,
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
                UtteranceStart::Fresh,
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
    fn queued_admission_waits_for_memory_but_accepts_exact_and_released_capacity() {
        let tokenizer = tokenizer();
        let request = SynthesisRequest::new("ab");
        let voice = VoiceConditioning::XVector(vec![0.25; TALKER_HIDDEN]);
        let row = BatchSynthesisRequest {
            request: &request,
            voice: &voice,
            seed: 17,
            cancellation: CancellationToken::new(),
            packet_frames: 2,
        };
        for start_mode in [UtteranceStart::Fresh, UtteranceStart::Continuation] {
            let first = prepare_live_text_when_available(
                &tokenizer,
                &row,
                start_mode,
                policy(),
                2,
                LiveReservation::default(),
                |_| 4096,
            )
            .unwrap()
            .unwrap()
            .admission;
            let current = LiveReservation {
                streams: 1,
                bytes: first.predicted_peak_bytes,
            };
            let exact = first.predicted_peak_bytes * 2 - first.weights_resident_bytes;
            for (budget_bytes, expected_ready) in [(exact - 1, false), (exact, true)] {
                let ready = prepare_live_text_when_available(
                    &tokenizer,
                    &row,
                    start_mode,
                    AdmissionPolicy {
                        budget_bytes,
                        ..policy()
                    },
                    2,
                    current,
                    |_| 4096,
                )
                .unwrap();
                assert_eq!(ready.is_some(), expected_ready);
            }
            // Retiring the peer admits the same request even with a one-stream budget.
            assert!(
                prepare_live_text_when_available(
                    &tokenizer,
                    &row,
                    start_mode,
                    AdmissionPolicy {
                        budget_bytes: first.predicted_peak_bytes,
                        ..policy()
                    },
                    2,
                    LiveReservation::default(),
                    |_| 4096,
                )
                .unwrap()
                .is_some()
            );
            // Stream count is an independent temporary bound even with ample memory.
            assert!(
                prepare_live_text_when_available(
                    &tokenizer,
                    &row,
                    start_mode,
                    policy(),
                    1,
                    current,
                    |_| 4096,
                )
                .unwrap()
                .is_none()
            );
        }
    }

    #[test]
    fn queued_admission_never_defers_impossible_invalid_or_cancelled_input() {
        let tokenizer = tokenizer();
        let request = SynthesisRequest::new("ab");
        let voice = VoiceConditioning::XVector(vec![0.25; TALKER_HIDDEN]);
        let mut row = BatchSynthesisRequest {
            request: &request,
            voice: &voice,
            seed: 9,
            cancellation: CancellationToken::new(),
            packet_frames: 2,
        };
        let full = LiveReservation {
            streams: 1,
            bytes: 1,
        };
        assert!(matches!(
            prepare_live_text_when_available(
                &tokenizer,
                &row,
                UtteranceStart::Fresh,
                AdmissionPolicy {
                    budget_bytes: 1,
                    ..policy()
                },
                1,
                full,
                |_| 4096,
            ),
            Err(FttsError::BudgetTimeout(_))
        ));
        assert!(matches!(
            prepare_live_text_when_available(
                &tokenizer,
                &row,
                UtteranceStart::Fresh,
                policy(),
                2,
                LiveReservation {
                    streams: 1,
                    bytes: u64::MAX
                },
                |_| 4096,
            ),
            Err(FttsError::BudgetTimeout(_))
        ));
        row.packet_frames = 0;
        assert!(
            prepare_live_text_when_available(
                &tokenizer,
                &row,
                UtteranceStart::Fresh,
                policy(),
                1,
                full,
                |_| panic!("invalid cadence must not reach codec geometry"),
            )
            .is_err()
        );
        row.cancellation.cancel();
        assert!(matches!(
            prepare_live_text_when_available(
                &tokenizer,
                &row,
                UtteranceStart::Fresh,
                policy(),
                1,
                full,
                |_| panic!("cancelled input must not reach codec geometry"),
            ),
            Err(FttsError::Cancelled(_))
        ));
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
            UtteranceStart::Fresh,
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
                UtteranceStart::Fresh,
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
        let error = prepare_live_text(
            &tokenizer,
            &row,
            UtteranceStart::Fresh,
            policy(),
            2,
            occupied,
            |_| panic!("capacity refusal must precede codec work"),
        )
        .err()
        .unwrap();
        assert!(matches!(error, FttsError::Generic(_)));
        for packet_frames in [0, MAX_CODEC_PACKET_FRAMES + 1, usize::MAX] {
            row.packet_frames = packet_frames;
            assert!(
                prepare_live_text(
                    &tokenizer,
                    &row,
                    UtteranceStart::Fresh,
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
            prepare_live_text(
                &tokenizer,
                &row,
                UtteranceStart::Fresh,
                policy(),
                2,
                occupied,
                |_| { panic!("cancellation must precede codec work") }
            ),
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

#[cfg(test)]
mod continuation_tests;

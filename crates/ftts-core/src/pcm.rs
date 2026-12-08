//! Bounded, blocking PCM synthesis for library callers.
//!
//! [`TtsEngine::synthesize_pcm_to`] joins the existing text/frame pipeline to a
//! model-specific [`CodecDecoder`]. It emits the codec's original finite mono
//! 24 kHz `f32` samples, without resampling or tail trimming. A callback can write
//! them with [`crate::audio::WavWriter`] or convert them with
//! [`crate::audio::pcm_f32_to_i16`]. No whole-utterance audio buffer is retained.
//!
//! ```no_run
//! use std::fs::File;
//! use ftts_core::{
//!     CancellationToken, CodecDecoder, FrameGenerator, GenerationError,
//!     PcmSynthesisResult, SynthesisRequest, TextPreparer, TtsEngine,
//!     audio::{SAMPLE_RATE_HZ, WavWriter},
//! };
//!
//! fn write_speech(
//!     engine: &TtsEngine,
//!     text: &str,
//!     preparer: &impl TextPreparer,
//!     generator: &mut dyn FrameGenerator,
//!     decoder: &mut dyn CodecDecoder,
//!     output: File,
//! ) -> Result<PcmSynthesisResult, Box<dyn std::error::Error>> {
//!     let mut wav = WavWriter::new(output, SAMPLE_RATE_HZ)?;
//!     let cancellation = CancellationToken::new();
//!     let result = engine.synthesize_pcm_to(
//!         SynthesisRequest::new(text), preparer, generator, decoder, 4,
//!         &cancellation, &|_event| {}, None,
//!         |samples, _frames| wav.write_samples(samples)
//!             .map_err(|error| GenerationError::new(error.to_string())),
//!     )?;
//!     wav.finish()?;
//!     Ok(result)
//! }
//! ```

use crate::{
    BoundedReceiver, CancellationToken, CodeFrame, EngineError, FrameGenerator, GenerationError,
    SynthesisEvent, SynthesisObserver, SynthesisRequest, SynthesisResult, TextControl,
    TextPreparer, TtsEngine,
    audio::{MAX_CODEC_PACKET_FRAMES, SAMPLES_PER_FRAME},
    batching::{BatchSchedulerConfig, PreparedBatchRequest},
};

/// Model-specific stateful decoding of complete code frames to native-rate PCM.
///
/// The engine calls `begin_utterance` only after resource admission, then decodes
/// bounded packets in order, and calls `end_utterance` before releasing its
/// single-inference lease on success, error, or cancellation. No decoder method
/// overlaps another one. The supplied checkpoint preserves the engine's exact
/// cancellation/budget error; reference priming must call it between frames.
///
/// Reference conditioning is the decoder implementation's explicit configuration.
/// An ICL generator must use the same reference codes as its codec decoder.
pub trait CodecDecoder {
    /// Fixed number of codes in each frame. Must be nonzero and allocation-free.
    fn codes_per_frame(&self) -> usize;

    /// Additional packet scratch owned by this adapter, beyond the core's code
    /// and PCM buffers. This allocation-free estimate is included in initial
    /// and continuation admission. Configure persistent decoder rings/weights
    /// separately through [`crate::admission::AdmissionPolicy`].
    fn packet_scratch_bytes(&self, _packet_frames: usize) -> u64 {
        0
    }

    /// Additional per-row scratch retained only by [`Self::decode_packets`].
    ///
    /// The typed batch facade adds this allocation-free estimate to ordinary
    /// packet scratch before any prefill or decoder initialization. The dynamic
    /// and singleton facades do not allocate or reserve this cohort workspace.
    fn batch_packet_scratch_bytes(&self, _packet_frames: usize) -> u64 {
        0
    }

    /// Reset per-utterance state and apply any explicit reference conditioning.
    fn begin_utterance(
        &mut self,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError>;

    /// Replace `output` with exactly `frames * SAMPLES_PER_FRAME` finite samples.
    /// `codes` contains `frames` complete rows in frame-major order.
    fn decode_packet(
        &mut self,
        codes: &[u32],
        frames: usize,
        output: &mut Vec<f32>,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError>;

    /// Decode independently ready packets using their original packet shapes.
    ///
    /// `outputs` has exactly one slot per packet, in the same order. Replace
    /// every slot, including failed or cancelled rows; one row's failure must
    /// not prevent its peers from running. Packets may have different lengths,
    /// conditioning, histories, and checkpoints. Backends may share immutable
    /// weights or operations across compatible rows, while retaining independent
    /// causal state and falling back to ordinary decoding for incompatible rows.
    ///
    /// Each packet's checkpoint must be called at the same bounded work seams
    /// as singleton decoding. Return its exact error and never deliver audio
    /// here: the engine validates PCM, checks cancellation, and invokes each
    /// consumer afterward. Additional cohort scratch must be included in
    /// [`Self::batch_packet_scratch_bytes`]. Use the existing shared parallel owner;
    /// do not create a worker pool per row.
    /// Hold the checkpoint's work scope only while that packet participates in
    /// an operation. Serial stage interleaving requires separate per-packet scopes;
    /// a shared operation holds every participant's scope. Preserve the checkpoint's
    /// actual packet-size allowance and check late work before reporting success.
    ///
    /// The default is serial. `Self: Sized` preserves existing trait-object
    /// callers; [`TtsEngine::synthesize_prepared_codec_batch_to`] retains the
    /// concrete decoder type needed to dispatch an override.
    ///
    /// # Panics
    /// The default implementation panics if the slices have different lengths.
    fn decode_packets(
        packets: &mut [CodecPacket<'_, Self>],
        outputs: &mut [Result<(), EngineError>],
    ) where
        Self: Sized,
    {
        assert_eq!(packets.len(), outputs.len());
        for (packet, output) in packets.iter_mut().zip(outputs) {
            let _scope = packet.checkpoint.scope();
            *output = packet.checkpoint.check().and_then(|()| {
                let decoded = packet.decoder.decode_packet(
                    packet.codes,
                    packet.frames,
                    packet.output,
                    &|| packet.checkpoint.check(),
                );
                packet.checkpoint.check().and(decoded)
            });
        }
    }

    /// Release or clear request-local state, including after a failed begin.
    /// This method must not emit audio or start model work.
    fn end_utterance(&mut self);
}

/// One bounded packet in a concrete decoder cohort.
///
/// The buffers and decoder are borrowed exclusively for the cohort call. Its
/// output must contain exactly `frames * SAMPLES_PER_FRAME` finite samples on
/// success. The checkpoint belongs to this row, including its rolling budget.
pub struct CodecPacket<'a, D: CodecDecoder> {
    /// Independent, already begun decoder state.
    pub decoder: &'a mut D,
    /// Complete frame-major rows, with `decoder.codes_per_frame()` codes each.
    pub codes: &'a [u32],
    /// Number of frames in this packet, including a possible final partial.
    pub frames: usize,
    /// Replace this row's PCM buffer; it is empty when the engine dispatches it.
    pub output: &'a mut Vec<f32>,
    /// Preserve this row's exact cancellation or budget error.
    pub checkpoint: crate::WorkCheckpoint<'a>,
}

/// Successful PCM delivery, with the engine's original termination evidence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PcmSynthesisResult {
    /// Generated-frame counts, EOS/cap reason, and admission ceiling. Its
    /// `code_frames` is empty because the codec consumed them incrementally.
    pub synthesis: SynthesisResult,
    /// Packets whose consumer returned success.
    pub packet_count: u64,
    /// Mono samples whose consumer returned success, at 24 kHz.
    pub sample_count: u64,
}

/// One prepared batch request and its independent, caller-owned codec state.
///
/// Generators may share immutable model weights; decoders must retain independent
/// causal histories. An ICL request's generator and decoder must use the same
/// reference codes, just as for [`TtsEngine::synthesize_pcm_to`].
pub struct PreparedPcmBatchRequest<'a, G: FrameGenerator> {
    /// Prepared text, generator, and cancellation for this row.
    pub request: PreparedBatchRequest<G>,
    /// Decoder borrowed exclusively until this blocking batch call returns.
    pub decoder: &'a mut dyn CodecDecoder,
    /// Independent packet schedule in `1..=MAX_CODEC_PACKET_FRAMES`.
    pub packet_frames: usize,
}

/// A prepared PCM request retaining its concrete decoder type for codec batching.
///
/// This is the typed companion to [`PreparedPcmBatchRequest`]. Decoders have
/// independent histories and may borrow the same immutable model checkpoint.
/// Different conditioning and packet schedules are allowed in one batch.
pub struct PreparedCodecBatchRequest<'a, G: FrameGenerator, D: CodecDecoder> {
    /// Prepared text, generator, and cancellation for this row.
    pub request: PreparedBatchRequest<G>,
    /// Decoder borrowed exclusively until this blocking batch call returns.
    pub decoder: &'a mut D,
    /// Independent packet schedule in `1..=MAX_CODEC_PACKET_FRAMES`.
    pub packet_frames: usize,
}

impl TtsEngine {
    /// Stream prepared requests through both generator and codec cohort hooks.
    ///
    /// This typed companion to [`Self::synthesize_prepared_pcm_batch_to`] retains
    /// `D` so ready packets can call [`CodecDecoder::decode_packets`]. Each
    /// generation quantum dispatches its full or final partial packets together,
    /// without waiting for equal packet lengths. A backend may share operations
    /// across compatible decoders; the default hook still executes serially.
    /// No throughput improvement is implied merely by using this API.
    ///
    /// All admission, callback, cancellation, per-row error, and cleanup rules
    /// of the dynamic API apply. Buffering stays bounded to one code/PCM packet
    /// per request. Decoding a cohort never permits a failed, cancelled, expired,
    /// or malformed row to deliver audio, and healthy peers continue. A frame
    /// that fills a packet earns its budget only after that packet's callback
    /// succeeds and the original deadline is checked.
    ///
    /// ```no_run
    /// use ftts_core::{
    ///     CodecDecoder, EngineError, FrameGenerator, PcmSynthesisResult,
    ///     PreparedCodecBatchRequest, TtsEngine, batching::BatchSchedulerConfig,
    /// };
    ///
    /// fn render<G: FrameGenerator, D: CodecDecoder>(
    ///     engine: &TtsEngine,
    ///     requests: Vec<PreparedCodecBatchRequest<'_, G, D>>,
    /// ) -> Result<Vec<Result<PcmSynthesisResult, EngineError>>, EngineError> {
    ///     engine.synthesize_prepared_codec_batch_to(
    ///         requests, BatchSchedulerConfig::default(),
    ///         |request_index, samples, frames| {
    ///             // Route each bounded packet to its own writer or transport.
    ///             let _ = (request_index, samples, frames);
    ///             Ok(())
    ///         },
    ///     )
    /// }
    /// ```
    pub fn synthesize_prepared_codec_batch_to<G: FrameGenerator, D: CodecDecoder>(
        &self,
        requests: Vec<PreparedCodecBatchRequest<'_, G, D>>,
        config: BatchSchedulerConfig,
        consume_pcm: impl FnMut(usize, &[f32], usize) -> Result<(), GenerationError>,
    ) -> Result<Vec<Result<PcmSynthesisResult, EngineError>>, EngineError> {
        let callback = std::cell::RefCell::new(consume_pcm);
        let requests = requests.into_iter().enumerate().map(|(index, row)| {
            let callback = &callback;
            let consumer = PcmConsumer::new(
                row.decoder,
                row.packet_frames,
                &|_| {},
                move |pcm, frames| callback.borrow_mut()(index, pcm, frames),
            )
            .and_then(CodecBatchConsumer::new);
            (row.request, consumer)
        });
        self.run_prepared_batch(requests, config, |synthesis, consumer| PcmSynthesisResult {
            synthesis,
            sample_count: consumer.0.sample_count,
            packet_count: consumer.0.packet_count,
        })
    }

    /// Stream a prepared multi-request batch directly to native-rate PCM.
    ///
    /// Uses the same cohort hook and exclusive engine lease as
    /// [`Self::synthesize_prepared_batch_to`], with one bounded codec packet per
    /// request. `consume_pcm` receives the original request index, finite 24 kHz
    /// mono samples, and the number of generated frames in that packet. The
    /// callback supplies backpressure for the whole batch and must return or
    /// cooperate with cancellation. No whole-utterance audio is retained.
    ///
    /// Every decoder's declared scratch and code/PCM packet buffers count toward
    /// aggregate admission before any decoder initialization or model prefill.
    /// Shared weight and persistent ring reservations still come from the
    /// engine's admission policy; this is a modeled payload bound, not an RSS
    /// guarantee. Codec work runs serially between generator cohorts; this API
    /// does not claim shared codec matrix operations or a measured speedup.
    ///
    /// EOS and frame caps flush the request's final partial packet. A decoder,
    /// model, or callback failure, cancellation, or expired budget ends only that
    /// row and discards its undelivered partial packet; healthy peers continue.
    /// All begun decoder states are ended before the engine lease is released,
    /// including on unwind. Results retain request order and count only successful
    /// PCM callbacks in `packet_count` and `sample_count`; `synthesis.generated_frames`
    /// retains the model's generated-frame count. Previously delivered audio remains
    /// the caller's partial recording when a row fails. A callback may cancel its
    /// own or a peer's token.
    ///
    /// # Errors
    /// Outer errors follow [`Self::synthesize_prepared_batch_to`]. Invalid packet
    /// geometry, overflowed packet scratch, and runtime failures are per-request:
    /// an unusable codec cannot prevent healthy peer requests from running.
    ///
    /// ```no_run
    /// use ftts_core::{
    ///     CancellationToken, CodecDecoder, FrameGenerator, GenerationError,
    ///     PreparedBatchRequest, PreparedPcmBatchRequest, PreparedText, TtsEngine,
    ///     batching::BatchSchedulerConfig,
    /// };
    ///
    /// fn render<G: FrameGenerator>(
    ///     engine: &TtsEngine,
    ///     rows: Vec<(PreparedText, G, &mut dyn CodecDecoder)>,
    /// ) -> Result<(), Box<dyn std::error::Error>> {
    ///     let requests = rows.into_iter().map(|(prepared, generator, decoder)| {
    ///         PreparedPcmBatchRequest {
    ///             request: PreparedBatchRequest {
    ///                 prepared, generator, cancellation: CancellationToken::new(),
    ///             },
    ///             decoder,
    ///             packet_frames: 4,
    ///         }
    ///     }).collect();
    ///     let results = engine.synthesize_prepared_pcm_batch_to(
    ///         requests, BatchSchedulerConfig::default(),
    ///         |request_index, samples, frames| {
    ///             // Route this packet to that request's file or bounded transport.
    ///             let _ = (request_index, samples, frames);
    ///             Ok::<(), GenerationError>(())
    ///         },
    ///     )?;
    ///     for result in results { result?; }
    ///     Ok(())
    /// }
    /// ```
    pub fn synthesize_prepared_pcm_batch_to<G: FrameGenerator>(
        &self,
        requests: Vec<PreparedPcmBatchRequest<'_, G>>,
        config: BatchSchedulerConfig,
        consume_pcm: impl FnMut(usize, &[f32], usize) -> Result<(), GenerationError>,
    ) -> Result<Vec<Result<PcmSynthesisResult, EngineError>>, EngineError> {
        let callback = std::cell::RefCell::new(consume_pcm);
        let requests = requests.into_iter().enumerate().map(|(index, row)| {
            let callback = &callback;
            let consumer = PcmConsumer::new(
                row.decoder,
                row.packet_frames,
                &|_| {},
                move |pcm, frames| callback.borrow_mut()(index, pcm, frames),
            );
            (row.request, consumer)
        });
        self.run_prepared_batch(requests, config, |synthesis, consumer| PcmSynthesisResult {
            synthesis,
            sample_count: consumer.sample_count,
            packet_count: consumer.packet_count,
        })
    }

    /// Synthesize directly to a blocking PCM consumer with bounded packet storage.
    ///
    /// `packet_frames` must be in `1..=MAX_CODEC_PACKET_FRAMES`; one, two and four
    /// frames are the normal streaming schedules. Admission includes the code/PCM
    /// packet buffers and the decoder's declared packet scratch. As with other
    /// engine admission, this is a modeled payload bound, not a process-RSS bound.
    ///
    /// Text underrun flushes any ready partial packet before waiting for more
    /// text, preserving codec history across the pause. EOS and the admitted
    /// frame cap flush the final partial packet before the
    /// success event and before releasing engine ownership. Cancellation or an
    /// error discards undelivered codes and emits no later audio; previously
    /// delivered callbacks remain the caller's partial recording. Decoder state
    /// is ended before the engine accepts another inference operation.
    ///
    /// Backpressure is the callback itself: generation does not advance while it
    /// runs. A callback must return or cooperate with cancellation; the engine
    /// cannot interrupt a caller's blocking system write. Callback errors abort
    /// synthesis and are preserved as [`EngineError::Generation`].
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_pcm_to<P: TextPreparer + ?Sized>(
        &self,
        request: SynthesisRequest,
        text_preparer: &P,
        frame_generator: &mut dyn FrameGenerator,
        decoder: &mut dyn CodecDecoder,
        packet_frames: usize,
        cancellation: &CancellationToken,
        observer: &dyn SynthesisObserver,
        text_feed: Option<&BoundedReceiver<TextControl>>,
        consume_pcm: impl FnMut(&[f32], usize) -> Result<(), GenerationError>,
    ) -> Result<PcmSynthesisResult, EngineError> {
        let mut consumer = PcmConsumer::new(decoder, packet_frames, observer, consume_pcm)?;
        let synthesis = self.synthesize_with_consumer(
            request,
            text_preparer,
            frame_generator,
            cancellation,
            observer,
            text_feed,
            &mut consumer,
        )?;
        Ok(PcmSynthesisResult {
            synthesis,
            packet_count: consumer.packet_count,
            sample_count: consumer.sample_count,
        })
    }
}

/// Shared lifecycle around both the existing code-frame callback and PCM output.
pub(super) trait FrameConsumer {
    /// Actual codec work triggered by the next frame; a plain frame sink costs one.
    fn consume_work_frames(&self) -> usize {
        1
    }

    /// Nonempty codec work remaining for a final or continuation flush.
    fn pending_frames(&self) -> usize {
        0
    }

    fn buffer_bytes(&self) -> u64 {
        0
    }

    fn admission_policy(
        &self,
        mut policy: crate::admission::AdmissionPolicy,
    ) -> Result<crate::admission::AdmissionPolicy, EngineError> {
        policy.ring_buffer_bytes = policy
            .ring_buffer_bytes
            .checked_add(self.buffer_bytes())
            .ok_or(EngineError::ResourceAdmission(
                crate::admission::AdmissionRejection::Overflow {
                    term: "codec packet buffers",
                },
            ))?;
        Ok(policy)
    }

    fn begin(
        &mut self,
        _checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    fn consume(
        &mut self,
        frame: CodeFrame,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError>;

    fn flush(
        &mut self,
        _checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    /// Deliver one scheduling quantum, preserving serial behavior by default.
    /// PCM consumers with concrete decoders may stage its ready packets together.
    fn consume_batch(rows: &mut [ConsumerBatchRow<'_, Self>])
    where
        Self: Sized,
    {
        for row in rows {
            row.result = (|| {
                row.checkpoint.check()?;
                for frame in std::mem::take(&mut row.frames) {
                    let work = row
                        .checkpoint
                        .with_frames(row.consumer.consume_work_frames());
                    let _scope = work.scope();
                    work.check()?;
                    let delivery = row.consumer.consume(frame, &|| work.check());
                    // Late delivery must not extend its own rolling deadline.
                    work.check()?;
                    delivery?;
                    work.record_progress()?;
                    row.delivered_frames.set(row.delivered_frames.get() + 1);
                }
                if row.flush {
                    let pending = row.consumer.pending_frames();
                    let work = row.checkpoint.with_frames(pending);
                    let _scope = work.scope();
                    let flushed = row.consumer.flush(&|| work.check());
                    work.check().and(flushed)?;
                    if pending > 0 {
                        work.record_progress()?;
                    }
                }
                Ok(())
            })();
        }
    }

    fn end(&mut self) {}
}

/// Disjoint request state borrowed for one consumer cohort. A counter cell lets
/// checkpoints see only frame credits already earned by successful delivery.
pub(super) struct ConsumerBatchRow<'a, C> {
    pub(super) consumer: &'a mut C,
    pub(super) frames: Vec<CodeFrame>,
    pub(super) flush: bool,
    pub(super) checkpoint: crate::WorkCheckpoint<'a>,
    pub(super) delivered_frames: &'a std::cell::Cell<u64>,
    pub(super) result: Result<(), EngineError>,
}

impl<F: FnMut(CodeFrame) -> Result<(), GenerationError>> FrameConsumer for F {
    fn consume(
        &mut self,
        frame: CodeFrame,
        _checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self(frame).map_err(EngineError::Generation)
    }
}

pub(super) struct ConsumerGuard<'a> {
    consumer: &'a mut dyn FrameConsumer,
}

impl<'a> ConsumerGuard<'a> {
    pub(super) fn new(consumer: &'a mut dyn FrameConsumer) -> Self {
        Self { consumer }
    }

    pub(super) fn consume_work_frames(&self) -> usize {
        self.consumer.consume_work_frames()
    }

    pub(super) fn pending_frames(&self) -> usize {
        self.consumer.pending_frames()
    }

    pub(super) fn admission_policy(
        &self,
        policy: crate::admission::AdmissionPolicy,
    ) -> Result<crate::admission::AdmissionPolicy, EngineError> {
        self.consumer.admission_policy(policy)
    }

    pub(super) fn begin(
        &mut self,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.consumer.begin(checkpoint)
    }

    pub(super) fn consume(
        &mut self,
        frame: CodeFrame,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.consumer.consume(frame, checkpoint)
    }

    pub(super) fn flush(
        &mut self,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.consumer.flush(checkpoint)
    }
}

impl Drop for ConsumerGuard<'_> {
    fn drop(&mut self) {
        self.consumer.end();
    }
}

/// Allocation-free packet geometry shared by borrowed and owned PCM consumers.
pub(super) struct PacketLayout {
    pub(super) code_groups: usize,
    pub(super) code_capacity: usize,
    pub(super) sample_capacity: usize,
    pub(super) buffer_bytes: u64,
}

impl PacketLayout {
    pub(super) fn new(
        decoder: &(impl CodecDecoder + ?Sized),
        packet_frames: usize,
    ) -> Result<Self, EngineError> {
        if !(1..=MAX_CODEC_PACKET_FRAMES).contains(&packet_frames) {
            return Err(EngineError::InvalidConfiguration(
                "PCM packet_frames must be between 1 and MAX_CODEC_PACKET_FRAMES",
            ));
        }
        let code_groups = decoder.codes_per_frame();
        if code_groups == 0 {
            return Err(EngineError::InvalidConfiguration(
                "a codec frame must contain at least one code",
            ));
        }
        let overflow = || {
            EngineError::ResourceAdmission(crate::admission::AdmissionRejection::Overflow {
                term: "codec packet buffers",
            })
        };
        let code_capacity = packet_frames
            .checked_mul(code_groups)
            .ok_or_else(overflow)?;
        let sample_capacity = packet_frames * SAMPLES_PER_FRAME;
        let buffer_bytes = code_capacity
            .checked_mul(size_of::<u32>())
            .and_then(|bytes| bytes.checked_add(sample_capacity * size_of::<f32>()))
            .and_then(|bytes| u64::try_from(bytes).ok())
            .and_then(|bytes| bytes.checked_add(decoder.packet_scratch_bytes(packet_frames)))
            .ok_or_else(overflow)?;
        Ok(Self {
            code_groups,
            code_capacity,
            sample_capacity,
            buffer_bytes,
        })
    }

    pub(super) fn with_cohort_scratch(
        mut self,
        decoder: &(impl CodecDecoder + ?Sized),
        packet_frames: usize,
    ) -> Result<Self, EngineError> {
        self.buffer_bytes = self
            .buffer_bytes
            .checked_add(decoder.batch_packet_scratch_bytes(packet_frames))
            .ok_or(EngineError::ResourceAdmission(
                crate::admission::AdmissionRejection::Overflow {
                    term: "codec cohort scratch",
                },
            ))?;
        Ok(self)
    }
}

struct PcmConsumer<'a, F, D: CodecDecoder + ?Sized = dyn CodecDecoder + 'a> {
    decoder: &'a mut D,
    observer: &'a dyn SynthesisObserver,
    consume_pcm: F,
    packet_frames: usize,
    code_groups: usize,
    code_capacity: usize,
    sample_capacity: usize,
    buffer_bytes: u64,
    codes: Vec<u32>,
    pcm: Vec<f32>,
    buffered_frames: usize,
    packet_count: u64,
    sample_count: u64,
    started: bool,
}

impl<'a, F: FnMut(&[f32], usize) -> Result<(), GenerationError>, D: CodecDecoder + ?Sized>
    PcmConsumer<'a, F, D>
{
    fn new(
        decoder: &'a mut D,
        packet_frames: usize,
        observer: &'a dyn SynthesisObserver,
        consume_pcm: F,
    ) -> Result<Self, EngineError> {
        let PacketLayout {
            code_groups,
            code_capacity,
            sample_capacity,
            buffer_bytes,
        } = PacketLayout::new(decoder, packet_frames)?;
        Ok(Self {
            decoder,
            observer,
            consume_pcm,
            packet_frames,
            code_groups,
            code_capacity,
            sample_capacity,
            buffer_bytes,
            codes: Vec::new(),
            pcm: Vec::new(),
            buffered_frames: 0,
            packet_count: 0,
            sample_count: 0,
            started: false,
        })
    }

    fn emit(
        &mut self,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        if self.buffered_frames == 0 {
            return Ok(());
        }
        checkpoint()?;
        // A decoder that fails before touching its output cannot expose a previous packet.
        self.pcm.clear();
        self.decoder
            .decode_packet(&self.codes, self.buffered_frames, &mut self.pcm, checkpoint)?;
        checkpoint()?;
        self.deliver(checkpoint)
    }

    fn deliver(
        &mut self,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let expected = self.buffered_frames * SAMPLES_PER_FRAME;
        if self.pcm.len() != expected {
            return Err(pcm_error(format!(
                "codec returned {} samples for {} frames; expected {expected}",
                self.pcm.len(),
                self.buffered_frames,
            )));
        }
        if let Some(index) = self.pcm.iter().position(|sample| !sample.is_finite()) {
            return Err(pcm_error(format!(
                "codec returned a non-finite sample at packet index {index}"
            )));
        }
        checkpoint()?;
        (self.consume_pcm)(&self.pcm, self.buffered_frames).map_err(EngineError::Generation)?;
        self.packet_count += 1;
        self.sample_count += self.pcm.len() as u64;
        self.observer.on_event(SynthesisEvent::PacketEmitted {
            frame_count: self.buffered_frames,
            sample_count: self.pcm.len(),
        });
        self.codes.clear();
        self.buffered_frames = 0;
        Ok(())
    }

    fn buffer_frame(&mut self, frame: CodeFrame) -> Result<(), EngineError> {
        if frame.codes.len() != self.code_groups {
            return Err(pcm_error(format!(
                "generated frame contains {} codes; codec requires {}",
                frame.codes.len(),
                self.code_groups,
            )));
        }
        if self.buffered_frames == self.packet_frames {
            return Err(pcm_error(
                "a ready codec packet must be decoded before buffering another frame",
            ));
        }
        self.codes.extend_from_slice(&frame.codes);
        self.buffered_frames += 1;
        Ok(())
    }
}

impl<F: FnMut(&[f32], usize) -> Result<(), GenerationError>, D: CodecDecoder + ?Sized> FrameConsumer
    for PcmConsumer<'_, F, D>
{
    fn consume_work_frames(&self) -> usize {
        if self.buffered_frames.saturating_add(1) == self.packet_frames {
            self.packet_frames
        } else {
            1
        }
    }

    fn pending_frames(&self) -> usize {
        self.buffered_frames
    }

    fn buffer_bytes(&self) -> u64 {
        self.buffer_bytes
    }

    fn begin(
        &mut self,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.codes
            .try_reserve_exact(self.code_capacity)
            .map_err(|error| pcm_error(format!("cannot allocate codec packet: {error}")))?;
        self.pcm
            .try_reserve_exact(self.sample_capacity)
            .map_err(|error| pcm_error(format!("cannot allocate PCM packet: {error}")))?;
        self.started = true;
        self.decoder.begin_utterance(checkpoint)
    }

    fn consume(
        &mut self,
        frame: CodeFrame,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.buffer_frame(frame)?;
        if self.buffered_frames == self.packet_frames {
            self.emit(checkpoint)?;
        }
        Ok(())
    }

    fn flush(
        &mut self,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.emit(checkpoint)
    }

    fn end(&mut self) {
        self.end_decoder();
    }
}

// Owned by a live batch row or by the singleton facade. End even after a
// partial begin or a callback unwind, while its engine lease is still held.
impl<F, D: CodecDecoder + ?Sized> Drop for PcmConsumer<'_, F, D> {
    fn drop(&mut self) {
        self.end_decoder();
    }
}

impl<F, D: CodecDecoder + ?Sized> PcmConsumer<'_, F, D> {
    fn end_decoder(&mut self) {
        if std::mem::take(&mut self.started) {
            self.decoder.end_utterance();
        }
    }
}

/// Retain the decoder type without changing singleton or erased-decoder paths.
struct CodecBatchConsumer<'a, F, D: CodecDecoder>(PcmConsumer<'a, F, D>);

impl<'a, F, D: CodecDecoder> CodecBatchConsumer<'a, F, D> {
    fn new(mut consumer: PcmConsumer<'a, F, D>) -> Result<Self, EngineError> {
        consumer.buffer_bytes = consumer
            .buffer_bytes
            .checked_add(
                consumer
                    .decoder
                    .batch_packet_scratch_bytes(consumer.packet_frames),
            )
            .ok_or(EngineError::ResourceAdmission(
                crate::admission::AdmissionRejection::Overflow {
                    term: "codec cohort scratch",
                },
            ))?;
        Ok(Self(consumer))
    }
}

impl<F: FnMut(&[f32], usize) -> Result<(), GenerationError>, D: CodecDecoder> FrameConsumer
    for CodecBatchConsumer<'_, F, D>
{
    fn buffer_bytes(&self) -> u64 {
        self.0.buffer_bytes
    }

    fn pending_frames(&self) -> usize {
        self.0.buffered_frames
    }

    fn begin(
        &mut self,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.0.begin(checkpoint)
    }

    fn consume(
        &mut self,
        frame: CodeFrame,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.0.consume(frame, checkpoint)
    }

    fn flush(
        &mut self,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.0.flush(checkpoint)
    }

    fn consume_batch(rows: &mut [ConsumerBatchRow<'_, Self>]) {
        let mut pending = vec![(0_u64, None); rows.len()];
        for (index, row) in rows.iter_mut().enumerate() {
            row.result = (|| {
                row.checkpoint.check()?;
                for frame in std::mem::take(&mut row.frames) {
                    let _scope = row.checkpoint.scope();
                    row.checkpoint.check()?;
                    let buffered = row.consumer.0.buffer_frame(frame);
                    row.checkpoint.check()?;
                    buffered?;
                    if row.consumer.0.buffered_frames == row.consumer.0.packet_frames {
                        // The frame that fills the packet earns no time until
                        // decoding, callback, and the original checkpoint pass.
                        pending[index].0 += 1;
                    } else {
                        row.checkpoint.record_progress()?;
                        row.delivered_frames.set(row.delivered_frames.get() + 1);
                    }
                }
                Ok(())
            })();
        }

        let mut indices = Vec::new();
        let mut packets = Vec::new();
        for (index, row) in rows.iter_mut().enumerate() {
            let consumer = &mut row.consumer.0;
            if row.result.is_err()
                || consumer.buffered_frames == 0
                || (!row.flush && consumer.buffered_frames != consumer.packet_frames)
            {
                continue;
            }
            let checkpoint = row.checkpoint.with_frames(consumer.buffered_frames);
            if let Err(error) = checkpoint.check() {
                row.result = Err(error);
                continue;
            }
            consumer.pcm.clear();
            indices.push(index);
            packets.push(CodecPacket {
                decoder: &mut *consumer.decoder,
                codes: &consumer.codes,
                frames: consumer.buffered_frames,
                output: &mut consumer.pcm,
                checkpoint,
            });
        }
        let mut decoded: Vec<_> = packets
            .iter()
            .map(|_| {
                Err(pcm_error(
                    "codec batch hook did not report a packet outcome",
                ))
            })
            .collect();
        if !packets.is_empty() {
            D::decode_packets(&mut packets, &mut decoded);
        }
        drop(packets);

        for (index, decoded) in indices.into_iter().zip(decoded) {
            pending[index].1 = Some(decoded);
        }
        for (row, (credits, decoded)) in rows.iter_mut().zip(pending) {
            if row.result.is_err() {
                continue;
            }
            row.result = (|| {
                // Peer codec work and earlier callbacks count toward every live
                // row's deadline, including an empty EOS or a buffered partial.
                let work = row.checkpoint.with_frames(row.consumer.0.buffered_frames);
                work.check()?;
                if let Some(decoded) = decoded {
                    decoded?;
                    let _scope = work.scope();
                    let delivered = row.consumer.0.deliver(&|| work.check());
                    work.check()?;
                    delivered?;
                    work.record_progress()?;
                    row.delivered_frames
                        .set(row.delivered_frames.get() + credits);
                }
                Ok(())
            })();
        }
    }

    fn end(&mut self) {
        self.0.end_decoder();
    }
}

fn pcm_error(message: impl Into<String>) -> EngineError {
    EngineError::Generation(GenerationError::new(message))
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };
    use std::time::Duration;

    use super::*;
    use crate::{
        EngineConfig, EngineStage, FrameStep, NormalizationOptions, NormalizationTrace,
        PreparedText, TextPreparationError, UtteranceStart,
        admission::{AdmissionPolicy, StopReason},
    };

    #[derive(Default)]
    struct Preparer(AtomicUsize);

    impl TextPreparer for Preparer {
        fn prepare(
            &self,
            _: &str,
            options: &NormalizationOptions,
        ) -> Result<PreparedText, TextPreparationError> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(PreparedText::new(
                vec![1, 2],
                NormalizationTrace {
                    mode: options.mode,
                    unicode_version: "test".into(),
                    changes: Vec::new(),
                },
            ))
        }
    }

    struct Generator {
        total: usize,
        next: usize,
        begins: usize,
        steps: usize,
        appends: usize,
        fail_at: Option<usize>,
        code_groups: usize,
        continuation: bool,
        finished: bool,
        fail_begin: bool,
        begin_calls: Option<Arc<AtomicUsize>>,
    }

    impl Generator {
        fn new(total: usize) -> Self {
            Self {
                total,
                next: 0,
                begins: 0,
                steps: 0,
                appends: 0,
                fail_at: None,
                code_groups: 2,
                continuation: false,
                finished: false,
                fail_begin: false,
                begin_calls: None,
            }
        }
    }

    impl FrameGenerator for Generator {
        fn begin_utterance(
            &mut self,
            _: &PreparedText,
            mode: UtteranceStart,
        ) -> Result<(), GenerationError> {
            self.next = 0;
            self.begins += 1;
            if let Some(calls) = &self.begin_calls {
                calls.fetch_add(1, Ordering::Relaxed);
            }
            if self.fail_begin {
                return Err(GenerationError::new("prefill failed"));
            }
            self.continuation = mode == UtteranceStart::Continuation;
            self.finished = false;
            Ok(())
        }

        fn append_text(&mut self, prepared: &PreparedText) -> Result<(), GenerationError> {
            self.appends += 1;
            self.total += prepared.token_ids.len();
            Ok(())
        }

        fn finish_text(&mut self) -> Result<(), GenerationError> {
            self.finished = true;
            Ok(())
        }

        fn next_frame(&mut self) -> Result<FrameStep, GenerationError> {
            self.steps += 1;
            if self.fail_at == Some(self.next) {
                return Err(GenerationError::new("generator failed"));
            }
            if self.next == self.total {
                return Ok(if self.continuation && !self.finished {
                    FrameStep::AwaitingText
                } else {
                    FrameStep::Finished
                });
            }
            self.next += 1;
            Ok(FrameStep::Frame(CodeFrame {
                codes: vec![self.next as u32; self.code_groups],
            }))
        }
    }

    #[derive(Default)]
    struct Decoder {
        begins: usize,
        ends: usize,
        packets: Vec<usize>,
        active: bool,
        history: u32,
        fail_begin: bool,
        cancel_begin: Option<CancellationToken>,
        fail_decode_at: Option<usize>,
        invalid_output: u8,
        cancel_decode: Option<CancellationToken>,
        decode_delay: Duration,
        scratch: u64,
        on_end: Option<Box<dyn FnMut()>>,
    }

    impl CodecDecoder for Decoder {
        fn codes_per_frame(&self) -> usize {
            2
        }

        fn packet_scratch_bytes(&self, _: usize) -> u64 {
            self.scratch
        }

        fn begin_utterance(
            &mut self,
            checkpoint: &dyn Fn() -> Result<(), EngineError>,
        ) -> Result<(), EngineError> {
            checkpoint()?;
            self.begins += 1;
            self.active = true;
            self.history = 0;
            if let Some(cancellation) = &self.cancel_begin {
                cancellation.cancel();
                checkpoint()?;
            }
            if self.fail_begin {
                Err(pcm_error("reference prime failed"))
            } else {
                Ok(())
            }
        }

        fn decode_packet(
            &mut self,
            codes: &[u32],
            frames: usize,
            output: &mut Vec<f32>,
            _: &dyn Fn() -> Result<(), EngineError>,
        ) -> Result<(), EngineError> {
            assert!(
                self.active,
                "codec state must stay live through the final partial packet"
            );
            assert_eq!(codes.len(), frames * 2);
            self.packets.push(frames);
            if self.fail_decode_at == Some(self.packets.len()) {
                return Err(pcm_error("decoder failed"));
            }
            output.clear();
            for row in codes.as_chunks::<2>().0 {
                self.history += row[0];
                output.resize(
                    output.len() + SAMPLES_PER_FRAME,
                    self.history as f32 / 100.0,
                );
            }
            match self.invalid_output {
                1 => {
                    output.pop();
                }
                2 => output[0] = f32::NAN,
                _ => {}
            }
            if !self.decode_delay.is_zero() {
                std::thread::sleep(self.decode_delay);
            }
            if let Some(cancellation) = &self.cancel_decode {
                cancellation.cancel();
            }
            Ok(())
        }

        fn end_utterance(&mut self) {
            self.active = false;
            self.history = 0;
            self.ends += 1;
            if let Some(on_end) = &mut self.on_end {
                on_end();
            }
        }
    }

    fn config(cap: u64) -> EngineConfig {
        EngineConfig {
            admission: AdmissionPolicy {
                max_new_tokens: cap,
                heuristic_eos_backstop: false,
                ..AdmissionPolicy::default()
            },
            ..EngineConfig::default()
        }
    }

    fn run(
        engine: &TtsEngine,
        generator: &mut Generator,
        decoder: &mut Decoder,
        packet_frames: usize,
        cancellation: &CancellationToken,
        observer: &dyn SynthesisObserver,
        sink: impl FnMut(&[f32], usize) -> Result<(), GenerationError>,
    ) -> Result<PcmSynthesisResult, EngineError> {
        engine.synthesize_pcm_to(
            SynthesisRequest::new("test"),
            &Preparer::default(),
            generator,
            decoder,
            packet_frames,
            cancellation,
            observer,
            None,
            sink,
        )
    }

    fn batch_request(
        generator: Generator,
        decoder: &mut Decoder,
        packet_frames: usize,
        cancellation: CancellationToken,
    ) -> PreparedPcmBatchRequest<'_, Generator> {
        PreparedPcmBatchRequest {
            request: PreparedBatchRequest {
                prepared: Preparer::default()
                    .prepare("test", &NormalizationOptions::default())
                    .unwrap(),
                generator,
                cancellation,
            },
            decoder,
            packet_frames,
        }
    }

    fn batch_row(
        decoder: &mut Decoder,
        total: usize,
        packet_frames: usize,
    ) -> PreparedPcmBatchRequest<'_, Generator> {
        batch_request(
            Generator::new(total),
            decoder,
            packet_frames,
            CancellationToken::new(),
        )
    }

    struct BatchDecoder<'a> {
        inner: Decoder,
        index: usize,
        cohorts: &'a std::cell::RefCell<Vec<Vec<(usize, usize)>>>,
        batch_scratch: u64,
        omit_outcome: bool,
        panic_batch: bool,
    }

    impl CodecDecoder for BatchDecoder<'_> {
        fn codes_per_frame(&self) -> usize {
            self.inner.codes_per_frame()
        }

        fn packet_scratch_bytes(&self, frames: usize) -> u64 {
            self.inner.packet_scratch_bytes(frames)
        }

        fn batch_packet_scratch_bytes(&self, _: usize) -> u64 {
            self.batch_scratch
        }

        fn begin_utterance(
            &mut self,
            checkpoint: &dyn Fn() -> Result<(), EngineError>,
        ) -> Result<(), EngineError> {
            self.inner.begin_utterance(checkpoint)
        }

        fn decode_packet(
            &mut self,
            _: &[u32],
            _: usize,
            _: &mut Vec<f32>,
            _: &dyn Fn() -> Result<(), EngineError>,
        ) -> Result<(), EngineError> {
            panic!("a typed codec batch must reach the concrete cohort override")
        }

        fn decode_packets(
            packets: &mut [CodecPacket<'_, Self>],
            outputs: &mut [Result<(), EngineError>],
        ) {
            assert_eq!(packets.len(), outputs.len());
            assert!(
                !packets.is_empty(),
                "empty cohorts must not dispatch codec work"
            );
            packets[0].decoder.cohorts.borrow_mut().push(
                packets
                    .iter()
                    .map(|packet| (packet.decoder.index, packet.frames))
                    .collect(),
            );
            for (packet, output) in packets.iter_mut().zip(outputs) {
                assert!(!packet.decoder.panic_batch, "codec cohort panicked");
                if !packet.decoder.omit_outcome {
                    let _scope = packet.checkpoint.scope();
                    *output = packet.checkpoint.check().and_then(|()| {
                        packet.decoder.inner.decode_packet(
                            packet.codes,
                            packet.frames,
                            packet.output,
                            &|| packet.checkpoint.check(),
                        )
                    });
                }
            }
        }

        fn end_utterance(&mut self) {
            self.inner.end_utterance();
        }
    }

    fn codec_batch_request<D: CodecDecoder>(
        generator: Generator,
        decoder: &mut D,
        packet_frames: usize,
        cancellation: CancellationToken,
    ) -> PreparedCodecBatchRequest<'_, Generator, D> {
        PreparedCodecBatchRequest {
            request: PreparedBatchRequest {
                prepared: Preparer::default()
                    .prepare("test", &NormalizationOptions::default())
                    .unwrap(),
                generator,
                cancellation,
            },
            decoder,
            packet_frames,
        }
    }

    #[test]
    fn codec_batch_dispatches_ragged_full_and_final_packets_with_singleton_pcm() {
        let engine = TtsEngine::new(config(5)).unwrap();
        let totals = [3, 8, 2, 0];
        for schedules in [[4, 2, 1, 7], [1, 4, 7, 2]] {
            let cohorts = std::cell::RefCell::new(Vec::new());
            let mut decoders: Vec<_> = (0..totals.len())
                .map(|index| BatchDecoder {
                    inner: Decoder::default(),
                    index,
                    cohorts: &cohorts,
                    batch_scratch: 0,
                    omit_outcome: false,
                    panic_batch: false,
                })
                .collect();
            let requests = decoders
                .iter_mut()
                .enumerate()
                .map(|(index, decoder)| {
                    codec_batch_request(
                        Generator::new(totals[index]),
                        decoder,
                        schedules[index],
                        CancellationToken::new(),
                    )
                })
                .collect();
            let mut audio = totals.map(|_| Vec::new());
            let results = engine
                .synthesize_prepared_codec_batch_to(
                    requests,
                    Default::default(),
                    |index, samples, frames| {
                        assert!(frames <= schedules[index]);
                        assert_eq!(samples.len(), frames * SAMPLES_PER_FRAME);
                        audio[index].extend_from_slice(samples);
                        Ok(())
                    },
                )
                .unwrap();
            for index in 0..totals.len() {
                let mut expected = Vec::new();
                let reference = run(
                    &engine,
                    &mut Generator::new(totals[index]),
                    &mut Decoder::default(),
                    schedules[index],
                    &CancellationToken::new(),
                    &|_| {},
                    |pcm, _| {
                        expected.extend_from_slice(pcm);
                        Ok(())
                    },
                )
                .unwrap();
                assert_eq!(results[index], Ok(reference));
                assert_eq!(audio[index], expected);
                assert_eq!(
                    (decoders[index].inner.begins, decoders[index].inner.ends),
                    (1, 1)
                );
            }
            let cohorts = cohorts.borrow();
            assert!(cohorts.iter().any(|cohort| cohort.len() > 1));
            assert!(
                cohorts
                    .iter()
                    .flatten()
                    .all(|&(index, frames)| index != 3 && frames > 0)
            );
            if schedules == [4, 2, 1, 7] {
                assert!(cohorts.contains(&vec![(0, 3), (1, 2)]), "{cohorts:?}");
            }
        }
    }

    #[test]
    fn codec_batch_keeps_default_decoder_implementations_source_compatible() {
        let engine = TtsEngine::new(config(5)).unwrap();
        let mut decoder = Decoder::default();
        let request =
            codec_batch_request(Generator::new(3), &mut decoder, 2, CancellationToken::new());
        let mut delivered = 0;
        let results = engine
            .synthesize_prepared_codec_batch_to(
                vec![request],
                Default::default(),
                |_, _, frames| {
                    delivered += frames;
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(delivered, 3);
        assert_eq!(decoder.packets, [2, 1]);
        assert_eq!(results[0].as_ref().unwrap().packet_count, 2);
        assert_eq!((decoder.begins, decoder.ends), (1, 1));
    }

    #[test]
    fn codec_batch_isolates_failed_omitted_malformed_and_cancelled_rows() {
        let engine = TtsEngine::new(config(5)).unwrap();
        for cancelled_packet_frames in [1, 4] {
            let cancelled = CancellationToken::new();
            let cohorts = std::cell::RefCell::new(Vec::new());
            let mut decoders: Vec<_> = (0..8)
                .map(|index| BatchDecoder {
                    inner: Decoder {
                        fail_decode_at: (index == 1).then_some(1),
                        invalid_output: if index == 2 { 2 } else { 0 },
                        fail_begin: index == 7,
                        ..Decoder::default()
                    },
                    index,
                    cohorts: &cohorts,
                    batch_scratch: 0,
                    omit_outcome: index == 3,
                    panic_batch: false,
                })
                .collect();
            let requests = decoders
                .iter_mut()
                .enumerate()
                .map(|(index, decoder)| {
                    codec_batch_request(
                        Generator::new(3),
                        decoder,
                        if index == 4 {
                            cancelled_packet_frames
                        } else {
                            1
                        },
                        if index == 4 {
                            cancelled.clone()
                        } else {
                            CancellationToken::new()
                        },
                    )
                })
                .collect();
            let mut delivered = [0; 8];
            let results = engine
                .synthesize_prepared_codec_batch_to(
                    requests,
                    Default::default(),
                    |index, _, frames| {
                        if index == 0 {
                            cancelled.cancel();
                        }
                        if index == 5 {
                            return Err(GenerationError::new("sink failed"));
                        }
                        delivered[index] += frames;
                        Ok(())
                    },
                )
                .unwrap();
            assert!(results[0].is_ok());
            assert_eq!(results[1], Err(pcm_error("decoder failed")));
            assert_eq!(
                results[2],
                Err(pcm_error(
                    "codec returned a non-finite sample at packet index 0"
                ))
            );
            assert_eq!(
                results[3],
                Err(pcm_error(
                    "codec batch hook did not report a packet outcome"
                ))
            );
            assert_eq!(results[4], Err(EngineError::Cancelled));
            assert_eq!(results[5], Err(pcm_error("sink failed")));
            assert!(results[6].is_ok());
            assert_eq!(results[7], Err(pcm_error("reference prime failed")));
            assert_eq!(delivered, [3, 0, 0, 0, 0, 0, 3, 0]);
            if cancelled_packet_frames == 4 {
                assert!(
                    decoders[4].inner.packets.is_empty(),
                    "cancelled partial codes must be discarded"
                );
            } else {
                assert_eq!(
                    decoders[4].inner.packets,
                    [1],
                    "already decoded PCM must not reach its cancelled callback"
                );
            }
            assert!(
                decoders
                    .iter()
                    .all(|decoder| { decoder.inner.ends == 1 && !decoder.inner.active })
            );
        }
    }

    #[test]
    fn codec_batch_checks_empty_eos_and_buffered_peers_after_callbacks() {
        let engine = TtsEngine::new(config(5)).unwrap();
        let cancelled = CancellationToken::new();
        let cohorts = std::cell::RefCell::new(Vec::new());
        let totals = [1, 0, 3];
        let mut decoders: Vec<_> = (0..totals.len())
            .map(|index| BatchDecoder {
                inner: Decoder::default(),
                index,
                cohorts: &cohorts,
                batch_scratch: 0,
                omit_outcome: false,
                panic_batch: false,
            })
            .collect();
        let requests = decoders
            .iter_mut()
            .enumerate()
            .map(|(index, decoder)| {
                codec_batch_request(
                    Generator::new(totals[index]),
                    decoder,
                    if index == 0 { 1 } else { 4 },
                    if index == 0 {
                        CancellationToken::new()
                    } else {
                        cancelled.clone()
                    },
                )
            })
            .collect();
        let mut delivered = Vec::new();
        let results = engine
            .synthesize_prepared_codec_batch_to(requests, Default::default(), |index, _, _| {
                delivered.push(index);
                cancelled.cancel();
                Ok(())
            })
            .unwrap();
        assert!(results[0].is_ok());
        assert_eq!(
            results[1],
            Err(EngineError::Cancelled),
            "empty EOS must check after peer delivery"
        );
        assert_eq!(
            results[2],
            Err(EngineError::Cancelled),
            "buffered codes must be discarded"
        );
        assert_eq!(delivered, [0]);
        assert_eq!(*cohorts.borrow(), [vec![(0, 1)]]);
        assert!(
            decoders[1..]
                .iter()
                .all(|decoder| decoder.inner.packets.is_empty())
        );
        assert!(
            decoders
                .iter()
                .all(|decoder| decoder.inner.ends == 1 && !decoder.inner.active)
        );
    }

    #[test]
    fn codec_batch_admits_retained_scratch_before_prefill_and_decoder_begin() {
        let mut settings = config(5);
        let base = settings.admission.admit(2).unwrap();
        let schedules = [1, 4];
        let retained = [101, 203];
        let total = base.weights_resident_bytes
            + 2 * (base.predicted_peak_bytes - base.weights_resident_bytes)
            + schedules
                .iter()
                .zip(retained)
                .map(|(frames, scratch)| {
                    (frames * (2 * size_of::<u32>() + SAMPLES_PER_FRAME * size_of::<f32>())) as u64
                        + 13
                        + scratch
                })
                .sum::<u64>();
        settings.admission.budget_bytes = total - 1;
        for should_fit in [false, true] {
            let engine = TtsEngine::new(settings.clone()).unwrap();
            let prefill_calls = Arc::new(AtomicUsize::new(0));
            let cohorts = std::cell::RefCell::new(Vec::new());
            let mut decoders: Vec<_> = retained
                .iter()
                .enumerate()
                .map(|(index, &scratch)| BatchDecoder {
                    inner: Decoder {
                        scratch: 13,
                        ..Decoder::default()
                    },
                    index,
                    cohorts: &cohorts,
                    batch_scratch: scratch,
                    omit_outcome: false,
                    panic_batch: false,
                })
                .collect();
            let requests = decoders
                .iter_mut()
                .enumerate()
                .map(|(index, decoder)| {
                    let mut generator = Generator::new(2);
                    generator.begin_calls = Some(Arc::clone(&prefill_calls));
                    codec_batch_request(
                        generator,
                        decoder,
                        schedules[index],
                        CancellationToken::new(),
                    )
                })
                .collect();
            let result = engine.synthesize_prepared_codec_batch_to(
                requests,
                Default::default(),
                |_, _, _| Ok(()),
            );
            if should_fit {
                assert!(result.unwrap().iter().all(Result::is_ok));
                assert_eq!(prefill_calls.load(Ordering::Relaxed), 2);
                assert!(
                    decoders
                        .iter()
                        .all(|decoder| decoder.inner.begins == 1 && decoder.inner.ends == 1)
                );
            } else {
                assert_eq!(
                    result,
                    Err(EngineError::BatchResourceAdmission {
                        predicted_peak_bytes: total,
                        budget_bytes: total - 1,
                    })
                );
                assert_eq!(prefill_calls.load(Ordering::Relaxed), 0);
                assert!(cohorts.borrow().is_empty());
                assert!(
                    decoders
                        .iter()
                        .all(|decoder| decoder.inner.begins == 0 && decoder.inner.ends == 0)
                );
            }
            settings.admission.budget_bytes += 1;
        }
    }

    #[test]
    fn codec_batch_cannot_credit_the_current_frame_before_its_callback_checkpoint() {
        let cohorts = std::cell::RefCell::new(Vec::new());
        let mut decoder = BatchDecoder {
            inner: Decoder::default(),
            index: 0,
            cohorts: &cohorts,
            batch_scratch: 0,
            omit_outcome: false,
            panic_batch: false,
        };
        let credits = std::cell::Cell::new(0);
        let expired = std::cell::Cell::new(false);
        let checkpoint = || {
            if expired.get() && credits.get() == 0 {
                Err(EngineError::BudgetExceeded(EngineStage::Synthesis))
            } else {
                Ok(())
            }
        };
        let mut consumer = CodecBatchConsumer::new(
            PcmConsumer::new(&mut decoder, 1, &|_| {}, |_, _| {
                expired.set(true);
                Ok(())
            })
            .unwrap(),
        )
        .unwrap();
        consumer.begin(&checkpoint).unwrap();
        let mut rows = [ConsumerBatchRow {
            consumer: &mut consumer,
            frames: vec![CodeFrame { codes: vec![1, 1] }],
            flush: false,
            checkpoint: crate::WorkCheckpoint::untracked(&checkpoint),
            delivered_frames: &credits,
            result: Ok(()),
        }];
        CodecBatchConsumer::consume_batch(&mut rows);
        assert_eq!(
            rows[0].result,
            Err(EngineError::BudgetExceeded(EngineStage::Synthesis))
        );
        assert_eq!(credits.get(), 0);
    }

    #[test]
    fn codec_batch_unwind_ends_every_decoder_while_the_engine_lease_is_held() {
        let engine = Arc::new(TtsEngine::new(config(5)).unwrap());
        let cleanups = Arc::new(AtomicUsize::new(0));
        let cohorts = std::cell::RefCell::new(Vec::new());
        let mut decoders: Vec<_> = (0..2)
            .map(|index| {
                let engine = Arc::clone(&engine);
                let cleanups = Arc::clone(&cleanups);
                BatchDecoder {
                    inner: Decoder {
                        on_end: Some(Box::new(move || {
                            assert_eq!(
                                engine.synthesize_prepared_batch_to::<Generator>(
                                    Vec::new(),
                                    Default::default(),
                                    |_, _| Ok(()),
                                ),
                                Err(EngineError::Busy)
                            );
                            cleanups.fetch_add(1, Ordering::Relaxed);
                        })),
                        ..Decoder::default()
                    },
                    index,
                    cohorts: &cohorts,
                    batch_scratch: 0,
                    omit_outcome: false,
                    panic_batch: index == 0,
                }
            })
            .collect();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let requests = decoders
                .iter_mut()
                .map(|decoder| {
                    codec_batch_request(Generator::new(1), decoder, 4, CancellationToken::new())
                })
                .collect();
            let _ = engine.synthesize_prepared_codec_batch_to(
                requests,
                Default::default(),
                |_, _, _| Ok(()),
            );
        }));
        assert!(outcome.is_err());
        assert_eq!(cleanups.load(Ordering::Relaxed), 2);
        assert!(
            engine
                .synthesize_prepared_batch_to::<Generator>(
                    Vec::new(),
                    Default::default(),
                    |_, _| Ok(()),
                )
                .is_ok()
        );
    }

    #[test]
    fn pcm_batch_matches_singletons_through_eos_and_frame_caps() {
        let engine = TtsEngine::new(config(5)).unwrap();
        let cases = [(3, 2), (8, 4), (0, 1)];
        let mut decoders = cases.map(|_| Decoder::default());
        let requests = decoders
            .iter_mut()
            .zip(cases)
            .map(|(decoder, (total, packet))| batch_row(decoder, total, packet))
            .collect();
        let mut audio = cases.map(|_| Vec::new());
        let results = engine
            .synthesize_prepared_pcm_batch_to(requests, Default::default(), |i, pcm, frames| {
                assert_eq!(pcm.len(), frames * SAMPLES_PER_FRAME);
                audio[i].extend_from_slice(pcm);
                Ok(())
            })
            .unwrap();
        for (i, (total, packet)) in cases.into_iter().enumerate() {
            let mut expected = Vec::new();
            let reference = run(
                &engine,
                &mut Generator::new(total),
                &mut Decoder::default(),
                packet,
                &CancellationToken::new(),
                &|_| {},
                |pcm, _| {
                    expected.extend_from_slice(pcm);
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(results[i].as_ref().unwrap(), &reference);
            assert_eq!(audio[i], expected);
            assert_eq!((decoders[i].begins, decoders[i].ends), (1, 1));
        }
    }

    #[test]
    fn pcm_batch_isolates_codec_errors_and_cancellation_during_partial_flush() {
        let engine = TtsEngine::new(config(8)).unwrap();
        let cancel = CancellationToken::new();
        let mut decoders = [
            Decoder {
                fail_begin: true,
                ..Default::default()
            },
            Decoder {
                cancel_decode: Some(cancel.clone()),
                ..Default::default()
            },
            Decoder {
                invalid_output: 2,
                ..Default::default()
            },
            Decoder::default(),
            Decoder::default(),
            Decoder::default(),
        ];
        let mut requests: Vec<_> = decoders.iter_mut().map(|d| batch_row(d, 1, 4)).collect();
        requests[1].request.cancellation = cancel;
        requests[5].packet_frames = 0;
        let mut invoked = Vec::new();
        let results = engine
            .synthesize_prepared_pcm_batch_to(requests, Default::default(), |i, _, _| {
                invoked.push(i);
                if i == 3 {
                    return Err(GenerationError::new("sink closed"));
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(invoked, [3, 4]);
        assert_eq!(results[0], Err(pcm_error("reference prime failed")));
        assert_eq!(results[1], Err(EngineError::Cancelled));
        assert_eq!(
            results[2],
            Err(pcm_error(
                "codec returned a non-finite sample at packet index 0"
            ))
        );
        assert_eq!(results[3], Err(pcm_error("sink closed")));
        assert_eq!(
            results[4].as_ref().unwrap().sample_count,
            SAMPLES_PER_FRAME as u64
        );
        assert!(matches!(
            results[5],
            Err(EngineError::InvalidConfiguration(_))
        ));
        for (i, d) in decoders.iter().enumerate() {
            assert_eq!(d.begins, usize::from(i != 5));
            assert_eq!(d.ends, d.begins);
        }
    }

    #[test]
    fn pcm_batch_charges_each_decoders_private_scratch_before_begin() {
        let mut config = config(1);
        config.admission.weights_resident_bytes = 0;
        config.admission.ring_buffer_bytes = 0;
        config.admission.budget_bytes = 30_000_000;
        let engine = TtsEngine::new(config).unwrap();
        let mut decoders = [(); 2].map(|_| Decoder {
            scratch: 12_000_000,
            ..Default::default()
        });
        let requests = decoders.iter_mut().map(|d| batch_row(d, 1, 1)).collect();
        let result =
            engine.synthesize_prepared_pcm_batch_to(requests, Default::default(), |_, _, _| {
                panic!("over budget")
            });
        assert!(matches!(
            result,
            Err(EngineError::BatchResourceAdmission { .. })
        ));
        assert!(decoders.iter().all(|d| d.begins == 0 && d.ends == 0));
    }

    #[test]
    fn pcm_batch_matches_singletons_with_independent_packet_schedules_and_caps() {
        let engine = TtsEngine::new(config(5)).unwrap();
        for schedules in [[1, 2, 4], [4, 1, 7], [7, 4, 1]] {
            let totals = [7, 3, 0];
            let mut decoders: Vec<_> = (0..3).map(|_| Decoder::default()).collect();
            let requests = decoders
                .iter_mut()
                .enumerate()
                .map(|(index, decoder)| {
                    batch_request(
                        Generator::new(totals[index]),
                        decoder,
                        schedules[index],
                        CancellationToken::new(),
                    )
                })
                .collect();
            let mut batched = [Vec::new(), Vec::new(), Vec::new()];
            let results = engine
                .synthesize_prepared_pcm_batch_to(
                    requests,
                    BatchSchedulerConfig::default(),
                    |index, samples, frames| {
                        assert!(frames <= schedules[index]);
                        assert_eq!(samples.len(), frames * SAMPLES_PER_FRAME);
                        batched[index].extend_from_slice(samples);
                        Ok(())
                    },
                )
                .unwrap();
            for index in 0..3 {
                let mut singleton = Vec::new();
                let reference = run(
                    &engine,
                    &mut Generator::new(totals[index]),
                    &mut Decoder::default(),
                    schedules[index],
                    &CancellationToken::new(),
                    &|_| {},
                    |samples, _| {
                        singleton.extend_from_slice(samples);
                        Ok(())
                    },
                )
                .unwrap();
                assert_eq!(batched[index], singleton, "row {index}, {schedules:?}");
                assert_eq!(results[index], Ok(reference));
                let decoder = &decoders[index];
                assert_eq!(
                    (decoder.begins, decoder.ends, decoder.active),
                    (1, 1, false)
                );
            }
            assert_eq!(
                results[0].as_ref().unwrap().synthesis.stop_reason,
                StopReason::FrameCapReached
            );
            assert_eq!(
                results[1].as_ref().unwrap().synthesis.stop_reason,
                StopReason::EndOfSpeech
            );
            assert_eq!(results[2].as_ref().unwrap().packet_count, 0);
        }
    }

    #[test]
    fn pcm_batch_isolates_initialization_model_codec_and_sink_failures() {
        let engine = TtsEngine::new(config(8)).unwrap();
        let mut decoders: Vec<_> = (0..7).map(|_| Decoder::default()).collect();
        decoders[0].fail_begin = true;
        decoders[2].fail_decode_at = Some(2);
        decoders[4].invalid_output = 2;
        let prefill_calls = Arc::new(AtomicUsize::new(0));
        let requests = decoders
            .iter_mut()
            .enumerate()
            .map(|(index, decoder)| {
                let mut generator = Generator::new(5);
                if index == 0 {
                    generator.begin_calls = Some(Arc::clone(&prefill_calls));
                }
                if index == 1 {
                    generator.fail_at = Some(1);
                }
                if index == 5 {
                    generator.fail_begin = true;
                }
                batch_request(
                    generator,
                    decoder,
                    if index == 1 { 4 } else { 2 },
                    CancellationToken::new(),
                )
            })
            .collect();
        let mut delivered = [0usize; 7];
        let results = engine
            .synthesize_prepared_pcm_batch_to(
                requests,
                BatchSchedulerConfig::default(),
                |index, _, frames| {
                    if index == 3 {
                        return Err(GenerationError::new("sink failed"));
                    }
                    delivered[index] += frames;
                    Ok(())
                },
            )
            .unwrap();
        for (index, message) in [
            (0, "reference prime failed"),
            (1, "generator failed"),
            (2, "decoder failed"),
            (3, "sink failed"),
            (5, "prefill failed"),
        ] {
            assert_eq!(results[index], Err(pcm_error(message)), "row {index}");
        }
        assert!(
            matches!(&results[4], Err(EngineError::Generation(error)) if error.to_string().contains("non-finite"))
        );
        assert!(results[6].is_ok());
        assert_eq!(delivered, [0, 0, 2, 0, 0, 0, 5]);
        assert_eq!(
            prefill_calls.load(Ordering::Relaxed),
            1,
            "failed reference priming must not retry its initialized generator"
        );
        for (index, decoder) in decoders.iter().enumerate() {
            let began = usize::from(index != 5);
            assert_eq!(
                (decoder.begins, decoder.ends, decoder.active),
                (began, began, false)
            );
        }
    }

    #[test]
    fn pcm_batch_cancellation_discards_peer_partial_packets_and_final_callbacks_cannot_succeed() {
        let engine = TtsEngine::new(config(8)).unwrap();
        let cancelled_peer = CancellationToken::new();
        let cancelled_final = CancellationToken::new();
        let mut decoders: Vec<_> = (0..3).map(|_| Decoder::default()).collect();
        let requests = decoders
            .iter_mut()
            .enumerate()
            .map(|(index, decoder)| {
                batch_request(
                    Generator::new(if index == 2 { 1 } else { 4 }),
                    decoder,
                    if index == 1 { 1 } else { 4 },
                    match index {
                        0 => cancelled_peer.clone(),
                        2 => cancelled_final.clone(),
                        _ => CancellationToken::new(),
                    },
                )
            })
            .collect();
        let mut delivered = [0; 3];
        let results = engine
            .synthesize_prepared_pcm_batch_to(
                requests,
                BatchSchedulerConfig::default(),
                |index, _, frames| {
                    delivered[index] += frames;
                    if index == 1 {
                        cancelled_peer.cancel();
                    }
                    if index == 2 {
                        cancelled_final.cancel();
                    }
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(results[0], Err(EngineError::Cancelled));
        assert_eq!(results[2], Err(EngineError::Cancelled));
        assert_eq!(
            results[1].as_ref().unwrap().sample_count,
            (4 * SAMPLES_PER_FRAME) as u64
        );
        assert_eq!(delivered, [0, 4, 1]);
        assert!(decoders[0].packets.is_empty());
        assert!(
            decoders
                .iter()
                .all(|decoder| decoder.ends == 1 && !decoder.active)
        );
    }

    #[test]
    fn pcm_batch_accounts_for_each_packet_and_decoder_scratch_before_any_prefill() {
        let mut settings = config(8);
        let base = settings.admission.admit(2).unwrap();
        let scratch = [13, 29];
        let schedules = [1, 4];
        let packet_bytes: u64 = schedules
            .iter()
            .zip(scratch)
            .map(|(frames, scratch)| {
                (frames * (2 * size_of::<u32>() + SAMPLES_PER_FRAME * size_of::<f32>())) as u64
                    + scratch
            })
            .sum();
        let total = base.weights_resident_bytes
            + 2 * (base.predicted_peak_bytes - base.weights_resident_bytes)
            + packet_bytes;
        settings.admission.budget_bytes = total - 1;
        let prefill_calls = Arc::new(AtomicUsize::new(0));
        for should_fit in [false, true] {
            let engine = TtsEngine::new(settings.clone()).unwrap();
            let mut decoders: Vec<_> = scratch
                .iter()
                .map(|&scratch| Decoder {
                    scratch,
                    ..Decoder::default()
                })
                .collect();
            let requests = decoders
                .iter_mut()
                .enumerate()
                .map(|(index, decoder)| {
                    let mut generator = Generator::new(2);
                    generator.begin_calls = Some(Arc::clone(&prefill_calls));
                    batch_request(
                        generator,
                        decoder,
                        schedules[index],
                        CancellationToken::new(),
                    )
                })
                .collect();
            let result = engine.synthesize_prepared_pcm_batch_to(
                requests,
                BatchSchedulerConfig::default(),
                |_, _, _| Ok(()),
            );
            if should_fit {
                assert!(result.unwrap().iter().all(Result::is_ok));
                assert_eq!(prefill_calls.load(Ordering::Relaxed), 2);
                assert!(
                    decoders
                        .iter()
                        .all(|decoder| decoder.begins == 1 && decoder.ends == 1)
                );
            } else {
                assert_eq!(
                    result,
                    Err(EngineError::BatchResourceAdmission {
                        predicted_peak_bytes: total,
                        budget_bytes: total - 1
                    })
                );
                assert_eq!(prefill_calls.load(Ordering::Relaxed), 0);
                assert!(
                    decoders
                        .iter()
                        .all(|decoder| decoder.begins == 0 && decoder.ends == 0)
                );
            }
            settings.admission.budget_bytes += 1;
        }
    }

    #[test]
    fn pcm_batch_cleans_all_started_decoders_before_releasing_the_lease_on_unwind() {
        let engine = Arc::new(TtsEngine::new(config(8)).unwrap());
        let cleanups = Arc::new(AtomicUsize::new(0));
        let mut decoders: Vec<_> = (0..2)
            .map(|_| {
                let engine = Arc::clone(&engine);
                let cleanups = Arc::clone(&cleanups);
                Decoder {
                    on_end: Some(Box::new(move || {
                        assert_eq!(
                            engine.synthesize_prepared_batch_to::<Generator>(
                                Vec::new(),
                                BatchSchedulerConfig::default(),
                                |_, _| Ok(())
                            ),
                            Err(EngineError::Busy)
                        );
                        cleanups.fetch_add(1, Ordering::Relaxed);
                    })),
                    ..Decoder::default()
                }
            })
            .collect();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let requests = decoders
                .iter_mut()
                .map(|decoder| {
                    batch_request(Generator::new(1), decoder, 4, CancellationToken::new())
                })
                .collect();
            let _ = engine.synthesize_prepared_pcm_batch_to(
                requests,
                BatchSchedulerConfig::default(),
                |_, _, _| {
                    assert_eq!(
                        engine.synthesize_prepared_batch_to::<Generator>(
                            Vec::new(),
                            BatchSchedulerConfig::default(),
                            |_, _| Ok(())
                        ),
                        Err(EngineError::Busy)
                    );
                    panic!("consumer panicked during final flush");
                },
            );
        }));
        assert!(outcome.is_err());
        assert_eq!(cleanups.load(Ordering::Relaxed), 2);
        assert!(
            decoders
                .iter()
                .all(|decoder| decoder.ends == 1 && !decoder.active)
        );
        assert!(
            engine
                .synthesize_prepared_batch_to::<Generator>(
                    Vec::new(),
                    BatchSchedulerConfig::default(),
                    |_, _| Ok(())
                )
                .is_ok()
        );
    }

    #[test]
    fn packet_schedules_preserve_stateful_pcm_and_flush_eos_before_success() {
        let engine = TtsEngine::new(config(8)).unwrap();
        let mut reference = Vec::new();
        for packet_frames in [1, 2, 4, 7, MAX_CODEC_PACKET_FRAMES] {
            let mut generator = Generator::new(7);
            let mut decoder = Decoder::default();
            let events = Mutex::new(Vec::new());
            let mut audio = Vec::new();
            let result = run(
                &engine,
                &mut generator,
                &mut decoder,
                packet_frames,
                &CancellationToken::new(),
                &|event| events.lock().unwrap().push(event),
                |pcm, frames| {
                    assert_eq!(pcm.len(), frames * SAMPLES_PER_FRAME);
                    audio.extend_from_slice(pcm);
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(result.synthesis.stop_reason, StopReason::EndOfSpeech);
            assert_eq!(result.synthesis.generated_frames, 7);
            assert!(result.synthesis.code_frames.is_empty());
            assert_eq!(result.sample_count, (7 * SAMPLES_PER_FRAME) as u64);
            assert_eq!(
                result.packet_count as usize,
                7_usize.div_ceil(packet_frames)
            );
            assert!(
                decoder
                    .packets
                    .iter()
                    .all(|&frames| frames <= packet_frames)
            );
            assert_eq!(
                (decoder.begins, decoder.ends, decoder.active),
                (1, 1, false)
            );
            if reference.is_empty() {
                reference = audio;
            } else {
                assert_eq!(audio, reference);
            }
            let events = events.into_inner().unwrap();
            assert!(matches!(
                events.last(),
                Some(SynthesisEvent::StageFinished {
                    stage: EngineStage::Synthesis,
                    ..
                })
            ));
            assert_eq!(
                events
                    .iter()
                    .filter(|event| matches!(event, SynthesisEvent::PacketEmitted { .. }))
                    .count() as u64,
                result.packet_count
            );
        }
    }

    #[test]
    fn admitted_cap_flushes_one_partial_packet_without_probing_an_extra_frame() {
        let engine = TtsEngine::new(config(5)).unwrap();
        let mut generator = Generator::new(8);
        let mut decoder = Decoder::default();
        let mut sizes = Vec::new();
        let result = run(
            &engine,
            &mut generator,
            &mut decoder,
            4,
            &CancellationToken::new(),
            &|_| {},
            |_, frames| {
                sizes.push(frames);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(sizes, [4, 1]);
        assert_eq!(result.synthesis.stop_reason, StopReason::FrameCapReached);
        assert_eq!(generator.steps, 5);
        assert_eq!(result.sample_count, (5 * SAMPLES_PER_FRAME) as u64);
    }

    #[test]
    fn packet_limits_and_memory_reject_before_starting_decoder_or_generator() {
        let preparer = Preparer::default();
        let mut generator = Generator::new(2);
        let mut decoder = Decoder {
            scratch: 64,
            ..Decoder::default()
        };
        let engine = TtsEngine::new(config(8)).unwrap();
        for size in [0, MAX_CODEC_PACKET_FRAMES + 1, usize::MAX] {
            assert!(matches!(
                engine.synthesize_pcm_to(
                    SynthesisRequest::new("test"),
                    &preparer,
                    &mut generator,
                    &mut decoder,
                    size,
                    &CancellationToken::new(),
                    &|_| {},
                    None,
                    |_, _| Ok(())
                ),
                Err(EngineError::InvalidConfiguration(_))
            ));
        }
        assert_eq!(preparer.0.load(Ordering::Relaxed), 0);
        decoder.scratch = u64::MAX;
        assert!(matches!(
            run(
                &engine,
                &mut generator,
                &mut decoder,
                4,
                &CancellationToken::new(),
                &|_| {},
                |_, _| Ok(())
            ),
            Err(EngineError::ResourceAdmission(
                crate::admission::AdmissionRejection::Overflow { .. }
            ))
        ));
        decoder.scratch = 64;
        let mut limited = config(8);
        let base = limited.admission.admit(2).unwrap().predicted_peak_bytes;
        let packets = (4 * (2 * size_of::<u32>() + SAMPLES_PER_FRAME * size_of::<f32>())) as u64
            + decoder.scratch;
        limited.admission.budget_bytes = base + packets - 1;
        let engine = TtsEngine::new(limited.clone()).unwrap();
        assert!(matches!(
            run(
                &engine,
                &mut generator,
                &mut decoder,
                4,
                &CancellationToken::new(),
                &|_| {},
                |_, _| Ok(())
            ),
            Err(EngineError::ResourceAdmission(
                crate::admission::AdmissionRejection::BudgetExceeded { .. }
            ))
        ));
        assert_eq!((generator.begins, decoder.begins, decoder.ends), (0, 0, 0));
        limited.admission.budget_bytes += 1;
        let engine = TtsEngine::new(limited).unwrap();
        assert!(
            run(
                &engine,
                &mut generator,
                &mut decoder,
                4,
                &CancellationToken::new(),
                &|_| {},
                |_, _| Ok(())
            )
            .is_ok()
        );
    }

    #[test]
    fn continuation_readmission_keeps_packet_memory_reserved() {
        let mut settings = EngineConfig::default();
        settings.admission.budget_bytes = settings
            .admission
            .admit_with_text_tokens(2, 4)
            .unwrap()
            .predicted_peak_bytes;
        let engine = TtsEngine::new(settings).unwrap();
        let cancellation = CancellationToken::new();
        let (sender, receiver) = crate::text_control_queue(2).unwrap();
        sender
            .send(
                TextControl::Append(
                    Preparer::default()
                        .prepare("more", &NormalizationOptions::default())
                        .unwrap(),
                ),
                &cancellation,
            )
            .unwrap();
        sender.send(TextControl::Finish, &cancellation).unwrap();
        let events = Mutex::new(Vec::new());
        let mut generator = Generator::new(2);
        let mut decoder = Decoder::default();
        let result = engine
            .synthesize_pcm_to(
                SynthesisRequest::new("test"),
                &Preparer::default(),
                &mut generator,
                &mut decoder,
                4,
                &cancellation,
                &|event| events.lock().unwrap().push(event),
                Some(&receiver),
                |_, _| Ok(()),
            )
            .unwrap();
        assert_eq!(
            generator.appends, 0,
            "an append cannot spend the live PCM packet reservation"
        );
        assert_eq!(result.synthesis.generated_frames, 2);
        assert!(events.into_inner().unwrap().iter().any(|event| matches!(
            event,
            SynthesisEvent::TextAppendRejected {
                requested_tokens: 4
            }
        )));
    }

    #[test]
    fn text_underrun_delivers_partial_audio_before_waiting_for_the_next_text_chunk() {
        let mut settings = config(12);
        settings.text_stall_timeout = Duration::from_millis(100);
        let engine = TtsEngine::new(settings).unwrap();
        let cancellation = CancellationToken::new();
        let (sender, receiver) = crate::text_control_queue(2).unwrap();
        let mut generator = Generator::new(2);
        let mut decoder = Decoder::default();
        let mut audio = Vec::new();
        let mut first = true;
        let result = engine
            .synthesize_pcm_to(
                SynthesisRequest::new("first"),
                &Preparer::default(),
                &mut generator,
                &mut decoder,
                4,
                &cancellation,
                &|_| {},
                Some(&receiver),
                |samples, frames| {
                    assert_eq!(frames, 2);
                    audio.extend_from_slice(samples);
                    if first {
                        first = false;
                        let appended = Preparer::default()
                            .prepare("next", &NormalizationOptions::default())
                            .unwrap();
                        sender
                            .send(TextControl::Append(appended), &cancellation)
                            .map_err(|error| GenerationError::new(error.to_string()))?;
                        sender
                            .send(TextControl::Finish, &cancellation)
                            .map_err(|error| GenerationError::new(error.to_string()))?;
                    }
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(
            result.synthesis.generated_frames, 4,
            "the next text is supplied by the partial-audio consumer before the stall timeout"
        );
        assert_eq!(result.synthesis.prepared_token_count, 4);
        assert_eq!(decoder.packets, [2, 2]);
        for (index, expected) in [0.01, 0.03, 0.06, 0.10].iter().enumerate() {
            assert_eq!(
                audio[index * SAMPLES_PER_FRAME],
                *expected,
                "a nonterminal flush preserves codec history"
            );
        }
    }

    #[test]
    fn cancellation_discards_an_undelivered_partial_packet_and_releases_state() {
        let engine = TtsEngine::new(config(8)).unwrap();
        let cancellation = CancellationToken::new();
        let mut generator = Generator::new(7);
        let mut decoder = Decoder::default();
        let result = run(
            &engine,
            &mut generator,
            &mut decoder,
            4,
            &cancellation,
            &|event| {
                if matches!(event, SynthesisEvent::FrameProgress { frame: 0 }) {
                    cancellation.cancel();
                }
            },
            |_, _| panic!("an incomplete packet must not escape cancellation"),
        );
        assert_eq!(result, Err(EngineError::Cancelled));
        assert_eq!(generator.next, 1);
        assert!(decoder.packets.is_empty());
        assert_eq!((decoder.ends, decoder.active), (1, false));
        let mut next = Generator::new(1);
        assert!(
            run(
                &engine,
                &mut next,
                &mut decoder,
                4,
                &CancellationToken::new(),
                &|_| {},
                |pcm, _| {
                    assert_eq!(pcm[0], 0.01);
                    Ok(())
                }
            )
            .is_ok()
        );
        assert_eq!(decoder.ends, 2);
    }

    #[test]
    fn cancellation_during_decode_never_delivers_the_completed_packet() {
        let engine = TtsEngine::new(config(8)).unwrap();
        let cancellation = CancellationToken::new();
        let mut generator = Generator::new(2);
        let mut decoder = Decoder {
            cancel_decode: Some(cancellation.clone()),
            ..Decoder::default()
        };
        assert_eq!(
            run(
                &engine,
                &mut generator,
                &mut decoder,
                2,
                &cancellation,
                &|_| {},
                |_, _| panic!("cancelled codec output must not reach the sink")
            ),
            Err(EngineError::Cancelled)
        );
        assert_eq!(decoder.packets, [2]);
        assert_eq!(decoder.ends, 1);
    }

    #[test]
    fn final_sink_cancellation_is_not_reported_as_success() {
        let engine = TtsEngine::new(config(1)).unwrap();
        let cancellation = CancellationToken::new();
        let mut generator = Generator::new(2);
        let mut decoder = Decoder::default();
        let events = Mutex::new(Vec::new());
        let result = run(
            &engine,
            &mut generator,
            &mut decoder,
            4,
            &cancellation,
            &|event| events.lock().unwrap().push(event),
            |_, _| {
                cancellation.cancel();
                Ok(())
            },
        );
        assert_eq!(result, Err(EngineError::Cancelled));
        let events = events.into_inner().unwrap();
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, SynthesisEvent::PacketEmitted { .. }))
                .count(),
            1
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, SynthesisEvent::StageFinished { .. }))
        );
        assert_eq!(decoder.ends, 1);
    }

    #[test]
    fn final_flush_and_decoder_cleanup_keep_the_exclusive_engine_lease() {
        let engine = Arc::new(TtsEngine::new(config(8)).unwrap());
        let assert_busy = |engine: &TtsEngine| {
            let mut other = Generator::new(1);
            assert_eq!(
                engine.synthesize(
                    SynthesisRequest::new("other"),
                    &Preparer::default(),
                    &mut other,
                    &CancellationToken::new(),
                    &|_| {},
                    None
                ),
                Err(EngineError::Busy)
            );
        };
        let cleanup_engine = Arc::clone(&engine);
        let mut decoder = Decoder {
            on_end: Some(Box::new(move || assert_busy(&cleanup_engine))),
            ..Decoder::default()
        };
        let mut generator = Generator::new(1);
        run(
            &engine,
            &mut generator,
            &mut decoder,
            4,
            &CancellationToken::new(),
            &|_| {},
            |_, _| {
                assert_busy(&engine);
                Ok(())
            },
        )
        .unwrap();
        let mut other = Generator::new(1);
        assert!(
            engine
                .synthesize(
                    SynthesisRequest::new("other"),
                    &Preparer::default(),
                    &mut other,
                    &CancellationToken::new(),
                    &|_| {},
                    None
                )
                .is_ok()
        );
    }

    #[test]
    fn generator_decoder_and_sink_failures_never_flush_unaccepted_audio() {
        let engine = TtsEngine::new(config(8)).unwrap();
        for source in ["generator", "decoder", "sink"] {
            let mut generator = Generator::new(7);
            let mut decoder = Decoder::default();
            if source == "generator" {
                generator.fail_at = Some(3);
            }
            if source == "decoder" {
                decoder.fail_decode_at = Some(2);
            }
            let mut delivered = 0;
            let result = run(
                &engine,
                &mut generator,
                &mut decoder,
                2,
                &CancellationToken::new(),
                &|_| {},
                |_, _| {
                    if source == "sink" {
                        return Err(GenerationError::new("sink failed"));
                    }
                    delivered += 1;
                    Ok(())
                },
            );
            assert_eq!(result, Err(pcm_error(format!("{source} failed"))));
            assert_eq!(delivered, usize::from(source != "sink"));
            assert_eq!((decoder.ends, decoder.active), (1, false));
        }
    }

    #[test]
    fn malformed_frames_and_codec_output_are_refused_before_delivery() {
        let engine = TtsEngine::new(config(8)).unwrap();
        for fault in [0, 1, 2] {
            let mut generator = Generator::new(1);
            if fault == 0 {
                generator.code_groups = 3;
            }
            let mut decoder = Decoder {
                invalid_output: fault,
                ..Decoder::default()
            };
            assert!(matches!(
                run(
                    &engine,
                    &mut generator,
                    &mut decoder,
                    4,
                    &CancellationToken::new(),
                    &|_| {},
                    |_, _| panic!("malformed codec output must not be delivered")
                ),
                Err(EngineError::Generation(_))
            ));
            assert_eq!(decoder.ends, 1);
        }
    }

    #[test]
    fn failed_reference_initialization_cleans_state_before_any_generated_frame() {
        let engine = TtsEngine::new(config(8)).unwrap();
        let mut generator = Generator::new(2);
        let mut decoder = Decoder {
            fail_begin: true,
            ..Decoder::default()
        };
        assert_eq!(
            run(
                &engine,
                &mut generator,
                &mut decoder,
                4,
                &CancellationToken::new(),
                &|_| {},
                |_, _| Ok(())
            ),
            Err(pcm_error("reference prime failed"))
        );
        assert_eq!(generator.begins, 0);
        assert_eq!(
            (decoder.begins, decoder.ends, decoder.active),
            (1, 1, false)
        );
        decoder.fail_begin = false;
        assert!(
            run(
                &engine,
                &mut generator,
                &mut decoder,
                4,
                &CancellationToken::new(),
                &|_| {},
                |_, _| Ok(())
            )
            .is_ok()
        );
    }

    #[test]
    fn cancelled_reference_priming_preserves_cancellation_and_allows_engine_reuse() {
        let engine = TtsEngine::new(config(8)).unwrap();
        let cancellation = CancellationToken::new();
        let mut generator = Generator::new(1);
        let mut decoder = Decoder {
            cancel_begin: Some(cancellation.clone()),
            ..Decoder::default()
        };
        assert_eq!(
            run(
                &engine,
                &mut generator,
                &mut decoder,
                4,
                &cancellation,
                &|_| {},
                |_, _| panic!("reference samples must never reach the consumer")
            ),
            Err(EngineError::Cancelled)
        );
        assert_eq!(generator.begins, 0);
        assert_eq!((decoder.ends, decoder.active), (1, false));
        decoder.cancel_begin = None;
        assert!(
            run(
                &engine,
                &mut generator,
                &mut decoder,
                4,
                &CancellationToken::new(),
                &|_| {},
                |_, _| Ok(())
            )
            .is_ok()
        );
    }

    #[test]
    fn full_and_final_partial_packets_use_their_actual_work_allowance() {
        let mut settings = config(24);
        settings.synthesis_stage_budget = Duration::from_secs(2);
        settings.synthesis_frame_budget = Duration::from_millis(100);
        let engine = TtsEngine::new(settings).unwrap();
        let mut generator = Generator::new(23);
        let mut decoder = Decoder {
            decode_delay: Duration::from_millis(150),
            ..Decoder::default()
        };
        let mut delivered = Vec::new();
        let result = run(
            &engine,
            &mut generator,
            &mut decoder,
            16,
            &CancellationToken::new(),
            &|_| {},
            |_, frames| {
                delivered.push(frames);
                Ok(())
            },
        )
        .unwrap();
        // Each decode exceeds one frame's interval. The final seven-frame
        // flush also needs to record real progress without adding frame credits.
        assert_eq!(delivered, vec![16, 7]);
        assert_eq!(decoder.packets, vec![16, 7]);
        assert_eq!(result.synthesis.generated_frames, 23);
        assert_eq!(result.synthesis.stop_reason, StopReason::EndOfSpeech);
        assert_eq!(result.packet_count, 2);
        assert_eq!(result.sample_count, 23 * SAMPLES_PER_FRAME as u64);
        assert_eq!((decoder.begins, decoder.ends), (1, 1));
    }

    #[test]
    fn final_codec_packet_remains_inside_the_synthesis_deadline() {
        let mut settings = config(1);
        settings.synthesis_stage_budget = Duration::from_millis(100);
        settings.synthesis_frame_budget = Duration::from_millis(100);
        let engine = TtsEngine::new(settings).unwrap();
        let mut generator = Generator::new(2);
        let mut decoder = Decoder {
            decode_delay: Duration::from_millis(250),
            ..Decoder::default()
        };
        assert_eq!(
            run(
                &engine,
                &mut generator,
                &mut decoder,
                4,
                &CancellationToken::new(),
                &|_| {},
                |_, _| panic!("late final audio must not be delivered")
            ),
            Err(EngineError::BudgetExceeded(EngineStage::Synthesis))
        );
        assert_eq!(decoder.packets, [1]);
        assert_eq!(decoder.ends, 1);
    }
}

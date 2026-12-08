//! Native-rate PCM decoding for [`ftts_core::TtsEngine::synthesize_pcm_to`].
//!
//! Construct a [`QwenStreamingDecoder`] alongside the request's `QwenGenerator`,
//! borrowing the already-loaded [`CodecCheckpoint`]. Select [`CodecConditioning`]
//! explicitly: an ICL generator and decoder must use the same reference codes.
//! The adapter primes the causal decoder, discards only the reference waveform,
//! and emits generated audio unchanged. All generated packet sizes poll the caller’s
//! checkpoint between codec transformer layers and waveform stages. A stopped packet
//! publishes no PCM and must begin a fresh utterance before decoding resumes.
//! Packet conversion scratch is reported to core admission. Loaded weights,
//! persistent convolution state, and temporary model activations still require
//! the caller's configured/measured memory policy; this is not an RSS guarantee.
//! The typed [`ftts_core::TtsEngine::synthesize_prepared_codec_batch_to`] facade
//! also reserves the retained cohort activation buffers before initialization.
//! Its decoder hook groups rows borrowing the same checkpoint and runs the
//! original packet shapes stage by stage, with independent causal histories.
//!
//! ```no_run
//! use ftts_core::{
//!     CancellationToken, EngineError, FrameGenerator, GenerationError,
//!     PcmSynthesisResult, SynthesisRequest, TextPreparer, TtsEngine,
//! };
//! use ftts_model_qwen::{checkpoint::CodecCheckpoint,
//!     streaming::{CodecConditioning, QwenStreamingDecoder}};
//!
//! fn speak(
//!     engine: &TtsEngine,
//!     request: SynthesisRequest,
//!     preparer: &impl TextPreparer,
//!     generator: &mut dyn FrameGenerator,
//!     codec: &CodecCheckpoint,
//!     reference_codes: Option<&[u32]>,
//!     mut play: impl FnMut(&[f32]) -> Result<(), GenerationError>,
//! ) -> Result<PcmSynthesisResult, EngineError> {
//!     // The generator must have been configured with this same clone mode
//!     // and, for ICL, these exact reference codes and the matching transcript.
//!     let conditioning = match reference_codes {
//!         None => CodecConditioning::XVector,
//!         Some(reference_codes) => CodecConditioning::Icl { reference_codes },
//!     };
//!     let mut decoder = QwenStreamingDecoder::new(codec, conditioning)?;
//!     engine.synthesize_pcm_to(
//!         request, preparer, generator, &mut decoder, 4,
//!         &CancellationToken::new(), &|_event| {}, None,
//!         |samples, _frames| play(samples), // borrowed mono 24 kHz f32 PCM
//!     )
//! }
//! ```

use std::{borrow::Cow, ops::ControlFlow};

use ftts_core::{CodecDecoder, CodecPacket, EngineError, GenerationError};

use crate::{
    checkpoint::CodecCheckpoint,
    codec::{CODEBOOK_SIZE, CODEC_GROUPS, CodecBatchPacket, CodecStreamingState},
};

/// Codec history corresponding to the request's explicitly selected clone mode.
#[derive(Clone, Copy, Debug)]
pub enum CodecConditioning<'a> {
    /// A fresh codec history, for x-vector conditioning.
    XVector,
    /// The same frame-major reference tokens used by the ICL generator.
    /// The 30-second limit matches the public Qwen enrollment adapter.
    Icl { reference_codes: &'a [u32] },
}

/// Maximum reference duration accepted by this library adapter, in codec frames.
pub const MAX_REFERENCE_FRAMES: usize = crate::enrollment::MAX_REFERENCE_SECONDS
    * ftts_core::audio::SAMPLE_RATE_HZ as usize
    / ftts_core::audio::SAMPLES_PER_FRAME;

/// A request-local streaming decoder borrowing immutable Qwen codec weights.
///
/// Construction validates conditioning without allocating codec state. The core
/// engine initializes state after admission and ends it before releasing its
/// inference lease. Reusing this adapter always starts a fresh, fully primed
/// utterance; cancelled or failed state cannot carry into the next request.
pub struct QwenStreamingDecoder<'a> {
    codec: &'a CodecCheckpoint,
    reference_codes: Cow<'a, [u32]>,
    state: Option<CodecStreamingState>,
    codes: Vec<i32>,
}

impl<'a> QwenStreamingDecoder<'a> {
    /// Borrow loaded decoder weights and select the reference-conditioning mode.
    ///
    /// ICL references must contain 1..=375 complete 16-code frames with every
    /// id below 2,048. Empty ICL conditioning is refused, not changed to x-vector.
    pub fn new(
        codec: &'a CodecCheckpoint,
        conditioning: CodecConditioning<'a>,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            codec,
            reference_codes: Cow::Borrowed(reference_codes(conditioning)?),
            state: None,
            codes: Vec::new(),
        })
    }

    /// Borrow the shared codec and own this request's reference codes.
    ///
    /// `None` selects x-vector conditioning. `Some` selects ICL and must contain
    /// the same nonempty, bounded, valid reference frames as [`Self::new`]. The
    /// reference allocation is moved into the decoder; no codec state is allocated
    /// until the engine admits and begins the utterance.
    pub fn new_owned(
        codec: &'a CodecCheckpoint,
        reference_codes: Option<Vec<u32>>,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            codec,
            reference_codes: owned_reference_codes(reference_codes)?,
            state: None,
            codes: Vec::new(),
        })
    }

    fn decode(
        &mut self,
        codes: &[u32],
        frames: usize,
        output: &mut Vec<f32>,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        checkpoint()?;
        validate_codes(codes, frames, ftts_core::audio::MAX_CODEC_PACKET_FRAMES)?;
        let state = self
            .state
            .as_mut()
            .ok_or_else(|| codec_error("codec decoding requires a successfully begun utterance"))?;
        copy_codes(codes, &mut self.codes)?;
        self.codec
            .stream_push_with_checkpoint(state, &self.codes, frames, output, checkpoint)
    }
}

impl CodecDecoder for QwenStreamingDecoder<'_> {
    fn codes_per_frame(&self) -> usize {
        CODEC_GROUPS
    }

    fn packet_scratch_bytes(&self, packet_frames: usize) -> u64 {
        // Reference conversion and packet conversion reuse this one buffer.
        // An owned reference is also retained by the decoder for its entire
        // lifetime; borrowed references remain caller-owned input as before.
        (packet_frames as u64)
            .saturating_mul(CODEC_GROUPS as u64)
            .max(self.reference_codes.len() as u64)
            .max(self.codes.capacity() as u64)
            .saturating_mul(size_of::<i32>() as u64)
            .saturating_add(owned_reference_bytes(&self.reference_codes))
    }

    fn batch_packet_scratch_bytes(&self, packet_frames: usize) -> u64 {
        self.codec.batch_packet_scratch_bytes(packet_frames)
    }

    fn begin_utterance(
        &mut self,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.end_utterance();
        checkpoint()?;
        let mut state = self.codec.stream_state();
        if !self.reference_codes.is_empty() {
            copy_codes(&self.reference_codes, &mut self.codes)?;
            let mut interrupted = None;
            let primed = self.codec.stream_prime_reference_interruptible(
                &mut state,
                &self.codes,
                self.reference_codes.len() / CODEC_GROUPS,
                || match checkpoint() {
                    Ok(()) => ControlFlow::Continue(()),
                    Err(error) => {
                        interrupted = Some(error);
                        ControlFlow::Break(())
                    }
                },
            );
            self.codes.clear();
            if let Some(error) = interrupted {
                return Err(error);
            }
            if primed
                .map_err(|error| codec_error(error.to_string()))?
                .is_break()
            {
                return Err(codec_error(
                    "reference priming stopped without a checkpoint error",
                ));
            }
        }
        checkpoint()?;
        self.state = Some(state);
        Ok(())
    }

    fn decode_packet(
        &mut self,
        codes: &[u32],
        frames: usize,
        output: &mut Vec<f32>,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        output.clear();
        let result = self.decode(codes, frames, output, checkpoint);
        if result.is_err() {
            output.clear();
            self.end_utterance();
        }
        result
    }

    fn decode_packets(
        packets: &mut [CodecPacket<'_, Self>],
        outputs: &mut [Result<(), EngineError>],
    ) {
        assert_eq!(packets.len(), outputs.len());
        // Reject malformed or unbegun rows before any shared codec stage can
        // mutate their state. Conversion scratch was included in admission.
        for (packet, output) in packets.iter_mut().zip(outputs.iter_mut()) {
            let _scope = packet.checkpoint.scope();
            packet.output.clear();
            *output = packet.checkpoint.check().and_then(|()| {
                validate_codes(
                    packet.codes,
                    packet.frames,
                    ftts_core::audio::MAX_CODEC_PACKET_FRAMES,
                )?;
                if packet.decoder.state.is_none() {
                    return Err(codec_error(
                        "codec decoding requires a successfully begun utterance",
                    ));
                }
                copy_codes(packet.codes, &mut packet.decoder.codes)
            });
            if output.is_err() {
                packet.decoder.end_utterance();
            }
        }

        let checks: Vec<_> = packets
            .iter()
            .map(|packet| {
                let checkpoint = packet.checkpoint;
                move || checkpoint.check()
            })
            .collect();
        let mut dispatched = vec![false; packets.len()];
        for first in 0..packets.len() {
            if dispatched[first] || outputs[first].is_err() {
                continue;
            }
            let codec = packets[first].decoder.codec;
            let mut indices = Vec::new();
            let mut cohort = Vec::new();
            for (index, packet) in packets.iter_mut().enumerate() {
                if dispatched[index]
                    || outputs[index].is_err()
                    || !std::ptr::eq(codec, packet.decoder.codec)
                {
                    continue;
                }
                dispatched[index] = true;
                indices.push(index);
                cohort.push(CodecBatchPacket {
                    state: packet
                        .decoder
                        .state
                        .as_mut()
                        .expect("validated codec state"),
                    codes: &packet.decoder.codes,
                    frames: packet.frames,
                    output: &mut *packet.output,
                    checkpoint: &checks[index],
                    work: Some(packet.checkpoint),
                });
            }
            let mut outcomes: Vec<_> = cohort
                .iter()
                .map(|_| Err(codec_error("codec cohort did not report a packet outcome")))
                .collect();
            codec.stream_push_batch(&mut cohort, &mut outcomes);
            drop(cohort);
            for (index, outcome) in indices.into_iter().zip(outcomes) {
                let packet = &mut packets[index];
                outputs[index] = packet.checkpoint.check().and(outcome);
                if outputs[index].is_err() {
                    packet.output.clear();
                    packet.decoder.end_utterance();
                }
            }
        }
    }

    fn end_utterance(&mut self) {
        self.state = None;
        self.codes.clear();
    }
}

fn reference_codes(conditioning: CodecConditioning<'_>) -> Result<&[u32], EngineError> {
    match conditioning {
        CodecConditioning::XVector => Ok(&[]),
        CodecConditioning::Icl { reference_codes } => {
            validate_codes(
                reference_codes,
                reference_codes.len() / CODEC_GROUPS,
                MAX_REFERENCE_FRAMES,
            )?;
            Ok(reference_codes)
        }
    }
}

fn owned_reference_codes(codes: Option<Vec<u32>>) -> Result<Cow<'static, [u32]>, EngineError> {
    match codes {
        None => Ok(Cow::Borrowed(&[])),
        Some(codes) => {
            reference_codes(CodecConditioning::Icl {
                reference_codes: &codes,
            })?;
            Ok(Cow::Owned(codes))
        }
    }
}

// A slice would discard whether this request owns the allocation and its capacity.
#[allow(clippy::ptr_arg)]
fn owned_reference_bytes(codes: &Cow<'_, [u32]>) -> u64 {
    match codes {
        Cow::Borrowed(_) => 0,
        Cow::Owned(codes) => (codes.capacity() as u64).saturating_mul(size_of::<u32>() as u64),
    }
}

fn validate_codes(codes: &[u32], frames: usize, max_frames: usize) -> Result<(), EngineError> {
    if frames == 0 || frames > max_frames || frames.checked_mul(CODEC_GROUPS) != Some(codes.len()) {
        return Err(codec_error(format!(
            "codec input must contain 1..={max_frames} complete {CODEC_GROUPS}-code frames"
        )));
    }
    if let Some((index, code)) = codes
        .iter()
        .enumerate()
        .find(|(_, code)| **code >= CODEBOOK_SIZE as u32)
    {
        return Err(codec_error(format!(
            "codec code {code} at index {index} exceeds vocabulary size {CODEBOOK_SIZE}"
        )));
    }
    Ok(())
}

fn copy_codes(source: &[u32], target: &mut Vec<i32>) -> Result<(), EngineError> {
    target.clear();
    target
        .try_reserve_exact(source.len())
        .map_err(|error| codec_error(format!("cannot allocate codec code scratch: {error}")))?;
    // Every caller validates the codec vocabulary before this lossless conversion.
    target.extend(source.iter().map(|&code| code as i32));
    Ok(())
}

impl From<crate::codec::CodecError> for EngineError {
    fn from(error: crate::codec::CodecError) -> Self {
        codec_error(crate::checkpoint::CheckpointError::Codec(error).to_string())
    }
}

fn codec_error(message: impl Into<String>) -> EngineError {
    EngineError::Generation(GenerationError::new(message))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_conditioning_is_explicit_and_matches_enrollment_limits() {
        assert!(
            reference_codes(CodecConditioning::XVector)
                .unwrap()
                .is_empty()
        );
        for codes in [
            vec![],
            vec![0; CODEC_GROUPS - 1],
            vec![0; CODEC_GROUPS + 1],
            vec![0; (MAX_REFERENCE_FRAMES + 1) * CODEC_GROUPS],
            vec![CODEBOOK_SIZE as u32; CODEC_GROUPS],
        ] {
            assert!(
                reference_codes(CodecConditioning::Icl {
                    reference_codes: &codes
                })
                .is_err()
            );
        }
        let codes = vec![CODEBOOK_SIZE as u32 - 1; MAX_REFERENCE_FRAMES * CODEC_GROUPS];
        assert_eq!(
            reference_codes(CodecConditioning::Icl {
                reference_codes: &codes
            })
            .unwrap(),
            codes
        );
        assert_eq!(MAX_REFERENCE_FRAMES, 375);
    }

    #[test]
    fn owned_reference_codes_preserve_borrowed_validation_and_order() {
        assert!(matches!(
            owned_reference_codes(None).unwrap(),
            Cow::Borrowed([])
        ));
        for codes in [
            vec![],
            vec![0; CODEC_GROUPS - 1],
            vec![0; CODEC_GROUPS + 1],
            vec![0; (MAX_REFERENCE_FRAMES + 1) * CODEC_GROUPS],
            vec![CODEBOOK_SIZE as u32; CODEC_GROUPS],
            vec![CODEBOOK_SIZE as u32 - 1; MAX_REFERENCE_FRAMES * CODEC_GROUPS],
        ] {
            let borrowed = reference_codes(CodecConditioning::Icl {
                reference_codes: &codes,
            })
            .map(<[u32]>::to_vec)
            .map_err(|error| error.to_string());
            let owned = owned_reference_codes(Some(codes))
                .map(Cow::into_owned)
                .map_err(|error| error.to_string());
            assert_eq!(owned, borrowed);
        }

        let mut input = Vec::with_capacity(4 * CODEC_GROUPS);
        input.extend(0..2 * CODEC_GROUPS as u32);
        let pointer = input.as_ptr();
        let capacity = input.capacity();
        let owned = owned_reference_codes(Some(input)).unwrap();
        let Cow::Owned(ref retained) = owned else {
            panic!("ICL must own the caller's allocation");
        };
        assert_eq!(retained.as_ptr(), pointer);
        assert_eq!(retained.capacity(), capacity);
        assert_eq!(owned_reference_bytes(&owned), capacity as u64 * 4);
        assert_eq!(owned_reference_bytes(&Cow::Borrowed(owned.as_ref())), 0);
        let mut actual = Vec::new();
        copy_codes(&owned, &mut actual).unwrap();
        assert_eq!(actual, (0..2 * CODEC_GROUPS as i32).collect::<Vec<_>>());
    }

    #[test]
    fn generated_packets_reject_partial_rows_and_preserve_code_order() {
        for (codes, frames) in [
            (vec![0; CODEC_GROUPS], 0),
            (vec![0; CODEC_GROUPS - 1], 1),
            (vec![u32::MAX; CODEC_GROUPS], 1),
            (vec![], usize::MAX),
        ] {
            assert!(
                validate_codes(&codes, frames, ftts_core::audio::MAX_CODEC_PACKET_FRAMES).is_err()
            );
        }
        let codes: Vec<u32> = (0..2 * CODEC_GROUPS as u32).collect();
        validate_codes(&codes, 2, 2).unwrap();
        let mut copied = vec![-1; 64];
        copy_codes(&codes, &mut copied).unwrap();
        assert_eq!(
            copied,
            codes.iter().map(|&code| code as i32).collect::<Vec<_>>()
        );
    }

    #[test]
    #[ignore = "requires the real codec; set FTTS_MODEL_DIR"]
    fn default_packet_schedules_interrupt_before_pcm_and_restart_fresh() {
        let model = std::env::var_os("FTTS_MODEL_DIR").expect("set FTTS_MODEL_DIR for this test");
        let path = std::path::Path::new(&model).join("speech_tokenizer/model.safetensors");
        let codec = CodecCheckpoint::load(&path).unwrap();
        let mut decoder = QwenStreamingDecoder::new(&codec, CodecConditioning::XVector).unwrap();
        for frames in [1, 2, 4] {
            let codes = vec![0; frames * CODEC_GROUPS];
            let mut pcm = vec![0.5];
            decoder.begin_utterance(&|| Ok(())).unwrap();
            let checks = std::cell::Cell::new(0);
            let stopped = decoder.decode_packet(&codes, frames, &mut pcm, &|| {
                checks.set(checks.get() + 1);
                if checks.get() == 3 {
                    Err(EngineError::Cancelled)
                } else {
                    Ok(())
                }
            });
            assert!(matches!(stopped, Err(EngineError::Cancelled)));
            assert_eq!(checks.get(), 3);
            assert!(pcm.is_empty());
            assert!(
                decoder
                    .decode_packet(&codes, frames, &mut pcm, &|| Ok(()))
                    .is_err()
            );

            let mut expected = Vec::new();
            codec
                .stream_push(
                    &mut codec.stream_state(),
                    &vec![0; codes.len()],
                    frames,
                    &mut expected,
                )
                .unwrap();
            decoder.begin_utterance(&|| Ok(())).unwrap();
            decoder
                .decode_packet(&codes, frames, &mut pcm, &|| Ok(()))
                .unwrap();
            assert_eq!(pcm.len(), expected.len());
            assert!(
                pcm.iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            decoder.end_utterance();
        }
    }
}

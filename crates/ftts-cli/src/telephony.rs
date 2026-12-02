//! Native telephony output for [`crate::synth::synthesize`].
//!
//! [`MulawPacketSink`] receives the model's original 24 kHz mono PCM and delivers
//! 160-byte, 20 ms packets of 8 kHz ITU-T G.711 μ-law. The stateful band-limited
//! converter lives in [`ftts_core::telephony`]; inference, sampling, and the codec's
//! native PCM remain unchanged. No complete waveform is retained by this adapter.
//!
//! A successful synthesis automatically finishes the converter after joining its
//! codec worker. Cancellation and errors discard the pending tail when the adapter
//! is dropped or reset. Packet duration describes the audio payload, not a wall-clock
//! pacing guarantee: packets are handed to the consumer as soon as they are ready.

use ftts_core::audio::SAMPLES_PER_FRAME;
use ftts_core::telephony::{MULAW_FRAME_SAMPLES, Mulaw8KhzEncoder, MulawEncodeError};

use crate::error::FttsError;
use crate::synth::PcmPacketSink;

/// A bounded, stateful PCM sink producing phone-ready G.711 μ-law packets.
///
/// The callback receives one complete 160-byte packet and the number of valid
/// 8 kHz samples it contains. Normal model output comprises whole 80 ms frames,
/// so every packet contains 160 valid samples, including the successful tail.
/// The callback may block to backpressure synthesis or return an error to abort it.
/// It must drain its own output or observe cancellation while it waits.
///
/// Use a fresh sink for each utterance, or call [`Self::reset`] after the previous
/// synthesis has returned. Resetting and dropping never flush delayed audio.
/// [`PcmPacketSink::finish`] is called automatically by synthesis on success;
/// callers manually driving this sink must call it themselves to retain the tail.
///
/// ```no_run
/// use std::io::Write;
/// use ftts_cli::{FttsError, synth::PcmPacketSink, telephony::MulawPacketSink};
///
/// fn write_phone_packet(pcm: &[f32]) -> Result<(), FttsError> {
///     let mut output = std::io::stdout();
///     let mut sink = MulawPacketSink::new(move |packet, _valid_samples| {
///         output.write_all(packet)
///             .and_then(|()| output.flush())
///             .map_err(|error| FttsError::Generic(error.to_string()))
///     });
///     // In normal use, pass Some(&mut sink) to synth::synthesize instead.
///     sink.deliver(pcm, 1)?; // exactly 1,920 native 24 kHz samples
///     sink.finish()
/// }
/// ```
pub struct MulawPacketSink<F> {
    encoder: Mulaw8KhzEncoder,
    emit: F,
    failed: bool,
}

impl<F> MulawPacketSink<F>
where
    F: FnMut(&[u8; MULAW_FRAME_SAMPLES], usize) -> Result<(), FttsError> + Send,
{
    /// Creates an empty converter. The callback runs on the codec worker during
    /// delivery and on the synthesis caller during finalization, never concurrently.
    #[must_use]
    pub fn new(emit: F) -> Self {
        Self {
            encoder: Mulaw8KhzEncoder::new(),
            emit,
            failed: false,
        }
    }

    /// Discards all delayed audio and filter history, readying a fresh utterance.
    /// Already accepted packets remain the consumer's responsibility.
    pub fn reset(&mut self) {
        self.encoder.reset();
        self.failed = false;
    }

    fn check_failed(&self) -> Result<(), FttsError> {
        if self.failed {
            Err(FttsError::Usage(
                "the μ-law packet sink failed; reset it before another utterance".to_owned(),
            ))
        } else {
            Ok(())
        }
    }

    fn output_result(
        &mut self,
        result: Result<(), MulawEncodeError<FttsError>>,
    ) -> Result<(), FttsError> {
        match result {
            Ok(()) => Ok(()),
            Err(MulawEncodeError::Sink(error)) => {
                // Erase the undelivered tail immediately. Refuse future delivery until
                // an explicit reset, preserving the original failure on this call.
                self.encoder.reset();
                self.failed = true;
                Err(error)
            }
            Err(MulawEncodeError::Closed) => Err(FttsError::Usage(
                "the μ-law packet sink is finished; reset it before another utterance".to_owned(),
            )),
        }
    }
}

impl<F> PcmPacketSink for MulawPacketSink<F>
where
    F: FnMut(&[u8; MULAW_FRAME_SAMPLES], usize) -> Result<(), FttsError> + Send,
{
    fn retain_pcm(&self) -> bool {
        false
    }

    fn deliver(&mut self, samples: &[f32], frames: usize) -> Result<(), FttsError> {
        self.check_failed()?;
        let expected = frames.checked_mul(SAMPLES_PER_FRAME).ok_or_else(|| {
            FttsError::Input("μ-law PCM packet frame count overflows its sample count".to_owned())
        })?;
        if frames == 0 || samples.len() != expected {
            return Err(FttsError::Input(format!(
                "μ-law PCM packet has {} samples for {frames} frames; expected \
                 {expected} samples and at least one 80 ms frame",
                samples.len(),
            )));
        }
        let result = self.encoder.push(samples, &mut self.emit);
        self.output_result(result)
    }

    fn finish(&mut self) -> Result<(), FttsError> {
        self.check_failed()?;
        let result = self.encoder.finish(&mut self.emit);
        self.output_result(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::FttsExitCode;
    use ftts_core::telephony::MULAW_SILENCE;
    use std::sync::{Arc, Mutex};

    #[test]
    fn one_model_frame_streams_before_finish_and_finishes_as_four_phone_packets() {
        let packets = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&packets);
        let mut sink = MulawPacketSink::new(move |packet, valid| {
            captured.lock().unwrap().push((*packet, valid));
            Ok(())
        });
        assert!(!sink.retain_pcm());
        sink.deliver(&[0.0; SAMPLES_PER_FRAME], 1).unwrap();
        assert_eq!(
            packets.lock().unwrap().len(),
            3,
            "the 4 ms lookahead is bounded"
        );
        sink.finish().unwrap();
        sink.finish().unwrap();
        let packets = packets.lock().unwrap();
        assert_eq!(packets.len(), 4);
        for (packet, valid) in packets.iter() {
            assert_eq!(*valid, MULAW_FRAME_SAMPLES);
            assert_eq!(*packet, [MULAW_SILENCE; MULAW_FRAME_SAMPLES]);
        }
    }

    #[test]
    fn codec_packet_schedules_preserve_the_exact_phone_stream() {
        let pcm: Vec<f32> = (0..SAMPLES_PER_FRAME * 8)
            .map(|index| ((index as f32) * 0.17).sin() * 0.7)
            .collect();
        let mut expected = Vec::new();
        let mut encoder = Mulaw8KhzEncoder::new();
        let mut collect = |packet: &[u8; MULAW_FRAME_SAMPLES], valid| {
            assert_eq!(valid, MULAW_FRAME_SAMPLES);
            expected.extend_from_slice(packet);
            Ok::<(), FttsError>(())
        };
        encoder.push(&pcm, &mut collect).unwrap();
        encoder.finish(&mut collect).unwrap();
        for frames in [1, 2, 4] {
            let mut actual = Vec::new();
            {
                let mut sink = MulawPacketSink::new(|packet, valid| {
                    assert_eq!(valid, MULAW_FRAME_SAMPLES);
                    actual.extend_from_slice(packet);
                    Ok(())
                });
                for packet in pcm.chunks(frames * SAMPLES_PER_FRAME) {
                    sink.deliver(packet, frames).unwrap();
                }
                sink.finish().unwrap();
            }
            assert_eq!(actual.len(), 8 * 640);
            assert_eq!(actual, expected, "{frames}-frame codec schedule");
        }
    }

    #[test]
    fn malformed_packets_leave_converter_state_and_consumer_untouched() {
        let packets = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&packets);
        let mut sink = MulawPacketSink::new(move |packet, _| {
            captured.lock().unwrap().push(*packet);
            Ok(())
        });
        for (samples, frames) in [
            (&[0.75; SAMPLES_PER_FRAME - 1][..], 1),
            (&[][..], 0),
            (&[][..], usize::MAX),
        ] {
            assert_eq!(
                sink.deliver(samples, frames).unwrap_err().exit_code(),
                FttsExitCode::Input
            );
        }
        assert!(packets.lock().unwrap().is_empty());
        sink.deliver(&[0.0; SAMPLES_PER_FRAME], 1).unwrap();
        sink.finish().unwrap();
        let packets = packets.lock().unwrap();
        assert_eq!(packets.len(), 4);
        assert!(
            packets
                .iter()
                .all(|packet| *packet == [MULAW_SILENCE; MULAW_FRAME_SAMPLES])
        );
    }

    #[test]
    fn failed_consumer_aborts_once_and_reset_discards_its_delayed_tail() {
        let attempts = Arc::new(Mutex::new(0));
        let captured = Arc::clone(&attempts);
        let mut sink = MulawPacketSink::new(move |_, _| {
            let mut attempts = captured.lock().unwrap();
            *attempts += 1;
            if *attempts == 2 {
                Err(FttsError::SessionTransport("phone disconnected".to_owned()))
            } else {
                Ok(())
            }
        });
        let error = sink.deliver(&[0.5; SAMPLES_PER_FRAME], 1).unwrap_err();
        assert_eq!(error.exit_code(), FttsExitCode::SessionTransport);
        assert!(error.to_string().contains("phone disconnected"));
        assert!(sink.deliver(&[0.0; SAMPLES_PER_FRAME], 1).is_err());
        assert!(sink.finish().is_err());
        assert_eq!(*attempts.lock().unwrap(), 2);
        sink.reset();
        sink.deliver(&[0.0; SAMPLES_PER_FRAME], 1).unwrap();
        sink.finish().unwrap();
        assert_eq!(*attempts.lock().unwrap(), 6);
    }

    #[test]
    fn tail_delivery_failure_is_preserved_and_never_retried() {
        let attempts = Arc::new(Mutex::new(0));
        let captured = Arc::clone(&attempts);
        let mut sink = MulawPacketSink::new(move |_, _| {
            let mut attempts = captured.lock().unwrap();
            *attempts += 1;
            if *attempts == 4 {
                Err(FttsError::Cancelled(
                    "phone cancelled during final delivery".to_owned(),
                ))
            } else {
                Ok(())
            }
        });
        sink.deliver(&[0.25; SAMPLES_PER_FRAME], 1).unwrap();
        assert_eq!(
            sink.finish().unwrap_err().exit_code(),
            FttsExitCode::Cancelled
        );
        assert!(sink.finish().is_err());
        assert_eq!(*attempts.lock().unwrap(), 4);
    }

    #[test]
    fn reset_and_drop_never_emit_cancelled_audio_or_carry_history_to_the_next_turn() {
        let packets = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&packets);
        {
            let mut sink = MulawPacketSink::new(move |packet, _| {
                captured.lock().unwrap().push(*packet);
                Ok(())
            });
            sink.deliver(&[0.75; SAMPLES_PER_FRAME], 1).unwrap();
            assert_eq!(packets.lock().unwrap().len(), 3);
            sink.reset();
            assert_eq!(packets.lock().unwrap().len(), 3);
            sink.deliver(&[0.0; SAMPLES_PER_FRAME], 1).unwrap();
            sink.finish().unwrap();
            assert!(sink.deliver(&[0.0; SAMPLES_PER_FRAME], 1).is_err());
            sink.reset();
            sink.deliver(&[0.0; SAMPLES_PER_FRAME], 1).unwrap();
        }
        let packets = packets.lock().unwrap();
        assert_eq!(
            packets.len(),
            10,
            "Drop must not release the eleventh, delayed packet"
        );
        assert!(
            packets[3..]
                .iter()
                .all(|packet| *packet == [MULAW_SILENCE; MULAW_FRAME_SAMPLES])
        );
    }
}

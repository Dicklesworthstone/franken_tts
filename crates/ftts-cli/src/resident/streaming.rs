//! Live resident replies interleave bounded packet headers with little-endian f32 PCM.
//! A terminal record confirms the total. Once the caller receives audio, retrying inline
//! would play the beginning of the utterance twice. Buffered callers retain packets privately
//! until that terminal record is validated, so a broken wire can still fall back safely.

use std::io::{BufRead, Write};
use std::time::{Duration, Instant};

use ftts_core::audio::SAMPLES_PER_FRAME;
use serde_json::Value;

use super::{
    FttsError, WireRequest, language_from_wire, math_mode_matches, reply, synthesis_error,
    termination_from_reply,
};
use crate::synth::{AUDIBLE_FLOOR, PcmPacketSink, SynthesizedAudio, validate_pcm};

pub(crate) type StreamDelivery<'a> = dyn FnMut(&[f32], u8) -> Result<(), FttsError> + 'a;

pub(crate) struct StreamOutput<'a> {
    pub(crate) packet_frames: u8,
    pub(crate) deliver: &'a mut StreamDelivery<'a>,
}

pub(super) const BUFFERED_PACKET_FRAMES: u8 = 4;

pub(super) fn request_packet_frames(frames: Option<u8>, finite_cohorts: bool) -> Option<u8> {
    frames.or_else(|| (!finite_cohorts).then_some(BUFFERED_PACKET_FRAMES))
}

pub(super) fn valid_handshake(record: &Value, request: &WireRequest<'_>) -> bool {
    record["ok"].as_bool() == Some(true)
        && record["stream"].as_bool() == Some(true)
        && language_from_wire(record) == Some(request.language)
        && math_mode_matches(record)
}

pub(super) struct PacketWriter<W> {
    pub(super) writer: W,
    pub(super) packet_frames: u8,
    pub(super) sent_samples: usize,
    pub(super) write_failed: bool,
}

impl<W: Write + Send> PcmPacketSink for PacketWriter<W> {
    fn retain_pcm(&self) -> bool {
        false
    }

    fn deliver(&mut self, samples: &[f32], frames: usize) -> Result<(), FttsError> {
        if frames == 0
            || frames > usize::from(self.packet_frames)
            || samples.len() != frames * SAMPLES_PER_FRAME
        {
            return Err(FttsError::Generic("invalid codec packet dimensions".into()));
        }
        validate_pcm(samples)?;
        writeln!(self.writer, "{{\"packet_frames\":{frames}}}")
            .and_then(|()| reply::write_pcm(&mut self.writer, samples))
            .map_err(|error| {
                self.write_failed = true;
                FttsError::Generic(format!("cannot send resident audio packet: {error}"))
            })?;
        self.sent_samples += samples.len();
        Ok(())
    }
}

pub(super) fn receive(
    reader: &mut impl BufRead,
    request: &WireRequest<'_>,
    output: StreamOutput<'_>,
    tripped: &dyn Fn() -> bool,
    start: Instant,
) -> Result<Option<SynthesizedAudio>, FttsError> {
    receive_packets(reader, request, Some(output), tripped, start)
}

/// Keep buffered synthesis on the same bounded wire as live callbacks. No samples reach
/// the caller until the terminal record validates, including when earlier packets arrived.
pub(super) fn receive_buffered(
    reader: &mut impl BufRead,
    request: &WireRequest<'_>,
    tripped: &dyn Fn() -> bool,
    start: Instant,
) -> Result<Option<SynthesizedAudio>, FttsError> {
    receive_packets(reader, request, None, tripped, start)
}

/// Finite cohorts return one completed waveform. Keep that opt-in wire compatible,
/// while applying the same terminal frame and sample limits as packet replies.
pub(super) fn receive_cohort(
    reader: &mut impl BufRead,
    record: &Value,
    request: &WireRequest<'_>,
    tripped: &dyn Fn() -> bool,
) -> Result<Option<SynthesizedAudio>, FttsError> {
    let failed_read = || {
        if tripped() {
            Err(FttsError::Cancelled(
                "cancelled during resident audio delivery".into(),
            ))
        } else {
            Ok(None)
        }
    };
    if tripped() {
        return failed_read();
    }
    if let Some(error) = synthesis_error(record) {
        return Err(error);
    }
    let Some(frames) = record["frames"].as_u64() else {
        return failed_read();
    };
    let Some(mut audio) = terminal_audio(record, request, frames) else {
        return failed_read();
    };
    let samples = usize::try_from(frames)
        .ok()
        .and_then(|frames| frames.checked_mul(SAMPLES_PER_FRAME));
    let Some(samples) = samples else {
        return failed_read();
    };
    let Ok(pcm) = reply::read_pcm(reader, samples) else {
        return failed_read();
    };
    if tripped() {
        return failed_read();
    }
    validate_pcm(&pcm)?;
    audio.pcm = pcm;
    Ok(Some(audio))
}

fn receive_packets(
    reader: &mut impl BufRead,
    request: &WireRequest<'_>,
    mut output: Option<StreamOutput<'_>>,
    tripped: &dyn Fn() -> bool,
    start: Instant,
) -> Result<Option<SynthesizedAudio>, FttsError> {
    let packet_frames = output
        .as_ref()
        .map_or(BUFFERED_PACKET_FRAMES, |output| output.packet_frames);
    let publishes_packets = output.is_some();
    let mut buffered_pcm = Vec::new();
    let mut frames = 0_u64;
    let mut ttfa: Option<Duration> = None;
    let mut ttfa_audible = None;
    let interrupted = || FttsError::Cancelled("cancelled during resident audio delivery".into());
    loop {
        if tripped() {
            return Err(interrupted());
        }
        // Private packets can be discarded and synthesized inline. After any callback
        // delivery, a wire failure must reach the caller without restarting the speech.
        let wire_failure = || {
            if tripped() {
                Err(interrupted())
            } else if frames == 0 || !publishes_packets {
                Ok(None)
            } else {
                Err(FttsError::Generic(format!(
                    "resident audio stream interrupted after {frames} frames"
                )))
            }
        };
        let Some(record) = reply::header(reader)
            .ok()
            .and_then(|line| serde_json::from_slice::<Value>(&line).ok())
        else {
            return wire_failure();
        };
        if tripped() {
            return Err(interrupted());
        }
        if let Some(field) = record.get("packet_frames") {
            if record.get("ok").is_some() || record.get("kind").is_some() {
                return wire_failure();
            }
            let Some(count) = field.as_u64().filter(|&n| {
                n > 0
                    && n <= u64::from(packet_frames)
                    && n + frames <= ftts_core::admission::MAX_CONTEXT_TOKENS
            }) else {
                return wire_failure();
            };
            let Ok(pcm) = reply::read_pcm(reader, count as usize * SAMPLES_PER_FRAME) else {
                return wire_failure();
            };
            if tripped() {
                return Err(interrupted());
            }
            validate_pcm(&pcm)?;
            if let Some(output) = output.as_mut() {
                // Propagate consumer errors even on the first write: a failed write may
                // have already put a prefix of the packet on stdout.
                (output.deliver)(&pcm, count as u8)?;
                let delivered = start.elapsed();
                ttfa.get_or_insert(delivered);
                if ttfa_audible.is_none() && pcm.iter().any(|x| x.abs() > AUDIBLE_FLOOR) {
                    ttfa_audible = Some(delivered);
                }
            } else {
                // Grow only after validated, complete packets arrive. The frame ceiling
                // above bounds the retained samples without trusting a terminal allocation.
                buffered_pcm.extend_from_slice(&pcm);
            }
            frames += count;
            continue;
        }
        if let Some(error) = synthesis_error(&record) {
            return Err(error);
        }
        let Some(mut audio) = terminal_audio(&record, request, frames) else {
            return wire_failure();
        };
        audio.pcm = buffered_pcm;
        if publishes_packets {
            audio.ttfa = ttfa;
            audio.ttfa_audible = ttfa_audible;
        }
        return Ok(Some(audio));
    }
}

pub(super) fn terminal_audio(
    record: &Value,
    request: &WireRequest<'_>,
    frames: u64,
) -> Option<SynthesizedAudio> {
    let (stop_reason, frame_limit) = termination_from_reply(record)?;
    let samples = frames.checked_mul(SAMPLES_PER_FRAME as u64)?;
    if record["ok"].as_bool() != Some(true)
        || language_from_wire(record) != Some(request.language)
        || !math_mode_matches(record)
        || record["frames"].as_u64() != Some(frames)
        || record["samples"].as_u64() != Some(samples)
        || frame_limit > ftts_core::admission::MAX_CONTEXT_TOKENS
        || frames > frame_limit
        || (stop_reason == ftts_core::admission::StopReason::FrameCapReached
            && frames != frame_limit)
    {
        return None;
    }
    Some(SynthesizedAudio {
        language: request.language,
        stop_reason,
        frame_limit,
        utterance_start: ftts_core::UtteranceStart::Fresh,
        normalization: None,
        seed: request.seed,
        sampling_mode: ftts_model_qwen::sampler::SamplingMode::Production,
        pcm: Vec::new(),
        frames,
        prepared_token_count: record["prepared_token_count"].as_u64().unwrap_or(0) as usize,
        // Private buffering preserves the daemon's generation metric. Packet callbacks
        // replace this with their actual delivery time after validation.
        ttfa: record["ttfa_ms"].as_u64().map(Duration::from_millis),
        ttfa_audible: None,
    })
}

#[cfg(test)]
mod tests;

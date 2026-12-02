//! Live resident replies interleave bounded packet headers with little-endian f32 PCM.
//! A terminal record confirms the total. Once the caller receives audio, retrying inline
//! would play the beginning of the utterance twice.

use std::io::{BufRead, Write};
use std::time::{Duration, Instant};

use ftts_core::audio::SAMPLES_PER_FRAME;
use serde_json::Value;

use super::{
    FttsError, WireRequest, language_from_wire, math_mode_matches, reply, synthesis_error,
    termination_from_reply,
};
use crate::synth::{AUDIBLE_FLOOR, PcmPacketSink, SynthesizedAudio};

pub(crate) type StreamDelivery<'a> = dyn FnMut(&[f32], u8) -> Result<(), FttsError> + 'a;

pub(crate) struct StreamOutput<'a> {
    pub(crate) packet_frames: u8,
    pub(crate) deliver: &'a mut StreamDelivery<'a>,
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
    let mut frames = 0_u64;
    let mut ttfa: Option<Duration> = None;
    let mut ttfa_audible = None;
    let interrupted = || FttsError::Cancelled("cancelled during resident audio delivery".into());
    loop {
        if tripped() {
            return Err(interrupted());
        }
        // If the wire fails before the first complete packet, the caller may still load
        // inline. After delivery, a failure must reach the caller without restarting.
        let wire_failure = || {
            if tripped() {
                Err(interrupted())
            } else if frames == 0 {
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
        if let Some(field) = record.get("packet_frames") {
            if record.get("ok").is_some() || record.get("kind").is_some() {
                return wire_failure();
            }
            let Some(count) = field.as_u64().filter(|&n| {
                n > 0
                    && n <= u64::from(output.packet_frames)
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
            // Propagate consumer errors even on the first write: a failed write may
            // have already put a prefix of the packet on stdout.
            (output.deliver)(&pcm, count as u8)?;
            frames += count;
            let delivered = start.elapsed();
            ttfa.get_or_insert(delivered);
            if ttfa_audible.is_none() && pcm.iter().any(|x| x.abs() > AUDIBLE_FLOOR) {
                ttfa_audible = Some(delivered);
            }
            continue;
        }
        if let Some(error) = synthesis_error(&record) {
            return Err(error);
        }
        let Some((stop_reason, frame_limit)) = termination_from_reply(&record) else {
            return wire_failure();
        };
        if record["ok"].as_bool() != Some(true)
            || language_from_wire(&record) != Some(request.language)
            || !math_mode_matches(&record)
            || record["frames"].as_u64() != Some(frames)
            || record["samples"].as_u64() != Some(frames * SAMPLES_PER_FRAME as u64)
            || frame_limit > ftts_core::admission::MAX_CONTEXT_TOKENS
            || frames > frame_limit
            || (stop_reason == ftts_core::admission::StopReason::FrameCapReached
                && frames != frame_limit)
        {
            return wire_failure();
        }
        return Ok(Some(SynthesizedAudio {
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
            ttfa,
            ttfa_audible,
        }));
    }
}

#[cfg(test)]
mod tests;

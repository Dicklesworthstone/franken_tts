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

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use ftts_artifacts::sha256::{Sha256, hex_digest, to_hex};
use ftts_core::audio::{SAMPLES_PER_FRAME, wav_header};
use ftts_core::telephony::{
    MULAW_FRAME_SAMPLES, MULAW_SAMPLE_RATE_HZ, Mulaw8KhzEncoder, MulawEncodeError, mulaw_to_linear,
};
use serde_json::{Value, json};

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

/// Input to the model-free telephony preparation command.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, clap::ValueEnum)]
pub enum TelephonyInputFormat {
    /// Unencoded WAV/FLAC, downmixed and resampled to native 24 kHz before G.711.
    #[default]
    Pcm,
    /// A captured, headerless stream of complete 160-byte G.711 packets.
    #[value(name = "mulaw-8khz")]
    Mulaw8Khz,
}

const MAX_PREPARATION_SECONDS: u32 = 600;
const MAX_SOURCE_BYTES: u64 = 256 * 1024 * 1024;

/// Produce matched phone-channel bytes and a lossless playback WAV without a model.
///
/// PCM input uses the same encoder as live synthesis. Playback contains the exact
/// G.711-decoded valid samples, excluding terminal packet padding. A raw capture is
/// copied and decoded directly: it is never filtered or companded a second time.
/// Since raw streams have no valid-length header, every captured byte is valid.
///
/// WAV/FLAC conversion is bounded to ten minutes, 1–8 channels at 8–384 kHz, and
/// 256 MiB of source bytes, and 128 MiB of decoded mono source samples. Output paths
/// must be new files in existing directories.
/// A failed conversion leaves any partial outputs in place and emits no success
/// receipt. No loudness normalization, denoising, model loading, or external DSP
/// process is performed.
pub fn prepare_telephony(
    input: &Path,
    ulaw_out: &Path,
    wav_out: &Path,
    input_format: TelephonyInputFormat,
) -> Result<Value, FttsError> {
    if [input, ulaw_out, wav_out]
        .iter()
        .any(|path| path.to_str().is_none())
    {
        return Err(FttsError::Usage(
            "telephony preparation requires UTF-8 file paths for its JSON provenance".to_owned(),
        ));
    }
    if ulaw_out == wav_out {
        return Err(FttsError::Usage(
            "--ulaw-out and --wav-out must name different new files".to_owned(),
        ));
    }
    for path in [ulaw_out, wav_out] {
        check_new_output(path)?;
    }

    enum Source {
        Pcm(Vec<f32>),
        Mulaw(Vec<u8>),
    }
    let (source, source_hash, source_bytes) = match input_format {
        TelephonyInputFormat::Pcm => {
            let before = fingerprint_file(input, MAX_SOURCE_BYTES)?;
            let pcm = crate::synth::decode_reference_audio_limited(input, MAX_PREPARATION_SECONDS)?;
            let after = fingerprint_file(input, MAX_SOURCE_BYTES)?;
            if before != after {
                return Err(FttsError::Input(format!(
                    "audio {} changed while it was being decoded",
                    input.display()
                )));
            }
            (Source::Pcm(pcm), before.1, before.0)
        }
        TelephonyInputFormat::Mulaw8Khz => {
            let limit = u64::from(MAX_PREPARATION_SECONDS) * u64::from(MULAW_SAMPLE_RATE_HZ);
            check_source_file(input, limit)?;
            let mut bytes = Vec::new();
            File::open(input)
                .and_then(|file| file.take(limit + 1).read_to_end(&mut bytes))
                .map_err(|error| {
                    FttsError::Input(format!(
                        "cannot read G.711 source {}: {error}",
                        input.display()
                    ))
                })?;
            if bytes.is_empty()
                || bytes.len() as u64 > limit
                || !bytes.len().is_multiple_of(MULAW_FRAME_SAMPLES)
            {
                return Err(FttsError::Input(
                    "G.711 source must contain one or more complete 160-byte packets \
                     and no more than 600 seconds of audio"
                        .to_owned(),
                ));
            }
            let hash = hex_digest(&bytes);
            let size = bytes.len() as u64;
            (Source::Mulaw(bytes), hash, size)
        }
    };

    let create = |path: &Path| -> Result<BufWriter<File>, FttsError> {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map(BufWriter::new)
            .map_err(|error| {
                FttsError::Generic(format!(
                    "cannot create new telephony output {}: {error}",
                    path.display()
                ))
            })
    };
    let mut ulaw = create(ulaw_out)?;
    let mut playback = create(wav_out)?;
    let output_error = |error: std::io::Error| {
        FttsError::Generic(format!(
            "cannot write telephony outputs {} and {}: {error}; partial files were kept",
            ulaw_out.display(),
            wav_out.display()
        ))
    };
    playback
        .write_all(&wav_header(MULAW_SAMPLE_RATE_HZ, 0))
        .map_err(output_error)?;
    let mut valid_samples = 0usize;
    let mut packets = 0usize;
    {
        let mut emit = |packet: &[u8; MULAW_FRAME_SAMPLES], valid: usize| {
            ulaw.write_all(packet).map_err(output_error)?;
            let mut linear = [0u8; MULAW_FRAME_SAMPLES * 2];
            for (bytes, &sample) in linear
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(&packet[..valid])
            {
                bytes.copy_from_slice(&mulaw_to_linear(sample).to_le_bytes());
            }
            playback
                .write_all(&linear[..valid * 2])
                .map_err(output_error)?;
            valid_samples += valid;
            packets += 1;
            Ok::<(), FttsError>(())
        };
        match source {
            Source::Pcm(pcm) => {
                let mut encoder = Mulaw8KhzEncoder::new();
                let result = encoder
                    .push(&pcm, &mut emit)
                    .and_then(|()| encoder.finish(&mut emit));
                result.map_err(|error| match error {
                    MulawEncodeError::Sink(error) => error,
                    MulawEncodeError::Closed => FttsError::Generic(
                        "telephony encoder closed before conversion finished".to_owned(),
                    ),
                })?;
            }
            Source::Mulaw(bytes) => {
                for packet in bytes.as_chunks::<MULAW_FRAME_SAMPLES>().0 {
                    emit(packet, MULAW_FRAME_SAMPLES)?;
                }
            }
        }
    }
    playback.seek(SeekFrom::Start(0)).map_err(output_error)?;
    playback
        .write_all(&wav_header(MULAW_SAMPLE_RATE_HZ, valid_samples))
        .and_then(|()| playback.flush())
        .map_err(output_error)?;
    ulaw.flush().map_err(output_error)?;
    // All payloads and the final RIFF header are written before hashes and receipt.
    let (ulaw_bytes, ulaw_hash) = fingerprint_file(ulaw_out, MAX_SOURCE_BYTES)?;
    let (_, wav_hash) = fingerprint_file(wav_out, MAX_SOURCE_BYTES)?;
    Ok(json!({
        "schema_version": 1,
        "audio_profile": {
            "format": "mulaw-8khz", "rate": MULAW_SAMPLE_RATE_HZ, "channels": 1,
            "packet_samples": MULAW_FRAME_SAMPLES, "packet_bytes": MULAW_FRAME_SAMPLES,
            "packet_ms": 20,
        },
        "input_format": match input_format {
            TelephonyInputFormat::Pcm => "pcm",
            TelephonyInputFormat::Mulaw8Khz => "mulaw-8khz",
        },
        "source": {"path": input, "sha256": source_hash, "bytes": source_bytes},
        "ulaw": {"path": ulaw_out, "sha256": ulaw_hash, "bytes": ulaw_bytes},
        "playback": {"path": wav_out, "sha256": wav_hash, "samples": valid_samples},
        "valid_samples": valid_samples,
        "padding_samples": packets * MULAW_FRAME_SAMPLES - valid_samples,
        "packets": packets,
    }))
}

fn check_new_output(path: &Path) -> Result<(), FttsError> {
    match fs::symlink_metadata(path) {
        Ok(_) => {
            return Err(FttsError::Usage(format!(
                "telephony output {} already exists; choose a new path",
                path.display()
            )));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(FttsError::Generic(format!(
                "cannot inspect telephony output {}: {error}",
                path.display()
            )));
        }
    }
    let parent = path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if !parent.is_dir() {
        return Err(FttsError::Usage(format!(
            "telephony output directory {} does not exist",
            parent.display()
        )));
    }
    Ok(())
}

fn check_source_file(path: &Path, limit: u64) -> Result<(), FttsError> {
    let metadata = fs::metadata(path).map_err(|error| {
        FttsError::Input(format!(
            "cannot inspect audio source {}: {error}",
            path.display()
        ))
    })?;
    if !metadata.is_file() || metadata.len() == 0 || metadata.len() > limit {
        return Err(FttsError::Input(format!(
            "audio source {} must be a nonempty regular file of at most {limit} bytes",
            path.display()
        )));
    }
    Ok(())
}

fn fingerprint_file(path: &Path, limit: u64) -> Result<(u64, String), FttsError> {
    check_source_file(path, limit)?;
    let mut file = File::open(path).map_err(|error| {
        FttsError::Input(format!(
            "cannot open audio file {}: {error}",
            path.display()
        ))
    })?;
    let mut hash = Sha256::new();
    let mut bytes = 0u64;
    let mut buffer = [0u8; 16 * 1024];
    loop {
        let count = file.read(&mut buffer).map_err(|error| {
            FttsError::Input(format!(
                "cannot hash audio file {}: {error}",
                path.display()
            ))
        })?;
        if count == 0 {
            break;
        }
        bytes += count as u64;
        if bytes > limit {
            return Err(FttsError::Input(format!(
                "audio file {} grew beyond its {limit}-byte limit",
                path.display()
            )));
        }
        hash.update(&buffer[..count]);
    }
    Ok((bytes, to_hex(&hash.finish())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::FttsExitCode;
    use ftts_core::telephony::MULAW_SILENCE;
    use std::sync::{Arc, Mutex};

    fn preparation_directory(label: &str) -> std::path::PathBuf {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let sequence = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "ftts-telephony-{label}-{}-{timestamp}-{sequence}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        path
    }

    #[test]
    fn file_preparation_matches_live_encoder_and_decodes_only_valid_audio() {
        let root = preparation_directory("native");
        let input = root.join("source.wav");
        let ulaw = root.join("phone.ulaw");
        let playback = root.join("phone.wav");
        let pcm: Vec<f32> = (0..SAMPLES_PER_FRAME * 2 + 23)
            .map(|i| (i as f32 * 0.17).sin() * 0.7)
            .collect();
        let source = ftts_core::audio::encode_reference_wav(&pcm, 24_000).unwrap();
        fs::write(&input, &source).unwrap();
        let receipt = prepare_telephony(&input, &ulaw, &playback, TelephonyInputFormat::Pcm)
            .expect("native file conversion");

        let mut expected = Vec::new();
        let mut encoder = Mulaw8KhzEncoder::new();
        let mut collect = |packet: &[u8; MULAW_FRAME_SAMPLES], _: usize| {
            expected.extend_from_slice(packet);
            Ok::<(), std::convert::Infallible>(())
        };
        encoder.push(&pcm, &mut collect).unwrap();
        encoder.finish(&mut collect).unwrap();
        let encoded = fs::read(&ulaw).unwrap();
        assert_eq!(
            encoded, expected,
            "file and live channel must be byte-identical"
        );
        let valid = pcm.len().div_ceil(3);
        assert_eq!(receipt["valid_samples"], valid);
        assert_eq!(receipt["padding_samples"], encoded.len() - valid);
        assert_eq!(receipt["packets"], encoded.len() / MULAW_FRAME_SAMPLES);
        assert_eq!(receipt["source"]["sha256"], hex_digest(&source));
        assert_eq!(receipt["ulaw"]["sha256"], hex_digest(&encoded));
        assert!(encoded[valid..].iter().all(|&byte| byte == MULAW_SILENCE));

        let wav = fs::read(&playback).unwrap();
        assert_eq!(&wav[..44], &wav_header(8_000, valid));
        assert_eq!(wav.len(), 44 + valid * 2);
        for (sample, &code) in wav[44..].as_chunks::<2>().0.iter().zip(&encoded[..valid]) {
            assert_eq!(i16::from_le_bytes(*sample), mulaw_to_linear(code));
        }
        assert_eq!(receipt["playback"]["sha256"], hex_digest(&wav));
        assert_eq!(receipt["playback"]["samples"], valid);
    }

    #[test]
    fn captured_mulaw_is_copied_without_reencoding_or_resampling() {
        let root = preparation_directory("capture");
        let input = root.join("captured.ulaw");
        let ulaw = root.join("phone.ulaw");
        let playback = root.join("phone.wav");
        let codes = [0xff, 0x7f, 0x00, 0x80, 0xf7, 0x77, 0xe7, 0x67];
        let linear = [0i16, 0, -32_124, 32_124, 64, -64, 260, -260];
        let source = codes.repeat(40);
        fs::write(&input, &source).unwrap();
        let receipt = prepare_telephony(&input, &ulaw, &playback, TelephonyInputFormat::Mulaw8Khz)
            .expect("captured stream wrapping");
        assert_eq!(fs::read(&ulaw).unwrap(), source);
        assert_eq!(receipt["valid_samples"], 320);
        assert_eq!(receipt["padding_samples"], 0);
        assert_eq!(receipt["packets"], 2);
        assert_eq!(receipt["source"]["sha256"], receipt["ulaw"]["sha256"]);
        let wav = fs::read(&playback).unwrap();
        assert_eq!(&wav[..44], &wav_header(8_000, 320));
        for (sample, expected) in wav[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .zip(linear.into_iter().cycle())
        {
            assert_eq!(i16::from_le_bytes(*sample), expected);
        }
    }

    #[test]
    fn external_stereo_48khz_recording_prepares_without_a_model_or_system_decoder() {
        let root = preparation_directory("external");
        let input = root.join("commercial.wav");
        let frames = 4_800;
        let mut source = wav_header(48_000, frames * 2).to_vec();
        source[22..24].copy_from_slice(&2u16.to_le_bytes());
        source[28..32].copy_from_slice(&(48_000u32 * 4).to_le_bytes());
        source[32..34].copy_from_slice(&4u16.to_le_bytes());
        for i in 0..frames {
            let left = ((i as f32 * 0.06).sin() * 10_000.0) as i16;
            let right = ((i as f32 * 0.05).cos() * 5_000.0) as i16;
            source.extend_from_slice(&left.to_le_bytes());
            source.extend_from_slice(&right.to_le_bytes());
        }
        fs::write(&input, source).unwrap();
        let receipt = prepare_telephony(
            &input,
            &root.join("phone.ulaw"),
            &root.join("phone.wav"),
            TelephonyInputFormat::Pcm,
        )
        .unwrap();
        assert_eq!(receipt["valid_samples"], 800);
        assert_eq!(receipt["ulaw"]["bytes"], 800);
        assert_eq!(receipt["packets"], 5);
        let wav = fs::read(root.join("phone.wav")).unwrap();
        assert_eq!(&wav[..44], &wav_header(8_000, 800));
        assert!(
            wav[44..].iter().any(|&byte| byte != 0),
            "real samples were converted"
        );
    }

    #[test]
    fn preparation_refuses_existing_outputs_before_creating_or_truncating_files() {
        let root = preparation_directory("collision");
        let input = root.join("captured.ulaw");
        let ulaw = root.join("new.ulaw");
        let playback = root.join("existing.wav");
        fs::write(&input, [MULAW_SILENCE; MULAW_FRAME_SAMPLES]).unwrap();
        fs::write(&playback, b"keep my original recording").unwrap();
        let error = prepare_telephony(&input, &ulaw, &playback, TelephonyInputFormat::Mulaw8Khz)
            .unwrap_err();
        assert_eq!(error.exit_code(), FttsExitCode::Usage);
        assert!(!ulaw.exists());
        assert_eq!(fs::read(playback).unwrap(), b"keep my original recording");
        assert!(prepare_telephony(&input, &ulaw, &ulaw, TelephonyInputFormat::Mulaw8Khz).is_err());
        assert!(!ulaw.exists());
    }

    #[cfg(unix)]
    #[test]
    fn preparation_refuses_unrepresentable_receipt_paths_before_creating_output() {
        use std::os::unix::ffi::OsStringExt;

        let root = preparation_directory("non-utf8");
        let input = root.join("captured.ulaw");
        let ulaw = root.join("new.ulaw");
        let playback = root.join("new.wav");
        let invalid = root.join(std::ffi::OsString::from_vec(b"bad-\xff.wav".to_vec()));
        fs::write(&input, [MULAW_SILENCE; MULAW_FRAME_SAMPLES]).unwrap();
        for index in 0..3 {
            let mut paths = [input.as_path(), ulaw.as_path(), playback.as_path()];
            paths[index] = &invalid;
            let error = prepare_telephony(
                paths[0],
                paths[1],
                paths[2],
                TelephonyInputFormat::Mulaw8Khz,
            )
            .unwrap_err();
            assert_eq!(error.exit_code(), FttsExitCode::Usage);
            assert!(error.to_string().contains("UTF-8"));
            assert!(!ulaw.exists());
            assert!(!playback.exists());
            assert!(!invalid.exists());
        }
    }

    #[test]
    fn preparation_refuses_truncated_packets_and_nonfinite_pcm_without_output() {
        let root = preparation_directory("invalid");
        let ulaw = root.join("new.ulaw");
        let playback = root.join("new.wav");
        let input = root.join("partial.ulaw");
        fs::write(&input, [MULAW_SILENCE; MULAW_FRAME_SAMPLES - 1]).unwrap();
        assert!(
            prepare_telephony(&input, &ulaw, &playback, TelephonyInputFormat::Mulaw8Khz).is_err()
        );
        assert!(!ulaw.exists());
        assert!(!playback.exists());
        let input = root.join("nonfinite.wav");
        let mut source = ftts_core::audio::encode_reference_wav(&[0.0; 3], 24_000).unwrap();
        let last = source.len() - 4;
        source[last..].copy_from_slice(&f32::NAN.to_le_bytes());
        fs::write(&input, source).unwrap();
        let error =
            prepare_telephony(&input, &ulaw, &playback, TelephonyInputFormat::Pcm).unwrap_err();
        assert!(error.to_string().contains("non-finite"));
        assert!(!ulaw.exists());
        assert!(!playback.exists());
    }

    #[test]
    fn preparation_decode_duration_is_bounded_before_collecting_long_inputs() {
        let root = preparation_directory("duration");
        let input = root.join("long.wav");
        fs::write(
            &input,
            ftts_core::audio::encode_wav(&vec![0.2; 24_001], 24_000),
        )
        .unwrap();
        let error = crate::synth::decode_reference_audio_limited(&input, 1).unwrap_err();
        assert!(error.to_string().contains("1-second conversion limit"));
    }

    #[test]
    fn preparation_does_not_publish_a_truncated_wav_as_a_complete_recording() {
        let root = preparation_directory("truncated");
        let input = root.join("partial.wav");
        let mut source = wav_header(24_000, 24_000).to_vec();
        source.extend_from_slice(&[0u8; 4_000]);
        fs::write(&input, source).unwrap();
        let ulaw = root.join("new.ulaw");
        let playback = root.join("new.wav");
        assert!(prepare_telephony(&input, &ulaw, &playback, TelephonyInputFormat::Pcm).is_err());
        assert!(!ulaw.exists());
        assert!(!playback.exists());
    }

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

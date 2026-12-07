//! Minimal RIFF/WAV reader for the renderer's audio input.
//!
//! `ftts make-video` feeds this either the WAV that `ftts say` just wrote
//! (mono s16, 24 kHz) or a user-supplied PCM WAV. Only uncompressed PCM
//! (s16/s24/s32) and IEEE f32 are accepted; anything else is a refusal that
//! names the supported forms — the same posture as the rest of the CLI.

use std::io::{Cursor, Read, Seek, SeekFrom};
use std::ops::Range;

/// Decoded audio, downmixed to mono f32 in [-1, 1].
pub struct MonoAudio {
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

#[derive(Clone, Copy)]
enum Encoding {
    S16,
    S24,
    S32,
    Float,
}

struct Format {
    encoding: Encoding,
    channels: usize,
    rate: u32,
    sample_bytes: usize,
}

impl Format {
    fn parse(fmt: &[u8], size: u64) -> Result<Self, String> {
        if fmt.len() < 16 {
            return Err("fmt chunk truncated".into());
        }
        let mut tag = u16::from_le_bytes([fmt[0], fmt[1]]);
        let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
        let rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
        let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
        if tag == 0xFFFE {
            if fmt.len() < 40 {
                return Err("extensible fmt chunk truncated".into());
            }
            let extension_size = u16::from_le_bytes([fmt[16], fmt[17]]);
            let valid_bits = u16::from_le_bytes([fmt[18], fmt[19]]);
            const SUBFORMAT_TAIL: [u8; 14] =
                [0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71];
            if extension_size < 22
                || size < 18 + u64::from(extension_size)
                || valid_bits == 0
                || valid_bits > bits
                || fmt[26..40] != SUBFORMAT_TAIL
            {
                return Err("unsupported WAVE_FORMAT_EXTENSIBLE descriptor".into());
            }
            tag = u16::from_le_bytes([fmt[24], fmt[25]]);
        }
        if channels == 0 {
            return Err("WAV reports zero channels".into());
        }
        if rate == 0 || rate > 768_000 {
            return Err(format!("implausible WAV sample rate {rate}"));
        }
        let encoding = match (tag, bits) {
            (1, 16) => Encoding::S16,
            (1, 24) => Encoding::S24,
            (1, 32) => Encoding::S32,
            (3, 32) => Encoding::Float,
            _ => {
                return Err(format!(
                    "unsupported WAV encoding (format tag {tag}, {bits}-bit); supply uncompressed PCM s16/s24/s32 or IEEE f32"
                ));
            }
        };
        Ok(Self {
            encoding,
            channels: usize::from(channels),
            rate,
            sample_bytes: usize::from(bits / 8),
        })
    }

    fn frame_bytes(&self) -> usize {
        self.sample_bytes * self.channels
    }

    fn decode_sample(&self, b: &[u8]) -> Result<f32, String> {
        Ok(match self.encoding {
            Encoding::S16 => f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0,
            Encoding::S24 => (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8_388_608.0,
            Encoding::S32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2_147_483_648.0,
            Encoding::Float => {
                let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                if !v.is_finite() {
                    return Err("IEEE-float WAV contains a non-finite sample".into());
                }
                v.clamp(-1.0, 1.0)
            }
        })
    }
}

/// Seekable PCM reader. Opening the stream reads chunk headers and the format
/// descriptor. Audio payloads and ancillary chunks are skipped by seeking.
pub struct WavReader<R> {
    source: R,
    format: Format,
    data_start: u64,
    sample_count: usize,
    encoded: Vec<u8>,
}

fn io_error(error: std::io::Error) -> String {
    format!("reading WAV: {error}")
}

impl<R: Read + Seek> WavReader<R> {
    /// Open a seekable WAV and check its format and channel-frame geometry.
    ///
    /// # Errors
    /// Returns an error for unsupported formats, invalid chunks, or I/O failure.
    pub fn new(mut source: R) -> Result<Self, String> {
        let length = source.seek(SeekFrom::End(0)).map_err(io_error)?;
        source.rewind().map_err(io_error)?;
        let mut header = [0u8; 12];
        if length < 12 {
            return Err("not a RIFF/WAVE stream".into());
        }
        source.read_exact(&mut header).map_err(io_error)?;
        if &header[..4] != b"RIFF" || &header[8..] != b"WAVE" {
            return Err("not a RIFF/WAVE stream".into());
        }
        let mut pos = 12;
        let mut format = None;
        let mut payload = None;
        while length.saturating_sub(pos) >= 8 {
            let mut chunk = [0u8; 8];
            source.seek(SeekFrom::Start(pos)).map_err(io_error)?;
            source.read_exact(&mut chunk).map_err(io_error)?;
            let declared = u64::from(u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]));
            let start = pos + 8;
            let remaining = length - start;
            if declared > remaining && &chunk[..4] != b"data" {
                return Err("chunk body truncated".into());
            }
            let size = declared.min(remaining);
            match &chunk[..4] {
                b"fmt " => {
                    let mut fmt = [0; 40];
                    let count = size.min(40) as usize;
                    source.read_exact(&mut fmt[..count]).map_err(io_error)?;
                    format = Some(Format::parse(&fmt[..count], size)?);
                }
                b"data" => payload = Some((start, size)),
                _ => {}
            }
            // Streaming writers may leave the final data size at 0xFFFFFFFF.
            if size == remaining {
                break;
            }
            pos = start + size + (size & 1);
        }
        let format = format.ok_or("missing fmt chunk")?;
        let (data_start, size) = payload.ok_or("missing data chunk")?;
        if !size.is_multiple_of(format.sample_bytes as u64) {
            return Err("WAV data ends with a partial sample".into());
        }
        if !size.is_multiple_of(format.frame_bytes() as u64) {
            return Err("WAV data ends with a partial channel frame".into());
        }
        let sample_count = usize::try_from(size / format.frame_bytes() as u64)
            .map_err(|_| "WAV sample count exceeds addressable range")?;
        if sample_count == 0 {
            return Err("WAV contains no audio samples".into());
        }
        Ok(Self {
            source,
            format,
            data_start,
            sample_count,
            encoded: Vec::new(),
        })
    }

    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.format.rate
    }

    #[must_use]
    pub fn sample_count(&self) -> usize {
        self.sample_count
    }

    /// Decode the specified mono sample range into an exactly sized destination.
    /// The encoded scratch space holds at most 64 KiB or one multichannel frame.
    ///
    /// # Errors
    /// Returns an error for out-of-range requests, invalid float PCM, or I/O failure.
    pub fn read_window(&mut self, range: Range<usize>, dest: &mut [f32]) -> Result<(), String> {
        if range.start > range.end || range.end > self.sample_count || range.len() != dest.len() {
            return Err("invalid WAV sample window".into());
        }
        if dest.is_empty() {
            return Ok(());
        }
        let frame_bytes = self.format.frame_bytes();
        let offset = self.data_start + range.start as u64 * frame_bytes as u64;
        self.source
            .seek(SeekFrom::Start(offset))
            .map_err(io_error)?;
        let block_frames = (64 * 1024 / frame_bytes).max(1);
        for block in dest.chunks_mut(block_frames) {
            self.encoded.resize(block.len() * frame_bytes, 0);
            self.source
                .read_exact(&mut self.encoded)
                .map_err(io_error)?;
            for (out, frame) in block.iter_mut().zip(self.encoded.chunks_exact(frame_bytes)) {
                if self.format.channels == 1 {
                    *out = self.format.decode_sample(frame)?;
                } else {
                    let mut sum = 0.0;
                    for sample in frame.chunks_exact(self.format.sample_bytes) {
                        sum += self.format.decode_sample(sample)?;
                    }
                    *out = sum / self.format.channels as f32;
                }
            }
        }
        Ok(())
    }

    /// Check all float samples before opening an output sink. Integer encodings
    /// have no invalid bit patterns and need no preflight scan.
    ///
    /// # Errors
    /// Returns an error for non-finite float PCM or I/O failure.
    pub fn validate_float_samples(&mut self) -> Result<(), String> {
        if matches!(self.format.encoding, Encoding::Float) {
            let mut samples = vec![0.0; self.sample_count.min(8192)];
            for start in (0..self.sample_count).step_by(samples.len()) {
                let count = (self.sample_count - start).min(samples.len());
                self.read_window(start..start + count, &mut samples[..count])?;
            }
        }
        Ok(())
    }
}

/// Parse a WAV byte stream and downmix to mono f32.
///
/// # Errors
/// Returns an error for invalid or unsupported audio.
pub fn decode(data: &[u8]) -> Result<MonoAudio, String> {
    let mut reader = WavReader::new(Cursor::new(data))?;
    let sample_rate = reader.sample_rate();
    let mut samples = vec![0.0; reader.sample_count()];
    reader.read_window(0..samples.len(), &mut samples)?;
    Ok(MonoAudio {
        sample_rate,
        samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(format_tag: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        wav_with_fmt_extra(format_tag, channels, rate, bits, &[], data)
    }

    fn wav_with_fmt_extra(
        format_tag: u16,
        channels: u16,
        rate: u32,
        bits: u16,
        fmt_extra: &[u8],
        data: &[u8],
    ) -> Vec<u8> {
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&format_tag.to_le_bytes());
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&rate.to_le_bytes());
        fmt.extend_from_slice(&(rate * u32::from(channels) * u32::from(bits) / 8).to_le_bytes());
        fmt.extend_from_slice(&(channels * bits / 8).to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());
        fmt.extend_from_slice(fmt_extra);

        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&0_u32.to_le_bytes()); // RIFF size: unread
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&fmt);
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&(data.len() as u32).to_le_bytes());
        bytes.extend_from_slice(data);
        bytes
    }

    #[test]
    fn s16_mono_decodes_exactly() {
        let data: Vec<u8> = [0_i16, 16384, -16384, 32767]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let audio = decode(&wav(1, 1, 24000, 16, &data)).expect("valid wav");
        assert_eq!(audio.sample_rate, 24000);
        assert_eq!(audio.samples, [0.0, 0.5, -0.5, 32767.0 / 32768.0]);
    }

    #[test]
    fn stereo_downmixes_to_the_channel_mean() {
        let data: Vec<u8> = [16384_i16, -16384, 8192, 8192]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let audio = decode(&wav(1, 2, 48000, 16, &data)).expect("valid wav");
        assert_eq!(audio.samples, [0.0, 0.25]);
    }

    #[test]
    fn extensible_resolves_the_subformat_and_float_decodes() {
        // WAVE_FORMAT_EXTENSIBLE (0xFFFE): cbSize(22) + validBits + channelMask + SubFormat
        // GUID whose first two bytes are the real format code — 3 = IEEE float here. The old
        // reader pattern-matched 0xFFFE as int PCM, decoding float bytes as garbage ints.
        let mut extra = Vec::new();
        extra.extend_from_slice(&22_u16.to_le_bytes());
        extra.extend_from_slice(&32_u16.to_le_bytes());
        extra.extend_from_slice(&0_u32.to_le_bytes());
        extra.extend_from_slice(&[
            0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38,
            0x9B, 0x71,
        ]); // KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
        let data: Vec<u8> = [0.25_f32, -1.0]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let audio =
            decode(&wav_with_fmt_extra(0xFFFE, 1, 24000, 32, &extra, &data)).expect("valid wav");
        assert_eq!(audio.samples, [0.25, -1.0]);
    }

    #[test]
    fn extensible_rejects_a_nonstandard_subformat_guid() {
        let mut extra = Vec::new();
        extra.extend_from_slice(&22_u16.to_le_bytes());
        extra.extend_from_slice(&32_u16.to_le_bytes());
        extra.extend_from_slice(&0_u32.to_le_bytes());
        extra.extend_from_slice(&3_u16.to_le_bytes());
        extra.extend_from_slice(&[0; 14]);

        assert!(decode(&wav_with_fmt_extra(0xFFFE, 1, 24000, 32, &extra, &[0; 4])).is_err());
    }

    #[test]
    fn extensible_rejects_a_declared_extension_larger_than_the_fmt_chunk() {
        let mut extra = Vec::new();
        extra.extend_from_slice(&23_u16.to_le_bytes());
        extra.extend_from_slice(&32_u16.to_le_bytes());
        extra.extend_from_slice(&0_u32.to_le_bytes());
        extra.extend_from_slice(&[
            0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38,
            0x9B, 0x71,
        ]);

        assert!(decode(&wav_with_fmt_extra(0xFFFE, 1, 24000, 32, &extra, &[0; 4])).is_err());
    }

    #[test]
    fn ieee_float_refuses_nonfinite_and_clamps_finite_overrange_samples() {
        let finite: Vec<u8> = [-2.0_f32, 0.25, 1.5]
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect();
        let decoded = decode(&wav(3, 1, 24000, 32, &finite)).expect("finite float WAV");
        assert_eq!(decoded.samples, [-1.0, 0.25, 1.0]);

        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                decode(&wav(3, 1, 24000, 32, &invalid.to_le_bytes())).is_err(),
                "non-finite sample {invalid:?} must refuse"
            );
        }
    }

    #[test]
    fn a_placeholder_data_size_clamps_to_the_bytes_present() {
        // Streaming writers leave 0xFFFFFFFF in the final data chunk header.
        let mut bytes = wav(1, 1, 24000, 16, &1234_i16.to_le_bytes());
        let data_size_at = bytes.len() - 2 - 4;
        bytes[data_size_at..data_size_at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        let audio = decode(&bytes).expect("clamped, not refused");
        assert_eq!(audio.samples.len(), 1);
    }

    #[test]
    fn hostile_headers_are_refused() {
        assert!(decode(b"RIFFxxxxWAVE").is_err(), "no chunks");
        assert!(
            decode(&wav(1, 1, 0, 16, &[0, 0])).is_err(),
            "zero sample rate would divide by zero downstream"
        );
        assert!(
            decode(&wav(1, 0, 24000, 16, &[0, 0])).is_err(),
            "zero channels"
        );
        assert!(
            decode(&wav(85, 1, 24000, 16, &[0, 0])).is_err(),
            "compressed encodings are a typed refusal"
        );
        assert!(decode(&wav(1, 1, 24000, 16, &[])).is_err(), "no samples");
        assert!(
            decode(&wav(1, 1, 24000, 16, &[0, 0, 1])).is_err(),
            "partial samples must not be silently discarded"
        );
        assert!(
            decode(&wav(1, 2, 24000, 16, &[0, 0])).is_err(),
            "partial channel frames must not be silently discarded"
        );
    }

    #[test]
    fn seeks_over_metadata_and_reads_only_requested_channel_frames() {
        struct Counted {
            inner: Cursor<Vec<u8>>,
            bytes_read: usize,
            largest_read: usize,
        }
        impl Read for Counted {
            fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
                self.largest_read = self.largest_read.max(bytes.len());
                let n = self.inner.read(bytes)?;
                self.bytes_read += n;
                Ok(n)
            }
        }
        impl Seek for Counted {
            fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
                self.inner.seek(pos)
            }
        }

        let frame_count = 70_000;
        let mut pcm = vec![0; frame_count * 6];
        // Last stereo s24 frame contains -1.0 and +0.5.
        pcm[frame_count * 6 - 6..].copy_from_slice(&[0, 0, 128, 0, 0, 64]);
        let mut bytes = wav(1, 2, 44_100, 24, &pcm);
        let mut junk = b"JUNK".to_vec();
        junk.extend_from_slice(&100_001u32.to_le_bytes());
        junk.resize(junk.len() + 100_002, 0); // odd payload plus RIFF padding
        bytes.splice(12..12, junk);
        let counted = Counted {
            inner: Cursor::new(bytes),
            bytes_read: 0,
            largest_read: 0,
        };
        let mut reader = WavReader::new(counted).expect("seekable WAV");
        assert_eq!(reader.sample_count(), frame_count);
        assert!(reader.source.bytes_read < 100);
        let header_bytes = reader.source.bytes_read;
        let mut pair = [0.0; 2];
        reader
            .read_window(frame_count - 2..frame_count, &mut pair)
            .unwrap();
        assert_eq!(pair, [0.0, -0.25]);
        assert_eq!(reader.source.bytes_read, header_bytes + 12);
        let mut all = vec![0.0; frame_count];
        reader.read_window(0..frame_count, &mut all).unwrap();
        assert_eq!(&all[frame_count - 2..], &pair);
        assert!(reader.source.largest_read <= 64 * 1024);
        assert!(reader.read_window(0..3, &mut pair).is_err());
        assert!(
            reader
                .read_window(frame_count - 1..frame_count + 1, &mut pair)
                .is_err()
        );
        reader
            .read_window(frame_count..frame_count, &mut [])
            .unwrap();
    }

    #[test]
    fn float_validation_checks_the_tail_before_output_can_start() {
        let mut pcm = vec![0; 9000 * 4];
        pcm.extend_from_slice(&f32::NAN.to_le_bytes());
        let mut reader = WavReader::new(Cursor::new(wav(3, 1, 24_000, 32, &pcm))).unwrap();
        reader.read_window(0..1, &mut [0.0]).unwrap();
        assert!(
            reader
                .validate_float_samples()
                .unwrap_err()
                .contains("non-finite")
        );
    }
}

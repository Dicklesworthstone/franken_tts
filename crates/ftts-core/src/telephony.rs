//! Native G.711 μ-law streaming, downstream of the model's original 24 kHz PCM.
//!
//! [`Mulaw8KhzEncoder`] applies a fixed, band-limited 3:1 polyphase decimator and
//! emits headerless 160-byte packets: mono 8 kHz μ-law, 20 ms per packet. It never
//! changes the model, its codec, or the native-rate conformance path. RTP headers,
//! transport pacing, and network delivery belong to the caller.
//!
//! The symmetric 193-tap FIR has 96 input samples (4 ms) of lookahead. This delay
//! is compensated: output sample `n` is centred on input sample `3*n`, with zero
//! extension at the utterance edges. [`Mulaw8KhzEncoder::finish`] emits exactly
//! `ceil(input_samples / 3)` valid output samples, without appending a filter tail.
//! Only a short final packet is padded, with μ-law silence; its callback reports
//! the number of valid samples separately. Codec packets can be split anywhere
//! without changing any output bytes.
//!
//! The encoder uses fixed storage, allocates nothing, and calls the sink
//! synchronously for backpressure. Finishing is explicit; dropping or resetting
//! an encoder discards undelivered audio, as required for cancellation.

use std::fmt;

use crate::audio::sample_to_i16;

/// Telephony output sample rate in Hz.
pub const MULAW_SAMPLE_RATE_HZ: u32 = 8_000;

/// One 20 ms packet contains this many samples and bytes.
pub const MULAW_FRAME_SAMPLES: usize = 160;

/// G.711 μ-law positive zero, also used for terminal packet padding.
pub const MULAW_SILENCE: u8 = 0xff;

/// Native 24 kHz input samples of lookahead used by the centred FIR (4 ms).
///
/// Transcript upper bounds must include this filter support: audio ending on
/// a model-frame boundary can already contain part of the following frame.
pub const MULAW_LOOKAHEAD_SAMPLES: usize = (FIR_TAPS - 1) / 2;

const DECIMATION: usize = 3;
const FIR_TAPS: usize = 193;
const LOOKAHEAD: usize = MULAW_LOOKAHEAD_SAMPLES;
const PHASE_TAPS: usize = FIR_TAPS.div_ceil(DECIMATION);

/// Convert a signed 16-bit linear PCM sample to an ITU-T G.711 μ-law byte.
///
/// Negative magnitudes use `-sample - 1`, including the asymmetric quantum at
/// zero; simply taking an absolute value is not reference-exact. Saturation
/// includes `i16::MIN`, and the optional military zero trap is not applied.
/// The segmented mapping is checked against the ITU-reference-exact WebRTC
/// implementation pinned in the tests below.
#[must_use]
pub fn linear_to_mulaw(sample: i16) -> u8 {
    let linear = i32::from(sample);
    let (biased, mask) = if linear < 0 {
        ((132 - linear - 1) as u32, 0x7f)
    } else {
        ((132 + linear) as u32, 0xff)
    };
    let segment = 24 - (biased | 0xff).leading_zeros();
    if segment >= 8 {
        return (0x7f ^ mask) as u8;
    }
    (mask ^ ((segment << 4) | ((biased >> (segment + 3)) & 0x0f))) as u8
}

/// Decode an ITU-T G.711 μ-law byte to a signed 16-bit linear PCM sample.
///
/// Both μ-law zero codewords (`0x7f` and `0xff`) decode to zero. The largest
/// reconstructed magnitude is 32,124; companding is lossy, so this is not an
/// inverse that recovers the original sample passed to [`linear_to_mulaw`].
/// Every codeword is checked against the pinned reference in the tests below.
#[must_use]
pub fn mulaw_to_linear(codeword: u8) -> i16 {
    let value = !codeword;
    let magnitude = ((i32::from(value & 0x0f) << 3) + 132) << ((value & 0x70) >> 4);
    if value & 0x80 != 0 {
        (132 - magnitude) as i16
    } else {
        (magnitude - 132) as i16
    }
}

/// A sink failure or use of an encoder that can no longer accept input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MulawEncodeError<E> {
    /// The caller's packet sink rejected a packet. The encoder is now closed.
    Sink(E),
    /// Input was supplied after finishing, or an earlier sink call failed.
    /// Call [`Mulaw8KhzEncoder::reset`] before starting another utterance.
    Closed,
}

impl<E: fmt::Display> fmt::Display for MulawEncodeError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sink(error) => write!(formatter, "μ-law packet sink failed: {error}"),
            Self::Closed => formatter.write_str("μ-law encoder is closed; reset before reuse"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for MulawEncodeError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Sink(error) => Some(error),
            Self::Closed => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Open,
    Finished,
    Failed,
}

/// Stateful, allocation-free 24 kHz float PCM to 8 kHz μ-law packet encoder.
///
/// Construct one encoder per utterance, or explicitly [`reset`](Self::reset)
/// between utterances. Callback errors close the encoder immediately, so neither
/// a retry nor `finish` can repeat a possibly partially written packet.
pub struct Mulaw8KhzEncoder {
    decimator: Decimator,
    pending_samples: usize,
    packet: [u8; MULAW_FRAME_SAMPLES],
    packet_len: usize,
    state: State,
}

impl Default for Mulaw8KhzEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Mulaw8KhzEncoder {
    /// Start an empty utterance with zero history.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            decimator: Decimator::new(),
            pending_samples: 0,
            packet: [MULAW_SILENCE; MULAW_FRAME_SAMPLES],
            packet_len: 0,
            state: State::Open,
        }
    }

    /// Accept native-rate mono PCM and synchronously deliver every full packet.
    ///
    /// `emit` receives `(packet, valid_samples)`. Here `valid_samples` is always
    /// 160; only [`finish`](Self::finish) can produce padding. Non-finite input
    /// becomes zero **before** entering the FIR, so it cannot contaminate later
    /// samples. Finite overshoot is clamped after filtering, before companding.
    ///
    /// On sink failure no more samples from this call are consumed, the original
    /// error is returned as [`MulawEncodeError::Sink`], and the encoder is closed.
    pub fn push<E>(
        &mut self,
        pcm: &[f32],
        mut emit: impl FnMut(&[u8; MULAW_FRAME_SAMPLES], usize) -> Result<(), E>,
    ) -> Result<(), MulawEncodeError<E>> {
        if self.state != State::Open {
            return Err(MulawEncodeError::Closed);
        }
        for &sample in pcm {
            // Count desired output instants, not total utterance samples. The
            // difference stays bounded by the 4 ms lookahead even for an
            // indefinitely long stream, with no lifetime counter to overflow.
            if self.decimator.phase == 0 {
                self.pending_samples += 1;
            }
            if let Some(filtered) = self.decimator.feed(sample) {
                self.pending_samples -= 1;
                self.append(filtered, &mut emit)?;
            }
        }
        Ok(())
    }

    /// Complete the utterance, delivering delayed valid samples and one padded
    /// terminal packet if needed. Empty utterances emit nothing.
    ///
    /// Zero extension only supplies the FIR lookahead for output instants that
    /// lie inside the input duration. It never creates extra valid samples or a
    /// gratuitous filter-tail packet. A padded packet reports `1..160` valid
    /// samples, and all remaining bytes are [`MULAW_SILENCE`].
    ///
    /// Repeated successful finishes are no-ops. After finishing, `push` returns
    /// [`MulawEncodeError::Closed`]; use [`reset`](Self::reset) for a new utterance.
    pub fn finish<E>(
        &mut self,
        mut emit: impl FnMut(&[u8; MULAW_FRAME_SAMPLES], usize) -> Result<(), E>,
    ) -> Result<(), MulawEncodeError<E>> {
        match self.state {
            State::Finished => return Ok(()),
            State::Failed => return Err(MulawEncodeError::Closed),
            State::Open => {}
        }
        while self.pending_samples > 0 {
            if let Some(filtered) = self.decimator.feed(0.0) {
                self.pending_samples -= 1;
                self.append(filtered, &mut emit)?;
            }
        }
        if self.packet_len > 0 {
            let valid_samples = self.packet_len;
            self.packet[valid_samples..].fill(MULAW_SILENCE);
            self.deliver(valid_samples, &mut emit)?;
        }
        self.state = State::Finished;
        Ok(())
    }

    /// Discard pending audio and filter history, then begin an empty utterance.
    /// No callback is invoked, including after cancellation or a sink failure.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    fn append<E>(
        &mut self,
        sample: f32,
        emit: &mut impl FnMut(&[u8; MULAW_FRAME_SAMPLES], usize) -> Result<(), E>,
    ) -> Result<(), MulawEncodeError<E>> {
        self.packet[self.packet_len] = linear_to_mulaw(sample_to_i16(sample));
        self.packet_len += 1;
        if self.packet_len == MULAW_FRAME_SAMPLES {
            self.deliver(MULAW_FRAME_SAMPLES, emit)?;
        }
        Ok(())
    }

    fn deliver<E>(
        &mut self,
        valid_samples: usize,
        emit: &mut impl FnMut(&[u8; MULAW_FRAME_SAMPLES], usize) -> Result<(), E>,
    ) -> Result<(), MulawEncodeError<E>> {
        self.packet_len = 0;
        emit(&self.packet, valid_samples).map_err(|error| {
            self.state = State::Failed;
            MulawEncodeError::Sink(error)
        })
    }
}

struct Decimator {
    // Each input phase has its own duplicated ring. A phase dot product reads
    // a contiguous oldest-to-newest slice, with no modulo in the multiply loop.
    history: [[f32; PHASE_TAPS * 2]; DECIMATION],
    positions: [usize; DECIMATION],
    phase: usize,
    warmup: usize,
}

impl Decimator {
    const fn new() -> Self {
        Self {
            history: [[0.0; PHASE_TAPS * 2]; DECIMATION],
            positions: [0; DECIMATION],
            phase: 0,
            warmup: LOOKAHEAD,
        }
    }

    fn feed(&mut self, sample: f32) -> Option<f32> {
        let phase = self.phase;
        let position = self.positions[phase];
        let sample = if sample.is_finite() { sample } else { 0.0 };
        self.history[phase][position] = sample;
        self.history[phase][position + PHASE_TAPS] = sample;
        self.positions[phase] = (position + 1) % PHASE_TAPS;
        self.phase = (phase + 1) % DECIMATION;
        if self.warmup > 0 {
            self.warmup -= 1;
            return None;
        }
        if phase != 0 {
            return None;
        }

        let mut output = 0.0;
        for (filter_phase, coefficients) in FIR_PHASES.iter().enumerate() {
            let input_phase = (DECIMATION - filter_phase) % DECIMATION;
            let position = self.positions[input_phase];
            let samples = &self.history[input_phase][position..position + PHASE_TAPS];
            for (&sample, &coefficient) in samples.iter().zip(coefficients) {
                output += f64::from(sample) * coefficient;
            }
        }
        // f64 accumulation also prevents finite f32 overshoot from overflowing
        // inside the FIR; saturation happens only at the linear PCM boundary.
        Some(output.clamp(-1.0, 1.0) as f32)
    }
}

// A normalized 193-tap Blackman-windowed sinc, cutoff 3700/24000 cycles/sample:
// sinc[n] = sin(2*pi*fc*(n-96))/(pi*(n-96)), with sinc[96] = 2*fc;
// window[n] = 0.42 - 0.5*cos(2*pi*n/192) + 0.08*cos(4*pi*n/192).
// Normalize by the coefficient sum. The second half mirrors the first exactly.
// Store fixed coefficients so initializing a stream needs neither allocation
// nor platform-dependent trigonometry. The tested passband extends to 3400 Hz;
// rejection is at least 54 dB from the 4000 Hz output Nyquist limit upward.
#[allow(clippy::excessive_precision)]
const FIR_HALF: [f64; LOOKAHEAD + 1] = [
    0.0,
    -2.56307125560574184e-07,
    6.84309811396460038e-08,
    2.54027752060405714e-06,
    4.90435589453808477e-06,
    1.55073674222198332e-06,
    -8.79739345813403156e-06,
    -1.69196428700837746e-05,
    -9.29687799586662714e-06,
    1.53840774361962496e-05,
    3.69738754228192369e-05,
    2.77991956841530950e-05,
    -1.71301448028374287e-05,
    -6.36722514620490963e-05,
    -6.11329744599659356e-05,
    7.24100008976515155e-06,
    9.29929468273653923e-05,
    1.11945853801909232e-04,
    2.22670475174804988e-05,
    -1.17821224138984847e-04,
    -1.80375744688066373e-04,
    -7.97494194261377267e-05,
    1.27732175449521532e-04,
    2.62843417283051555e-04,
    1.72666852678908983e-04,
    -1.09204548517629084e-04,
    -3.50881863446516045e-04,
    -3.05874733971183289e-04,
    4.64413460629274104e-05,
    4.30234047027247589e-04,
    4.79569897974345221e-04,
    7.70761976415153689e-05,
    -4.80492701772966080e-04,
    -6.87103353977914035e-04,
    -2.76265389117031225e-04,
    4.75555281984494684e-04,
    9.12964079230615391e-04,
    5.61436739586861707e-04,
    -3.85114996816434340e-04,
    -1.13130438787941530e-03,
    -9.34831584469171962e-04,
    1.77304730754615085e-04,
    1.30539275861579762e-03,
    1.38705731567639228e-03,
    1.77535825899938866e-04,
    -1.38833298488453107e-03,
    -1.89387042195123282e-03,
    -7.02169129871024842e-04,
    1.32527597197954969e-03,
    2.41379476451729228e-03,
    1.40720993915709820e-03,
    -1.05718019716196537e-03,
    -2.88702245989522384e-03,
    -2.28581223088840683e-03,
    5.25967263910525826e-04,
    3.23591635982267440e-03,
    3.30885070396602166e-03,
    3.19302632515270561e-04,
    -3.36721375379591889e-03,
    -4.42111725210112862e-03,
    -1.51581176939382897e-03,
    3.17572299859854345e-03,
    5.53888485036818472e-03,
    3.08064707000133648e-03,
    -2.54890606183375045e-03,
    -6.54885487114481406e-03,
    -5.00553501527102509e-03,
    1.37122105410371841e-03,
    7.30792917749099186e-03,
    7.25340848877088773e-03,
    4.73649229719998752e-04,
    -7.64226723718263324e-03,
    -9.75742758734412900e-03,
    -3.10585605934751144e-03,
    7.34224944286210410e-03,
    1.24228441855220584e-02,
    6.66367318826754842e-03,
    -6.14597650232672019e-03,
    -1.51317967930538252e-02,
    -1.13419599378138287e-02,
    3.69374170446066206e-03,
    1.77507837994473200e-02,
    1.74883032410859084e-02,
    5.94918714364044750e-04,
    -2.01402324854460038e-02,
    -2.58617577865805845e-02,
    -7.88365974120390674e-03,
    2.21653023619581765e-02,
    3.84724651617800867e-02,
    2.12353401044948521e-02,
    -2.37068735672373611e-02,
    -6.24278270108709135e-02,
    -5.28747807148548660e-02,
    2.46716024668638782e-02,
    1.48323124886942881e-01,
    2.62212251939754504e-01,
    3.08333213890681024e-01,
];

const fn coefficient(index: usize) -> f64 {
    if index >= FIR_TAPS {
        0.0
    } else if index > LOOKAHEAD {
        FIR_HALF[FIR_TAPS - 1 - index]
    } else {
        FIR_HALF[index]
    }
}

const fn polyphase_coefficients() -> [[f64; PHASE_TAPS]; DECIMATION] {
    let mut phases = [[0.0; PHASE_TAPS]; DECIMATION];
    let mut phase = 0;
    while phase < DECIMATION {
        let mut tap = 0;
        while tap < PHASE_TAPS {
            phases[phase][tap] = coefficient(DECIMATION * (PHASE_TAPS - 1 - tap) + phase);
            tap += 1;
        }
        phase += 1;
    }
    phases
}

const FIR_PHASES: [[f64; PHASE_TAPS]; DECIMATION] = polyphase_coefficients();

#[cfg(test)]
mod tests {
    use super::*;
    use std::{convert::Infallible, f64::consts::TAU};

    fn encoded(pcm: &[f32], chunk_size: usize) -> Vec<([u8; MULAW_FRAME_SAMPLES], usize)> {
        let mut encoder = Mulaw8KhzEncoder::new();
        let mut packets = Vec::new();
        let mut collect = |packet: &[u8; MULAW_FRAME_SAMPLES], valid| {
            packets.push((*packet, valid));
            Ok::<_, Infallible>(())
        };
        for chunk in pcm.chunks(chunk_size) {
            encoder.push(&[], &mut collect).unwrap();
            encoder.push(chunk, &mut collect).unwrap();
        }
        encoder.finish(&mut collect).unwrap();
        encoder.finish(&mut collect).unwrap();
        packets
    }

    fn signal(count: usize) -> Vec<f32> {
        (0..count)
            .map(|index| {
                (0.4 * (TAU * 731.0 * index as f64 / 24_000.0).sin()
                    + 0.2 * (TAU * 3_117.0 * index as f64 / 24_000.0).cos()
                    + 0.1 * (TAU * 6_821.0 * index as f64 / 24_000.0).sin()) as f32
            })
            .collect()
    }

    #[test]
    fn mulaw_matches_reference_vectors_and_all_i16_codewords() {
        // Oracle: WebRTC's ITU-reference-exact public-domain G.711 mapping,
        // commit dccd94bfcccfc8ece3e1d62cf4d195835b79e4a5, g711.h:
        // https://chromium.googlesource.com/external/webrtc/stable/webrtc/+/dccd94bfcccfc8ece3e1d62cf4d195835b79e4a5/modules/audio_coding/codecs/g711/g711.h
        // FNV-1a of its bytes for ascending signed input -32768..=32767.
        // The fixed digest covers every quantization boundary, particularly
        // the negative -1 adjustment that many nominal G.711 encoders miss.
        let vectors = [
            (-32768, 0x00),
            (-32636, 0x00),
            (-32125, 0x00),
            (-16385, 0x0f),
            (-8193, 0x1f),
            (-4097, 0x2f),
            (-2049, 0x3e),
            (-1025, 0x4d),
            (-513, 0x5b),
            (-257, 0x67),
            (-129, 0x6f),
            (-125, 0x6f),
            (-124, 0x70),
            (-13, 0x7d),
            (-12, 0x7e),
            (-5, 0x7e),
            (-4, 0x7f),
            (-1, 0x7f),
            (0, 0xff),
            (1, 0xff),
            (3, 0xff),
            (4, 0xfe),
            (11, 0xfe),
            (12, 0xfd),
            (123, 0xf0),
            (124, 0xef),
            (128, 0xef),
            (256, 0xe7),
            (512, 0xdb),
            (1024, 0xcd),
            (2048, 0xbe),
            (4096, 0xaf),
            (8192, 0x9f),
            (16384, 0x8f),
            (32124, 0x80),
            (32635, 0x80),
            (32767, 0x80),
        ];
        for (linear, expected) in vectors {
            assert_eq!(linear_to_mulaw(linear), expected, "linear sample {linear}");
        }
        let mut fingerprint = 0xcbf2_9ce4_8422_2325_u64;
        for linear in i16::MIN..=i16::MAX {
            fingerprint ^= u64::from(linear_to_mulaw(linear));
            fingerprint = fingerprint.wrapping_mul(0x100_0000_01b3);
        }
        assert_eq!(fingerprint, 0x04ec_1f08_3fd7_8c2d, "G.711 oracle digest");
    }

    #[test]
    fn mulaw_decode_matches_pinned_reference_for_all_256_codewords() {
        // All outputs of ulaw_to_linear(uint8_t), ascending codeword 0..=255,
        // from the same pinned WebRTC/SpanDSP oracle as the encoder above:
        // https://chromium.googlesource.com/external/webrtc/stable/webrtc/+/dccd94bfcccfc8ece3e1d62cf4d195835b79e4a5/modules/audio_coding/codecs/g711/g711.h
        // Store reference outputs rather than duplicating the decoder formula.
        const EXPECTED: [i16; 256] = [
            -32124, -31100, -30076, -29052, -28028, -27004, -25980, -24956, -23932, -22908, -21884,
            -20860, -19836, -18812, -17788, -16764, -15996, -15484, -14972, -14460, -13948, -13436,
            -12924, -12412, -11900, -11388, -10876, -10364, -9852, -9340, -8828, -8316, -7932,
            -7676, -7420, -7164, -6908, -6652, -6396, -6140, -5884, -5628, -5372, -5116, -4860,
            -4604, -4348, -4092, -3900, -3772, -3644, -3516, -3388, -3260, -3132, -3004, -2876,
            -2748, -2620, -2492, -2364, -2236, -2108, -1980, -1884, -1820, -1756, -1692, -1628,
            -1564, -1500, -1436, -1372, -1308, -1244, -1180, -1116, -1052, -988, -924, -876, -844,
            -812, -780, -748, -716, -684, -652, -620, -588, -556, -524, -492, -460, -428, -396,
            -372, -356, -340, -324, -308, -292, -276, -260, -244, -228, -212, -196, -180, -164,
            -148, -132, -120, -112, -104, -96, -88, -80, -72, -64, -56, -48, -40, -32, -24, -16,
            -8, 0, 32124, 31100, 30076, 29052, 28028, 27004, 25980, 24956, 23932, 22908, 21884,
            20860, 19836, 18812, 17788, 16764, 15996, 15484, 14972, 14460, 13948, 13436, 12924,
            12412, 11900, 11388, 10876, 10364, 9852, 9340, 8828, 8316, 7932, 7676, 7420, 7164,
            6908, 6652, 6396, 6140, 5884, 5628, 5372, 5116, 4860, 4604, 4348, 4092, 3900, 3772,
            3644, 3516, 3388, 3260, 3132, 3004, 2876, 2748, 2620, 2492, 2364, 2236, 2108, 1980,
            1884, 1820, 1756, 1692, 1628, 1564, 1500, 1436, 1372, 1308, 1244, 1180, 1116, 1052,
            988, 924, 876, 844, 812, 780, 748, 716, 684, 652, 620, 588, 556, 524, 492, 460, 428,
            396, 372, 356, 340, 324, 308, 292, 276, 260, 244, 228, 212, 196, 180, 164, 148, 132,
            120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16, 8, 0,
        ];
        for (codeword, expected) in (u8::MIN..=u8::MAX).zip(EXPECTED) {
            let decoded = mulaw_to_linear(codeword);
            assert_eq!(decoded, expected, "μ-law codeword {codeword:#04x}");
            assert_eq!(
                linear_to_mulaw(decoded),
                if codeword == 0x7f { 0xff } else { codeword },
                "re-encoding reconstruction {codeword:#04x}; signed zero is canonicalized"
            );
        }
    }

    #[test]
    fn arbitrary_chunk_boundaries_and_codec_packet_sizes_are_byte_identical() {
        let pcm = signal(19_217);
        let reference = encoded(&pcm, pcm.len());
        for chunk in [1, 2, 3, 17, 97, 479, 480, 481, 1_920, 3_840, 7_680] {
            assert_eq!(encoded(&pcm, chunk), reference, "input chunk size {chunk}");
        }
    }

    #[test]
    fn polyphase_stream_matches_offline_centered_convolution_including_edges() {
        let mut pcm = signal(2_713);
        // Deliberate discontinuities at utterance and packet edges expose phase
        // shifts, missing lookahead, and truncated final speech.
        for index in [0, 2, 479, 480, 1_919, 1_920, 2_712] {
            pcm[index] = 0.9;
        }
        let expected: Vec<_> = (0..pcm.len().div_ceil(DECIMATION))
            .map(|output| {
                let centre = (output * DECIMATION + LOOKAHEAD) as isize;
                let sum = (0..FIR_TAPS)
                    .map(|tap| {
                        let input = centre - tap as isize;
                        if (0..pcm.len() as isize).contains(&input) {
                            f64::from(pcm[input as usize]) * coefficient(tap)
                        } else {
                            0.0
                        }
                    })
                    .sum::<f64>();
                linear_to_mulaw(sample_to_i16(sum.clamp(-1.0, 1.0) as f32))
            })
            .collect();
        let actual: Vec<_> = encoded(&pcm, 479)
            .into_iter()
            .flat_map(|(packet, valid)| packet.into_iter().take(valid))
            .collect();
        assert_eq!(actual, expected, "centred offline vs streaming G.711 bytes");
    }

    #[test]
    fn exact_duration_and_silence_padding_have_no_extra_filter_tail() {
        for input_samples in [
            0_usize, 1, 2, 3, 4, 95, 96, 97, 479, 480, 481, 1_919, 1_920, 1_921, 7_680,
        ] {
            let expected = input_samples.div_ceil(DECIMATION);
            let packets = encoded(&vec![0.0; input_samples], 17);
            assert_eq!(
                packets.len(),
                expected.div_ceil(MULAW_FRAME_SAMPLES),
                "input={input_samples}"
            );
            assert_eq!(
                packets.iter().map(|(_, valid)| valid).sum::<usize>(),
                expected,
                "input={input_samples}"
            );
            for (index, (packet, valid)) in packets.iter().enumerate() {
                assert!((1..=MULAW_FRAME_SAMPLES).contains(valid));
                if index + 1 < packets.len() {
                    assert_eq!(*valid, MULAW_FRAME_SAMPLES);
                }
                assert_eq!(*packet, [MULAW_SILENCE; MULAW_FRAME_SAMPLES]);
            }
        }
    }

    #[test]
    fn first_packet_needs_only_twenty_ms_plus_filter_lookahead() {
        let mut encoder = Mulaw8KhzEncoder::new();
        let mut calls = 0;
        let mut emit = |_: &[u8; MULAW_FRAME_SAMPLES], valid| {
            calls += 1;
            assert_eq!(valid, MULAW_FRAME_SAMPLES);
            Ok::<_, Infallible>(())
        };
        encoder.push(&[0.0; 573], &mut emit).unwrap();
        assert_eq!(encoder.packet_len, 159);
        encoder.push(&[0.0], &mut emit).unwrap();
        assert_eq!(calls, 1);
        assert!(std::mem::size_of::<Mulaw8KhzEncoder>() <= 2_048);
    }

    #[test]
    fn lowpass_preserves_voice_band_and_rejects_nyquist_and_higher() {
        let gain = |frequency: usize| {
            let (mut real, mut imaginary) = (0.0, 0.0);
            for tap in 0..FIR_TAPS {
                let phase = TAU * frequency as f64 * tap as f64 / 24_000.0;
                real += coefficient(tap) * phase.cos();
                imaginary += coefficient(tap) * phase.sin();
            }
            real.hypot(imaginary)
        };
        assert!((gain(0) - 1.0).abs() < 1e-12, "DC gain must be unity");
        for frequency in (300..=3_400).step_by(25) {
            assert!(
                (gain(frequency) - 1.0).abs() < 0.003,
                "passband at {frequency} Hz"
            );
        }
        for frequency in (4_000..=12_000).step_by(25) {
            assert!(
                gain(frequency) < 10.0_f64.powf(-54.0 / 20.0),
                "54 dB stopband at {frequency} Hz"
            );
        }
        // Also exercise the actual phase/ring implementation, not just taps.
        for (frequency, minimum, maximum) in [(1_000.0, 0.499, 0.501), (6_000.0, 0.0, 0.0001)] {
            let mut decimator = Decimator::new();
            let mut square_sum = 0.0;
            let mut count = 0;
            for index in 0..24_000 {
                let sample = (0.5 * (TAU * frequency * index as f64 / 24_000.0).sin()) as f32;
                if let Some(output) = decimator.feed(sample)
                    && index >= 480
                {
                    square_sum += f64::from(output).powi(2);
                    count += 1;
                }
            }
            let amplitude = (2.0 * square_sum / f64::from(count)).sqrt();
            assert!(
                (minimum..=maximum).contains(&amplitude),
                "tone {frequency} Hz amplitude {amplitude}"
            );
        }
    }

    #[test]
    fn nonfinite_input_is_silenced_before_it_can_poison_filter_history() {
        let mut pcm = signal(1_921);
        for (index, invalid) in [
            (0, f32::NAN),
            (479, f32::INFINITY),
            (480, f32::NEG_INFINITY),
        ] {
            pcm[index] = invalid;
        }
        let clean: Vec<_> = pcm
            .iter()
            .map(|&sample| if sample.is_finite() { sample } else { 0.0 })
            .collect();
        assert_eq!(encoded(&pcm, 17), encoded(&clean, 480));
        for (sample, expected) in [(f32::MAX, 0x80), (-f32::MAX, 0x00)] {
            let packets = encoded(&[sample; 1_920], 480);
            assert!(
                packets[1].0.iter().all(|&byte| byte == expected),
                "finite overshoot must saturate"
            );
        }
    }

    #[test]
    fn sink_failure_closes_encoder_and_cannot_repeat_or_flush_packets() {
        let mut encoder = Mulaw8KhzEncoder::new();
        let mut calls = 0;
        let result = encoder.push(&signal(7_680), |_, _| {
            calls += 1;
            Err("disconnected")
        });
        assert_eq!(result, Err(MulawEncodeError::Sink("disconnected")));
        assert_eq!(calls, 1);
        assert_eq!(
            encoder.push(&[0.0; 480], |_, _| Ok::<_, &str>(())),
            Err(MulawEncodeError::Closed)
        );
        assert_eq!(
            encoder.finish(|_, _| Ok::<_, &str>(())),
            Err(MulawEncodeError::Closed)
        );
        encoder.reset();
        encoder.push(&[0.0; 3], |_, _| Ok::<_, &str>(())).unwrap();
        assert_eq!(
            encoder.finish(|_, _| Err("tail failed")),
            Err(MulawEncodeError::Sink("tail failed"))
        );
        assert_eq!(
            encoder.finish(|_, _| Ok::<_, &str>(())),
            Err(MulawEncodeError::Closed)
        );
    }

    #[test]
    fn finish_is_idempotent_and_reset_discards_pending_audio_and_history() {
        let mut encoder = Mulaw8KhzEncoder::new();
        encoder
            .push(&signal(573), |_, _| -> Result<(), Infallible> {
                panic!("no complete packet yet")
            })
            .unwrap();
        encoder.reset();
        let mut packets = Vec::new();
        let mut collect = |packet: &[u8; MULAW_FRAME_SAMPLES], valid| {
            packets.push((*packet, valid));
            Ok::<_, Infallible>(())
        };
        encoder.push(&[0.0; 480], &mut collect).unwrap();
        encoder.finish(&mut collect).unwrap();
        encoder.finish(&mut collect).unwrap();
        assert_eq!(
            encoder.push(&[], &mut collect),
            Err(MulawEncodeError::Closed)
        );
        assert_eq!(
            packets,
            vec![([MULAW_SILENCE; MULAW_FRAME_SAMPLES], MULAW_FRAME_SAMPLES)]
        );
    }
}

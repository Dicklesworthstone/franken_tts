//! Per-frame waveform visualization: a centered filled envelope ("cline")
//! of the audio window each frame covers, gradient-tinted green→cyan.

const TOP_COLOR: [f32; 3] = [0x5A as f32, 0xFF as f32, 0xC4 as f32];
const BOTTOM_COLOR: [f32; 3] = [0x49 as f32, 0xE6 as f32, 0xFF as f32];

/// Preserve absolute sample positions in both the read range and pixel interpolation.
fn positions(sample_rate: u32, fps: u32, frame: usize, width: usize) -> impl Fn(usize) -> f64 {
    let window = f64::from(sample_rate) / f64::from(fps);
    let start = frame as f64 * window;
    move |x| start + (x as f64 / width as f64) * window
}

pub(crate) fn sample_range(
    sample_count: usize,
    sample_rate: u32,
    fps: u32,
    frame: usize,
    width: usize,
) -> std::ops::Range<usize> {
    let position = positions(sample_rate, fps, frame, width);
    let first = position(0).floor() as usize;
    let last = position(width - 1).floor() as usize;
    first.min(sample_count)..last.saturating_add(2).min(sample_count)
}

/// Draw the waveform for frame `index` directly onto an RGB24 frame.
///
/// The window is the audio the frame spans (1/fps seconds). Amplitudes are
/// cube-root compressed with a 3× drive so quiet speech still registers —
/// the same shaping the launch videos used.
#[allow(clippy::too_many_arguments)]
pub fn draw(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    samples: &[f32],
    sample_rate: u32,
    fps: u32,
    frame_index: usize,
    center_y: usize,
    half_height: f64,
) {
    draw_window(
        rgb,
        width,
        height,
        samples,
        0,
        sample_rate,
        fps,
        frame_index,
        center_y,
        half_height,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_window(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    samples: &[f32],
    offset: usize,
    sample_rate: u32,
    fps: u32,
    frame_index: usize,
    center_y: usize,
    half_height: f64,
) {
    let position_at = positions(sample_rate, fps, frame_index, width);
    let opacity = 0.6f32;

    for x in 0..width {
        let position = position_at(x);
        let base = position.floor() as usize;
        let local = base - offset;
        let amplitude = if local < samples.len().saturating_sub(1) {
            let fraction = (position - base as f64) as f32;
            let sample = samples[local] * (1.0 - fraction) + samples[local + 1] * fraction;
            f64::from((sample * 3.0).abs().min(1.0)).cbrt()
        } else {
            0.0
        };
        // A hairline at zero amplitude keeps the lane alive through silence.
        let extent = (amplitude * half_height).max(1.5);
        let y_top = (center_y as f64 - extent).max(0.0) as usize;
        let y_bottom = ((center_y as f64 + extent) as usize).min(height - 1);
        for y in y_top..=y_bottom {
            let mix = ((y - y_top) as f32 / ((y_bottom - y_top).max(1)) as f32).clamp(0.0, 1.0);
            let at = (y * width + x) * 3;
            for c in 0..3 {
                let wave = TOP_COLOR[c] * (1.0 - mix) + BOTTOM_COLOR[c] * mix;
                let dst = f32::from(rgb[at + c]);
                rgb[at + c] = (dst * (1.0 - opacity) + wave * opacity)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windowed_waveforms_match_full_pcm_golden_pixels_at_fractional_frame_boundaries() {
        let pcm: Vec<f32> = (0..84).map(|i| ((i * 5 % 19) - 9) as f32 / 16.0).collect();
        // FNV-1a over RGB24 for the original full-source waveform on a grey canvas.
        let expected = [
            0xd3f3_b14d_5879_ea65_u64,
            0x02da_09f3_b53d_ed67,
            0xa98e_07fe_2abd_b8b9,
        ];
        for (frame, golden) in expected.into_iter().enumerate() {
            let range = sample_range(pcm.len(), 1001, 30, frame, 31);
            let mut full = vec![47; 31 * 29 * 3];
            let mut windowed = full.clone();
            draw(&mut full, 31, 29, &pcm, 1001, 30, frame, 14, 10.0);
            draw_window(
                &mut windowed,
                31,
                29,
                &pcm[range.clone()],
                range.start,
                1001,
                30,
                frame,
                14,
                10.0,
            );
            assert_eq!(windowed, full);
            let hash = full.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
            });
            assert_eq!(hash, golden);
        }
    }

    #[test]
    fn frame_sample_ranges_include_only_interpolation_input_and_clamp_at_eof() {
        assert_eq!(sample_range(24_000, 24_000, 30, 0, 1920), 0..801);
        assert_eq!(sample_range(24_000, 24_000, 30, 1, 1920), 800..1601);
        assert_eq!(sample_range(24_000, 24_000, 30, 29, 1920), 23_200..24_000);
        assert_eq!(sample_range(801, 24_000, 30, 1, 1920), 800..801);
        assert_eq!(sample_range(1, 1, 30, 29, 1920), 0..1);
    }
}

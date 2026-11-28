//! Opt-in signal-based selection for transcript-free enrollment.
//! Candidate coordinates refer to decoded mono 24 kHz audio, before cleanup.

use crate::{diagnostics, synth};
use ftts_artifacts::voice::ReferenceSegment;
use ftts_model_qwen::speaker::SPEAKER_SAMPLE_RATE_HZ;

const RATE: usize = SPEAKER_SAMPLE_RATE_HZ as usize;
const WINDOW: usize = 6 * RATE;
const HOP: usize = WINDOW / 2;

/// Scan overlapping six-second windows and score windows containing speech.
/// Empty means use the complete recording. Scores rank signal properties only.
pub(crate) fn ranked(pcm: &[f32]) -> Vec<ReferenceSegment> {
    if pcm.len() <= WINDOW {
        return Vec::new();
    }
    let last_start = pcm.len() - WINDOW;
    let mut candidates = Vec::new();
    for start in (0..last_start).step_by(HOP).chain([last_start]) {
        let clip = &pcm[start..start + WINDOW];
        if clip.iter().any(|sample| !sample.is_finite()) {
            continue;
        }
        let regions = diagnostics::voice_activity_regions(clip);
        let active: usize = regions.iter().map(|(begin, end)| end - begin).sum();
        if active < 2 * RATE {
            continue;
        }
        let rails = clip.iter().filter(|s| s.abs() >= 0.985).count();
        // 2% full-scale samples is a severely distorted excerpt. Even a
        // mildly clipped window should lose to otherwise equivalent clean speech.
        let rail_penalty = (rails as f64 / WINDOW as f64 / 0.02).min(1.0);
        if rail_penalty >= 1.0 {
            continue;
        }
        let coverage = (active as f64 / (4 * RATE) as f64).min(1.0);
        let (snr, floor) = diagnostics::snr_estimate_db(clip);
        // Digital pauses have zero noise power and hence no finite dB ratio.
        let clarity = snr.map_or(if floor == 0.0 { 1.0 } else { 0.0 }, |db| {
            (db / 30.0).clamp(0.0, 1.0)
        });
        let music = diagnostics::music_bed_likelihood(clip);
        let reverb = f64::from(synth::reverb_time_s(clip).unwrap_or(0.0));
        let dryness = 1.0 - (reverb - 0.3).clamp(0.0, 1.0);
        let score = coverage
            * (1.0 - rail_penalty)
            * (0.5 + 0.25 * clarity + 0.15 * (1.0 - music) + 0.10 * dryness);
        candidates.push(ReferenceSegment {
            start_sample: start as u64,
            end_sample: (start + WINDOW) as u64,
            score_bps: (score * 10_000.0).round() as u16,
        });
    }
    candidates.sort_by_key(|c| (std::cmp::Reverse(c.score_bps), c.start_sample));
    let mut distinct = Vec::new();
    for candidate in candidates {
        if distinct.iter().all(|other: &ReferenceSegment| {
            other.end_sample <= candidate.start_sample || candidate.end_sample <= other.start_sample
        }) {
            distinct.push(candidate);
            if distinct.len() == ReferenceSegment::MAX_CANDIDATES {
                break;
            }
        }
    }
    distinct
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_clean_speech_to_clipped_and_silent_windows() {
        let mut pcm = vec![0.0; WINDOW * 3];
        for i in 0..WINDOW {
            if i % RATE < RATE * 2 / 3 {
                let sample = (i as f32 * 0.04).sin();
                pcm[i] = if i % 100 < 2 {
                    sample.signum()
                } else {
                    sample * 0.3
                };
                pcm[i + WINDOW * 2] = sample * 0.3;
            }
        }
        let ranks = ranked(&pcm);
        assert_eq!(ranks[0].start_sample, (2 * WINDOW) as u64);
        assert_eq!(ranks[0].end_sample, pcm.len() as u64);
        assert!(ranks.len() >= 2);
        assert!(ranks[0].score_bps > ranks[1].score_bps);
        assert_eq!(ranks, ranked(&pcm));
    }

    #[test]
    fn short_and_silent_references_use_the_whole_recording() {
        assert!(ranked(&[0.5; 200]).is_empty());
        assert!(ranked(&vec![0.0; WINDOW + HOP + 1]).is_empty());
    }
}

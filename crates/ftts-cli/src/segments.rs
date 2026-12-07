//! Opt-in signal-based reference selection for QUICK or transcribed QUALITY enrollment.
//! Candidate coordinates refer to decoded mono 24 kHz audio, before cleanup.

use crate::{diagnostics, synth};
use ftts_artifacts::voice::ReferenceSegment;
use ftts_model_qwen::speaker::SPEAKER_SAMPLE_RATE_HZ;

const RATE: usize = SPEAKER_SAMPLE_RATE_HZ as usize;
const WINDOW: usize = 6 * RATE;
const HOP: usize = WINDOW / 2;

const SHORT_WINDOW: usize = 3 * RATE;
const MAX_RAIL_FRACTION: f64 = 0.02;

fn at_rail(sample: f32) -> bool {
    sample.abs() >= 0.985
}

/// Prefer six-second candidates or a whole clean short take. When the full
/// short take is severely clipped, try to salvage a clean three-second excerpt.
pub fn ranked(pcm: &[f32]) -> Vec<ReferenceSegment> {
    ranked_with_checkpoint(pcm, &|| Ok(())).expect("an unconditional checkpoint succeeds")
}

pub(crate) fn ranked_with_checkpoint(
    pcm: &[f32],
    checkpoint: &dyn Fn() -> Result<(), crate::FttsError>,
) -> Result<Vec<ReferenceSegment>, crate::FttsError> {
    checkpoint()?;
    if pcm.len() <= SHORT_WINDOW {
        return Ok(Vec::new());
    }
    if pcm.len() <= WINDOW {
        let rail_count = pcm.iter().filter(|s| at_rail(**s)).count();
        if (rail_count as f64) < pcm.len() as f64 * MAX_RAIL_FRACTION {
            return Ok(Vec::new());
        }
        return rank_windows(pcm, SHORT_WINDOW, short_starts(pcm), checkpoint);
    }
    let last_start = pcm.len() - WINDOW;
    let long = rank_windows(
        pcm,
        WINDOW,
        (0..last_start).step_by(HOP).chain([last_start]),
        checkpoint,
    )?;
    if !long.is_empty() {
        return Ok(long);
    }
    rank_windows(pcm, SHORT_WINDOW, short_starts(pcm), checkpoint)
}

/// Evaluate one short window per half-window of possible start positions.
/// A rolling count finds the least clipped start even between grid points,
/// e.g. when a usable three-second take is bracketed by saturated samples.
fn short_starts(pcm: &[f32]) -> impl Iterator<Item = usize> + '_ {
    let last = pcm.len() - SHORT_WINDOW;
    let hop = SHORT_WINDOW / 2;
    let mut rails = pcm[..SHORT_WINDOW].iter().filter(|s| at_rail(**s)).count();
    (0..=last).step_by(hop).map(move |first| {
        let mut best = first;
        let mut fewest = usize::MAX;
        for start in first..=(first + hop - 1).min(last) {
            if start > 0 {
                rails -= usize::from(at_rail(pcm[start - 1]));
                rails += usize::from(at_rail(pcm[start + SHORT_WINDOW - 1]));
            }
            if rails < fewest {
                best = start;
                fewest = rails;
            }
        }
        best
    })
}

/// Evaluate the same signal criteria for fixed windows and time-aligned excerpts.
pub(super) fn score_clip(clip: &[f32]) -> Option<(u16, usize)> {
    if clip.iter().any(|sample| !sample.is_finite()) {
        return None;
    }
    let rails = clip.iter().filter(|s| at_rail(**s)).count();
    // 2% full-scale samples is a severely distorted excerpt. Even a
    // mildly clipped window should lose to otherwise equivalent clean speech.
    let rail_penalty = (rails as f64 / clip.len() as f64 / MAX_RAIL_FRACTION).min(1.0);
    if rail_penalty >= 1.0 {
        return None;
    }
    let regions = diagnostics::voice_activity_regions(clip);
    let active: usize = regions.iter().map(|(begin, end)| end - begin).sum();
    if active < 2 * RATE {
        return None;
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
    Some(((score * 10_000.0).round() as u16, active))
}

fn rank_windows(
    pcm: &[f32],
    window: usize,
    starts: impl IntoIterator<Item = usize>,
    checkpoint: &dyn Fn() -> Result<(), crate::FttsError>,
) -> Result<Vec<ReferenceSegment>, crate::FttsError> {
    // Starts occur at most once per half-window bucket (the long grid also
    // includes its last endpoint). A chosen window rules out at most five
    // ranked candidates, including itself: their starts must lie strictly
    // within one window length on either side. Retaining the best 5*(k-1)+1
    // therefore preserves all k greedy picks, even for an hours-long input.
    const SHORTLIST: usize = 5 * (ReferenceSegment::MAX_CANDIDATES - 1) + 1;
    let mut candidates = Vec::with_capacity(SHORTLIST);
    for start in starts {
        checkpoint()?;
        let clip = &pcm[start..start + window];
        let Some((score_bps, _)) = score_clip(clip) else {
            continue;
        };
        let candidate = ReferenceSegment {
            start_sample: start as u64,
            end_sample: (start + window) as u64,
            score_bps,
        };
        let key = (
            std::cmp::Reverse(candidate.score_bps),
            candidate.start_sample,
        );
        let index = candidates.partition_point(|other: &ReferenceSegment| {
            (std::cmp::Reverse(other.score_bps), other.start_sample) <= key
        });
        if index < SHORTLIST {
            if candidates.len() == SHORTLIST {
                candidates.pop();
            }
            candidates.insert(index, candidate);
        }
    }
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
    checkpoint()?;
    Ok(distinct)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enrollment_interrupts_discovery_without_returning_partial_candidates() {
        let pcm = vec![0.0; 4 * WINDOW];
        let polls = std::cell::Cell::new(0);
        let result = ranked_with_checkpoint(&pcm, &|| {
            polls.set(polls.get() + 1);
            if polls.get() == 4 {
                Err(crate::FttsError::BudgetTimeout(
                    "out of enrollment time".into(),
                ))
            } else {
                Ok(())
            }
        });
        assert!(matches!(result, Err(crate::FttsError::BudgetTimeout(_))));
        assert_eq!(polls.get(), 4);
    }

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
    fn clean_three_second_take_between_clipped_regions_survives_off_grid() {
        for (seconds, start) in [(12, 3 * RATE + 2047), (6, RATE + 2047), (4, 2047)] {
            let mut pcm = vec![1.0; seconds * RATE];
            for (i, sample) in pcm[start..start + SHORT_WINDOW].iter_mut().enumerate() {
                *sample = if i % RATE < RATE * 4 / 5 {
                    (i as f32 * 0.04).sin() * 0.3
                } else {
                    0.0
                };
            }
            let selected = ranked(&pcm);
            assert_eq!(selected.len(), 1);
            assert_eq!(selected[0].start_sample, start as u64);
            assert_eq!(selected[0].end_sample, (start + SHORT_WINDOW) as u64);
            assert!(selected[0].score_bps > 0);
        }
    }

    #[test]
    fn plentiful_clean_speech_keeps_only_the_preferred_six_second_windows() {
        let pcm = (0..60 * RATE)
            .map(|i| {
                if i % RATE < RATE * 4 / 5 {
                    (i as f32 * 0.04).sin() * 0.3
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        let ranks = ranked(&pcm);
        assert_eq!(ranks.len(), ReferenceSegment::MAX_CANDIDATES);
        for (index, window) in ranks.iter().enumerate() {
            assert_eq!(window.end_sample - window.start_sample, WINDOW as u64);
            for other in &ranks[..index] {
                assert!(
                    window.end_sample <= other.start_sample
                        || other.end_sample <= window.start_sample
                );
            }
        }
    }

    #[test]
    fn short_and_silent_references_use_the_whole_recording() {
        assert!(ranked(&[0.5; 200]).is_empty());
        let clean_take: Vec<_> = (0..WINDOW)
            .map(|i| {
                if i % RATE < RATE * 4 / 5 {
                    (i as f32 * 0.04).sin() * 0.3
                } else {
                    0.0
                }
            })
            .collect();
        assert!(ranked(&clean_take).is_empty());
        assert!(ranked(&vec![1.0; WINDOW]).is_empty());
        assert!(ranked(&vec![0.0; WINDOW + HOP + 1]).is_empty());
    }
}

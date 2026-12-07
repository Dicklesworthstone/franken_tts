//! Restrict reference discovery to a named speaker's exclusive turns on the source timeline.

use std::io::Read;
use std::ops::Range;
use std::path::{Path, PathBuf};

use ftts_artifacts::voice::ReferenceSegment;
use ftts_model_qwen::speaker::SPEAKER_SAMPLE_RATE_HZ;

use crate::{FttsError, segments};

const MAX_BYTES: u64 = 2 * 1024 * 1024;
const NANOS: u64 = 1_000_000_000;

#[derive(Debug, clap::Args)]
pub(super) struct SpeakerSelection {
    /// Local single-recording RTTM speaker turns, timed against the original recording.
    /// Only speech attributed exclusively to --reference-speaker can be selected.
    #[arg(long, value_name = "FILE", requires = "reference_speaker")]
    reference_rttm: Option<PathBuf>,
    /// Exact, case-sensitive speaker ID in --reference-rttm (for example SPEAKER_01).
    #[arg(long, value_name = "ID", requires = "reference_rttm")]
    pub reference_speaker: Option<String>,
}

impl SpeakerSelection {
    pub fn ranges(
        &self,
        samples: usize,
        checkpoint: &dyn Fn() -> Result<(), FttsError>,
    ) -> Result<Option<Vec<Range<usize>>>, FttsError> {
        let (Some(path), Some(speaker)) = (&self.reference_rttm, &self.reference_speaker) else {
            return Ok(None);
        };
        read_ranges(path, speaker, samples, checkpoint).map(Some)
    }
}

pub(super) fn read_ranges(
    path: &Path,
    speaker: &str,
    samples: usize,
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
) -> Result<Vec<Range<usize>>, FttsError> {
    checkpoint()?;
    let io_error = |e| {
        FttsError::Input(format!(
            "cannot read reference RTTM {}: {e}",
            path.display()
        ))
    };
    let metadata = std::fs::metadata(path).map_err(io_error)?;
    if !metadata.is_file() || metadata.len() > MAX_BYTES {
        return Err(FttsError::Input(
            "reference RTTM must be a regular UTF-8 file of at most 2 MiB".into(),
        ));
    }
    let mut data = String::new();
    std::fs::File::open(path)
        .map_err(io_error)?
        .take(MAX_BYTES + 1)
        .read_to_string(&mut data)
        .map_err(io_error)?;
    if data.len() as u64 > MAX_BYTES {
        return Err(FttsError::Input("reference RTTM exceeds 2 MiB".into()));
    }
    exclusive_ranges(&data, speaker, samples, checkpoint)
}

/// Decimal seconds in RTTM can be added exactly before conversion to sample indices.
fn nanos(value: &str) -> Option<u64> {
    let (seconds, fraction) = value.split_once('.').unwrap_or((value, ""));
    if seconds.is_empty()
        || !seconds.bytes().all(|b| b.is_ascii_digit())
        || fraction.len() > 9
        || !fraction.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let fraction = if fraction.is_empty() {
        0
    } else {
        fraction.parse::<u64>().ok()? * 10_u64.pow(9 - fraction.len() as u32)
    };
    seconds
        .parse::<u64>()
        .ok()?
        .checked_mul(NANOS)?
        .checked_add(fraction)
}

fn exclusive_ranges(
    data: &str,
    speaker: &str,
    samples: usize,
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
) -> Result<Vec<Range<usize>>, FttsError> {
    let mut events = Vec::new();
    let mut recording = None;
    let mut seen = false;
    for (line_no, line) in data.trim_start_matches('\u{feff}').lines().enumerate() {
        checkpoint()?;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(";;") {
            continue;
        }
        let mut fields = line.split_ascii_whitespace();
        let kind = fields.next();
        if kind == Some("SPKR-INFO") {
            continue;
        }
        let invalid =
            |reason| FttsError::Input(format!("invalid RTTM line {}: {reason}", line_no + 1));
        let id = fields.next();
        let channel = fields.next();
        let start = fields.next().and_then(nanos);
        let duration = fields.next().and_then(nanos);
        let name = fields.nth(2).filter(|name| *name != "<NA>");
        if kind != Some("SPEAKER")
            || channel.is_none()
            || name.is_none()
            || !(1..=2).contains(&fields.count())
        {
            return Err(invalid(
                "expected a SPEAKER row with recording, channel, start, duration and speaker ID",
            ));
        }
        if recording.is_some() && id != recording {
            return Err(invalid("supply turns for one recording per file"));
        }
        recording = id;
        let (Some(start), Some(duration)) = (start, duration.filter(|d| *d > 0)) else {
            return Err(invalid(
                "expected nonnegative start and positive duration in decimal seconds",
            ));
        };
        let end = start
            .checked_add(duration)
            .ok_or_else(|| invalid("turn end overflows"))?;
        let scale = u128::from(SPEAKER_SAMPLE_RATE_HZ);
        let (start, end) = (u128::from(start) * scale, u128::from(end) * scale);
        let unit = u128::from(NANOS);
        if end > samples as u128 * unit {
            return Err(invalid("speaker turn extends beyond decoded audio"));
        }
        let target = name == Some(speaker);
        seen |= target;
        // Round inwards for the target, outwards for any interfering speaker. A sample
        // straddling an uncertain boundary can never bring foreign speech into the clip.
        let (start, end) = if target {
            (start.div_ceil(unit), end / unit)
        } else {
            (start / unit, end.div_ceil(unit))
        };
        if start < end {
            let delta = if target { (1_i32, 0_i32) } else { (0, 1) };
            events.push((start as usize, delta.0, delta.1));
            events.push((end as usize, -delta.0, -delta.1));
        }
    }
    if !seen {
        return Err(FttsError::Input(format!(
            "reference RTTM contains no turns for speaker {speaker:?}"
        )));
    }
    events.sort_unstable_by_key(|event| event.0);
    let mut exclusive = Vec::new();
    let (mut target, mut foreign, mut onset) = (0, 0, None);
    for group in events.chunk_by(|left, right| left.0 == right.0) {
        checkpoint()?;
        let at = group[0].0;
        for &(_, dt, df) in group {
            target += dt;
            foreign += df;
        }
        if target > 0 && foreign == 0 {
            onset.get_or_insert(at);
        } else if let Some(start) = onset.take() {
            exclusive.push(start..at);
        }
    }
    Ok(exclusive)
}

pub(super) fn ranked(
    pcm: &[f32],
    ranges: &[Range<usize>],
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
) -> Result<Vec<ReferenceSegment>, FttsError> {
    let mut best: Vec<ReferenceSegment> = Vec::new();
    let rate = SPEAKER_SAMPLE_RATE_HZ as usize;
    for range in ranges {
        checkpoint()?;
        let clip = &pcm[range.clone()];
        if clip.len() < 3 * rate {
            continue;
        }
        let mut candidates = segments::ranked_with_checkpoint(clip, checkpoint)?;
        // For a clean short take the regular selector represents "use all" with an
        // empty list. Here "all" means just the exclusive turn, never the whole file.
        if candidates.is_empty()
            && clip.len() <= 6 * rate
            && let Some((score_bps, _)) = segments::score_clip(clip)
        {
            candidates.push(ReferenceSegment {
                start_sample: 0,
                end_sample: clip.len() as u64,
                score_bps,
            });
        }
        for mut candidate in candidates {
            candidate.start_sample += range.start as u64;
            candidate.end_sample += range.start as u64;
            best.push(candidate);
        }
        best.sort_unstable_by_key(|c| (std::cmp::Reverse(c.score_bps), c.start_sample));
        best.truncate(ReferenceSegment::MAX_CANDIDATES);
    }
    checkpoint()?;
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_union_excludes_overlaps_on_every_channel_and_unlabelled_audio() {
        let data = concat!(
            ";; intentionally unsorted\n",
            "SPEAKER take 1 5 4 <NA> <NA> Ada <NA> <NA>\n",
            "SPEAKER take 2 3.000001 1.000001 <NA> <NA> Ben <NA> <NA>\n",
            "SPEAKER take 1 1.000001 5 <NA> <NA> Ada <NA> <NA>\n",
            "SPEAKER take 1 9 1 <NA> <NA> Ada <NA> <NA>\n",
            "SPEAKER take 1 11 1 <NA> <NA> Ada <NA> <NA>\n",
        );
        assert_eq!(
            exclusive_ranges(data, "Ada", 12 * 24_000, &|| Ok(())).unwrap(),
            [24_001..72_000, 96_001..240_000, 264_000..288_000],
        );
        assert!(exclusive_ranges(data, "ada", 12 * 24_000, &|| Ok(())).is_err());
        for bad in [
            "SPEAKER other 1 0 1 <NA> <NA> Ada <NA> <NA>",
            "SPEAKER take 1 11 1.1 <NA> <NA> Ada <NA> <NA>",
            "SPEAKER take 1 nan 1 <NA> <NA> Ada <NA> <NA>",
            "SPEAKER take 1 0 0 <NA> <NA> Ada <NA> <NA>",
            "SPEAKER take 1 0 1 <NA> <NA> <NA> <NA> <NA>",
            "SPEAKER take 1 0 1",
        ] {
            assert!(
                exclusive_ranges(&format!("{data}{bad}"), "Ada", 12 * 24_000, &|| Ok(())).is_err(),
                "{bad}"
            );
        }
        assert!(matches!(
            exclusive_ranges(data, "Ada", 12 * 24_000, &|| Err(FttsError::BudgetTimeout(
                "expired".into()
            ))),
            Err(FttsError::BudgetTimeout(_))
        ));
    }
}

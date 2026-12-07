//! Select complete subtitle passages on the decoded reference audio's original timeline.

use crate::{FttsError, segments};
use ftts_artifacts::voice::ReferenceSegment;
use ftts_core::transcript::{MAX_TRANSCRIPT_BYTES, assess_transcript};
use ftts_model_qwen::speaker::SPEAKER_SAMPLE_RATE_HZ;
use std::io::Read;
use std::path::Path;

const RATE: usize = SPEAKER_SAMPLE_RATE_HZ as usize;
const MAX_SRT_BYTES: u64 = 2 * 1024 * 1024;

pub(super) struct Excerpt {
    pub segment: ReferenceSegment,
    pub transcript: String,
}

#[derive(Debug)]
struct Cue {
    start: usize,
    end: usize,
    text: String,
    overlaps_another_cue: bool,
}

fn timestamp_samples(value: &str) -> Option<usize> {
    let digits = |s: &str, width| {
        (s.len() == width && s.bytes().all(|b| b.is_ascii_digit()))
            .then(|| s.parse::<u64>().ok())
            .flatten()
    };
    let (h, rest) = value.split_once(':')?;
    let (m, rest) = rest.split_once(':')?;
    let (s, ms) = rest.split_once(',')?;
    let (h, m, s, ms) = (digits(h, 2)?, digits(m, 2)?, digits(s, 2)?, digits(ms, 3)?);
    if m >= 60 || s >= 60 {
        return None;
    }
    let millis = (h * 3600 + m * 60 + s) * 1000 + ms;
    usize::try_from(millis * RATE as u64 / 1000).ok()
}

/// Decode character references once, after stripping supported formatting.
/// This keeps an escaped literal "<i>" in the transcript as spoken text.
fn caption_entity(entity: &str) -> Option<char> {
    match entity {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        "nbsp" => Some('\u{a0}'),
        _ => {
            let number = entity.strip_prefix('#')?;
            let value = if let Some(hex) = number.strip_prefix(['x', 'X']) {
                u32::from_str_radix(hex, 16).ok()?
            } else {
                number.parse::<u32>().ok()?
            };
            char::from_u32(value).filter(|ch| !ch.is_control())
        }
    }
}

fn unescape_caption(line: &str) -> String {
    let mut pieces = line.split('&');
    let mut out = String::with_capacity(line.len());
    out.push_str(pieces.next().unwrap_or_default());
    for piece in pieces {
        if let Some((name, rest)) = piece.split_once(';')
            && let Some(ch) = caption_entity(name)
        {
            out.push(ch);
            out.push_str(rest);
        } else {
            out.push('&');
            out.push_str(piece);
        }
    }
    out
}

fn parse(
    data: &str,
    samples: usize,
    allow_overlapping_cues: bool,
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
) -> Result<Vec<Cue>, FttsError> {
    let mut cues: Vec<Cue> = Vec::new();
    let mut furthest_end = 0;
    let mut lines = data.trim_start_matches('\u{feff}').lines().map(str::trim);
    while let Some(index) = lines.find(|line| !line.is_empty()) {
        checkpoint()?;
        let invalid = |reason: &str| {
            FttsError::Input(format!("invalid SRT cue {}: {reason}", cues.len() + 1))
        };
        if !index.bytes().all(|b| b.is_ascii_digit()) {
            return Err(invalid("expected a numeric cue index"));
        }
        let (start, end) = lines
            .next()
            .and_then(|line| line.split_once("-->"))
            .ok_or_else(|| invalid("expected a timestamp range"))?;
        let start =
            timestamp_samples(start.trim()).ok_or_else(|| invalid("invalid start timestamp"))?;
        let end = timestamp_samples(end.trim()).ok_or_else(|| invalid("invalid end timestamp"))?;
        let overlaps_another_cue = start < furthest_end;
        if start >= end
            || end > samples
            || cues.last().is_some_and(|prev| start < prev.start)
            || (overlaps_another_cue && !allow_overlapping_cues)
        {
            return Err(invalid(
                "range overlaps, is out of order, or falls outside the recording",
            ));
        }
        let mut text = String::new();
        for line in lines.by_ref().take_while(|line| !line.is_empty()) {
            let mut plain = line.to_owned();
            for tag in ["<i>", "</i>", "<b>", "</b>", "<u>", "</u>"] {
                plain = plain.replace(tag, "");
            }
            if plain.contains(['<', '>']) {
                return Err(invalid("use plain spoken text or basic i/b/u formatting"));
            }
            if plain.contains('&') {
                plain = unescape_caption(&plain);
            }
            let plain = plain.trim();
            if plain.is_empty() {
                continue;
            }
            if text.len() + plain.len() + 1 > MAX_TRANSCRIPT_BYTES {
                return Err(invalid("caption text exceeds the transcript limit"));
            }
            if !text.is_empty() {
                text.push(' ');
            }
            text.push_str(plain);
        }
        if text.is_empty() {
            return Err(invalid("missing spoken text"));
        }
        if let Some(previous) = cues.last_mut()
            && start < previous.end
        {
            previous.overlaps_another_cue = true;
        }
        furthest_end = furthest_end.max(end);
        cues.push(Cue {
            start,
            end,
            text,
            overlaps_another_cue,
        });
    }
    if cues.is_empty() {
        return Err(FttsError::Input(
            "reference SRT contains no caption cues".into(),
        ));
    }
    Ok(cues)
}

fn consider(cues: &[Cue], pcm: &[f32], best: &mut Vec<Excerpt>) -> bool {
    let start = cues[0].start;
    let end = cues[cues.len() - 1].end;
    if !(3 * RATE..=12 * RATE).contains(&(end - start)) {
        return false;
    }
    let Some((score_bps, active)) = segments::score_clip(&pcm[start..end]) else {
        return false;
    };
    let mut transcript = String::new();
    for cue in cues {
        if transcript.len() + cue.text.len() + usize::from(!transcript.is_empty())
            > MAX_TRANSCRIPT_BYTES
        {
            return false;
        }
        if !transcript.is_empty() {
            transcript.push(' ');
        }
        transcript.push_str(&cue.text);
    }
    if !assess_transcript(&transcript, active as f64 / RATE as f64, None).accepted {
        return false;
    }
    let segment = ReferenceSegment {
        start_sample: start as u64,
        end_sample: end as u64,
        score_bps,
    };
    let index = best.partition_point(|other| other.segment.score_bps >= score_bps);
    if index < ReferenceSegment::MAX_CANDIDATES {
        best.insert(
            index,
            Excerpt {
                segment,
                transcript,
            },
        );
        best.truncate(ReferenceSegment::MAX_CANDIDATES);
    }
    true
}

fn rank(
    cues: &[Cue],
    pcm: &[f32],
    best: &mut Vec<Excerpt>,
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
) -> Result<(), FttsError> {
    let mut first = 0;
    while first < cues.len() {
        checkpoint()?;
        let mut last = first;
        while last + 1 < cues.len()
            && cues[last].end - cues[first].start < 6 * RATE
            && cues[last + 1].start - cues[last].end <= RATE
            && cues[last + 1].end - cues[first].start <= 12 * RATE
        {
            last += 1;
        }
        if !consider(&cues[first..=last], pcm, best) && first != last {
            // A clipped or mistranscribed neighbor must not rule out a useful
            // complete caption. These subranges remain disjoint.
            for cue in &cues[first..=last] {
                checkpoint()?;
                consider(std::slice::from_ref(cue), pcm, best);
            }
        }
        first = last + 1;
    }
    checkpoint()
}

pub(super) fn ranked(
    path: &Path,
    pcm: &[f32],
    speaker_ranges: Option<&[std::ops::Range<usize>]>,
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
) -> Result<Vec<Excerpt>, FttsError> {
    checkpoint()?;
    let io_error = |err| {
        FttsError::Input(format!(
            "cannot read reference SRT {}: {err}",
            path.display()
        ))
    };
    let meta = std::fs::metadata(path).map_err(io_error)?;
    if !meta.is_file() || meta.len() > MAX_SRT_BYTES {
        return Err(FttsError::Input(
            "reference SRT must be a regular UTF-8 file of at most 2 MiB".into(),
        ));
    }
    let mut data = String::new();
    std::fs::File::open(path)
        .map_err(io_error)?
        .take(MAX_SRT_BYTES + 1)
        .read_to_string(&mut data)
        .map_err(io_error)?;
    if data.len() as u64 > MAX_SRT_BYTES {
        return Err(FttsError::Input("reference SRT exceeds 2 MiB".into()));
    }
    let cues = parse(&data, pcm.len(), speaker_ranges.is_some(), checkpoint)?;
    let mut best = Vec::new();
    if let Some(ranges) = speaker_ranges {
        for range in ranges {
            // Both timelines are ordered. Keep complete cues inside this one exclusive
            // turn; a caption crossing an overlap cannot supply words for a shorter clip.
            let first = cues.partition_point(|cue| cue.start < range.start);
            let count = cues[first..].partition_point(|cue| cue.start < range.end);
            // Cross-talk is common in conversation captions. Treat ambiguous cues as
            // boundaries even when a diarizer attributed the time to just one person.
            for passage in cues[first..first + count]
                .split(|cue| cue.overlaps_another_cue || cue.end > range.end)
            {
                rank(passage, pcm, &mut best, checkpoint)?;
            }
        }
    } else {
        rank(&cues, pcm, &mut best, checkpoint)?;
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subrip_timestamps_match_resampled_coordinates_and_preserve_words() {
        let data = "\u{feff}1\r\n00:00:00,125 --> 00:00:02,750\r\n<i>Bonjour,</i>\r\nmon ami!\r\n\r\n2\r\n00:00:02,750 --> 00:00:04,001\r\nNous parlons.\r\n";
        let cues = parse(data, 5 * RATE, false, &|| Ok(())).unwrap();
        assert_eq!((cues[0].start, cues[0].end), (3_000, 66_000));
        assert_eq!(cues[0].text, "Bonjour, mon ami!");
        assert_eq!(cues[1].end, 96_024);
        for stamp in ["00:60:00,000", "00:00:60,000", "00:00:02.001", "00:00:2,01"] {
            assert_eq!(timestamp_samples(stamp), None);
        }
    }

    #[test]
    fn caption_entities_decode_once_and_keep_escaped_markup_literal() {
        let input = "1\n00:00:00,000 --> 00:00:04,000\n<i>R&amp;D</i> &lt;i&gt; &amp;lt; &#233; &#x1F642; &#39; &unknown;\n";
        let cues = parse(input, 4 * RATE, false, &|| Ok(())).unwrap();
        assert_eq!(cues[0].text, "R&D <i> &lt; é 🙂 ' &unknown;");
    }

    #[test]
    fn rejects_misaligned_timelines_and_unspoken_markup() {
        let base = "1\n00:00:00,000 --> 00:00:02,500\nA valid first cue.\n\n";
        for second in [
            "2\n00:00:02,000 --> 00:00:04,000\nOverlaps.\n",
            "2\n00:00:04,000 --> 00:00:03,000\nReversed.\n",
            "2\n00:00:04,000 --> 00:00:06,000\nOutside audio.\n",
            "2\n00:00:03,000 --> 00:00:04,000\n<span>Unsupported</span>\n",
            "2\n00:00:03,000 --> 00:00:04,000\n",
        ] {
            assert!(parse(&format!("{base}{second}"), 5 * RATE, false, &|| Ok(())).is_err());
        }
    }

    #[test]
    fn scoped_subtitles_keep_clean_passages_on_either_side_of_overlapping_dialogue() {
        let subtitles = concat!(
            "1\n00:00:00,000 --> 00:00:03,000\nThe first guest speaks clearly.\n\n",
            "2\n00:00:03,000 --> 00:00:03,600\nAn overlapping voice.\n\n",
            "3\n00:00:03,100 --> 00:00:03,200\nYes.\n\n",
            "4\n00:00:03,300 --> 00:00:03,400\nAgain.\n\n",
            "5\n00:00:03,600 --> 00:00:06,600\nThe guest finishes the sentence.\n",
        );
        let path = std::env::temp_dir().join(format!("ftts-cross-talk-{}.srt", std::process::id()));
        std::fs::write(&path, subtitles).unwrap();
        let pcm = (0..7 * RATE)
            .map(|i| {
                if i % RATE < RATE * 4 / 5 {
                    (i as f32 * 0.04).sin() * 0.3
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        let range = 0..pcm.len();
        let excerpts = ranked(&path, &pcm, Some(std::slice::from_ref(&range)), &|| Ok(())).unwrap();
        let mut intervals: Vec<_> = excerpts
            .iter()
            .map(|e| {
                (
                    e.segment.start_sample,
                    e.segment.end_sample,
                    e.transcript.as_str(),
                )
            })
            .collect();
        intervals.sort_unstable();
        assert_eq!(
            intervals,
            [
                (0, 72_000, "The first guest speaks clearly."),
                (86_400, 158_400, "The guest finishes the sentence."),
            ]
        );
        assert!(ranked(&path, &pcm, None, &|| Ok(())).is_err());
    }

    #[test]
    fn a_bad_neighbor_does_not_hide_a_clean_complete_cue() {
        let pcm = (0..6 * RATE)
            .map(|i| {
                if i < 2 * RATE {
                    1.0
                } else if i % RATE < RATE * 4 / 5 {
                    (i as f32 * 0.04).sin() * 0.3
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        let data = "1\n00:00:00,000 --> 00:00:02,000\nThese clipped words must stay behind.\n\n2\n00:00:02,000 --> 00:00:06,000\nKeep only the clear complete passage.\n";
        let cues = parse(data, pcm.len(), false, &|| Ok(())).unwrap();
        let mut selected = Vec::new();
        rank(&cues, &pcm, &mut selected, &|| Ok(())).unwrap();
        assert_eq!(selected.len(), 1);
        assert_eq!(
            selected[0].transcript,
            "Keep only the clear complete passage."
        );
        assert_eq!(
            (
                selected[0].segment.start_sample,
                selected[0].segment.end_sample
            ),
            (48_000, 144_000)
        );
        let silent = vec![0.0; pcm.len()];
        let mut selected = Vec::new();
        rank(&cues, &silent, &mut selected, &|| Ok(())).unwrap();
        assert!(selected.is_empty());
        assert!(
            rank(&cues, &pcm, &mut selected, &|| Err(
                FttsError::BudgetTimeout("expired".into())
            ))
            .is_err()
        );
    }
}

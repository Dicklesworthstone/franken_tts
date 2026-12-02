//! Bounded, lossless text partitioning for independently synthesized document chunks.
//!
//! This is a deterministic boundary heuristic, not a linguistic sentence tokenizer.
//! Paragraphs, sentence punctuation and whitespace are preferred to cutting a long
//! word. Returned ranges borrow the original text: no byte is rewritten, trimmed,
//! duplicated or discarded. Callers may skip whitespace-only chunks when speaking.

use std::{fmt, ops::Range};

/// Default upper bound on Unicode scalar values in one document chunk.
pub const DEFAULT_CHUNK_CHARACTERS: usize = 500;

/// Largest accepted per-chunk character limit.
pub const MAX_CHUNK_CHARACTERS: usize = 4_000;

/// The requested document chunk size is outside the supported bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DocumentChunkError {
    /// Rejected number of Unicode scalar values per chunk.
    pub requested: usize,
}

impl fmt::Display for DocumentChunkError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "document chunk size must be between 1 and {MAX_CHUNK_CHARACTERS} Unicode characters (got {})",
            self.requested
        )
    }
}

impl std::error::Error for DocumentChunkError {}

/// Partition every byte of `text` into consecutive, nonempty UTF-8 ranges.
///
/// Each chunk contains at most `max_characters` Unicode scalar values, as counted
/// by [`str::chars`]. Empty text returns no ranges. The final chunk is kept whole
/// when it fits; earlier chunks prefer the latest paragraph, sentence or whitespace
/// boundary, in that order. A boundary in the latter half of the window takes
/// precedence over an earlier one, avoiding unnecessarily short chunks.
///
/// Sentence punctuation keeps immediately following closing quotes and brackets
/// when they fit. Periods inside decimals or dotted words do not form sentence
/// boundaries. Long text with no suitable boundary is cut at a character boundary;
/// the hard size limit always takes precedence over punctuation attachment.
///
/// The working character window is bounded by `max_characters + 1`; the returned
/// range vector grows with the number of chunks. Text is never copied.
///
/// # Errors
///
/// Returns [`DocumentChunkError`] for a zero limit or one exceeding
/// [`MAX_CHUNK_CHARACTERS`], including when `text` is empty.
pub fn chunk_ranges(
    text: &str,
    max_characters: usize,
) -> Result<Vec<Range<usize>>, DocumentChunkError> {
    if !(1..=MAX_CHUNK_CHARACTERS).contains(&max_characters) {
        return Err(DocumentChunkError {
            requested: max_characters,
        });
    }

    let mut ranges = Vec::new();
    let mut window = Vec::with_capacity(max_characters + 1);
    let mut start = 0;
    while start < text.len() {
        window.clear();
        window.extend(text[start..].char_indices().take(max_characters + 1));
        if window.len() <= max_characters {
            ranges.push(start..text.len());
            break;
        }
        let characters = preferred_boundary(&window, max_characters);
        let end = start + window[characters].0;
        ranges.push(start..end);
        start = end;
    }
    Ok(ranges)
}

/// `window` includes one lookahead character beyond the maximum chunk length.
fn preferred_boundary(window: &[(usize, char)], maximum: usize) -> usize {
    // Ordering is: latter-half preference, paragraph/sentence/space, latest end.
    let mut best: Option<(bool, u8, usize)> = None;
    let latter_half = maximum.div_ceil(2);
    let mut line_breaks = 0;
    let mut paragraph = false;
    let mut punctuation_run: Option<bool> = None;
    let mut after_sentence = false;

    for index in 0..maximum {
        let character = window[index].1;
        let next = window[index + 1].1;
        let priority = if character.is_whitespace() {
            // Quotes after whitespace may open the NEXT sentence. Only an
            // immediately adjacent closer can extend the punctuation run.
            punctuation_run = None;
            if matches!(character, '\n' | '\u{2028}') || (character == '\r' && next != '\n') {
                line_breaks += 1;
            }
            paragraph |= line_breaks >= 2 || character == '\u{2029}';
            if character == '\r' && next == '\n' {
                // Keep CRLF together when another boundary is available.
                None
            } else {
                Some(if paragraph {
                    2
                } else if after_sentence {
                    1
                } else {
                    0
                })
            }
        } else {
            line_breaks = 0;
            paragraph = false;
            if is_sentence_mark(character) {
                // An ASCII period requires a separator after the complete
                // punctuation/quote run. Thus 3.14 and example.com stay intact.
                punctuation_run = Some(punctuation_run.unwrap_or(false) || character != '.');
            } else if !is_closer(character) {
                punctuation_run = None;
            }
            after_sentence = punctuation_run.is_some_and(|allow_unspaced| {
                !is_sentence_mark(next)
                    && !is_closer(next)
                    && (allow_unspaced || next.is_whitespace())
            });
            after_sentence.then_some(1)
        };
        if let Some(priority) = priority {
            let end = index + 1;
            let candidate = (end >= latter_half, priority, end);
            if best.is_none_or(|current| candidate > current) {
                best = Some(candidate);
            }
        }
    }
    best.map_or(maximum, |(_, _, end)| end)
}

fn is_sentence_mark(character: char) -> bool {
    matches!(
        character,
        '.' | '!' | '?' | '。' | '！' | '？' | '…' | '؟' | '।' | '॥'
    )
}

fn is_closer(character: char) -> bool {
    matches!(
        character,
        '"' | '\''
            | '’'
            | '”'
            | '»'
            | '›'
            | ')'
            | ']'
            | '}'
            | '）'
            | '］'
            | '｝'
            | '」'
            | '』'
            | '】'
            | '〉'
            | '》'
            | '〕'
            | '〗'
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunks(text: &str, limit: usize) -> Vec<&str> {
        chunk_ranges(text, limit)
            .unwrap()
            .into_iter()
            .map(|range| &text[range])
            .collect()
    }

    fn assert_partition(text: &str, limit: usize) {
        let ranges = chunk_ranges(text, limit).unwrap();
        assert_eq!(ranges, chunk_ranges(text, limit).unwrap());
        let mut expected_start = 0;
        for range in &ranges {
            assert_eq!(range.start, expected_start, "{text:?}, limit {limit}");
            assert!(range.start < range.end);
            assert!(text.is_char_boundary(range.start));
            assert!(text.is_char_boundary(range.end));
            assert!(text[range.clone()].chars().count() <= limit);
            expected_start = range.end;
        }
        assert_eq!(expected_start, text.len());
        let reconstructed: String = ranges.into_iter().map(|range| &text[range]).collect();
        assert_eq!(reconstructed, text);
    }

    #[test]
    fn limits_are_checked_even_for_empty_documents() {
        for requested in [0, MAX_CHUNK_CHARACTERS + 1, usize::MAX] {
            assert_eq!(
                chunk_ranges("", requested),
                Err(DocumentChunkError { requested })
            );
        }
        assert!(
            chunk_ranges("", DEFAULT_CHUNK_CHARACTERS)
                .unwrap()
                .is_empty()
        );
        assert!(
            DocumentChunkError { requested: 0 }
                .to_string()
                .contains("4000")
        );
        assert_eq!(chunks("hello", MAX_CHUNK_CHARACTERS), ["hello"]);
    }

    #[test]
    fn unicode_text_is_partitioned_losslessly_at_every_small_bound() {
        let fixtures = [
            "",
            "One sentence. Another one! Last?",
            "Cafe\u{301} — café; 👩🏽‍💻 says: 你好世界。続きます！",
            " \t\r\n\r\n  \u{2028}\u{2029}\n\n",
            "He said, \"Really?!\" Then she answered: ‘Indeed.’",
            "Values 3.14159 and 2.71828 at example.com are unchanged.",
            "بداية النص؟ نهاية النص।",
        ];
        for text in fixtures {
            for limit in 1..=32 {
                assert_partition(text, limit);
            }
        }
    }

    #[test]
    fn fitting_documents_stay_whole_including_their_whitespace() {
        let text = "One.\n\nTwo. \t";
        assert_eq!(chunks(text, text.chars().count()), [text]);
        assert_eq!(chunks(text, text.chars().count() + 1), [text]);
        assert_eq!(chunks("\n\t  ", 4), ["\n\t  "]);
    }

    #[test]
    fn paragraph_boundary_outranks_a_later_sentence_in_the_same_half() {
        let text = "Alpha beta.\n\nGamma delta. Tail end.";
        assert_eq!(chunks(text, 26)[0], "Alpha beta.\n\n");
        let text = "Alpha beta.\r\n\r\nGamma delta. Tail end.";
        assert_eq!(chunks(text, 28)[0], "Alpha beta.\r\n\r\n");
        let text = "Alpha beta.\n \t\nGamma delta. Tail end.";
        assert_eq!(chunks(text, 28)[0], "Alpha beta.\n \t\n");
    }

    #[test]
    fn latter_half_boundaries_avoid_a_tiny_leading_paragraph() {
        let text = "A\n\nThis sentence ends well. More words after.";
        assert_eq!(chunks(text, 30)[0], "A\n\nThis sentence ends well. ");
        assert_eq!(
            chunks("A\n\nseveral words without punctuation here", 25)[0],
            "A\n\nseveral words without "
        );
    }

    #[test]
    fn unspaced_cjk_and_emphatic_punctuation_end_chunks() {
        assert_eq!(
            chunks("你好世界。明天很好！继续学习？结束。", 7)[0],
            "你好世界。"
        );
        assert_eq!(
            chunks("Hello!World?More.", 8),
            ["Hello!", "World?", "More."]
        );
    }

    #[test]
    fn closing_quotes_stay_with_the_sentence_but_opening_quotes_do_not() {
        assert_eq!(
            chunks("One long thought.” More follows.", 23)[0],
            "One long thought.” "
        );
        assert_eq!(
            chunks("First sentence. \"Second starts here.\"", 24)[0],
            "First sentence. "
        );
        assert_eq!(
            chunks("A full thought.\") Next words follow.", 23)[0],
            "A full thought.\") "
        );
        assert_eq!(chunks("word word.】 next words keep going", 10)[0], "word ");
    }

    #[test]
    fn decimal_and_dotted_word_periods_are_not_sentence_boundaries() {
        assert_eq!(
            chunks("Value 3.141592653589793 repeats in prose.", 12)[0],
            "Value "
        );
        assert_eq!(
            chunks("Read example.com quickly then continue.", 18)[0],
            "Read example.com "
        );
        assert_eq!(
            chunks("Wait... Then continue the story.", 12)[0],
            "Wait... "
        );
    }

    #[test]
    fn whitespace_and_character_fallbacks_respect_the_exact_bound() {
        assert_eq!(chunks("alpha beta gamma delta", 12)[0], "alpha beta ");
        assert_eq!(chunks("𝄞𝄞𝄞𝄞𝄞𝄞𝄞𝄞𝄞𝄞𝄞", 4), ["𝄞𝄞𝄞𝄞", "𝄞𝄞𝄞𝄞", "𝄞𝄞𝄞"]);
        assert_eq!(chunks("abc", 1), ["a", "b", "c"]);
        let text = "界".repeat(MAX_CHUNK_CHARACTERS * 3 + 7);
        assert_partition(&text, MAX_CHUNK_CHARACTERS);
        assert_eq!(chunks(&text, MAX_CHUNK_CHARACTERS).len(), 4);
    }
}

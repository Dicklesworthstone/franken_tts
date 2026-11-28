//! Literal pronunciation substitutions over the original input.
//!
//! At each UTF-8 boundary the longest matching surface wins. Equal-length ties
//! use declaration order. Inserted speech is never scanned for more matches.
//! Matching is case-sensitive and has no implicit word-boundary or locale rules;
//! the tokenizer selects the applicable language entries before calling this module.

/// A malformed rule or a result that cannot fit the caller's byte budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReplacementError {
    EmptySurface,
    OutputTooLarge { limit_bytes: usize },
}

/// The final text and whether any rule matched, including an identity replacement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Replacement {
    pub text: String,
    pub matched: bool,
}

/// Rewrites original text with leftmost-longest, non-cascading literal matches.
///
/// The same scanner first counts the exact result and then writes it. No result
/// allocation occurs until every replacement AND unchanged byte fits the budget.
/// This permits a shrinking replacement to fit a smaller remaining span budget.
pub(crate) fn replace_literals(
    text: &str,
    rules: &[(&str, &str)],
    max_output_bytes: usize,
) -> Result<Replacement, ReplacementError> {
    if rules.iter().any(|(surface, _)| surface.is_empty()) {
        return Err(ReplacementError::EmptySurface);
    }
    let mut output_bytes = 0;
    let matched = visit_pieces(text, rules, |piece| {
        output_bytes = checked_output_length(output_bytes, piece.len(), max_output_bytes)?;
        Ok(())
    })?;
    let mut output = String::with_capacity(output_bytes);
    visit_pieces(text, rules, |piece| {
        output.push_str(piece);
        Ok(())
    })?;
    debug_assert_eq!(output.len(), output_bytes);
    Ok(Replacement {
        text: output,
        matched,
    })
}

fn checked_output_length(
    current: usize,
    additional: usize,
    max_output_bytes: usize,
) -> Result<usize, ReplacementError> {
    current
        .checked_add(additional)
        .filter(|&length| length <= max_output_bytes)
        .ok_or(ReplacementError::OutputTooLarge {
            limit_bytes: max_output_bytes,
        })
}

/// Visits borrowed original substrings and spoken replacements in output order.
/// Both passes use this exact selection path; neither sees previously inserted text.
fn visit_pieces(
    text: &str,
    rules: &[(&str, &str)],
    mut visit: impl FnMut(&str) -> Result<(), ReplacementError>,
) -> Result<bool, ReplacementError> {
    let mut cursor = 0;
    let mut unchanged_start = 0;
    let mut matched = false;
    while cursor < text.len() {
        let remainder = &text[cursor..];
        let mut selected: Option<(&str, &str)> = None;
        for &(surface, spoken) in rules {
            if remainder.starts_with(surface)
                && selected.is_none_or(|(previous, _)| surface.len() > previous.len())
            {
                selected = Some((surface, spoken));
            }
        }
        if let Some((surface, spoken)) = selected {
            visit(&text[unchanged_start..cursor])?;
            visit(spoken)?;
            cursor += surface.len();
            unchanged_start = cursor;
            matched = true;
        } else {
            // cursor starts at a character boundary and advances only by a valid
            // matched surface or the next complete input character.
            cursor += remainder
                .chars()
                .next()
                .expect("nonempty remainder")
                .len_utf8();
        }
    }
    visit(&text[unchanged_start..])?;
    Ok(matched)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rewrite(text: &str, rules: &[(&str, &str)]) -> Replacement {
        replace_literals(text, rules, usize::MAX).expect("valid literal rules")
    }

    #[test]
    fn inserted_speech_is_never_rewritten() {
        let result = rewrite("GPU and you", &[("GPU", "gee pee you"), ("you", "U")]);
        assert_eq!(result.text, "gee pee you and U");
        assert!(result.matched);
        assert_eq!(
            rewrite("a b", &[("a", "b"), ("b", "a")]).text,
            "b a",
            "mutual references cannot cascade or loop"
        );
    }

    #[test]
    fn longest_match_wins_at_each_original_position() {
        let rules = [("G", "letter"), ("GPU", "processor"), ("GPUX", "extended")];
        assert_eq!(
            rewrite("GPUX GPU G", &rules).text,
            "extended processor letter"
        );
        assert_eq!(
            rewrite("abc", &[("bc", "tail"), ("ab", "head")]).text,
            "headc",
            "a later overlapping match cannot displace a match at an earlier position"
        );
    }

    #[test]
    fn equal_length_ties_use_the_first_declared_rule() {
        assert_eq!(
            rewrite("xx", &[("x", "first"), ("x", "second")]).text,
            "firstfirst"
        );
        assert_eq!(
            rewrite("xx", &[("x", "second"), ("x", "first")]).text,
            "secondsecond"
        );
    }

    #[test]
    fn unicode_boundaries_and_unmatched_remainder_are_preserved() {
        let result = rewrite(
            "🙂GPU café 漢字! é",
            &[("GPU", "gee"), ("café", "coffee"), ("漢字", "characters")],
        );
        assert_eq!(result.text, "🙂gee coffee characters! é");
        assert_eq!(rewrite("é🙂末尾", &[("🙂", "smile")]).text, "ésmile末尾");
    }

    #[test]
    fn matching_is_literal_case_sensitive_and_has_no_word_boundary_heuristic() {
        assert_eq!(
            rewrite("gpu GPU GpU GPUs", &[("GPU", "gee")]).text,
            "gpu gee GpU gees"
        );
        assert_eq!(rewrite("a.b a?b", &[("a.b", "dot")]).text, "dot a?b");
    }

    #[test]
    fn empty_no_match_and_identity_cases_are_explicit() {
        assert_eq!(
            replace_literals("", &[], 0).unwrap(),
            Replacement {
                text: String::new(),
                matched: false,
            }
        );
        assert_eq!(
            rewrite("unchanged", &[("absent", "spoken")]),
            Replacement {
                text: "unchanged".to_owned(),
                matched: false,
            }
        );
        let identity = rewrite("same", &[("same", "same")]);
        assert_eq!(identity.text, "same");
        assert!(identity.matched);
        assert_eq!(
            replace_literals("remove", &[("remove", "")], 0)
                .unwrap()
                .text,
            ""
        );
    }

    #[test]
    fn unchanged_prefix_and_suffix_count_toward_the_budget() {
        let rules = [("X", "long")];
        assert_eq!(replace_literals("aXz", &rules, 6).unwrap().text, "alongz");
        assert_eq!(
            replace_literals("aXz", &rules, 5),
            Err(ReplacementError::OutputTooLarge { limit_bytes: 5 })
        );
        assert_eq!(
            replace_literals("plain", &[], 4),
            Err(ReplacementError::OutputTooLarge { limit_bytes: 4 })
        );
    }

    #[test]
    fn budgets_count_utf8_bytes_and_allow_shrinking_replacements() {
        assert_eq!(
            replace_literals("x", &[("x", "é🙂")], 6).unwrap().text,
            "é🙂"
        );
        assert_eq!(
            replace_literals("x", &[("x", "é🙂")], 5),
            Err(ReplacementError::OutputTooLarge { limit_bytes: 5 })
        );
        assert_eq!(
            replace_literals("aaaa", &[("aaaa", "z")], 1).unwrap().text,
            "z"
        );
    }

    #[test]
    fn oversized_expansions_are_rejected_during_the_count_pass() {
        let input = "x".repeat(1024);
        let spoken = "word".repeat(256);
        assert_eq!(
            replace_literals(&input, &[("x", &spoken)], 4096),
            Err(ReplacementError::OutputTooLarge { limit_bytes: 4096 })
        );
        assert_eq!(
            checked_output_length(usize::MAX, 1, usize::MAX),
            Err(ReplacementError::OutputTooLarge {
                limit_bytes: usize::MAX
            })
        );
    }

    #[test]
    fn empty_surfaces_are_refused_even_for_empty_input() {
        assert_eq!(
            replace_literals("", &[("", "spoken")], 0),
            Err(ReplacementError::EmptySurface)
        );
        assert_eq!(
            replace_literals("text", &[("", "")], 100),
            Err(ReplacementError::EmptySurface)
        );
    }
}

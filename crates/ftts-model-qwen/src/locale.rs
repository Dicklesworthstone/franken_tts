//! Opt-in English readings of complete, unambiguous numeric text tokens.
//!
//! Only explicit `en-US` and `en-GB` locales select these rules. A numeric token
//! must occupy a whole whitespace-delimited input token, apart from sentence
//! punctuation and quotes. Dates, times, versions, identifiers, ranges, scientific
//! notation, leading-zero integers, and malformed grouping stay literal. Integers
//! have at most twelve digits; decimal fractions have at most twelve digits.
//! Currency symbols require a whole amount and at most two fractional digits.
//!
//! Literal pronunciation matches take precedence even inside a numeric token.
//! Everything is selected from the original input: inserted text is never scanned.
//! The same scanner counts and writes, so no result allocation precedes the exact
//! byte-budget check. Number rendering itself uses borrowed words without allocation.

use crate::pronunciation::{ReplacementError, replace_literals};

const MAX_INTEGER_DIGITS: usize = 12;
const MAX_FRACTION_DIGITS: usize = 12;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Locale {
    American,
    British,
}

impl Locale {
    fn parse(value: Option<&str>) -> Option<Self> {
        let value = value?;
        if value.eq_ignore_ascii_case("en-US") {
            Some(Self::American)
        } else if value.eq_ignore_ascii_case("en-GB") {
            Some(Self::British)
        } else {
            None
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Replacement {
    pub text: String,
    pub lexicon_matched: bool,
    pub numbers_matched: bool,
}

/// Apply literals and explicitly selected numeric rules to the original segment.
#[cfg(test)]
pub(crate) fn replace(
    text: &str,
    locale: Option<&str>,
    rules: &[(&str, &str)],
    max_output_bytes: usize,
) -> Result<Replacement, ReplacementError> {
    replace_segment(text, locale, rules, max_output_bytes, (true, true))
}

/// Language spans may cut through an original token. Such cuts are not implicit
/// word boundaries; only complete tokens inside the original text may expand.
pub(crate) fn replace_segment(
    text: &str,
    locale: Option<&str>,
    rules: &[(&str, &str)],
    max_output_bytes: usize,
    boundaries: (bool, bool),
) -> Result<Replacement, ReplacementError> {
    let Some(locale) = Locale::parse(locale) else {
        let result = replace_literals(text, rules, max_output_bytes)?;
        return Ok(Replacement {
            text: result.text,
            lexicon_matched: result.matched,
            numbers_matched: false,
        });
    };
    if rules.iter().any(|(surface, _)| surface.is_empty()) {
        return Err(ReplacementError::EmptySurface);
    }
    let mut bytes = 0_usize;
    let (lexicon_matched, numbers_matched) =
        visit_pieces(text, locale, rules, boundaries, |piece| {
            bytes = bytes
                .checked_add(piece.len())
                .filter(|&length| length <= max_output_bytes)
                .ok_or(ReplacementError::OutputTooLarge {
                    limit_bytes: max_output_bytes,
                })?;
            Ok(())
        })?;
    let mut output = String::with_capacity(bytes);
    visit_pieces(text, locale, rules, boundaries, |piece| {
        output.push_str(piece);
        Ok(())
    })?;
    debug_assert_eq!(output.len(), bytes);
    Ok(Replacement {
        text: output,
        lexicon_matched,
        numbers_matched,
    })
}

fn longest_literal<'a>(text: &str, rules: &'a [(&str, &str)]) -> Option<(&'a str, &'a str)> {
    let mut selected: Option<(&str, &str)> = None;
    for &(surface, spoken) in rules {
        if text.starts_with(surface)
            && selected.is_none_or(|(previous, _)| surface.len() > previous.len())
        {
            selected = Some((surface, spoken));
        }
    }
    selected
}

fn visit_pieces(
    text: &str,
    locale: Locale,
    rules: &[(&str, &str)],
    boundaries: (bool, bool),
    mut visit: impl FnMut(&str) -> Result<(), ReplacementError>,
) -> Result<(bool, bool), ReplacementError> {
    let mut cursor = 0;
    let mut unchanged = 0;
    let mut lexicon_matched = false;
    let mut numbers_matched = false;
    while cursor < text.len() {
        let remaining = &text[cursor..];
        if let Some((surface, spoken)) = longest_literal(remaining, rules) {
            visit(&text[unchanged..cursor])?;
            visit(spoken)?;
            cursor += surface.len();
            unchanged = cursor;
            lexicon_matched = true;
            continue;
        }
        let starts_token = (cursor == 0 && boundaries.0)
            || text[..cursor]
                .chars()
                .next_back()
                .is_some_and(char::is_whitespace);
        if starts_token {
            let length = remaining
                .find(char::is_whitespace)
                .unwrap_or(remaining.len());
            let token = &remaining[..length];
            let ends_token = length < remaining.len() || boundaries.1;
            if let Some((prefix, number, suffix)) = ends_token.then(|| parse_token(token)).flatten()
            {
                // A later explicit match may also consume following whitespace or
                // words. Its intersection with this token still takes precedence.
                let explicit = token
                    .char_indices()
                    .any(|(at, _)| longest_literal(&remaining[at..], rules).is_some());
                if !explicit {
                    visit(&text[unchanged..cursor])?;
                    visit(prefix)?;
                    number.render(locale, &mut visit)?;
                    visit(suffix)?;
                    cursor += length;
                    unchanged = cursor;
                    numbers_matched = true;
                    continue;
                }
            }
        }
        cursor += remaining
            .chars()
            .next()
            .expect("nonempty original remainder")
            .len_utf8();
    }
    visit(&text[unchanged..])?;
    Ok((lexicon_matched, numbers_matched))
}

fn leading_punctuation(character: char) -> bool {
    matches!(
        character,
        '(' | '[' | '{' | '"' | '\'' | '“' | '‘' | '«' | '‹' | '¿' | '¡'
    )
}

fn trailing_punctuation(character: char) -> bool {
    matches!(
        character,
        ')' | ']' | '}' | '"' | '\'' | '”' | '’' | '»' | '›' | '.' | ',' | ';' | '!' | '?'
    )
}

fn parse_token(token: &str) -> Option<(&str, Number<'_>, &str)> {
    let start = token
        .char_indices()
        .find(|(_, character)| !leading_punctuation(*character))?
        .0;
    let end = token
        .char_indices()
        .rev()
        .find(|(_, character)| !trailing_punctuation(*character))
        .map(|(at, character)| at + character.len_utf8())?;
    if end <= start {
        return None;
    }
    // A single final comma/period can be sentence punctuation. Removing several
    // would reinterpret malformed grouping or fractions (`1,,`, `$1.,`, `1.2..`).
    // Ambiguous ellipses also stay literal; explicit pronunciation can disambiguate.
    if token[end..]
        .bytes()
        .filter(|&byte| matches!(byte, b'.' | b','))
        .take(2)
        .count()
        > 1
    {
        return None;
    }
    Some((
        &token[..start],
        Number::parse(&token[start..end])?,
        &token[end..],
    ))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Sign {
    Plus,
    Minus,
}

fn take_sign(text: &str) -> (Option<Sign>, &str) {
    if let Some(rest) = text.strip_prefix('+') {
        (Some(Sign::Plus), rest)
    } else if let Some(rest) = text.strip_prefix('-').or_else(|| text.strip_prefix('−')) {
        (Some(Sign::Minus), rest)
    } else {
        (None, text)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Currency {
    Dollars,
    Pounds,
    Euros,
}

impl Currency {
    fn major(self, singular: bool) -> &'static str {
        match (self, singular) {
            (Self::Dollars, true) => "dollar",
            (Self::Dollars, false) => "dollars",
            (Self::Pounds, true) => "pound",
            (Self::Pounds, false) => "pounds",
            (Self::Euros, true) => "euro",
            (Self::Euros, false) => "euros",
        }
    }

    fn minor(self, singular: bool) -> &'static str {
        match (self, singular) {
            (Self::Pounds, true) => "penny",
            (Self::Pounds, false) => "pence",
            (_, true) => "cent",
            (_, false) => "cents",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Number<'a> {
    integer: u64,
    fraction: Option<&'a str>,
    sign: Option<Sign>,
    currency: Option<Currency>,
    percent: bool,
}

impl<'a> Number<'a> {
    fn parse(text: &'a str) -> Option<Self> {
        let (mut sign, mut rest) = take_sign(text);
        let currency = if let Some(value) = rest.strip_prefix('$') {
            rest = value;
            Some(Currency::Dollars)
        } else if let Some(value) = rest.strip_prefix('£') {
            rest = value;
            Some(Currency::Pounds)
        } else if let Some(value) = rest.strip_prefix('€') {
            rest = value;
            Some(Currency::Euros)
        } else {
            None
        };
        if currency.is_some() && sign.is_none() {
            (sign, rest) = take_sign(rest);
        }
        let percent = rest.ends_with('%');
        if percent {
            if currency.is_some() {
                return None;
            }
            rest = &rest[..rest.len() - 1];
        }
        let (integer, fraction) = match rest.split_once('.') {
            Some((integer, fraction)) => {
                let limit = if currency.is_some() {
                    2
                } else {
                    MAX_FRACTION_DIGITS
                };
                if fraction.is_empty()
                    || fraction.len() > limit
                    || !fraction.bytes().all(|byte| byte.is_ascii_digit())
                {
                    return None;
                }
                (integer, Some(fraction))
            }
            None => (rest, None),
        };
        Some(Self {
            integer: parse_integer(integer)?,
            fraction,
            sign,
            currency,
            percent,
        })
    }

    fn render(
        self,
        locale: Locale,
        visit: &mut impl FnMut(&str) -> Result<(), ReplacementError>,
    ) -> Result<(), ReplacementError> {
        let mut words = Words { visit, first: true };
        match self.sign {
            Some(Sign::Minus) => words.word("minus")?,
            Some(Sign::Plus) => words.word("plus")?,
            None => {}
        }
        cardinal(self.integer, locale, &mut words)?;
        if let Some(currency) = self.currency {
            words.word(currency.major(self.integer == 1))?;
            let cents = self.fraction.map_or(0, |fraction| {
                let bytes = fraction.as_bytes();
                u64::from(bytes[0] - b'0') * 10
                    + bytes.get(1).map_or(0, |&byte| u64::from(byte - b'0'))
            });
            if cents != 0 {
                words.word("and")?;
                cardinal(cents, locale, &mut words)?;
                words.word(currency.minor(cents == 1))?;
            }
        } else if let Some(fraction) = self.fraction {
            words.word("point")?;
            for digit in fraction.bytes() {
                words.word(SMALL[usize::from(digit - b'0')])?;
            }
        }
        if self.percent {
            words.word("percent")?;
        }
        Ok(())
    }
}

fn parse_integer(text: &str) -> Option<u64> {
    let mut groups = text.split(',');
    let first = groups.next()?;
    if first.is_empty() || !first.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    // Leading zeroes can identify phone numbers, postal codes, or other IDs.
    if first.starts_with('0') && (first.len() > 1 || text.contains(',')) {
        return None;
    }
    let grouped = text.contains(',');
    if grouped && first.len() > 3 {
        return None;
    }
    let mut digits = first.len();
    let mut value = 0_u64;
    for byte in first.bytes() {
        if digits > MAX_INTEGER_DIGITS {
            return None;
        }
        value = value * 10 + u64::from(byte - b'0');
    }
    for group in groups {
        if group.len() != 3 || !group.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        digits += 3;
        if digits > MAX_INTEGER_DIGITS {
            return None;
        }
        for byte in group.bytes() {
            value = value * 10 + u64::from(byte - b'0');
        }
    }
    Some(value)
}

const SMALL: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

struct Words<'a, F> {
    visit: &'a mut F,
    first: bool,
}

impl<F: FnMut(&str) -> Result<(), ReplacementError>> Words<'_, F> {
    fn word(&mut self, text: &str) -> Result<(), ReplacementError> {
        if !self.first {
            (self.visit)(" ")?;
        }
        self.first = false;
        (self.visit)(text)
    }
}

fn cardinal(
    mut value: u64,
    locale: Locale,
    words: &mut Words<'_, impl FnMut(&str) -> Result<(), ReplacementError>>,
) -> Result<(), ReplacementError> {
    if value == 0 {
        return words.word("zero");
    }
    let mut high_group = false;
    for (scale, name) in [
        (1_000_000_000, "billion"),
        (1_000_000, "million"),
        (1_000, "thousand"),
    ] {
        if value >= scale {
            under_thousand(value / scale, locale, words)?;
            words.word(name)?;
            value %= scale;
            high_group = true;
        }
    }
    if value != 0 {
        if high_group && locale == Locale::British && value < 100 {
            words.word("and")?;
        }
        under_thousand(value, locale, words)?;
    }
    Ok(())
}

fn under_thousand(
    mut value: u64,
    locale: Locale,
    words: &mut Words<'_, impl FnMut(&str) -> Result<(), ReplacementError>>,
) -> Result<(), ReplacementError> {
    debug_assert!(value < 1000);
    if value >= 100 {
        words.word(SMALL[(value / 100) as usize])?;
        words.word("hundred")?;
        value %= 100;
        if value != 0 && locale == Locale::British {
            words.word("and")?;
        }
    }
    if value >= 20 {
        words.word(TENS[(value / 10) as usize])?;
        if !value.is_multiple_of(10) {
            (words.visit)("-")?;
            (words.visit)(SMALL[(value % 10) as usize])?;
        }
    } else if value != 0 {
        words.word(SMALL[value as usize])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn american(text: &str) -> String {
        replace(text, Some("en-US"), &[], usize::MAX).unwrap().text
    }

    #[test]
    fn cardinals_cover_zero_tens_and_all_supported_groups() {
        for (input, expected) in [
            ("0", "zero"),
            ("11", "eleven"),
            ("20", "twenty"),
            ("42", "forty-two"),
            ("100", "one hundred"),
            ("101", "one hundred one"),
            ("1,001", "one thousand one"),
            ("1,000,100", "one million one hundred"),
            ("1,000,000,001", "one billion one"),
            (
                "999999999999",
                "nine hundred ninety-nine billion nine hundred ninety-nine million nine hundred ninety-nine thousand nine hundred ninety-nine",
            ),
        ] {
            assert_eq!(american(input), expected, "{input}");
        }
    }

    #[test]
    fn regional_conjunctions_are_explicit_and_case_insensitive() {
        let result = replace("101 1001 1100 1000101", Some("EN-gB"), &[], usize::MAX).unwrap();
        assert_eq!(
            result.text,
            "one hundred and one one thousand and one one thousand one hundred one million one hundred and one"
        );
        assert!(result.numbers_matched);
        for locale in [None, Some("en"), Some("und"), Some("fr-FR"), Some("en_US")] {
            let result = replace("101", locale, &[], usize::MAX).unwrap();
            assert_eq!(result.text, "101");
            assert!(!result.numbers_matched);
        }
    }

    #[test]
    fn decimal_signs_percent_and_punctuation_preserve_original_surroundings() {
        assert_eq!(
            american("(-2.050), +7; −0.2% “12.5%!”\n0.000000000001\t42."),
            "(minus two point zero five zero), plus seven; minus zero point two percent “twelve point five percent!”\nzero point zero zero zero zero zero zero zero zero zero zero zero one\tforty-two."
        );
    }

    #[test]
    fn money_has_exact_minor_units_and_singular_plural_forms() {
        assert_eq!(
            american("$1 $2.00 $1.01 $0.05 £1.01 £2.02 €1.1 -$2.50 £-0.01"),
            "one dollar two dollars one dollar and one cent zero dollars and five cents one pound and one penny two pounds and two pence one euro and ten cents minus two dollars and fifty cents minus zero pounds and one penny"
        );
        assert_eq!(
            replace("$105.05", Some("en-GB"), &[], usize::MAX)
                .unwrap()
                .text,
            "one hundred and five dollars and five cents"
        );
    }

    #[test]
    fn ambiguous_or_out_of_range_tokens_remain_whole() {
        let text = "2026-12-03 03/12/2026 12:30 12: v1.2 1.2.3 1e10 1E-3 1-3 1–3 1/2 +1-555-123-4567 01234 00.5 1_000 0x12 A123 123A #123 @123 `123` https://x/123 123@example.com 12,34 1,,234 1234,567 1,0000 0,001 1000000000000 0.1234567890123 $1.001 $.50 $1% ++2 --2 +$-2 1st";
        assert_eq!(american(text), text);
        let malformed_suffixes = "1,, $1., 1.2.. 1,. 1,234,, (1.2..), 2...";
        assert_eq!(american(malformed_suffixes), malformed_suffixes);
        assert_eq!(
            american("1,234, ($1.05). 12?!"),
            "one thousand two hundred thirty-four, (one dollar and five cents). twelve?!"
        );
        // Numeric text embedded in non-ASCII identifiers is not a word boundary.
        assert_eq!(
            american("漢123 123字 é123 123é 123\u{301}"),
            "漢123 123字 é123 123é 123\u{301}"
        );
    }

    #[test]
    fn literal_matches_override_intersections_without_cascading() {
        let result = replace(
            "1000 $2.50 GPU 42",
            Some("en-US"),
            &[
                ("000", "three zeroes"),
                ("$2.50", "$999"),
                ("GPU", "literal 123"),
                ("42", "Cafe\u{301}"),
            ],
            usize::MAX,
        )
        .unwrap();
        assert_eq!(result.text, "1three zeroes $999 literal 123 Cafe\u{301}");
        assert!(result.lexicon_matched);
        assert!(!result.numbers_matched);
        assert_eq!(
            replace(
                "12 cats 3",
                Some("en-US"),
                &[("2 cats", "4 dogs")],
                usize::MAX
            )
            .unwrap()
            .text,
            "14 dogs three"
        );
        assert_eq!(
            replace(
                "123",
                Some("en-US"),
                &[("1", "first"), ("123", "longest"), ("123", "later")],
                usize::MAX
            )
            .unwrap()
            .text,
            "longest"
        );
    }

    #[test]
    fn limits_count_exact_output_and_reject_large_expansion() {
        let expected = "🙂 one dollar and one cent!";
        assert_eq!(
            replace("🙂 $1.01!", Some("en-US"), &[], expected.len())
                .unwrap()
                .text,
            expected
        );
        assert_eq!(
            replace("🙂 $1.01!", Some("en-US"), &[], expected.len() - 1),
            Err(ReplacementError::OutputTooLarge {
                limit_bytes: expected.len() - 1
            })
        );
        assert_eq!(
            replace(&"999999999999 ".repeat(1000), Some("en-US"), &[], 65536),
            Err(ReplacementError::OutputTooLarge { limit_bytes: 65536 })
        );
        assert_eq!(
            replace("1234567890123", Some("en-US"), &[("1234567890123", "x")], 1)
                .unwrap()
                .text,
            "x"
        );
        assert_eq!(replace("", Some("en-US"), &[], 0).unwrap().text, "");
        assert_eq!(
            replace("", Some("en-US"), &[("", "x")], 0),
            Err(ReplacementError::EmptySurface)
        );
    }

    #[test]
    fn complete_whitespace_tokens_concatenate_without_different_readings() {
        let text = "Cost $12.50 and 101, then −0.25% before 1.2.3 ends.";
        let whole = american(text);
        for (at, character) in text.char_indices() {
            if character == ' ' {
                assert_eq!(
                    format!("{}{}", american(&text[..at]), american(&text[at..])),
                    whole,
                    "split {at}"
                );
            }
        }
    }
}

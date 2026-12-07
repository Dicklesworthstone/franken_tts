//! Public API coverage for opt-in locale normalization, linked to the production model crate.

use ftts_core::{LanguageSpan, NormalizationMode, NormalizationOptions, PronunciationEntry};
use ftts_model_qwen::tokenizer::{
    QwenTokenizer, TokenizerError, TokenizerFiles, TokenizerRegex, normalize_text_bounded,
};

fn options(locale: &str) -> NormalizationOptions {
    NormalizationOptions {
        mode: NormalizationMode::LocaleAware,
        locale: Some(locale.to_owned()),
        ..NormalizationOptions::default()
    }
}

fn literal(surface: &str, spoken: &str) -> PronunciationEntry {
    PronunciationEntry {
        language: "und".to_owned(),
        surface: surface.to_owned(),
        spoken: spoken.to_owned(),
    }
}

#[test]
fn browser_and_native_pronunciation_share_literal_fixtures() {
    type Fixture = (String, Vec<(String, String)>, String);
    let fixtures: Vec<Fixture> =
        serde_json::from_str(include_str!("fixtures/pronunciation.json")).unwrap();
    for (source, rules, expected) in fixtures {
        let policy = NormalizationOptions {
            mode: NormalizationMode::LocaleAware,
            pronunciation_lexicon: rules
                .iter()
                .map(|(surface, spoken)| literal(surface, spoken))
                .collect(),
            ..NormalizationOptions::default()
        };
        let actual = normalize_text_bounded(&source, &policy, 4096).unwrap();
        assert_eq!(actual.text, expected, "source {source:?}");
    }
}

/// A complete GPT-2 byte alphabet plus two real BPE merges. No model weights or
/// substituted tokenizer/normalizer are involved; every input byte is encodable.
fn tokenizer(mode: TokenizerRegex) -> QwenTokenizer {
    let visible = |byte: u8| matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    let mut hidden = 256_u32;
    let mut vocab = serde_json::Map::new();
    for byte in 0_u8..=u8::MAX {
        let codepoint = if visible(byte) {
            u32::from(byte)
        } else {
            let value = hidden;
            hidden += 1;
            value
        };
        let symbol = char::from_u32(codepoint).expect("fixture byte alphabet");
        vocab.insert(symbol.to_string(), serde_json::json!(u32::from(byte)));
    }
    vocab.insert("on".to_owned(), serde_json::json!(256));
    vocab.insert("one".to_owned(), serde_json::json!(257));
    let vocab = serde_json::Value::Object(vocab).to_string();
    QwenTokenizer::from_files(
        TokenizerFiles {
            vocab_json: &vocab,
            merges_txt: "#version: 0.2\no n\non e\n",
            tokenizer_config_json: r#"{"added_tokens_decoder":{}}"#,
        },
        mode,
    )
    .expect("complete byte-level fixture")
}

#[test]
fn public_normalizer_requires_explicit_region_and_preserves_default_modes() {
    let input = "Invoice 101 costs $1.05 at 2.5%.";
    for (region, expected) in [
        (
            "en-US",
            "Invoice one hundred one costs one dollar and five cents at two point five percent.",
        ),
        (
            "EN-gB",
            "Invoice one hundred and one costs one dollar and five cents at two point five percent.",
        ),
    ] {
        let mut policy = options(region);
        assert_eq!(
            normalize_text_bounded(input, &policy, 4096).unwrap().text,
            expected
        );
        for mode in [NormalizationMode::Verbatim, NormalizationMode::Conservative] {
            policy.mode = mode;
            let result = normalize_text_bounded(input, &policy, 4096).unwrap();
            assert_eq!(result.text, input);
            assert!(result.trace.changes.is_empty());
        }
    }
    for region in [None, Some("en"), Some("und"), Some("fr-FR")] {
        let mut policy = options("en-US");
        policy.locale = region.map(str::to_owned);
        let result = normalize_text_bounded(input, &policy, 4096).unwrap();
        assert_eq!(result.text, input);
        assert!(result.trace.changes.is_empty());
    }
}

#[test]
fn public_numeric_grammar_preserves_ambiguous_whole_tokens() {
    let policy = options("en-US");
    let input = "0 1,001 -2.050 +7% £1.01 €1.10 $2.00";
    let expected = "zero one thousand one minus two point zero five zero plus seven percent one pound and one penny one euro and ten cents two dollars";
    assert_eq!(
        normalize_text_bounded(input, &policy, 4096).unwrap().text,
        expected
    );
    let ambiguous = "2026-12-03 12:30 v1.2 1.2.3 1e10 1-3 1/2 +1-555-123-4567 01234 00.5 12,34 1,,234 1234,567 0,001 1000000000000 0.1234567890123 $1.001 $.50 $1% 1,, $1., 1.2.. 1st 漢123 123é";
    assert_eq!(
        normalize_text_bounded(ambiguous, &policy, 4096)
            .unwrap()
            .text,
        ambiguous
    );
}

#[test]
fn explicit_literals_win_over_any_intersection_and_are_not_rewritten() {
    let mut policy = options("en-US");
    policy.pronunciation_lexicon = vec![
        literal("000", "three zeroes"),
        literal("$2.50", "$999"),
        literal("X", "Cafe\u{301} 202"),
        literal("2 cats", "4 dogs"),
    ];
    let input = "1000 $2.50 X 12 cats 3";
    let expected = "1three zeroes $999 Cafe\u{301} 202 14 dogs three";
    let result = normalize_text_bounded(input, &policy, 4096).unwrap();
    assert_eq!(result.text, expected);
    assert_eq!(result.trace.changes.len(), 1);
    assert_eq!(
        result.trace.changes[0].rule,
        "locale_numbers_and_pronunciation_lexicon"
    );
    assert_eq!(result.trace.changes[0].before, input);
    assert_eq!(result.trace.changes[0].after, expected);
}

#[test]
fn original_nfc_span_coordinates_override_regions_without_splitting_numbers() {
    let mut policy = options("en-US");
    policy.language_spans = vec![
        LanguageSpan {
            range: 3..6,
            language: "en-GB".to_owned(),
        },
        LanguageSpan {
            range: 11..14,
            language: "und".to_owned(),
        },
        LanguageSpan {
            range: 15..18,
            language: "fr-FR".to_owned(),
        },
    ];
    let result = normalize_text_bounded("e\u{301} 101 101 101 101", &policy, 4096).unwrap();
    assert_eq!(result.text, "é one hundred and one one hundred one 101 101");
    assert_eq!(
        result.trace.summary().rules,
        ["locale_numbers", "unicode_nfc"]
    );

    for range in [0..1, 1..4, 3..5] {
        policy.language_spans = vec![LanguageSpan {
            range,
            language: "en-GB".to_owned(),
        }];
        assert_eq!(
            normalize_text_bounded("12345 12 34", &policy, 4096)
                .unwrap()
                .text,
            "12345 twelve thirty-four"
        );
    }
    policy.language_spans = vec![LanguageSpan {
        range: 1..2,
        language: "en-GB".to_owned(),
    }];
    assert!(matches!(
        normalize_text_bounded("é 12", &policy, 4096),
        Err(TokenizerError::InvalidLanguageSpan { .. })
    ));
}

#[test]
fn public_output_budget_counts_utf8_and_refuses_numeric_expansion() {
    let policy = options("en-US");
    let input = "🙂 $1.05 Cafe\u{301}";
    let expected = "🙂 one dollar and five cents Café";
    assert_eq!(
        normalize_text_bounded(input, &policy, expected.len())
            .unwrap()
            .text,
        expected
    );
    assert_eq!(
        normalize_text_bounded(input, &policy, expected.len() - 1),
        Err(TokenizerError::NormalizedTextTooLarge {
            limit_bytes: expected.len() - 1,
        })
    );
    assert_eq!(
        normalize_text_bounded(&"999999999999 ".repeat(1000), &policy, 65536),
        Err(TokenizerError::NormalizedTextTooLarge { limit_bytes: 65536 })
    );
}

#[test]
fn preview_and_real_tokenizer_ids_agree_without_renormalizing_inserted_text() {
    let mut policy = options("en-US");
    policy.pronunciation_lexicon = vec![literal("X", "Cafe\u{301} $12.50")];
    let input = "X 101 $2.50";
    let expected = "Cafe\u{301} $12.50 one hundred one two dollars and fifty cents";
    let preview = normalize_text_bounded(input, &policy, 4096).unwrap();
    assert_eq!(preview.text, expected);
    for mode in [TokenizerRegex::Official, TokenizerRegex::Native] {
        let tokenizer = tokenizer(mode);
        let (ids, trace) = tokenizer.encode_with_normalization(input, &policy).unwrap();
        assert_eq!(trace, preview.trace);
        assert_eq!(ids, tokenizer.encode_normalized(expected).unwrap());
        assert_eq!(tokenizer.decode(&ids).unwrap(), expected);
        assert!(
            ids.contains(&257),
            "the actual BPE merges the expanded word one"
        );
        assert_ne!(
            ids,
            tokenizer.encode(expected).unwrap(),
            "a second normalization pass would change the literal decomposed accent"
        );
    }
}

//! Qwen3-TTS's pinned GPT-2-lineage byte-level BPE tokenizer.
//!
//! The official Qwen3-TTS entrypoints use transformers' accidental
//! `fix_mistral_regex=True` path.  `TokenizerRegex::Official` therefore means
//! that Mistral pre-tokenizer, not the Qwen-native expression.  Keep the
//! native expression available only as an explicit, visible experiment.

use std::{collections::HashMap, env, fmt, ops::Range, str::FromStr};

mod bpe;
use bpe::BytePairEncoder;

use fancy_regex::Regex;
pub use ftts_core::{
    LanguageSpan, NormalizationChange, NormalizationMode, NormalizationOptions, NormalizationTrace,
    PronunciationEntry,
};
use ftts_core::{PreparedText, TextPreparationError, TextPreparer};
use unicode_normalization::UnicodeNormalization;

const OFFICIAL_PRETOKENIZER: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const NATIVE_PRETOKENIZER: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

type AddedTokensById = HashMap<u32, String>;
type AddedTokensByText = Vec<(String, u32)>;

/// Which pre-tokenizer is applied before byte-level BPE.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TokenizerRegex {
    /// The exact regex used by the pinned official inference stack.
    #[default]
    Official,
    /// Qwen's own regex, retained for the explicitly visible listening test.
    Native,
}

impl TokenizerRegex {
    /// Reads the restoration switch, defaulting to the official contract.
    pub fn from_environment() -> Result<Self, TokenizerError> {
        match env::var("FTTS_TOKENIZER_REGEX") {
            Ok(value) => value.parse(),
            Err(env::VarError::NotPresent) => Ok(Self::Official),
            Err(error) => Err(TokenizerError::Environment(error.to_string())),
        }
    }

    fn expression(self) -> &'static str {
        match self {
            Self::Official => OFFICIAL_PRETOKENIZER,
            Self::Native => NATIVE_PRETOKENIZER,
        }
    }
}

impl fmt::Display for TokenizerRegex {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Official => "official",
            Self::Native => "native",
        })
    }
}

impl FromStr for TokenizerRegex {
    type Err = TokenizerError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "official" => Ok(Self::Official),
            "native" => Ok(Self::Native),
            _ => Err(TokenizerError::InvalidRegexMode(value.to_owned())),
        }
    }
}

/// Text after requested normalization, plus its explainable trace.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NormalizedText {
    pub text: String,
    pub trace: NormalizationTrace,
}

/// The three pinned tokenizer files, supplied by the truth pack or model artifact loader.
#[derive(Clone, Copy, Debug)]
pub struct TokenizerFiles<'a> {
    pub vocab_json: &'a str,
    pub merges_txt: &'a str,
    pub tokenizer_config_json: &'a str,
}

/// Pure-Rust byte-level BPE with Qwen's added-token table.
#[derive(Debug)]
pub struct QwenTokenizer {
    fingerprint: [u8; 32],
    vocabulary_len: usize,
    decoder: HashMap<u32, String>,
    bpe: BytePairEncoder,
    added_by_id: AddedTokensById,
    added_by_text: AddedTokensByText,
    byte_decoder: HashMap<char, u8>,
    regex_mode: TokenizerRegex,
    pretokenizer: Regex,
}

/// A tokenizer construction, tokenization, or normalizer validation failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TokenizerError {
    Json(String),
    Regex(String),
    Environment(String),
    InvalidRegexMode(String),
    InvalidMerge(String),
    InvalidAddedTokenId(String),
    MissingAddedTokenContent(String),
    MissingVocabPiece(String),
    UnknownTokenId(u32),
    InvalidLanguageSpan {
        range: Range<usize>,
        text_len: usize,
    },
    OverlappingLanguageSpans,
    EmptyPronunciationSurface,
    /// The NFC intermediate or rewritten text exceeds the caller's UTF-8 byte budget.
    NormalizedTextTooLarge {
        limit_bytes: usize,
    },
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(message) => write!(formatter, "invalid tokenizer JSON: {message}"),
            Self::Regex(message) => write!(formatter, "invalid tokenizer regex: {message}"),
            Self::Environment(message) => {
                write!(formatter, "cannot read tokenizer environment: {message}")
            }
            Self::InvalidRegexMode(value) => write!(
                formatter,
                "invalid FTTS_TOKENIZER_REGEX={value:?}; expected official or native"
            ),
            Self::InvalidMerge(line) => write!(formatter, "invalid BPE merge line: {line:?}"),
            Self::InvalidAddedTokenId(id) => write!(formatter, "invalid added-token id: {id:?}"),
            Self::MissingAddedTokenContent(id) => {
                write!(
                    formatter,
                    "added token {id:?} has no nonempty string content"
                )
            }
            Self::MissingVocabPiece(piece) => {
                write!(formatter, "vocabulary lacks BPE piece {piece:?}")
            }
            Self::UnknownTokenId(id) => write!(formatter, "unknown tokenizer id {id}"),
            Self::InvalidLanguageSpan { range, text_len } => write!(
                formatter,
                "invalid language span {range:?} for normalized text of {text_len} bytes"
            ),
            Self::OverlappingLanguageSpans => formatter.write_str("language spans overlap"),
            Self::EmptyPronunciationSurface => {
                formatter.write_str("pronunciation entry surface is empty")
            }
            Self::NormalizedTextTooLarge { limit_bytes } => write!(
                formatter,
                "normalized text exceeds the {limit_bytes}-byte limit"
            ),
        }
    }
}

impl std::error::Error for TokenizerError {}

/// Applies the exact tokenizer normalization path without loading vocabulary or model files.
///
/// This preserves the existing unbounded library behavior. Call
/// [`normalize_text_bounded`] when a caller requires an output byte budget.
pub fn normalize_text(
    input: &str,
    options: &NormalizationOptions,
) -> Result<NormalizedText, TokenizerError> {
    normalize_text_bounded(input, options, usize::MAX)
}

/// Normalizes without allowing either the NFC intermediate or final text to exceed a budget.
///
/// The limit counts UTF-8 bytes, including all unchanged text. A literal rewrite is
/// measured before allocating its result; overflow is the same refusal as exceeding
/// the limit. Spoken replacements remain literal and are never normalized or rewritten
/// a second time. In locale-aware mode, explicit `en-US` / `en-GB` locales also
/// read complete numeric tokens. The trace contains one atomic before/after entry
/// per changed language segment, identifying numeric, literal, or combined rules.
///
/// # Errors
///
/// Refuses oversized text, invalid language spans, and empty pronunciation surfaces.
/// Language-span offsets still refer to the NFC-normalized original input.
pub fn normalize_text_bounded(
    input: &str,
    options: &NormalizationOptions,
    max_output_bytes: usize,
) -> Result<NormalizedText, TokenizerError> {
    let nfc: String = if max_output_bytes == usize::MAX {
        input.nfc().collect()
    } else {
        let mut normalized = String::new();
        for character in input.nfc() {
            if normalized
                .len()
                .checked_add(character.len_utf8())
                .is_none_or(|length| length > max_output_bytes)
            {
                return Err(TokenizerError::NormalizedTextTooLarge {
                    limit_bytes: max_output_bytes,
                });
            }
            normalized.push(character);
        }
        normalized
    };
    let mut changes = Vec::new();
    if nfc != input {
        changes.push(NormalizationChange {
            rule: "unicode_nfc",
            before: input.to_owned(),
            after: nfc.clone(),
        });
    }
    let text = match options.mode {
        NormalizationMode::Verbatim | NormalizationMode::Conservative => nfc,
        NormalizationMode::LocaleAware => apply_locale_lexicon(
            nfc,
            options.locale.as_deref(),
            &options.language_spans,
            &options.pronunciation_lexicon,
            &mut changes,
            max_output_bytes,
        )?,
    };
    Ok(NormalizedText {
        text,
        trace: NormalizationTrace {
            mode: options.mode,
            unicode_version: unicode_version(),
            changes,
        },
    })
}

impl QwenTokenizer {
    /// Parses the three pinned source files.  This accepts the artifacts at runtime instead of
    /// baking a machine-local truth-pack path into the library binary.
    pub fn from_files(
        files: TokenizerFiles<'_>,
        regex_mode: TokenizerRegex,
    ) -> Result<Self, TokenizerError> {
        let vocab: HashMap<String, u32> = serde_json::from_str(files.vocab_json)
            .map_err(|error| TokenizerError::Json(error.to_string()))?;
        let decoder = vocab
            .iter()
            .map(|(piece, id)| (*id, piece.clone()))
            .collect();
        let (byte_encoder, byte_decoder) = byte_maps();
        let bpe = BytePairEncoder::new(&vocab, files.merges_txt, byte_encoder)
            .map_err(TokenizerError::InvalidMerge)?;
        let (added_by_id, mut added_by_text) = parse_added_tokens(files.tokenizer_config_json)?;
        added_by_text.sort_unstable_by(|left, right| {
            right
                .0
                .len()
                .cmp(&left.0.len())
                .then_with(|| left.0.cmp(&right.0))
        });
        let pretokenizer = Regex::new(regex_mode.expression())
            .map_err(|error| TokenizerError::Regex(error.to_string()))?;

        // Bind already-prepared token IDs to the actual bytes used to build this
        // tokenizer. Reading the files again later would miss a stale warm owner
        // or a replacement between client preparation and resident admission.
        let mut fingerprint = ftts_artifacts::sha256::Sha256::new();
        fingerprint.update(b"franken_tts-tokenizer-v1\0");
        for bytes in [
            files.vocab_json.as_bytes(),
            files.merges_txt.as_bytes(),
            files.tokenizer_config_json.as_bytes(),
            regex_mode.expression().as_bytes(),
        ] {
            fingerprint.update(&(bytes.len() as u64).to_le_bytes());
            fingerprint.update(&ftts_artifacts::sha256::digest(bytes));
        }

        Ok(Self {
            fingerprint: fingerprint.finish(),
            vocabulary_len: vocab.len(),
            decoder,
            bpe,
            added_by_id,
            added_by_text,
            byte_decoder,
            regex_mode,
            pretokenizer,
        })
    }

    /// Uses the visible environment switch, defaulting to exact official behavior.
    pub fn from_files_using_environment(files: TokenizerFiles<'_>) -> Result<Self, TokenizerError> {
        Self::from_files(files, TokenizerRegex::from_environment()?)
    }

    pub fn regex_mode(&self) -> TokenizerRegex {
        self.regex_mode
    }

    /// Identity of the exact source files and pre-tokenizer used at construction.
    /// Prepared-token transports compare this before sharing a warm model; no
    /// caller text or voice data contributes to it, and no files are read here.
    #[must_use]
    pub fn fingerprint(&self) -> &[u8; 32] {
        &self.fingerprint
    }

    pub fn vocabulary_len(&self) -> usize {
        self.vocabulary_len
    }

    pub fn tokenizer_len(&self) -> usize {
        self.vocabulary_len + self.added_by_id.len()
    }

    /// Whether an added token can straddle a cut immediately before this separator.
    pub fn added_token_spans_separator(&self, separator: char) -> bool {
        self.added_by_text.iter().any(|(token, _)| {
            token
                .chars()
                .skip(1)
                .any(|character| character == separator)
        })
    }

    /// Split incremental text into a stable prefix and a still-provisional suffix.
    ///
    /// With the default NFC normalization policy, separately preparing successive
    /// prefixes preserves the token IDs of the complete text. Keep the suffix and
    /// concatenate the next fragment verbatim; prepare the entire suffix on finish.
    /// A final word, whitespace run, punctuation run, or possible added token must
    /// remain intact. This may withhold all input until a safe boundary arrives.
    /// Locale and pronunciation substitutions require their own wider lookahead.
    #[must_use]
    pub fn split_stable_prefix<'a>(&self, text: &'a str) -> (&'a str, &'a str) {
        let clause_mark =
            |character| matches!(character, '。' | '、' | '，' | '！' | '？' | '；' | '：');
        let word_end = |character: char| {
            character.is_ascii_alphanumeric()
                || matches!(character, '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}'
                    | '\u{3041}'..='\u{3096}' | '\u{30a1}'..='\u{30fa}' | '\u{ac00}'..='\u{d7a3}')
        };
        let cut = text.char_indices().rev().find_map(|(at, character)| {
            if !(character.is_whitespace() || clause_mark(character)) {
                return None;
            }
            let previous = text[..at].chars().next_back()?;
            let safe = if clause_mark(character) || matches!(character, '\r' | '\n') {
                word_end(previous)
            } else {
                !previous.is_whitespace()
            };
            (safe && !self.added_token_spans_separator(character)).then_some(at)
        });
        text.split_at(cut.unwrap_or(0))
    }

    /// Normalizes with the upstream NFC baseline and applies explicit opt-in additions.
    pub fn normalize(
        &self,
        input: &str,
        options: &NormalizationOptions,
    ) -> Result<NormalizedText, TokenizerError> {
        normalize_text(input, options)
    }

    /// Encodes under the pinned verbatim normalization contract.
    pub fn encode(&self, input: &str) -> Result<Vec<u32>, TokenizerError> {
        Ok(self
            .encode_with_normalization(input, &NormalizationOptions::default())?
            .0)
    }

    /// Encodes after an explicit normalization policy and returns its trace.
    pub fn encode_with_normalization(
        &self,
        input: &str,
        options: &NormalizationOptions,
    ) -> Result<(Vec<u32>, NormalizationTrace), TokenizerError> {
        let normalized = self.normalize(input, options)?;
        let ids = self.encode_normalized(&normalized.text)?;
        Ok((ids, normalized.trace))
    }

    /// Decodes ids using replacement semantics for an invalid UTF-8 byte sequence, matching the
    /// pinned `errors="replace"` tokenizer setting.
    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        let mut output = String::new();
        let mut bytes = Vec::new();
        for id in ids {
            if let Some(added) = self.added_by_id.get(id) {
                flush_bytes(&mut output, &mut bytes);
                output.push_str(added);
                continue;
            }
            let piece = self
                .decoder
                .get(id)
                .ok_or(TokenizerError::UnknownTokenId(*id))?;
            for symbol in piece.chars() {
                let byte = self
                    .byte_decoder
                    .get(&symbol)
                    .ok_or_else(|| TokenizerError::MissingVocabPiece(piece.clone()))?;
                bytes.push(*byte);
            }
        }
        flush_bytes(&mut output, &mut bytes);
        Ok(output)
    }

    /// Encodes text whose caller-selected normalization has already completed.
    ///
    /// This performs the same added-token matching and byte-level BPE as [`Self::encode`],
    /// without applying Unicode normalization or pronunciation rules again. In particular,
    /// a literal spoken replacement may contain decomposed Unicode even after normalization
    /// has completed. Preserving those bytes lets document chunks share one normalization
    /// pass without changing their pronunciation replacements at each synthesis boundary.
    /// Call [`Self::encode_with_normalization`] for text that still needs normalization.
    pub fn encode_normalized(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let mut ids = Vec::new();
        let mut ordinary_start = 0;
        let mut offset = 0;

        while offset < text.len() {
            let remaining = &text[offset..];
            if let Some((special, id)) = self
                .added_by_text
                .iter()
                .find(|(special, _)| remaining.starts_with(special))
            {
                self.encode_ordinary(&text[ordinary_start..offset], &mut ids)?;
                ids.push(*id);
                offset += special.len();
                ordinary_start = offset;
            } else {
                let character = remaining
                    .chars()
                    .next()
                    .expect("offset is always a valid non-terminal UTF-8 boundary");
                offset += character.len_utf8();
            }
        }
        self.encode_ordinary(&text[ordinary_start..], &mut ids)?;
        Ok(ids)
    }

    fn encode_ordinary(&self, text: &str, output: &mut Vec<u32>) -> Result<(), TokenizerError> {
        for matched in self.pretokenizer.find_iter(text) {
            let matched = matched.map_err(|error| TokenizerError::Regex(error.to_string()))?;
            self.bpe
                .encode(matched.as_str(), output)
                .map_err(TokenizerError::MissingVocabPiece)?;
        }
        Ok(())
    }
}

impl TextPreparer for QwenTokenizer {
    fn prepare(
        &self,
        text: &str,
        options: &NormalizationOptions,
    ) -> Result<PreparedText, TextPreparationError> {
        let (token_ids, normalization_trace) = self
            .encode_with_normalization(text, options)
            .map_err(|error| TextPreparationError::new(error.to_string()))?;
        Ok(PreparedText::new(token_ids, normalization_trace))
    }
}

fn parse_added_tokens(
    tokenizer_config_json: &str,
) -> Result<(AddedTokensById, AddedTokensByText), TokenizerError> {
    let config: serde_json::Value = serde_json::from_str(tokenizer_config_json)
        .map_err(|error| TokenizerError::Json(error.to_string()))?;
    let added = config
        .get("added_tokens_decoder")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| TokenizerError::Json("missing added_tokens_decoder object".to_owned()))?;

    let mut by_id = HashMap::new();
    let mut by_text = Vec::new();
    for (id, token) in added {
        let id = id
            .parse::<u32>()
            .map_err(|_| TokenizerError::InvalidAddedTokenId(id.clone()))?;
        let content = token
            .get("content")
            .and_then(serde_json::Value::as_str)
            // An empty prefix matches every offset without consuming a byte.
            .filter(|content| !content.is_empty())
            .ok_or_else(|| TokenizerError::MissingAddedTokenContent(id.to_string()))?
            .to_owned();
        by_id.insert(id, content.clone());
        by_text.push((content, id));
    }
    Ok((by_id, by_text))
}

pub(crate) fn byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bytes: Vec<u8> = (b'!'..=b'~')
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut codepoints: Vec<u32> = bytes.iter().map(|byte| u32::from(*byte)).collect();
    let mut next = 0_u32;
    for byte in 0_u8..=u8::MAX {
        if !bytes.contains(&byte) {
            bytes.push(byte);
            codepoints.push(256 + next);
            next += 1;
        }
    }

    let mut encoder = ['\0'; 256];
    let mut decoder = HashMap::new();
    for (byte, codepoint) in bytes.into_iter().zip(codepoints) {
        let symbol = char::from_u32(codepoint).expect("GPT-2 byte mapping is valid Unicode");
        encoder[usize::from(byte)] = symbol;
        decoder.insert(symbol, byte);
    }
    (encoder, decoder)
}

fn flush_bytes(output: &mut String, bytes: &mut Vec<u8>) {
    if !bytes.is_empty() {
        output.push_str(&String::from_utf8_lossy(bytes));
        bytes.clear();
    }
}

/// The Unicode version this build normalizes against.
///
/// Exposed so the robot `text_prepared` event can report normalization provenance without the
/// event carrying any of the user's text.
#[must_use]
pub fn unicode_version() -> String {
    let (major, minor, patch) = unicode_normalization::UNICODE_VERSION;
    format!("{major}.{minor}.{patch}")
}

fn apply_locale_lexicon(
    text: String,
    locale: Option<&str>,
    spans: &[LanguageSpan],
    lexicon: &[PronunciationEntry],
    changes: &mut Vec<NormalizationChange>,
    max_output_bytes: usize,
) -> Result<String, TokenizerError> {
    validate_language_spans(&text, spans)?;
    if lexicon.iter().any(|entry| entry.surface.is_empty()) {
        return Err(TokenizerError::EmptyPronunciationSurface);
    }

    let mut output = String::with_capacity(text.len().min(max_output_bytes));
    let default_language = locale.unwrap_or("und");
    let mut cursor = 0;
    for span in spans {
        append_locale_segment(
            &mut output,
            &text[cursor..span.range.start],
            default_language,
            lexicon,
            changes,
            max_output_bytes,
            segment_boundaries(&text, cursor..span.range.start),
        )?;
        append_locale_segment(
            &mut output,
            &text[span.range.clone()],
            &span.language,
            lexicon,
            changes,
            max_output_bytes,
            segment_boundaries(&text, span.range.clone()),
        )?;
        cursor = span.range.end;
    }
    append_locale_segment(
        &mut output,
        &text[cursor..],
        default_language,
        lexicon,
        changes,
        max_output_bytes,
        segment_boundaries(&text, cursor..text.len()),
    )?;
    Ok(output)
}

fn append_locale_segment(
    output: &mut String,
    text: &str,
    language: &str,
    lexicon: &[PronunciationEntry],
    changes: &mut Vec<NormalizationChange>,
    max_output_bytes: usize,
    boundaries: (bool, bool),
) -> Result<(), TokenizerError> {
    let remaining = max_output_bytes.checked_sub(output.len()).ok_or(
        TokenizerError::NormalizedTextTooLarge {
            limit_bytes: max_output_bytes,
        },
    )?;
    let segment = replace_entries(text, language, lexicon, changes, remaining, boundaries)
        .map_err(|error| match error {
            TokenizerError::NormalizedTextTooLarge { .. } => {
                TokenizerError::NormalizedTextTooLarge {
                    limit_bytes: max_output_bytes,
                }
            }
            other => other,
        })?;
    output.push_str(&segment);
    Ok(())
}

fn segment_boundaries(text: &str, range: Range<usize>) -> (bool, bool) {
    (
        range.start == 0
            || text[..range.start]
                .chars()
                .next_back()
                .is_some_and(char::is_whitespace),
        range.end == text.len()
            || text[range.end..]
                .chars()
                .next()
                .is_some_and(char::is_whitespace),
    )
}

fn validate_language_spans(text: &str, spans: &[LanguageSpan]) -> Result<(), TokenizerError> {
    let mut previous_end = 0;
    for span in spans {
        if span.range.start > span.range.end
            || span.range.end > text.len()
            || !text.is_char_boundary(span.range.start)
            || !text.is_char_boundary(span.range.end)
        {
            return Err(TokenizerError::InvalidLanguageSpan {
                range: span.range.clone(),
                text_len: text.len(),
            });
        }
        if span.range.start < previous_end {
            return Err(TokenizerError::OverlappingLanguageSpans);
        }
        previous_end = span.range.end;
    }
    Ok(())
}

fn replace_entries(
    text: &str,
    language: &str,
    lexicon: &[PronunciationEntry],
    changes: &mut Vec<NormalizationChange>,
    max_output_bytes: usize,
    boundaries: (bool, bool),
) -> Result<String, TokenizerError> {
    let candidates: Vec<_> = lexicon
        .iter()
        .filter(|entry| entry.language == language || entry.language == "und")
        .map(|entry| (entry.surface.as_str(), entry.spoken.as_str()))
        .collect();
    let replacement = crate::locale::replace_segment(
        text,
        Some(language),
        &candidates,
        max_output_bytes,
        boundaries,
    )
    .map_err(|error| match error {
        crate::pronunciation::ReplacementError::EmptySurface => {
            TokenizerError::EmptyPronunciationSurface
        }
        crate::pronunciation::ReplacementError::OutputTooLarge { limit_bytes } => {
            TokenizerError::NormalizedTextTooLarge { limit_bytes }
        }
    })?;
    let rule = match (replacement.lexicon_matched, replacement.numbers_matched) {
        (true, true) => Some("locale_numbers_and_pronunciation_lexicon"),
        (true, false) => Some("pronunciation_lexicon"),
        (false, true) => Some("locale_numbers"),
        (false, false) => None,
    };
    if let Some(rule) = rule {
        // One atomic rewrite of this original segment. Recording sequential
        // intermediate states would imply the cascading semantics we prohibit.
        changes.push(NormalizationChange {
            rule,
            before: text.to_owned(),
            after: replacement.text.clone(),
        });
    }
    Ok(replacement.text)
}

#[cfg(test)]
mod tests {
    use std::{fs, path::Path};

    use super::*;

    fn fixture_files() -> TokenizerFiles<'static> {
        TokenizerFiles {
            vocab_json: r#"{"a":0,"b":1,"ab":2,"ÿ":3}"#,
            merges_txt: "#version: 0.2\na b\n",
            tokenizer_config_json: r#"{"added_tokens_decoder":{"4":{"content":"<s>"}}}"#,
        }
    }

    #[test]
    fn byte_level_bpe_merges_and_preserves_added_tokens() {
        let tokenizer = QwenTokenizer::from_files(fixture_files(), TokenizerRegex::Official)
            .expect("fixture tokenizer");
        assert_eq!(tokenizer.encode("ab<s>ab").expect("encode"), vec![2, 4, 2]);
        assert_eq!(tokenizer.decode(&[2, 4, 2]).expect("decode"), "ab<s>ab");
        assert_eq!(tokenizer.tokenizer_len(), 5);
    }

    #[test]
    fn prepared_token_identity_binds_loaded_files_and_regex() {
        let baseline =
            QwenTokenizer::from_files(fixture_files(), TokenizerRegex::Official).unwrap();
        let identical =
            QwenTokenizer::from_files(fixture_files(), TokenizerRegex::Official).unwrap();
        assert_eq!(baseline.fingerprint(), identical.fingerprint());
        for (files, mode) in [
            (fixture_files(), TokenizerRegex::Native),
            (
                TokenizerFiles {
                    vocab_json: r#"{"a":0,"b":1,"ab":2,"ÿ":3,"c":5}"#,
                    ..fixture_files()
                },
                TokenizerRegex::Official,
            ),
            (
                TokenizerFiles {
                    merges_txt: "#version: 0.2\n",
                    ..fixture_files()
                },
                TokenizerRegex::Official,
            ),
            (
                TokenizerFiles {
                    tokenizer_config_json: r#"{"added_tokens_decoder":{"4":{"content":"<other>"}}}"#,
                    ..fixture_files()
                },
                TokenizerRegex::Official,
            ),
        ] {
            let changed = QwenTokenizer::from_files(files, mode).unwrap();
            assert_ne!(baseline.fingerprint(), changed.fingerprint());
        }
        // Creating another tokenizer must not alter an already-loaded identity.
        assert_eq!(baseline.fingerprint(), identical.fingerprint());
        assert_eq!(baseline.encode("ab<s>").unwrap(), vec![2, 4]);
    }

    #[test]
    fn empty_added_token_is_rejected_before_encoding() {
        let files = TokenizerFiles {
            tokenizer_config_json: r#"{"added_tokens_decoder":{"4":{"content":""}}}"#,
            ..fixture_files()
        };
        assert!(matches!(
            QwenTokenizer::from_files(files, TokenizerRegex::Official),
            Err(TokenizerError::MissingAddedTokenContent(id)) if id == "4"
        ));
    }

    #[test]
    fn decoder_replaces_invalid_utf8() {
        let tokenizer = QwenTokenizer::from_files(fixture_files(), TokenizerRegex::Official)
            .expect("fixture tokenizer");
        assert_eq!(tokenizer.decode(&[3]).expect("decode"), "�");
    }

    #[test]
    fn normalization_trace_matches_the_verbatim_snapshot() {
        let tokenizer = QwenTokenizer::from_files(fixture_files(), TokenizerRegex::Official)
            .expect("fixture tokenizer");
        let result = tokenizer
            .normalize("Cafe\u{301}", &NormalizationOptions::default())
            .expect("normalize");
        assert_eq!(result.text, "Café");
        assert_eq!(
            result.trace,
            NormalizationTrace {
                mode: NormalizationMode::Verbatim,
                unicode_version: unicode_version(),
                changes: vec![NormalizationChange {
                    rule: "unicode_nfc",
                    before: "Cafe\u{301}".to_owned(),
                    after: "Café".to_owned(),
                }],
            }
        );
        assert!(!result.trace.unicode_version.is_empty());
    }

    #[test]
    fn encoding_already_normalized_text_preserves_literal_spoken_unicode() {
        let vocabulary: HashMap<_, _> = byte_maps()
            .0
            .into_iter()
            .enumerate()
            .map(|(byte, symbol)| (symbol.to_string(), u32::try_from(byte).unwrap()))
            .collect();
        let vocabulary = serde_json::to_string(&vocabulary).unwrap();
        let options = pronunciation_options(&[("und", "X", "Cafe\u{301}")]);
        for regex_mode in [TokenizerRegex::Official, TokenizerRegex::Native] {
            let tokenizer = QwenTokenizer::from_files(
                TokenizerFiles {
                    vocab_json: &vocabulary,
                    merges_txt: "#version: 0.2\n",
                    tokenizer_config_json: r#"{"added_tokens_decoder":{"256":{"content":"<s>"}}}"#,
                },
                regex_mode,
            )
            .unwrap();
            let normalized = tokenizer.normalize("X", &options).unwrap();
            assert_eq!(normalized.text, "Cafe\u{301}");
            let literal_ids = tokenizer.encode_normalized(&normalized.text).unwrap();
            assert_eq!(tokenizer.decode(&literal_ids).unwrap(), "Cafe\u{301}");
            assert_eq!(
                tokenizer
                    .encode_with_normalization("X", &options)
                    .unwrap()
                    .0,
                literal_ids,
                "splitting normalization from encoding must preserve the one-pass token ids"
            );
            let renormalized_ids = tokenizer.encode(&normalized.text).unwrap();
            assert_eq!(tokenizer.decode(&renormalized_ids).unwrap(), "Café");
            assert_ne!(literal_ids, renormalized_ids);

            let mut with_special = literal_ids;
            with_special.push(256);
            assert_eq!(
                tokenizer.encode_normalized("Cafe\u{301}<s>").unwrap(),
                with_special,
                "the already-normalized seam retains the added-token contract"
            );
        }
    }

    #[test]
    fn locale_aware_requires_explicit_span_and_lexicon() {
        let tokenizer = QwenTokenizer::from_files(fixture_files(), TokenizerRegex::Official)
            .expect("fixture tokenizer");
        let options = NormalizationOptions {
            mode: NormalizationMode::LocaleAware,
            locale: None,
            language_spans: vec![LanguageSpan {
                range: 0..3,
                language: "en".to_owned(),
            }],
            pronunciation_lexicon: vec![PronunciationEntry {
                language: "en".to_owned(),
                surface: "GPU".to_owned(),
                spoken: "gee pee you".to_owned(),
            }],
        };
        let result = tokenizer.normalize("GPU", &options).expect("normalize");
        assert_eq!(result.text, "gee pee you");
        assert_eq!(result.trace.changes[0].rule, "pronunciation_lexicon");
    }

    #[test]
    fn tokenizer_preparer_preserves_the_engine_normalization_options() {
        let tokenizer = QwenTokenizer::from_files(fixture_files(), TokenizerRegex::Official)
            .expect("fixture tokenizer");
        let options = NormalizationOptions {
            mode: NormalizationMode::LocaleAware,
            locale: None,
            language_spans: vec![LanguageSpan {
                range: 0..1,
                language: "en".to_owned(),
            }],
            pronunciation_lexicon: vec![PronunciationEntry {
                language: "en".to_owned(),
                surface: "a".to_owned(),
                spoken: "ab".to_owned(),
            }],
        };

        let prepared = tokenizer.prepare("a", &options).expect("prepare text");
        let expected = tokenizer
            .encode_with_normalization("a", &options)
            .expect("encode with the same options");
        assert_eq!(prepared.token_ids, expected.0);
        assert_eq!(prepared.normalization_trace, expected.1);
        assert_eq!(
            prepared.normalization_trace.summary().rules,
            vec!["pronunciation_lexicon"]
        );
    }

    #[test]
    fn invalid_language_spans_do_not_silently_apply() {
        let tokenizer = QwenTokenizer::from_files(fixture_files(), TokenizerRegex::Official)
            .expect("fixture tokenizer");
        let options = NormalizationOptions {
            mode: NormalizationMode::LocaleAware,
            locale: None,
            language_spans: vec![LanguageSpan {
                range: 1..2,
                language: "en".to_owned(),
            }],
            pronunciation_lexicon: Vec::new(),
        };
        assert!(matches!(
            tokenizer.normalize("é", &options),
            Err(TokenizerError::InvalidLanguageSpan { .. })
        ));
    }

    fn pronunciation_options(rules: &[(&str, &str, &str)]) -> NormalizationOptions {
        NormalizationOptions {
            mode: NormalizationMode::LocaleAware,
            locale: None,
            language_spans: Vec::new(),
            pronunciation_lexicon: rules
                .iter()
                .map(|&(language, surface, spoken)| PronunciationEntry {
                    language: language.to_owned(),
                    surface: surface.to_owned(),
                    spoken: spoken.to_owned(),
                })
                .collect(),
        }
    }

    #[test]
    fn preview_and_tokenizer_use_the_same_non_cascading_normalizer() {
        let tokenizer = QwenTokenizer::from_files(fixture_files(), TokenizerRegex::Official)
            .expect("fixture tokenizer");
        let options = pronunciation_options(&[("und", "GPU", "gee pee you"), ("und", "you", "U")]);
        let preview = normalize_text("GPU and you", &options).expect("model-free preview");
        assert_eq!(preview.text, "gee pee you and U");
        assert_eq!(
            tokenizer.normalize("GPU and you", &options).unwrap(),
            preview
        );
        assert_eq!(preview.trace.changes.len(), 1);
        assert_eq!(preview.trace.changes[0].before, "GPU and you");
        assert_eq!(preview.trace.changes[0].after, "gee pee you and U");
        assert_eq!(preview.trace.summary().rules, ["pronunciation_lexicon"]);
    }

    #[test]
    fn language_selection_still_uses_original_nfc_span_boundaries() {
        let mut options = pronunciation_options(&[
            ("fr", "GPU", "French"),
            ("en", "GPU", "gee pee you"),
            ("und", "CPU", "see pee you"),
        ]);
        // NFC changes the byte length before the span. The selected range is over
        // "é GPU CPU GPU", not over the decomposed input or the expanded output.
        options.language_spans.push(LanguageSpan {
            range: 3..6,
            language: "en".to_owned(),
        });
        let result = normalize_text("e\u{301} GPU CPU GPU", &options).unwrap();
        assert_eq!(result.text, "é gee pee you see pee you GPU");
        assert_eq!(result.trace.changes[0].rule, "unicode_nfc");
        assert_eq!(
            result.trace.summary().rules,
            ["pronunciation_lexicon", "unicode_nfc"]
        );

        let mut separated = pronunciation_options(&[("und", "GPU", "changed")]);
        separated.language_spans.push(LanguageSpan {
            range: 0..1,
            language: "en".to_owned(),
        });
        assert_eq!(
            normalize_text("GPU", &separated).unwrap().text,
            "GPU",
            "a literal match cannot cross an explicit language boundary"
        );
    }

    #[test]
    fn equal_surfaces_keep_applicable_declaration_order() {
        let mut options = pronunciation_options(&[
            ("fr", "GPU", "inapplicable"),
            ("und", "GPU", "first"),
            ("en", "GPU", "second"),
        ]);
        options.language_spans.push(LanguageSpan {
            range: 0..3,
            language: "en".to_owned(),
        });
        assert_eq!(normalize_text("GPU", &options).unwrap().text, "first");
    }

    #[test]
    fn bounded_normalization_accounts_for_all_spans_and_unchanged_text() {
        let mut options =
            pronunciation_options(&[("en", "A", "aaa"), ("fr", "B", "bbb"), ("und", "C", "ccc")]);
        options.language_spans = vec![
            LanguageSpan {
                range: 0..1,
                language: "en".to_owned(),
            },
            LanguageSpan {
                range: 2..3,
                language: "fr".to_owned(),
            },
        ];
        assert_eq!(
            normalize_text_bounded("A B C", &options, 11).unwrap().text,
            "aaa bbb ccc"
        );
        assert_eq!(
            normalize_text_bounded("A B C", &options, 10),
            Err(TokenizerError::NormalizedTextTooLarge { limit_bytes: 10 })
        );

        let mut shrinking = pronunciation_options(&[("en", "A", "12345678"), ("und", "XYZ", "z")]);
        shrinking.language_spans.push(LanguageSpan {
            range: 0..1,
            language: "en".to_owned(),
        });
        assert_eq!(
            normalize_text_bounded("A XYZ", &shrinking, 10)
                .unwrap()
                .text,
            "12345678 z",
            "a later shrinking segment fits its exact remaining budget"
        );
    }

    #[test]
    fn byte_budget_covers_nfc_and_preserves_literal_spoken_unicode() {
        assert_eq!(
            normalize_text_bounded("Cafe\u{301}", &NormalizationOptions::default(), 5)
                .unwrap()
                .text,
            "Café"
        );
        assert_eq!(
            normalize_text_bounded("Cafe\u{301}", &NormalizationOptions::default(), 4),
            Err(TokenizerError::NormalizedTextTooLarge { limit_bytes: 4 })
        );
        let options = pronunciation_options(&[("und", "x", "e\u{301}")]);
        assert_eq!(
            normalize_text_bounded("x", &options, 3).unwrap().text,
            "e\u{301}",
            "spoken replacements remain literal after the input's NFC stage"
        );
        assert_eq!(
            normalize_text_bounded("x", &options, 2),
            Err(TokenizerError::NormalizedTextTooLarge { limit_bytes: 2 })
        );
    }

    #[test]
    fn verbatim_and_conservative_keep_the_existing_nfc_only_behavior() {
        for mode in [NormalizationMode::Verbatim, NormalizationMode::Conservative] {
            let mut options = pronunciation_options(&[("und", "GPU", "changed")]);
            options.mode = mode;
            let result = normalize_text("GPU Cafe\u{301}", &options).unwrap();
            assert_eq!(result.text, "GPU Café");
            assert_eq!(result.trace.summary().rules, ["unicode_nfc"]);
        }
    }

    #[test]
    fn model_free_preview_preserves_empty_surface_validation() {
        let options = pronunciation_options(&[("und", "", "spoken")]);
        assert_eq!(
            normalize_text("text", &options),
            Err(TokenizerError::EmptyPronunciationSurface)
        );
    }

    #[test]
    fn explicit_locale_numeric_rules_keep_literal_overrides_atomic() {
        let mut options = pronunciation_options(&[("und", "GPU", "GPU 123")]);
        options.locale = Some("en-GB".to_owned());
        let text = "Budget 105 and $2.50; GPU.";
        let expected = "Budget one hundred and five and two dollars and fifty cents; GPU 123.";
        let result = normalize_text(text, &options).unwrap();
        assert_eq!(result.text, expected);
        assert_eq!(
            result.trace.changes,
            vec![NormalizationChange {
                rule: "locale_numbers_and_pronunciation_lexicon",
                before: text.to_owned(),
                after: expected.to_owned(),
            }]
        );

        options.pronunciation_lexicon = vec![PronunciationEntry {
            language: "und".to_owned(),
            surface: "105".to_owned(),
            spoken: "Cafe\u{301} $2.50".to_owned(),
        }];
        assert_eq!(
            normalize_text("105 42", &options).unwrap().text,
            "Cafe\u{301} $2.50 forty-two",
            "the literal replacement bypasses numeric rules and a second NFC pass"
        );
    }

    #[test]
    fn locale_spans_override_the_global_region_without_moving_nfc_offsets() {
        let options = NormalizationOptions {
            mode: NormalizationMode::LocaleAware,
            locale: Some("en-US".to_owned()),
            language_spans: vec![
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
            ],
            pronunciation_lexicon: vec![],
        };
        let result = normalize_text("e\u{301} 101 101 101 101", &options).unwrap();
        assert_eq!(result.text, "é one hundred and one one hundred one 101 101");
        assert_eq!(
            result.trace.summary().rules,
            ["locale_numbers", "unicode_nfc"]
        );
    }

    #[test]
    fn language_boundaries_do_not_create_partial_numeric_tokens() {
        let mut options = NormalizationOptions {
            mode: NormalizationMode::LocaleAware,
            locale: Some("en-US".to_owned()),
            ..NormalizationOptions::default()
        };
        for range in [0..1, 1..4, 3..5] {
            options.language_spans = vec![LanguageSpan {
                range,
                language: "en-GB".to_owned(),
            }];
            assert_eq!(
                normalize_text("12345 12 34", &options).unwrap().text,
                "12345 twelve thirty-four"
            );
        }
    }

    #[test]
    fn automatic_locale_expansion_is_opt_in_and_bounded() {
        let mut options = NormalizationOptions {
            locale: Some("en-US".to_owned()),
            ..NormalizationOptions::default()
        };
        for mode in [NormalizationMode::Verbatim, NormalizationMode::Conservative] {
            options.mode = mode;
            assert_eq!(
                normalize_text("101 $1.05", &options).unwrap().text,
                "101 $1.05"
            );
        }
        options.mode = NormalizationMode::LocaleAware;
        let expected = "one hundred one one dollar and five cents";
        assert_eq!(
            normalize_text_bounded("101 $1.05", &options, expected.len())
                .unwrap()
                .text,
            expected
        );
        assert_eq!(
            normalize_text_bounded("101 $1.05", &options, expected.len() - 1),
            Err(TokenizerError::NormalizedTextTooLarge {
                limit_bytes: expected.len() - 1,
            })
        );
        assert_eq!(
            normalize_text_bounded(&"999999999999 ".repeat(1000), &options, 65536),
            Err(TokenizerError::NormalizedTextTooLarge { limit_bytes: 65536 })
        );
        for locale in [None, Some("en"), Some("fr-FR")] {
            options.locale = locale.map(str::to_owned);
            let result = normalize_text("101 $1.05", &options).unwrap();
            assert_eq!(result.text, "101 $1.05");
            assert!(result.trace.changes.is_empty());
        }
    }

    #[test]
    fn regex_switch_is_explicit_and_rejects_typos() {
        assert_eq!("official".parse(), Ok(TokenizerRegex::Official));
        assert_eq!("native".parse(), Ok(TokenizerRegex::Native));
        assert!(matches!(
            "mistral".parse::<TokenizerRegex>(),
            Err(TokenizerError::InvalidRegexMode(_))
        ));
    }

    #[test]
    fn pinned_reference_corpus_is_id_exact_for_both_recorded_regexes() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let snapshot = root.join("docs/truth-pack/snapshots/hf");
        if !snapshot.join("vocab.json").is_file() {
            // The tokenizer snapshots are gitignored truth-pack artifacts; on an unfetched
            // checkout (CI, fresh clone) this conformance corpus cannot run. The same token-id
            // contract stays receipt-gated in ftts-conformance (prompt_l0, the ladder L0 rung),
            // where absence produces an auditable skip receipt rather than this stderr note.
            eprintln!(
                "SKIP pinned_reference_corpus_is_id_exact_for_both_recorded_regexes: \
                 tokenizer snapshots not fetched at {} — run docs/truth-pack/fetch-truth-pack.sh",
                snapshot.display()
            );
            return;
        }
        let vocab = fs::read_to_string(snapshot.join("vocab.json")).expect("read pinned vocab");
        let merges = fs::read_to_string(snapshot.join("merges.txt")).expect("read pinned merges");
        let config = fs::read_to_string(snapshot.join("tokenizer_config.json"))
            .expect("read pinned tokenizer config");
        let corpus: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(root.join("docs/truth-pack/tokenizer/tokenizer_conformance.json"))
                .expect("read generated conformance corpus"),
        )
        .expect("parse generated conformance corpus");
        let files = TokenizerFiles {
            vocab_json: &vocab,
            merges_txt: &merges,
            tokenizer_config_json: &config,
        };

        let mut recorded_divergences = 0;
        for mode in [TokenizerRegex::Official, TokenizerRegex::Native] {
            let tokenizer = QwenTokenizer::from_files(files, mode).expect("pinned tokenizer");
            assert_eq!(tokenizer.vocabulary_len(), 151_643);
            assert_eq!(tokenizer.tokenizer_len(), 151_676);
            for case in corpus["cases"].as_array().expect("cases array") {
                let text = case["text"].as_str().expect("case text");
                let expected = case[match mode {
                    TokenizerRegex::Official => "ids",
                    TokenizerRegex::Native => "ids_native_qwen_regex",
                }]
                .as_array()
                .expect("case ids")
                .iter()
                .map(|id| id.as_u64().expect("id") as u32)
                .collect::<Vec<_>>();
                if mode == TokenizerRegex::Official
                    && expected
                        != case["ids_native_qwen_regex"]
                            .as_array()
                            .expect("native case ids")
                            .iter()
                            .map(|id| id.as_u64().expect("native id") as u32)
                            .collect::<Vec<_>>()
                {
                    recorded_divergences += 1;
                }
                let actual = tokenizer.encode(text).expect("encode pinned corpus case");
                assert_eq!(actual, expected, "case {} ({mode})", case["name"]);
                let expected_decoded: String = text.nfc().collect();
                assert_eq!(
                    tokenizer
                        .decode(&actual)
                        .expect("decode pinned corpus case"),
                    expected_decoded,
                    "decode case {} ({mode})",
                    case["name"]
                );
            }
        }
        assert_eq!(recorded_divergences, 6, "pinned OQ-11 divergence count");

        let tokenizer = QwenTokenizer::from_files(files, TokenizerRegex::Official)
            .expect("pinned official tokenizer");
        let alphabet: Vec<char> = "aA0 /ไทย🤖\r\n".chars().collect();
        let mut state = 0xD1CE_F00D_u64;
        for case_number in 0..128 {
            let length = (case_number * 17) % 257;
            let mut text = String::with_capacity(length * 4);
            for _ in 0..length {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let alphabet_len = u64::try_from(alphabet.len()).expect("small test alphabet");
                let index = usize::try_from(state % alphabet_len).expect("bounded alphabet index");
                text.push(alphabet[index]);
            }
            let ids = tokenizer
                .encode(&text)
                .expect("deterministic Unicode fuzz encode");
            let expected: String = text.nfc().collect();
            assert_eq!(
                tokenizer
                    .decode(&ids)
                    .expect("deterministic Unicode fuzz decode"),
                expected,
                "deterministic Unicode fuzz case {case_number}"
            );
        }
    }

    #[test]
    fn deterministic_extreme_unicode_inputs_are_total() {
        let tokenizer = QwenTokenizer::from_files(fixture_files(), TokenizerRegex::Official)
            .expect("fixture tokenizer");
        let inputs = [String::new(), "a".repeat(8_192), "a\u{301}".repeat(2_048)];
        for input in &inputs {
            let normalized = tokenizer
                .normalize(input, &NormalizationOptions::default())
                .expect("normalization remains total");
            assert_eq!(normalized.text, input.nfc().collect::<String>());
        }
        let repeated = "a".repeat(8_192);
        assert_eq!(
            tokenizer
                .encode(&repeated)
                .expect("extreme BPE encode")
                .len(),
            repeated.len()
        );
    }
}

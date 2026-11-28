//! Explicit target-language conditioning for speech synthesis.
//!
//! This is separate from reference-audio metadata and text-normalization spans.
//! The default preserves the established English prompt; `Auto` asks the model to
//! infer the language and selects its distinct automatic-language prompt branch.

use std::{fmt, str::FromStr};

/// A target language supported by the pinned Qwen3-TTS Base checkpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SynthesisLanguage {
    /// Let the model infer the target language from the text.
    Auto,
    /// Chinese.
    Chinese,
    /// English, the backward-compatible default.
    #[default]
    English,
    /// German.
    German,
    /// Italian.
    Italian,
    /// Portuguese.
    Portuguese,
    /// Spanish.
    Spanish,
    /// Japanese.
    Japanese,
    /// Korean.
    Korean,
    /// French.
    French,
    /// Russian.
    Russian,
}

impl SynthesisLanguage {
    /// All supported choices, including automatic language inference.
    pub const ALL: [Self; 11] = [
        Self::Auto,
        Self::Chinese,
        Self::English,
        Self::German,
        Self::Italian,
        Self::Portuguese,
        Self::Spanish,
        Self::Japanese,
        Self::Korean,
        Self::French,
        Self::Russian,
    ];

    /// The canonical lowercase name used by the upstream model and wire formats.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Chinese => "chinese",
            Self::English => "english",
            Self::German => "german",
            Self::Italian => "italian",
            Self::Portuguese => "portuguese",
            Self::Spanish => "spanish",
            Self::Japanese => "japanese",
            Self::Korean => "korean",
            Self::French => "french",
            Self::Russian => "russian",
        }
    }
}

impl fmt::Display for SynthesisLanguage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// An unsupported language name. Invalid choices never silently select English.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseSynthesisLanguageError {
    value: String,
}

impl fmt::Display for ParseSynthesisLanguageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "unsupported synthesis language {:?}; expected auto, chinese (zh), english (en), \
             german (de), italian (it), portuguese (pt), spanish (es), japanese (ja), \
             korean (ko), french (fr), or russian (ru)",
            self.value
        )
    }
}

impl std::error::Error for ParseSynthesisLanguageError {}

impl FromStr for SynthesisLanguage {
    type Err = ParseSynthesisLanguageError;

    /// Accepts canonical names and two-letter ISO aliases, case-insensitively.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "chinese" | "zh" => Ok(Self::Chinese),
            "english" | "en" => Ok(Self::English),
            "german" | "de" => Ok(Self::German),
            "italian" | "it" => Ok(Self::Italian),
            "portuguese" | "pt" => Ok(Self::Portuguese),
            "spanish" | "es" => Ok(Self::Spanish),
            "japanese" | "ja" => Ok(Self::Japanese),
            "korean" | "ko" => Ok(Self::Korean),
            "french" | "fr" => Ok(Self::French),
            "russian" | "ru" => Ok(Self::Russian),
            _ => Err(ParseSynthesisLanguageError {
                value: value.to_owned(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_language_round_trips_through_its_canonical_name() {
        for language in SynthesisLanguage::ALL {
            assert_eq!(language.as_str().parse(), Ok(language));
            assert_eq!(language.to_string(), language.as_str());
        }
    }

    #[test]
    fn names_and_iso_aliases_are_case_insensitive() {
        for (alias, language) in [
            ("zh", SynthesisLanguage::Chinese),
            ("en", SynthesisLanguage::English),
            ("de", SynthesisLanguage::German),
            ("it", SynthesisLanguage::Italian),
            ("pt", SynthesisLanguage::Portuguese),
            ("es", SynthesisLanguage::Spanish),
            ("ja", SynthesisLanguage::Japanese),
            ("ko", SynthesisLanguage::Korean),
            ("fr", SynthesisLanguage::French),
            ("ru", SynthesisLanguage::Russian),
        ] {
            assert_eq!(alias.parse(), Ok(language));
            assert_eq!(
                format!(" {} ", alias.to_ascii_uppercase()).parse(),
                Ok(language)
            );
            assert_eq!(language.as_str().to_ascii_uppercase().parse(), Ok(language));
        }
        assert_eq!(" Auto ".parse(), Ok(SynthesisLanguage::Auto));
    }

    #[test]
    fn omitted_language_preserves_english_and_invalid_names_are_refused() {
        assert_eq!(SynthesisLanguage::default(), SynthesisLanguage::English);
        for invalid in ["", "unknown", "dutch", "en-US", "eng", "自动"] {
            let error = invalid
                .parse::<SynthesisLanguage>()
                .expect_err("unsupported language");
            assert!(error.to_string().contains("unsupported synthesis language"));
            assert!(error.to_string().contains("auto"));
        }
    }
}

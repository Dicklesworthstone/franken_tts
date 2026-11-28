//! Explicit, bounded command-line pronunciation overrides.
//!
//! Parsing keeps literal spacing and case. NFC matching and speech synthesis live
//! in the existing tokenizer path; this module needs no model or external crate.

use std::{fmt, str::FromStr};

pub(crate) const MAX_RULES: usize = 64;
const MAX_COMPONENT_BYTES: usize = 1_024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PronunciationOverride {
    pub(crate) surface: String,
    pub(crate) spoken: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PronunciationError(&'static str);

impl fmt::Display for PronunciationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for PronunciationError {}

impl FromStr for PronunciationOverride {
    type Err = PronunciationError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let (surface, spoken) = value.split_once('=').ok_or(PronunciationError(
            "--pronounce expects SURFACE=SPOKEN, for example GPU=gee pee you",
        ))?;
        if surface.trim().is_empty() || spoken.trim().is_empty() {
            return Err(PronunciationError(
                "--pronounce requires nonempty surface and spoken text",
            ));
        }
        if surface.len() > MAX_COMPONENT_BYTES || spoken.len() > MAX_COMPONENT_BYTES {
            return Err(PronunciationError(
                "each --pronounce surface and spoken replacement is limited to 1024 UTF-8 bytes",
            ));
        }
        Ok(Self {
            surface: surface.to_owned(),
            spoken: spoken.to_owned(),
        })
    }
}

/// Also call after NFC-normalizing surfaces, so equivalent Unicode spellings
/// cannot supply conflicting rules. Repeated identical surfaces are refused too.
pub(crate) fn validate_rules(rules: &[PronunciationOverride]) -> Result<(), PronunciationError> {
    if rules.len() > MAX_RULES {
        return Err(PronunciationError(
            "at most 64 --pronounce rules are supported per utterance",
        ));
    }
    for (index, rule) in rules.iter().enumerate() {
        if rules[..index]
            .iter()
            .any(|previous| previous.surface == rule.surface)
        {
            return Err(PronunciationError(
                "--pronounce surfaces must be unique after Unicode NFC normalization",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_literal_spacing_unicode_and_equals_in_spoken_text() {
        let rule: PronunciationOverride = " GPU =gee pee you ".parse().unwrap();
        assert_eq!(rule.surface, " GPU ");
        assert_eq!(rule.spoken, "gee pee you ");
        let rule: PronunciationOverride = "CUDA=coo=dah".parse().unwrap();
        assert_eq!(rule.spoken, "coo=dah");
        let rule: PronunciationOverride = "你好=您好".parse().unwrap();
        assert_eq!(rule.surface, "你好");
        assert_eq!(rule.spoken, "您好");
    }

    #[test]
    fn refuses_missing_separator_and_empty_or_blank_components() {
        for value in ["", "GPU", "=spoken", "surface=", " =spoken", "surface= \t"] {
            assert!(value.parse::<PronunciationOverride>().is_err(), "{value:?}");
        }
    }

    #[test]
    fn component_limits_count_utf8_bytes_and_accept_the_boundary() {
        let full = "é".repeat(MAX_COMPONENT_BYTES / 2);
        assert!(
            format!("{full}=spoken")
                .parse::<PronunciationOverride>()
                .is_ok()
        );
        assert!(
            format!("word={full}")
                .parse::<PronunciationOverride>()
                .is_ok()
        );
        assert!(
            format!("{full}x=spoken")
                .parse::<PronunciationOverride>()
                .is_err()
        );
        assert!(
            format!("word={full}x")
                .parse::<PronunciationOverride>()
                .is_err()
        );
    }

    #[test]
    fn rule_count_is_bounded_before_synthesis() {
        let mut rules: Vec<PronunciationOverride> = (0..MAX_RULES)
            .map(|index| format!("word{index}=spoken").parse().unwrap())
            .collect();
        assert!(validate_rules(&rules).is_ok());
        rules.push("extra=spoken".parse().unwrap());
        assert!(validate_rules(&rules).is_err());
        assert!(validate_rules(&[]).is_ok());
    }

    #[test]
    fn duplicate_surfaces_are_refused_without_folding_case() {
        let first: PronunciationOverride = "GPU=gee pee you".parse().unwrap();
        assert!(validate_rules(&[first.clone(), first.clone()]).is_err());
        assert!(validate_rules(&[first.clone(), "GPU=other".parse().unwrap()]).is_err());
        assert!(validate_rules(&[first, "gpu=lowercase".parse().unwrap()]).is_ok());
    }
}

//! Locale selection must reach real CLI preflight without loading a checkpoint or exposing text.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

const SOURCE: &str = "Invoice 101 costs $1.05 at 2.5%.";
const US_SPOKEN: &str =
    "Invoice one hundred one costs one dollar and five cents at two point five percent.";
const GB_SPOKEN: &str =
    "Invoice one hundred and one costs one dollar and five cents at two point five percent.";

struct Fixture {
    root: PathBuf,
    model: PathBuf,
    output: PathBuf,
    trace: PathBuf,
}

impl Fixture {
    fn new(label: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "ftts-test-text-locale-{label}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let model = root.join("unloadable.fttsq");
        // Preflight only resolves the path. Any accidental weight hydration must fail.
        fs::write(&model, b"this is deliberately not a model artifact").unwrap();
        Self {
            output: root.join("must-not-create-output").join("speech.wav"),
            trace: root.join("must-not-create-trace"),
            root,
            model,
        }
    }

    fn command(&self) -> Command {
        let mut command = cli();
        command
            .arg("--trace")
            .arg(&self.trace)
            .args(["say", "--robot", "--check", "--model"])
            .arg(&self.model)
            .arg("--output")
            .arg(&self.output);
        command
    }

    fn check(&self, text: &str, flags: &[&str], expected: &str) -> Vec<Value> {
        let result = self.command().arg(text).args(flags).output().unwrap();
        let records = self.receipts(result, text, expected);
        let admission = &event(&records, "check_complete")["admission"];
        assert_eq!(admission["text_bytes"], expected.len());
        assert_eq!(admission["text_characters"], expected.chars().count());
        assert_eq!(
            admission["estimated_prompt_tokens"],
            expected.chars().count(),
            "admission must budget the expanded text, not the original numerals"
        );
        assert!(
            admission["scope"].as_str().unwrap().contains("ESTIMATED"),
            "preflight must not claim it performed model tokenization"
        );
        records
    }

    fn receipts(&self, result: Output, source: &str, expected: &str) -> Vec<Value> {
        assert!(
            result.status.success(),
            "preflight must work with unhydratable weights: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(result.stderr.is_empty());
        let stdout = String::from_utf8(result.stdout).unwrap();
        assert!(
            !stdout.contains(source),
            "source text leaked into a receipt"
        );
        assert!(
            !stdout.contains(expected),
            "normalized speech leaked into a receipt"
        );
        let records: Vec<Value> = stdout
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        for record in &records {
            assert!(
                ftts_cli::validate_event(record).is_empty(),
                "receipt violates the advertised schema: {record}"
            );
        }
        let prepared = event(&records, "text_prepared");
        assert_eq!(prepared["char_count"], expected.chars().count());
        assert_eq!(prepared["trace_requested"], true);
        assert!(records.iter().all(|record| {
            record["event"] != "audio_chunk"
                && record["event"] != "frame"
                && !(record["event"] == "stage"
                    && matches!(
                        record["name"].as_str(),
                        Some("load" | "synthesis" | "output")
                    ))
        }));
        let complete = records.last().expect("preflight completion");
        assert_eq!(complete["event"], "run_complete");
        assert_eq!(complete["frames"], 0);
        assert_eq!(complete["audio_bytes"], 0);
        assert!(!self.output.parent().unwrap().exists());
        assert!(!self.trace.exists(), "--check must not create trace files");
        records
    }
}

fn cli() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_ftts"));
    for name in [
        "FTTS_PROFILE",
        "FTTS_PACKET_FRAMES",
        "FTTS_MATH_MODE",
        "FTTS_CANONICAL_NORM",
        "FTTS_MEMORY_BUDGET_MB",
        "FTTS_MAX_FRAMES",
        "FTTS_DEFAULT_VOICE",
    ] {
        command.env_remove(name);
    }
    command.stdin(Stdio::null());
    command
}

fn event<'a>(records: &'a [Value], name: &str) -> &'a Value {
    records
        .iter()
        .find(|record| record["event"] == name)
        .unwrap_or_else(|| panic!("missing {name} receipt"))
}

#[test]
fn numerals_remain_verbatim_until_a_text_locale_is_selected() {
    let fixture = Fixture::new("default");
    for mode in [
        None,
        Some("verbatim"),
        Some("conservative"),
        Some("locale-aware"),
    ] {
        let flags = mode.map_or_else(Vec::new, |mode| vec!["--normalize", mode]);
        let records = fixture.check(SOURCE, &flags, SOURCE);
        assert_eq!(
            event(&records, "text_prepared")["normalize"],
            mode.unwrap_or("verbatim")
        );
    }
}

#[test]
fn locale_preflight_budgets_spoken_text_and_keeps_receipts_private() {
    let fixture = Fixture::new("regional");
    for (locale, expected) in [("en-US", US_SPOKEN), ("EN-gb", GB_SPOKEN)] {
        let records = fixture.check(
            SOURCE,
            &[
                "--normalize",
                "locale-aware",
                "--text-locale",
                locale,
                "--language",
                "french",
            ],
            expected,
        );
        assert_eq!(
            event(&records, "text_prepared")["normalize"],
            "locale-aware"
        );
        assert_eq!(
            event(&records, "check_complete")["normalization_trace_requested"],
            true
        );
        assert!(expected.chars().count() > SOURCE.chars().count());
    }
}

#[test]
fn literal_pronunciation_replacements_are_not_expanded_again() {
    let fixture = Fixture::new("literal");
    fixture.check(
        SOURCE,
        &[
            "--normalize",
            "locale-aware",
            "--text-locale",
            "en-GB",
            "--pronounce",
            "101=literal 202",
            "--pronounce",
            "202=WRONG",
        ],
        "Invoice literal 202 costs one dollar and five cents at two point five percent.",
    );
}

#[test]
fn document_locale_normalization_precedes_chunking_and_preserves_literal_replacements() {
    let fixture = Fixture::new("document");
    // The explicit phrase crosses the first 32-character boundary in the source.
    let prefix = format!("{} ", "文".repeat(30));
    let source = format!("{prefix}101 costs $1.05 at 2.5%.\n\n").repeat(3);
    let expected =
        format!("{prefix}literal 202 one dollar and five cents at two point five percent.\n\n")
            .repeat(3);
    let input = fixture.root.join("document.txt");
    fs::write(&input, &source).unwrap();
    let result = fixture
        .command()
        .args([
            "--normalize",
            "locale-aware",
            "--text-locale",
            "en-GB",
            "--document",
            "--chunk-chars",
            "32",
            "--pronounce",
            "101 costs=literal 202",
            "--pronounce",
            "202=WRONG",
            "--file",
        ])
        .arg(&input)
        .output()
        .unwrap();
    let records = fixture.receipts(result, &source, &expected);
    let admission = &event(&records, "check_complete")["admission"];
    assert_eq!(admission["status"], "accepted");
    let document = &admission["document"];
    assert_eq!(document["text_bytes"], expected.len());
    assert_eq!(document["text_characters"], expected.chars().count());
    assert_eq!(document["chunk_characters"], 32);
    assert!(document["chunks"].as_u64().unwrap() > 3);
    assert_eq!(document["normalization"], "once before segmentation");
}

#[test]
fn invalid_locale_options_fail_before_input_model_or_output_access() {
    let fixture = Fixture::new("refusals");
    for surface in ["say", "document", "make-video"] {
        for (mode, locale) in [
            (None, "en-US"),
            (Some("verbatim"), "en-GB"),
            (Some("conservative"), "en-US"),
            (Some("locale-aware"), "fr-FR"),
        ] {
            let mut command = cli();
            if let Some(mode) = mode {
                command.args(["--normalize", mode]);
            }
            command.arg(if surface == "document" {
                "say"
            } else {
                surface
            });
            if surface != "make-video" {
                command.args(["--robot", "--check"]);
            }
            if surface == "document" {
                command.arg("--document");
            }
            let output_path = fixture.output.with_extension(if surface == "make-video" {
                "y4m"
            } else {
                "wav"
            });
            let result = command
                .args(["--text-locale", locale, "--file"])
                .arg(fixture.root.join("must-not-read.txt"))
                .arg("--model")
                .arg(fixture.root.join("must-not-load.fttsq"))
                .arg("--output")
                .arg(&output_path)
                .output()
                .unwrap();
            let stderr = String::from_utf8(result.stderr).unwrap();
            assert_eq!(
                result.status.code(),
                Some(2),
                "{surface} {mode:?}: {stderr}"
            );
            assert!(stderr.contains("--text-locale"), "{stderr}");
            assert!(
                result.stdout.is_empty(),
                "usage refusal must precede run_start"
            );
            assert!(!output_path.parent().unwrap().exists());
        }
    }
}

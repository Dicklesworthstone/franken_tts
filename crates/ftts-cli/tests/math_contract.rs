//! Process-level checks: CLI settings must select the actual kernel arithmetic route.
//! Each mode owns a fresh process because the route and loaded model caches are process-wide.

use std::process::Command;

use serde_json::Value;

fn active_math(binary: &str, arguments: &[&str], environment: &[(&str, &str)]) -> String {
    let mut command = Command::new(binary);
    command
        .args(arguments)
        .env_remove("FTTS_PROFILE")
        .env_remove("FTTS_PACKET_FRAMES")
        .env_remove("FTTS_MATH_MODE")
        .env_remove("FTTS_CANONICAL_NORM");
    for (key, value) in environment {
        command.env(key, value);
    }
    let output = command.output().expect("start the actual CLI");
    assert!(
        output.status.success(),
        "{arguments:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let reply: Value = serde_json::from_slice(&output.stdout).expect("backends JSON");
    assert_eq!(reply["event"], "backends");
    let violations = ftts_cli::validate_event(&reply);
    assert!(
        violations.is_empty(),
        "actual backends output violates its schema: {violations:?}"
    );
    reply["kernel_plan"]["math_mode"]
        .as_str()
        .expect("observed kernel arithmetic route")
        .to_owned()
}

#[test]
fn both_entrypoints_apply_explicit_math_before_kernel_initialization() {
    for binary in [
        env!("CARGO_BIN_EXE_ftts"),
        env!("CARGO_BIN_EXE_franken_tts"),
    ] {
        for mode in ["strict", "fast"] {
            for arguments in [
                vec!["--math-mode", mode, "robot", "backends"],
                vec!["robot", "backends", "--math-mode", mode],
            ] {
                assert_eq!(active_math(binary, &arguments, &[]), mode);
            }
        }
    }
}

#[test]
fn strict_profile_and_environment_reach_the_kernels() {
    let binary = env!("CARGO_BIN_EXE_ftts");
    assert_eq!(active_math(binary, &["robot", "backends"], &[]), "fast");
    assert_eq!(
        active_math(binary, &["--profile", "strict", "robot", "backends"], &[]),
        "strict"
    );
    for variable in ["FTTS_PROFILE", "FTTS_MATH_MODE"] {
        assert_eq!(
            active_math(binary, &["robot", "backends"], &[(variable, "strict")]),
            "strict"
        );
    }
    assert_eq!(
        active_math(
            binary,
            &["--math-mode", "fast", "robot", "backends"],
            &[("FTTS_PROFILE", "strict"), ("FTTS_MATH_MODE", "strict")],
        ),
        "fast"
    );
}

#[test]
fn legacy_restoration_switch_reports_the_arithmetic_it_forces() {
    assert_eq!(
        active_math(
            env!("CARGO_BIN_EXE_ftts"),
            &["--math-mode", "fast", "robot", "backends"],
            &[("FTTS_CANONICAL_NORM", "1")],
        ),
        "strict"
    );
}

#[test]
fn explicit_math_mode_overrides_an_invalid_inherited_mode() {
    assert_eq!(
        active_math(
            env!("CARGO_BIN_EXE_ftts"),
            &["--math-mode", "fast", "robot", "backends"],
            &[("FTTS_MATH_MODE", "invalid")],
        ),
        "fast"
    );
}

#[test]
fn invalid_math_keeps_raw_synthesis_errors_on_the_ndjson_contract() {
    let output = Command::new(env!("CARGO_BIN_EXE_ftts"))
        .args([
            "say",
            "--robot",
            "--stream",
            "raw",
            "--model",
            "must-not-read",
            "Hello.",
        ])
        .env_remove("FTTS_PROFILE")
        .env_remove("FTTS_PACKET_FRAMES")
        .env_remove("FTTS_CANONICAL_NORM")
        .env("FTTS_MATH_MODE", "invalid")
        .output()
        .expect("start actual CLI");
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty(), "a refused run must emit no PCM");
    let stderr = String::from_utf8(output.stderr).unwrap();
    let events: Vec<Value> = stderr
        .lines()
        .map(|line| serde_json::from_str(line).expect("stderr must remain NDJSON"))
        .collect();
    assert!(!events.is_empty());
    assert!(
        events
            .iter()
            .any(|event| { event["event"] == "run_error" && event["exit_code"] == 2 })
    );
}

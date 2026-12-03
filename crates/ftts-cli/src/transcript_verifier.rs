//! Explicitly selected local transcript verifier: one JSON request on stdin, one response on
//! stdout. No shell interprets paths/text. Selected excerpts use a bounded, private WAV that
//! is removed after the helper finishes; ordinary requests read the original recording.
//! Input, stdout, stderr and process exit all share one deadline and cancellation check.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use ftts_core::transcript::{VERIFIER_SCHEMA_VERSION, VerifierRequest, VerifierResponse};

const MAX_REQUEST_BYTES: usize = 512 * 1024;
const MAX_RESPONSE_BYTES: usize = 256 * 1024;
const MAX_STDERR_BYTES: usize = 16 * 1024;

/// The recognizer must hear precisely the selected PCM, not the rest of the source recording.
/// Float WAV preserves those samples without quantization, resampling, or another decoder.
pub(crate) struct TemporaryReference {
    path: PathBuf,
}

impl TemporaryReference {
    pub(crate) fn from_pcm(pcm: &[f32]) -> Result<Self, String> {
        // Discovery currently selects six or three seconds. Keep this allocation bounded even
        // if a future caller accidentally supplies a whole recording instead of its excerpt.
        Self::with_duration_limit(pcm, 12)
    }

    /// Whole-recording audition controls use the same bound as the enrollment encoders.
    pub(crate) fn from_enrollment_pcm(pcm: &[f32]) -> Result<Self, String> {
        Self::with_duration_limit(pcm, ftts_model_qwen::enrollment::MAX_REFERENCE_SECONDS)
    }

    fn with_duration_limit(pcm: &[f32], max_seconds: usize) -> Result<Self, String> {
        if pcm.is_empty() || pcm.len() > max_seconds * 24_000 {
            return Err(format!(
                "selected reference must contain at most {max_seconds} seconds of audio"
            ));
        }
        let wav = ftts_core::audio::encode_reference_wav(pcm, 24_000)
            .map_err(|error| format!("cannot encode selected reference: {error}"))?;
        let dir = crate::synth::private_staging_dir().map_err(|error| {
            format!("cannot create selected-reference staging directory: {error}")
        })?;
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        for _ in 0..64 {
            let path = dir.join(format!(
                "ftts-transcribe-{}-{}.wav",
                std::process::id(),
                SEQUENCE.fetch_add(1, Ordering::Relaxed)
            ));
            let mut options = std::fs::OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            let mut file = match options.open(&path) {
                Ok(file) => file,
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => {
                    return Err(format!("cannot stage selected reference: {error}"));
                }
            };
            // Own cleanup immediately after exclusive creation, including partial writes.
            let reference = Self { path };
            let written = file.write_all(&wav);
            // Windows also needs the handle closed before the guard can remove the file.
            drop(file);
            written.map_err(|error| format!("cannot write selected reference: {error}"))?;
            return Ok(reference);
        }
        Err("cannot reserve a unique selected-reference staging file".to_owned())
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TemporaryReference {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

struct VerifierChild(Child);

impl Drop for VerifierChild {
    fn drop(&mut self) {
        // Settle the direct helper on every early return. Helpers own their subprocesses and
        // must not leave inherited pipes open; this is not process-tree containment.
        if !matches!(self.0.try_wait(), Ok(Some(_))) {
            let _ = self.0.kill();
        }
        let _ = self.0.wait();
    }
}

enum PipeResult {
    Input(io::Result<()>),
    Output(io::Result<Vec<u8>>),
    Error(io::Result<Vec<u8>>),
}

fn read_bounded(reader: impl Read, limit: usize, stream: &str) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    reader.take(limit as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("verifier {stream} exceeds {limit} bytes"),
        ));
    }
    Ok(bytes)
}

pub(crate) fn verify(
    executable: &Path,
    request: &VerifierRequest,
    timeout: Duration,
    cancelled: &dyn Fn() -> bool,
) -> Result<VerifierResponse, String> {
    let checkpoint = || {
        if cancelled() {
            Err("transcript verification cancelled".to_owned())
        } else {
            Ok(())
        }
    };
    checkpoint()?;
    if timeout.is_zero() {
        return Err("verifier timeout must be positive".to_owned());
    }
    let mut input = serde_json::to_vec(request)
        .map_err(|error| format!("cannot serialize verifier request: {error}"))?;
    input.push(b'\n');
    if input.len() > MAX_REQUEST_BYTES {
        return Err(format!(
            "verifier request exceeds {MAX_REQUEST_BYTES} bytes"
        ));
    }
    checkpoint()?;
    let started = Instant::now();
    let child = Command::new(executable)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| format!("cannot start verifier {}: {error}", executable.display()))?;
    let mut child = VerifierChild(child);
    let mut stdin = child
        .0
        .stdin
        .take()
        .ok_or("verifier stdin is unavailable")?;
    let stdout = child
        .0
        .stdout
        .take()
        .ok_or("verifier stdout is unavailable")?;
    let stderr = child
        .0
        .stderr
        .take()
        .ok_or("verifier stderr is unavailable")?;
    let (tx, rx) = mpsc::sync_channel(3);
    let input_tx = tx.clone();
    std::thread::Builder::new()
        .name("ftts-verifier-input".to_owned())
        .spawn(move || {
            let result = stdin.write_all(&input);
            drop(stdin);
            let _ = input_tx.send(PipeResult::Input(result));
        })
        .map_err(|error| format!("cannot start verifier input writer: {error}"))?;
    let output_tx = tx.clone();
    std::thread::Builder::new()
        .name("ftts-verifier-output".to_owned())
        .spawn(move || {
            let _ = output_tx.send(PipeResult::Output(read_bounded(
                stdout,
                MAX_RESPONSE_BYTES,
                "stdout",
            )));
        })
        .map_err(|error| format!("cannot start verifier output reader: {error}"))?;
    std::thread::Builder::new()
        .name("ftts-verifier-error".to_owned())
        .spawn(move || {
            let _ = tx.send(PipeResult::Error(read_bounded(
                stderr,
                MAX_STDERR_BYTES,
                "stderr",
            )));
        })
        .map_err(|error| format!("cannot start verifier error reader: {error}"))?;

    let mut input_done = false;
    let mut output = None;
    let mut diagnostic = None;
    let mut status = None;
    loop {
        checkpoint()?;
        if started.elapsed() >= timeout {
            return Err(format!(
                "verifier exceeded its {} ms deadline",
                timeout.as_millis()
            ));
        }
        if status.is_none() {
            status = child
                .0
                .try_wait()
                .map_err(|error| format!("cannot observe verifier exit: {error}"))?;
        }
        if input_done && output.is_some() && diagnostic.is_some() && status.is_some() {
            break;
        }
        let wait = timeout
            .saturating_sub(started.elapsed())
            .min(Duration::from_millis(10));
        match rx.recv_timeout(wait) {
            Ok(PipeResult::Input(result)) => {
                result.map_err(|error| format!("cannot send verifier request: {error}"))?;
                input_done = true;
            }
            Ok(PipeResult::Output(result)) => {
                output = Some(result.map_err(|error| error.to_string())?);
            }
            Ok(PipeResult::Error(result)) => {
                diagnostic = Some(result.map_err(|error| error.to_string())?);
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                if !(input_done && output.is_some() && diagnostic.is_some()) {
                    return Err(
                        "verifier pipe worker stopped before completing its stream".to_owned()
                    );
                }
                std::thread::sleep(wait);
            }
        }
    }
    let status = status.ok_or("verifier did not report an exit status")?;
    if !status.success() {
        return Err(format!(
            "verifier failed ({status}): {}",
            String::from_utf8_lossy(diagnostic.as_deref().unwrap_or_default()).trim()
        ));
    }
    let response: VerifierResponse = serde_json::from_slice(output.as_deref().unwrap_or_default())
        .map_err(|error| format!("invalid verifier JSON response: {error}"))?;
    if response.schema_version != VERIFIER_SCHEMA_VERSION {
        return Err(format!(
            "unsupported verifier schema_version {}; expected {VERIFIER_SCHEMA_VERSION}",
            response.schema_version
        ));
    }
    checkpoint()?;
    Ok(response)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn selected_reference_is_private_lossless_bounded_and_removed_on_drop() {
        let pcm = [0.0, -0.0, f32::MIN_POSITIVE, -0.987_654_3, 1.01];
        let reference = TemporaryReference::from_pcm(&pcm).unwrap();
        let path = reference.path().to_owned();
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let decoded = crate::synth::decode_reference_audio(&path).unwrap();
        assert_eq!(
            decoded
                .iter()
                .map(|sample| sample.to_bits())
                .collect::<Vec<_>>(),
            pcm.iter()
                .map(|sample| sample.to_bits())
                .collect::<Vec<_>>()
        );
        drop(reference);
        assert!(!path.exists());
        assert!(TemporaryReference::from_pcm(&[]).is_err());
        assert!(TemporaryReference::from_pcm(&[f32::NAN]).is_err());
        assert!(TemporaryReference::from_pcm(&vec![0.0; 12 * 24_000 + 1]).is_err());
    }

    #[test]
    fn whole_reference_staging_obeys_the_encoder_duration_bound() {
        let pcm = vec![0.125; 13 * 24_000];
        assert!(TemporaryReference::from_pcm(&pcm).is_err());
        let reference = TemporaryReference::from_enrollment_pcm(&pcm).unwrap();
        let path = reference.path().to_owned();
        assert_eq!(crate::synth::decode_reference_audio(&path).unwrap(), pcm);
        drop(reference);
        assert!(!path.exists());
        let max_samples = ftts_model_qwen::enrollment::limits(false).max_samples;
        assert!(TemporaryReference::from_enrollment_pcm(&vec![0.0; max_samples + 1]).is_err());
    }

    fn request() -> VerifierRequest {
        VerifierRequest {
            schema_version: VERIFIER_SCHEMA_VERSION,
            audio_path: "/a recording/with $shell; characters.wav".to_owned(),
            sample_rate_hz: 24_000,
            sample_count: 72_000,
            transcript: "Please call Stella.".to_owned(),
            language: None,
        }
    }

    fn companion(body: &str) -> PathBuf {
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "ftts-verifier-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("verifier with spaces;literal");
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
        path
    }

    #[test]
    fn verifier_reads_one_request_and_returns_a_versioned_response() {
        let path = companion(concat!(
            "IFS= read -r request || exit 9\n",
            "case \"$request\" in *'Please call Stella.'*) ;; *) exit 10 ;; esac\n",
            "printf '%s\\n' '{\"schema_version\":1,\"recognized_transcript\":\"Please call Stella.\",\"confidence\":0.99}'"
        ));
        let response = verify(&path, &request(), Duration::from_secs(3), &|| false).unwrap();
        assert_eq!(response.recognized_transcript, "Please call Stella.");
    }

    #[test]
    fn pre_cancelled_verification_never_starts_the_helper() {
        let error = verify(
            Path::new("/definitely/missing/verifier"),
            &request(),
            Duration::from_secs(30),
            &|| true,
        )
        .unwrap_err();
        assert_eq!(error, "transcript verification cancelled");
    }

    #[test]
    fn cancellation_settles_blocked_input_and_a_helper_waiting_to_exit() {
        for body in [
            concat!(
                "printf '%s' \"$$\" > \"$0.pid\"\n",
                "printf ready > \"$0.ready\"\nwhile :; do :; done",
            ),
            concat!(
                "printf '%s' \"$$\" > \"$0.pid\"\n",
                "cat >/dev/null\n",
                "printf '%s\\n' '{\"schema_version\":1,\"recognized_transcript\":\"Please call Stella.\",\"confidence\":0.99}'\n",
                "exec 1>&- 2>&-\n",
                "printf ready > \"$0.ready\"\nwhile :; do :; done",
            ),
        ] {
            let path = companion(body);
            let ready_path = path.with_extension("ready");
            let mut request = request();
            request.transcript = "word ".repeat(30_000);
            let started = Instant::now();
            let ready_at = std::cell::Cell::<Option<Instant>>::new(None);
            let cancelled_at = std::cell::Cell::<Option<Instant>>::new(None);
            let error = verify(&path, &request, Duration::from_secs(30), &|| {
                if ready_at.get().is_none()
                    && std::fs::read_to_string(&ready_path).is_ok_and(|text| text == "ready")
                {
                    ready_at.set(Some(Instant::now()));
                }
                let cancel = ready_at
                    .get()
                    .is_some_and(|ready| ready.elapsed() >= Duration::from_millis(150))
                    || started.elapsed() >= Duration::from_secs(5);
                if cancel && cancelled_at.get().is_none() {
                    cancelled_at.set(Some(Instant::now()));
                }
                cancel
            })
            .unwrap_err();
            assert_eq!(error, "transcript verification cancelled");
            assert!(
                ready_at.get().is_some(),
                "verifier did not publish its readiness marker before the watchdog"
            );
            assert!(cancelled_at.get().unwrap().elapsed() < Duration::from_secs(3));
            let pid = std::fs::read_to_string(path.with_extension("pid")).unwrap();
            let alive = Command::new("sh")
                .args([
                    "-c",
                    "kill -0 \"$1\" 2>/dev/null",
                    "ftts-verifier-test",
                    &pid,
                ])
                .status()
                .unwrap();
            assert!(!alive.success(), "cancelled verifier {pid} is still alive");
        }
    }

    #[test]
    fn verifier_rejects_malformed_versioned_and_failed_responses() {
        for body in [
            "cat >/dev/null\nprintf not-json",
            "cat >/dev/null\nprintf '%s' '{\"schema_version\":99,\"recognized_transcript\":\"hello\",\"confidence\":0.99}'",
            "cat >/dev/null\nprintf '%s' '{\"schema_version\":1,\"confidence\":0.99}'",
            "cat >/dev/null\nprintf 'recognizer unavailable' >&2\nexit 7",
        ] {
            assert!(
                verify(
                    &companion(body),
                    &request(),
                    Duration::from_secs(3),
                    &|| false
                )
                .is_err()
            );
        }
    }

    #[test]
    fn verifier_deadline_includes_a_child_that_never_reads_stdin() {
        let mut request = request();
        request.transcript = "word ".repeat(12_000);
        let started = Instant::now();
        let error = verify(
            &companion("while :; do :; done"),
            &request,
            Duration::from_millis(100),
            &|| false,
        )
        .unwrap_err();
        assert!(error.contains("deadline"), "{error}");
        assert!(started.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn valid_response_and_closed_pipes_still_require_the_helper_to_exit() {
        let path = companion(concat!(
            "cat >/dev/null\n",
            "printf '%s\\n' '{\"schema_version\":1,\"recognized_transcript\":\"Please call Stella.\",\"confidence\":0.99}'\n",
            "exec 1>&- 2>&-\n",
            "while :; do :; done"
        ));
        let started = Instant::now();
        let error = verify(&path, &request(), Duration::from_millis(100), &|| false).unwrap_err();
        assert!(error.contains("deadline"), "{error}");
        assert!(started.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn oversized_requests_are_rejected_before_starting_a_helper() {
        let mut request = request();
        request.transcript = "x".repeat(MAX_REQUEST_BYTES + 1);
        let error = verify(
            Path::new("/definitely/missing/verifier"),
            &request,
            Duration::from_secs(3),
            &|| false,
        )
        .unwrap_err();
        assert!(error.contains("request exceeds"), "{error}");
        assert!(!error.contains("cannot start"), "{error}");
    }

    #[test]
    fn verifier_output_and_diagnostics_have_independent_bounds() {
        for (body, stream) in [
            ("cat >/dev/null\nprintf '%300000s' x", "stdout"),
            ("cat >/dev/null\nprintf '%20000s' x >&2", "stderr"),
        ] {
            let error = verify(
                &companion(body),
                &request(),
                Duration::from_secs(3),
                &|| false,
            )
            .unwrap_err();
            assert!(
                error.contains(stream) && error.contains("exceeds"),
                "{error}"
            );
        }
    }
}

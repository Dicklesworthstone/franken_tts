//! Exercise the real raw-output CLI with a registered loopback resident and no checkpoint.
use serde_json::{Value, json};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::process::{Command, Output, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const SAMPLES_PER_FRAME: usize = 1_920;
const FIRST_FRAMES: usize = 2;
const DEADLINE: Duration = Duration::from_secs(15);
const TEXT: &str = "Warm speakers stream.";
const TOKEN: &str = "fake-resident-transport-test";

fn receive_request(listener: TcpListener) -> (TcpStream, Value) {
    listener.set_nonblocking(true).unwrap();
    let deadline = Instant::now() + DEADLINE;
    let stream = loop {
        match listener.accept() {
            Ok((stream, _)) => break stream,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline => {
                thread::sleep(Duration::from_millis(10));
            }
            Err(e) => panic!("CLI failed to connect to registered resident: {e}"),
        }
    };
    stream.set_nonblocking(false).unwrap();
    stream.set_read_timeout(Some(DEADLINE)).unwrap();
    stream.set_write_timeout(Some(DEADLINE)).unwrap();
    let mut request = String::new();
    BufReader::new(&stream).read_line(&mut request).unwrap();
    (stream, serde_json::from_str(&request).unwrap())
}

fn write_line(stream: &mut TcpStream, value: Value) {
    writeln!(stream, "{value}").unwrap();
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Ending {
    Clean,
    Truncated,
    Capped,
}

fn run_case(file: Option<&str>, ending: Ending) -> (Output, Vec<u8>, Vec<Value>) {
    run_case_with_math_mode(file, ending, "fast")
}

fn run_case_with_math_mode(
    file: Option<&str>,
    ending: Ending,
    math_mode: &'static str,
) -> (Output, Vec<u8>, Vec<Value>) {
    let root = std::env::temp_dir().join(format!(
        "ftts-test-resident-output-{ending:?}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let model = root.join("model");
    let state = root.join("state");
    fs::create_dir_all(model.join("speech_tokenizer")).unwrap();
    fs::create_dir_all(&state).unwrap();
    for name in [
        "model.safetensors",
        "speech_tokenizer/model.safetensors",
        "vocab.json",
        "merges.txt",
        "tokenizer_config.json",
    ] {
        // These pass bundle discovery but cannot hydrate an inline model.
        fs::write(model.join(name), []).unwrap();
    }
    let voice = model.join("speaker.spk");
    fs::write(&voice, 0.25_f32.to_le_bytes().repeat(1024)).unwrap();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let canonical = model.canonicalize().unwrap();
    let digest = canonical
        .to_string_lossy()
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        });
    fs::write(
        state.join(format!(
            "resident-{digest:016x}{}.json",
            if math_mode == "strict" { "-strict" } else { "" }
        )),
        json!({
            "token": TOKEN, "port": listener.local_addr().unwrap().port()
        })
        .to_string(),
    )
    .unwrap();

    let requested = file.map(|name| root.join(name));
    let staged = file.map(|name| {
        if name.ends_with(".wav") {
            root.join(name)
        } else {
            root.join(format!("{name}.ftts-staging.wav"))
        }
    });
    let mut command = Command::new(env!("CARGO_BIN_EXE_ftts"));
    command.args(["--math-mode", math_mode]);
    if let Some(path) = &requested {
        command.arg("say").arg("--output").arg(path);
    } else {
        command.args(["say", "--stream", "raw"]);
    }
    let mut child = command
        .args([
            "--robot",
            "--packet-frames",
            "2",
            "--seed",
            "37",
            "--language",
            "english",
            "--model",
        ])
        .arg(&model)
        .arg("--voice")
        .arg(&voice)
        .arg(TEXT)
        .env("FTTS_RESIDENT_DIR", state)
        .env_remove("FTTS_CANONICAL_NORM")
        .env_remove("FTTS_MATH_MODE")
        .env("FTTS_NO_RESIDENT", "0")
        .env("FTTS_TRIM_TAIL", "0")
        .env("FTTS_RESIDENT_SPAWN_WAIT_SECS", "1")
        .env("FTTS_RESIDENT_CLIENT_TIMEOUT_SECS", "10")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let (observed_tx, observed_rx) = mpsc::channel();
    let watch = staged.clone();
    let consumer = thread::spawn(move || {
        if let Some(wav) = watch {
            let mut reader = BufReader::new(stdout);
            let mut events = Vec::new();
            let mut chunk = false;
            let mut progress = false;
            while !chunk || !progress {
                let start = events.len();
                assert!(reader.read_until(b'\n', &mut events).unwrap() != 0);
                let record: Value = serde_json::from_slice(&events[start..]).unwrap();
                chunk |= record["event"] == "audio_chunk";
                progress |= record["event"] == "frame";
            }
            // With trimming disabled, the first packet must already be on disk.
            assert_eq!(
                fs::read(wav).unwrap()[44..],
                i16::MAX
                    .to_le_bytes()
                    .repeat(FIRST_FRAMES * SAMPLES_PER_FRAME)
            );
            observed_tx.send(()).unwrap();
            reader.read_to_end(&mut events).unwrap();
            return events;
        }
        let mut pcm = vec![0; FIRST_FRAMES * SAMPLES_PER_FRAME * 2];
        stdout
            .read_exact(&mut pcm)
            .expect("first packet must be flushed before the resident can reply again");
        observed_tx.send(()).unwrap();
        stdout.read_to_end(&mut pcm).unwrap();
        pcm
    });
    let server = thread::spawn(move || {
        let (mut stream, request) = receive_request(listener);
        assert_eq!(request["op"], "synthesize");
        assert_eq!(request["token"], TOKEN);
        assert_eq!(request["text"], TEXT);
        assert_eq!(request["language"], "english");
        assert_eq!(request["math_mode"], math_mode);
        assert_eq!(request["seed"], 37);
        assert_eq!(request["stream_frames"], FIRST_FRAMES);
        assert_eq!(request["speaker"].as_array().unwrap().len(), 1024);
        write_line(
            &mut stream,
            json!({"stream": true, "language": "english", "math_mode": math_mode}),
        );
        write_line(&mut stream, json!({"packet_frames": FIRST_FRAMES}));
        stream
            .write_all(
                &1.0_f32
                    .to_le_bytes()
                    .repeat(FIRST_FRAMES * SAMPLES_PER_FRAME),
            )
            .unwrap();
        observed_rx
            .recv_timeout(DEADLINE)
            .expect("CLI buffered the first packet waiting for more audio or the terminal header");
        write_line(&mut stream, json!({"packet_frames": 1}));
        if ending == Ending::Truncated {
            stream.write_all(&(-1.0_f32).to_le_bytes()).unwrap();
            return;
        }
        stream
            .write_all(&(-1.0_f32).to_le_bytes().repeat(SAMPLES_PER_FRAME))
            .unwrap();
        write_line(
            &mut stream,
            json!({"ok": true, "language": "english", "math_mode": math_mode, "frames": 3,
            "samples": 3*SAMPLES_PER_FRAME, "stop_reason": (if ending == Ending::Capped {"frame_cap_reached"} else {"end_of_speech"}),
            "frame_limit": (if ending == Ending::Capped {3} else {32}), "prepared_token_count": 5}),
        );
    });
    let output = child.wait_with_output().unwrap();
    let stderr = String::from_utf8(output.stderr.clone()).unwrap();
    server
        .join()
        .unwrap_or_else(|_| panic!("resident exchange failed; stderr: {stderr}"));
    let stdout = consumer.join().unwrap();
    let (pcm, diagnostics) = match staged {
        None => (stdout, stderr),
        Some(wav) => {
            let bytes = fs::read(&wav).unwrap();
            assert_eq!(&bytes[..4], b"RIFF");
            assert_eq!(
                u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize,
                bytes.len() - 8
            );
            assert_eq!(
                u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize,
                bytes.len() - 44
            );
            if Some(&wav) != requested.as_ref() {
                assert!(
                    !requested.unwrap().exists(),
                    "incomplete staged WAV must not be converted"
                );
                assert!(stderr.contains(&wav.display().to_string()), "{stderr}");
            }
            (
                bytes[44..].to_vec(),
                String::from_utf8(stdout).unwrap() + &stderr,
            )
        }
    };
    let events = diagnostics
        .lines()
        .map(|line| {
            serde_json::from_str(line)
                .unwrap_or_else(|e| panic!("invalid robot event ({e}): {line}"))
        })
        .collect();
    (output, pcm, events)
}

#[test]
fn strict_math_stream_uses_its_own_resident_and_preserves_the_contract() {
    let (output, pcm, events) = run_case_with_math_mode(None, Ending::Clean, "strict");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(pcm.len(), 3 * SAMPLES_PER_FRAME * 2);
    assert!(
        events.iter().any(|e| {
            e["event"] == "stage" && e["name"] == "resident-hit" && e["state"] == "end"
        })
    );
}

#[test]
fn warm_stream_flushes_the_first_packet_before_accepting_more_audio() {
    let (output, pcm, events) = run_case(None, Ending::Clean);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut expected = i16::MAX
        .to_le_bytes()
        .repeat(FIRST_FRAMES * SAMPLES_PER_FRAME);
    expected.extend((-i16::MAX).to_le_bytes().repeat(SAMPLES_PER_FRAME));
    assert_eq!(pcm, expected);
    assert!(
        events
            .iter()
            .any(|e| e["event"] == "stage" && e["name"] == "resident-hit" && e["state"] == "end")
    );
    let chunks: Vec<_> = events
        .iter()
        .filter(|e| e["event"] == "audio_chunk")
        .collect();
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0]["byte_offset"], 0);
    assert_eq!(chunks[0]["packet_frames"], "2");
    assert_eq!(
        chunks[1]["byte_offset"],
        FIRST_FRAMES * SAMPLES_PER_FRAME * 2
    );
    assert_eq!(chunks[1]["packet_frames"], "1");
    let last = events.last().unwrap();
    assert_eq!(last["event"], "run_complete");
    assert_eq!(last["frames"], 3);
    assert_eq!(last["samples"], 3 * SAMPLES_PER_FRAME);
    assert_eq!(last["audio_bytes"], pcm.len());
    assert_eq!(last["prepared_token_count"], 5);
}

#[test]
fn truncated_warm_packet_preserves_only_the_committed_prefix_and_reports_failure() {
    let (output, pcm, events) = run_case(None, Ending::Truncated);
    assert!(!output.status.success());
    assert!(
        !events
            .iter()
            .any(|e| e["event"] == "stage" && e["name"] == "resident-miss")
    );
    assert_eq!(
        pcm,
        i16::MAX
            .to_le_bytes()
            .repeat(FIRST_FRAMES * SAMPLES_PER_FRAME)
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| e["event"] == "audio_chunk")
            .count(),
        1
    );
    assert_eq!(
        events.iter().filter(|e| e["event"] == "run_error").count(),
        1
    );
    assert!(!events.iter().any(|e| e["event"] == "run_complete"));
    let last = events.last().unwrap();
    assert_eq!(last["event"], "run_error");
    assert!(
        last["message"].as_str().unwrap().contains("resident"),
        "{last}"
    );
}

#[test]
fn warm_file_reports_audio_and_progress_before_the_resident_finishes() {
    let (out, pcm, events) = run_case(Some("out.wav"), Ending::Clean);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(pcm.len(), 3 * SAMPLES_PER_FRAME * 2);
    assert_eq!(events.last().unwrap()["audio_bytes"], pcm.len());
}

#[test]
fn interrupted_file_requests_keep_a_valid_staged_wav_and_skip_the_encoder() {
    for (ending, frames, exit_code) in [(Ending::Truncated, 2, 1), (Ending::Capped, 3, 5)] {
        let (out, pcm, events) = run_case(Some("out.mp3"), ending);
        assert_eq!(
            out.status.code(),
            Some(exit_code),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(pcm.len(), frames * SAMPLES_PER_FRAME * 2);
        assert_eq!(events.last().unwrap()["event"], "run_error");
    }
}

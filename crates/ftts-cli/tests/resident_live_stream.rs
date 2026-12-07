//! Exercise real CLI delivery with a registered loopback resident and no checkpoint.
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

struct Fixture {
    root: std::path::PathBuf,
    model: std::path::PathBuf,
    state: std::path::PathBuf,
    voice: std::path::PathBuf,
    listener: TcpListener,
}

fn register_fixture(label: &str, math_mode: &str) -> Fixture {
    register_fixture_with_batch(label, math_mode, 1)
}

fn register_fixture_with_batch(label: &str, math_mode: &str, batch_max: usize) -> Fixture {
    let root = std::env::temp_dir().join(format!(
        "ftts-test-resident-output-{label}-{}-{}",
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
            "resident-{digest:016x}{}{}.json",
            if math_mode == "strict" { "-strict" } else { "" },
            if batch_max > 1 {
                format!("-batch{batch_max}")
            } else {
                String::new()
            }
        )),
        json!({
            "token": TOKEN, "port": listener.local_addr().unwrap().port()
        })
        .to_string(),
    )
    .unwrap();

    Fixture {
        root,
        model,
        state,
        voice,
        listener,
    }
}

#[test]
fn document_check_normalizes_and_partitions_a_large_utf8_file_without_loading_or_output() {
    let Fixture {
        root,
        model,
        state,
        voice,
        listener,
    } = register_fixture("document-check", "fast");
    // X Y crosses the 32-character cut in the original input. Its replacement must
    // happen before partitioning, must not cascade through spoken=WRONG, and must
    // share the document's NFC pass for the decomposed accent in the original text.
    let prefix = format!("{} ", "文".repeat(30));
    let input = format!("{prefix}X Y Cafe\u{301}.\n\n").repeat(650);
    let expected = format!("{prefix}spoken Café.\n\n").repeat(650);
    assert!(
        input.len() > 65_536,
        "exercise the document-only input limit"
    );
    let input_path = root.join("document.txt");
    let output_path = root.join("must-not-create").join("document.wav");
    let trace_path = root.join("must-not-create-trace");
    fs::write(&input_path, input).unwrap();

    for chunk_characters in [None, Some(32_u64)] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_ftts"));
        command
            .args(["--normalize", "locale-aware", "--trace"])
            .arg(&trace_path)
            .args(["say", "--robot", "--document", "--check", "--model"])
            .arg(&model)
            .arg("--voice")
            .arg(&voice)
            .arg("--file")
            .arg(&input_path)
            .args(["--pronounce", "X Y=spoken", "--pronounce", "spoken=WRONG"])
            .env("FTTS_RESIDENT_DIR", &state)
            .env("FTTS_NO_RESIDENT", "0")
            .env_remove("FTTS_MEMORY_BUDGET_MB")
            .env_remove("FTTS_MAX_FRAMES")
            .env("FTTS_RESIDENT_CLIENT_TIMEOUT_SECS", "1")
            .env("FTTS_RESIDENT_SPAWN_WAIT_SECS", "1")
            .stdin(Stdio::null());
        if let Some(limit) = chunk_characters {
            command
                .arg("--chunk-chars")
                .arg(limit.to_string())
                .arg("--output")
                .arg(&output_path);
        }
        let result = command.output().unwrap();
        assert!(
            result.status.success(),
            "--document --check must work with unhydratable fixture weights: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let records: Vec<Value> = String::from_utf8(result.stdout)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let check = records
            .iter()
            .find(|event| event["event"] == "check_complete")
            .expect("document preflight receipt");
        let document = &check["admission"]["document"];
        let limit = chunk_characters.unwrap_or(500);
        assert_eq!(check["normalize"], "locale-aware");
        assert_eq!(check["admission"]["status"], "accepted");
        assert_eq!(document["chunk_characters"], limit);
        assert_eq!(document["text_bytes"], expected.len());
        assert_eq!(document["text_characters"], expected.chars().count());
        let chunks = document["chunks"].as_u64().unwrap();
        assert!(chunks > 1);
        assert!(chunks * limit >= u64::try_from(expected.chars().count()).unwrap());
        let prepared = records
            .iter()
            .find(|event| event["event"] == "text_prepared")
            .expect("whole-document preparation receipt");
        assert_eq!(prepared["normalize"], "locale-aware");
        assert_eq!(prepared["char_count"], expected.chars().count());
        assert!(records.iter().all(|event| {
            event["event"] != "audio_chunk"
                && event["event"] != "frame"
                && !(event["event"] == "stage"
                    && matches!(
                        event["name"].as_str(),
                        Some("load" | "synthesis" | "output")
                    ))
        }));
        let complete = records.last().expect("preflight completion");
        assert_eq!(complete["event"], "run_complete");
        assert_eq!(complete["audio_bytes"], 0);
        assert_eq!(complete["samples"], 0);
        assert!(!output_path.parent().unwrap().exists());
        assert!(!trace_path.exists());
    }
    listener.set_nonblocking(true).unwrap();
    assert!(matches!(
        listener.accept(),
        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock
    ));
}

#[test]
fn document_chunk_flags_fail_before_reading_input_or_loading_a_model() {
    let Fixture { root, model, .. } = register_fixture("document-flags", "fast");
    let absent_input = root.join("must-not-read.txt");
    for flags in [
        vec!["--chunk-chars", "32"],
        vec!["--document", "--chunk-chars", "31"],
        vec!["--document", "--chunk-chars", "4001"],
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_ftts"))
            .args(["say", "--robot", "--check", "--model"])
            .arg(&model)
            .arg("--file")
            .arg(&absent_input)
            .args(&flags)
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert_eq!(result.status.code(), Some(2), "{flags:?}");
        assert!(
            result.stdout.is_empty(),
            "argument errors precede run_start"
        );
        let error = String::from_utf8(result.stderr).unwrap();
        assert!(error.contains("--chunk-chars") || error.contains("--document"));
    }
}

#[test]
fn document_reuses_the_resident_for_each_normalized_chunk_in_file_and_raw_modes() {
    for raw in [false, true] {
        run_document_case(raw, false);
    }
}

#[test]
fn interrupted_resident_document_keeps_earlier_and_current_chunk_audio_without_replay() {
    run_document_case(false, true);
}

#[cfg(unix)]
#[test]
fn failed_document_consumer_interrupts_a_waiting_resident_without_replay() {
    let Fixture {
        root,
        model,
        state,
        voice,
        listener,
    } = register_fixture("document-consumer-failure", "fast");
    let errors = root.join("events.ndjson");
    let mut child = Command::new(env!("CARGO_BIN_EXE_ftts"))
        .args([
            "--math-mode",
            "fast",
            "say",
            "--document",
            "--robot",
            "--stream",
            "raw",
            "--packet-frames",
            "1",
            "--chunk-chars",
            "32",
            "--model",
        ])
        .arg(model)
        .arg("--voice")
        .arg(voice)
        .arg("First waiting sentence. Second untouched sentence.")
        .env("FTTS_RESIDENT_DIR", state)
        .env("FTTS_NO_RESIDENT", "0")
        .env("FTTS_RESIDENT_BATCH_MAX", "1")
        .env("FTTS_RESIDENT_MAX_STREAMS", "1")
        .env("FTTS_RESIDENT_CLIENT_TIMEOUT_SECS", "30")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(fs::File::create(&errors).unwrap())
        .spawn()
        .unwrap();
    let (mut stream, _) = receive_request(listener.try_clone().unwrap());
    write_line(
        &mut stream,
        json!({"ok":true, "stream":true, "language":"english", "math_mode":"fast"}),
    );
    write_line(&mut stream, json!({"packet_frames":1}));
    stream
        .write_all(&0.5_f32.to_le_bytes().repeat(SAMPLES_PER_FRAME))
        .unwrap();

    // Close the real PCM consumer only after one complete packet was delivered.
    // The next packet must fail at output, while the resident stays connected and
    // deliberately sends neither another packet nor a terminal record.
    let mut reader = child.stdout.take().unwrap();
    let (received, prefix) = mpsc::channel();
    let consumer = thread::spawn(move || {
        let mut pcm = vec![0; SAMPLES_PER_FRAME * 2];
        let result = reader.read_exact(&mut pcm).map(|()| pcm);
        drop(reader);
        received.send(result).unwrap();
    });
    let prefix = match prefix.recv_timeout(DEADLINE) {
        Ok(Ok(pcm)) => pcm,
        _ => {
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "document did not deliver its first packet: {}",
                fs::read_to_string(&errors).unwrap()
            );
        }
    };
    consumer.join().unwrap();
    assert_eq!(prefix, 16384_i16.to_le_bytes().repeat(SAMPLES_PER_FRAME));
    write_line(&mut stream, json!({"packet_frames":1}));
    stream
        .write_all(&0.75_f32.to_le_bytes().repeat(SAMPLES_PER_FRAME))
        .unwrap();

    reap_by(&mut child, 1, Duration::from_secs(2));
    assert_eq!(stream.read(&mut [0]).unwrap(), 0);
    assert!(
        matches!(listener.accept(), Err(error) if error.kind() == std::io::ErrorKind::WouldBlock),
        "output failure must not replay the chunk or start another request"
    );
    let events: Vec<Value> = fs::read_to_string(errors)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(
        events
            .iter()
            .filter(|e| e["event"] == "audio_chunk")
            .count(),
        1
    );
    assert!(events.iter().all(|e| e["event"] != "run_complete"));
    assert!(events.iter().all(|e| {
        !(e["event"] == "stage"
            && e["name"]
                .as_str()
                .is_some_and(|name| name.starts_with("document_chunk_2/")))
    }));
    let terminal = events.last().unwrap();
    assert_eq!(terminal["event"], "run_error");
    assert_eq!(terminal["exit_code"], 1);
    assert_ne!(terminal["kind"], "cancelled");
    assert!(
        terminal["message"]
            .as_str()
            .unwrap()
            .contains("cannot write raw PCM"),
        "producer cancellation must retain the original output error: {terminal}"
    );
}

#[cfg(unix)]
#[test]
fn first_signal_cancels_resident_document_between_chunks_and_preserves_completed_audio() {
    let Fixture {
        root,
        model,
        state,
        voice,
        listener,
    } = register_fixture("document-cancel", "fast");
    let (ready, accepted) = mpsc::channel();
    let server = thread::spawn(move || {
        for index in 0..2 {
            let (mut stream, _) = receive_request(listener.try_clone().unwrap());
            write_line(
                &mut stream,
                json!({
                    "ok": true, "stream": true, "language": "english", "math_mode": "fast"
                }),
            );
            if index == 1 {
                ready.send(()).unwrap();
                assert_eq!(
                    stream.read(&mut [0]).unwrap(),
                    0,
                    "cancel closes the waiting request"
                );
                return listener;
            }
            write_line(&mut stream, json!({"packet_frames":1}));
            stream
                .write_all(&0.5_f32.to_le_bytes().repeat(SAMPLES_PER_FRAME))
                .unwrap();
            write_line(
                &mut stream,
                json!({
                    "ok":true, "language":"english", "math_mode":"fast", "frames":1,
                    "samples":SAMPLES_PER_FRAME, "stop_reason":"end_of_speech",
                    "frame_limit":32, "prepared_token_count":5, "ttfa_ms":0
                }),
            );
        }
        unreachable!()
    });
    let wav = root.join("cancelled.wav");
    let errors = root.join("errors.ndjson");
    let mut child = Command::new(env!("CARGO_BIN_EXE_ftts"))
        .args([
            "--math-mode",
            "fast",
            "say",
            "--document",
            "--robot",
            "--chunk-chars",
            "32",
            "--model",
        ])
        .arg(model)
        .arg("--voice")
        .arg(voice)
        .arg("--output")
        .arg(&wav)
        .arg("First completed sentence. Second waiting sentence. Third untouched sentence.")
        .env("FTTS_RESIDENT_DIR", state)
        .env("FTTS_NO_RESIDENT", "0")
        .env("FTTS_RESIDENT_BATCH_MAX", "1")
        .env("FTTS_RESIDENT_MAX_STREAMS", "1")
        .env("FTTS_TRIM_TAIL", "0")
        .env("FTTS_RESIDENT_CLIENT_TIMEOUT_SECS", "10")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(fs::File::create(&errors).unwrap())
        .spawn()
        .unwrap();
    if accepted.recv_timeout(DEADLINE).is_err() {
        let _ = child.kill();
        let _ = child.wait();
        panic!(
            "document never reached second chunk: {}",
            fs::read_to_string(errors).unwrap()
        );
    }
    cancel_and_reap(&mut child);
    let listener = server.join().unwrap();
    assert!(
        matches!(listener.accept(), Err(error) if error.kind() == std::io::ErrorKind::WouldBlock)
    );
    let bytes = fs::read(wav).unwrap();
    assert_eq!(
        u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize,
        SAMPLES_PER_FRAME * 2
    );
    assert_eq!(
        bytes[44..],
        16384_i16.to_le_bytes().repeat(SAMPLES_PER_FRAME)
    );
    let events: Vec<Value> = fs::read_to_string(errors)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0]["kind"], "cancelled");
}

fn run_document_case(raw: bool, interrupt_second: bool) {
    let Fixture {
        root,
        model,
        state,
        voice,
        listener,
    } = register_fixture("document-warm", "fast");
    let source = "GPU costs $1.05. Cafe\u{301}.\n\n".repeat(4);
    let normalized = "gee pee you costs one dollar and five cents. Café.\n\n".repeat(4);
    let expected_chunks: Vec<_> = ftts_core::document::chunk_ranges(&normalized, 64)
        .unwrap()
        .into_iter()
        .map(|range| normalized[range].to_owned())
        .filter(|text| !text.trim().is_empty())
        .collect();
    assert!(expected_chunks.len() > 2);
    let count = if interrupt_second {
        2
    } else {
        expected_chunks.len()
    };
    let server = thread::spawn(move || {
        for (index, text) in expected_chunks.iter().enumerate() {
            let (mut stream, request) = receive_request(listener.try_clone().unwrap());
            assert_eq!(request["token"], TOKEN);
            assert_eq!(request["text"], *text);
            assert_eq!(request["language"], "french");
            assert_eq!(request["seed"], 37);
            assert_eq!(request["normalize"], "verbatim");
            assert!(request.get("pronounce").is_none());
            assert!(request.get("text_locale").is_none());
            assert_eq!(request["stream_frames"], 2);
            write_line(
                &mut stream,
                json!({
                    "ok":true, "stream":true, "language":"french", "math_mode":"fast"
                }),
            );
            write_line(&mut stream, json!({"packet_frames":1}));
            stream
                .write_all(&0.5_f32.to_le_bytes().repeat(SAMPLES_PER_FRAME))
                .unwrap();
            if interrupt_second && index == 1 {
                return listener;
            }
            write_line(
                &mut stream,
                json!({
                    "ok":true, "language":"french", "math_mode":"fast", "frames":1,
                    "samples":SAMPLES_PER_FRAME, "stop_reason":"end_of_speech",
                    "frame_limit":32, "prepared_token_count":5, "ttfa_ms":0
                }),
            );
        }
        listener
    });
    let wav = root.join("document.wav");
    let mut command = Command::new(env!("CARGO_BIN_EXE_ftts"));
    command
        .args([
            "--math-mode",
            "fast",
            "--normalize",
            "locale-aware",
            "--seed",
            "37",
            "say",
            "--document",
            "--chunk-chars",
            "64",
            "--packet-frames",
            "2",
            "--robot",
            "--language",
            "french",
            "--text-locale",
            "en-US",
            "--pronounce",
            "GPU=gee pee you",
            "--pronounce",
            "gee pee you=WRONG",
            "--model",
        ])
        .arg(&model)
        .arg("--voice")
        .arg(&voice)
        .arg(source)
        .env("FTTS_RESIDENT_DIR", state)
        .env("FTTS_NO_RESIDENT", "0")
        .env("FTTS_RESIDENT_BATCH_MAX", "1")
        .env("FTTS_RESIDENT_MAX_STREAMS", "1")
        .env("FTTS_TRIM_TAIL", "0")
        .env("FTTS_RESIDENT_SPAWN_WAIT_SECS", "1")
        .env("FTTS_RESIDENT_CLIENT_TIMEOUT_SECS", "10")
        .stdin(Stdio::null());
    if raw {
        command.args(["--stream", "raw"]);
    } else {
        command.arg("--output").arg(&wav);
    }
    let output = command.output().unwrap();
    let listener = server.join().expect("resident document protocol");
    assert!(
        matches!(listener.accept(), Err(error) if error.kind() == std::io::ErrorKind::WouldBlock),
        "a failed document must not replay its current chunk or start later chunks"
    );
    assert_eq!(
        output.status.code(),
        Some(if interrupt_second { 1 } else { 0 }),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let (pcm, records) = if raw {
        (output.stdout, String::from_utf8(output.stderr).unwrap())
    } else {
        let bytes = fs::read(wav).unwrap();
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(
            u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize,
            count * SAMPLES_PER_FRAME * 2
        );
        (
            bytes[44..].to_vec(),
            String::from_utf8(output.stdout).unwrap() + &String::from_utf8(output.stderr).unwrap(),
        )
    };
    assert_eq!(
        pcm,
        16384_i16.to_le_bytes().repeat(count * SAMPLES_PER_FRAME)
    );
    let events: Vec<Value> = records
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    for event in &events {
        assert!(ftts_cli::validate_event(event).is_empty(), "{event}");
    }
    assert_eq!(
        events
            .iter()
            .filter(|e| e["event"] == "audio_chunk")
            .count(),
        count
    );
    let terminal = events.last().unwrap();
    if interrupt_second {
        assert_eq!(terminal["event"], "run_error");
        assert!(events.iter().all(|e| e["event"] != "run_complete"));
        assert!(events.iter().all(|e| {
            !(e["event"] == "stage"
                && e["name"]
                    .as_str()
                    .is_some_and(|n| n.starts_with("document_chunk_3/")))
        }));
    } else {
        assert_eq!(terminal["event"], "run_complete");
        assert_eq!(terminal["frames"], count);
        assert_eq!(terminal["samples"], count * SAMPLES_PER_FRAME);
        assert_eq!(terminal["prepared_token_count"], count * 5);
        assert!(
            events.iter().any(|e| e["event"] == "stage"
                && e["name"] == "resident-hit"
                && e["state"] == "end")
        );
    }
}

fn run_case_with_math_mode(
    file: Option<&str>,
    ending: Ending,
    math_mode: &'static str,
) -> (Output, Vec<u8>, Vec<Value>) {
    let Fixture {
        root,
        model,
        state,
        voice,
        listener,
    } = register_fixture(&format!("{ending:?}"), math_mode);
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
            json!({"ok": true, "stream": true, "language": "english", "math_mode": math_mode}),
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
fn finite_cohort_file_requests_deliver_exact_pcm_and_preserve_a_capped_result() {
    for ending in [Ending::Clean, Ending::Capped] {
        let Fixture {
            root,
            model,
            state,
            voice,
            listener,
        } = register_fixture_with_batch(&format!("finite-{ending:?}"), "fast", 2);
        let wav = root.join("finite.wav");
        let server = thread::spawn(move || {
            let (mut stream, request) = receive_request(listener);
            assert_eq!(request["token"], TOKEN);
            assert_eq!(request["text"], TEXT);
            assert_eq!(request["batch_max"], 2);
            assert_eq!(request["max_streams"], 1);
            assert_eq!(request["seed"], 37);
            assert!(
                request.get("stream_frames").is_none(),
                "ordinary file output must remain eligible for a finite cohort"
            );
            write_line(
                &mut stream,
                json!({
                    "ok": true, "language": "english", "math_mode": "fast", "frames": 3,
                    "samples": 3 * SAMPLES_PER_FRAME,
                    "stop_reason": if ending == Ending::Capped { "frame_cap_reached" } else { "end_of_speech" },
                    "frame_limit": if ending == Ending::Capped { 3 } else { 32 },
                    "prepared_token_count": 5,
                    "ttfa_ms": 0,
                }),
            );
            stream
                .write_all(&1.0_f32.to_le_bytes().repeat(2 * SAMPLES_PER_FRAME))
                .unwrap();
            stream
                .write_all(&(-1.0_f32).to_le_bytes().repeat(SAMPLES_PER_FRAME))
                .unwrap();
        });
        let output = Command::new(env!("CARGO_BIN_EXE_ftts"))
            .args([
                "--math-mode",
                "fast",
                "say",
                "--robot",
                "--packet-frames",
                "2",
                "--seed",
                "37",
                "--language",
                "english",
                "--output",
            ])
            .arg(&wav)
            .arg("--model")
            .arg(&model)
            .arg("--voice")
            .arg(&voice)
            .arg(TEXT)
            .env("FTTS_RESIDENT_DIR", &state)
            .env("FTTS_RESIDENT_BATCH_MAX", "2")
            .env("FTTS_RESIDENT_MAX_STREAMS", "1")
            .env_remove("FTTS_RESIDENT_MAX_CONNECTIONS")
            .env_remove("FTTS_RESIDENT_QUEUE_MS")
            .env_remove("FTTS_RESIDENT_QUEUE_TIMEOUT_SECS")
            .env_remove("FTTS_CANONICAL_NORM")
            .env_remove("FTTS_MATH_MODE")
            .env("FTTS_NO_RESIDENT", "0")
            .env("FTTS_TRIM_TAIL", "0")
            .env("FTTS_RESIDENT_SPAWN_WAIT_SECS", "1")
            .env("FTTS_RESIDENT_CLIENT_TIMEOUT_SECS", "10")
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        server
            .join()
            .unwrap_or_else(|_| panic!("finite resident exchange failed: {stderr}"));
        assert_eq!(
            output.status.code(),
            Some(if ending == Ending::Capped { 5 } else { 0 }),
            "{stderr}"
        );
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
        let mut expected = i16::MAX.to_le_bytes().repeat(2 * SAMPLES_PER_FRAME);
        expected.extend((-i16::MAX).to_le_bytes().repeat(SAMPLES_PER_FRAME));
        assert_eq!(&bytes[44..], expected);
        let diagnostics = String::from_utf8(output.stdout).unwrap() + &stderr;
        let events: Vec<Value> = diagnostics
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert!(events.iter().any(|event| event["event"] == "stage"
            && event["name"] == "resident-hit"
            && event["state"] == "end"));
        let chunks: Vec<_> = events
            .iter()
            .filter(|event| event["event"] == "audio_chunk")
            .collect();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0]["packet_frames"], "2");
        assert_eq!(chunks[0]["byte_offset"], 0);
        assert_eq!(chunks[1]["packet_frames"], "1");
        assert_eq!(chunks[1]["byte_offset"], 2 * SAMPLES_PER_FRAME * 2);
        let last = events.last().unwrap();
        if ending == Ending::Capped {
            assert_eq!(last["event"], "run_error");
            assert!(events.iter().all(|event| event["event"] != "run_complete"));
        } else {
            assert_eq!(last["event"], "run_complete");
            assert_eq!(last["frames"], 3);
            assert_eq!(last["samples"], 3 * SAMPLES_PER_FRAME);
            assert_eq!(last["audio_bytes"], expected.len());
            assert_eq!(last["prepared_token_count"], 5);
        }
    }
}

#[test]
fn finite_resident_preserves_text_locale_and_independent_target_language() {
    let Fixture {
        root,
        model,
        state,
        voice,
        listener,
    } = register_fixture_with_batch("finite-text-locale", "fast", 2);
    let wav = root.join("locale.wav");
    let source = "Invoice 101 costs $1.05 at 2.5%.";
    let expected =
        "Invoice one hundred and one costs one dollar and five cents at two point five percent.";
    let server = thread::spawn(move || {
        let (mut stream, request) = receive_request(listener);
        assert_eq!(request["token"], TOKEN);
        assert_eq!(request["text"], source, "the daemon owns normalization");
        assert_eq!(request["text_locale"], "en-GB");
        assert_eq!(request["language"], "french");
        assert_eq!(request["normalize"], "locale-aware");
        assert_eq!(request["batch_max"], 2);
        assert_eq!(request["max_streams"], 1);
        assert!(request.get("stream_frames").is_none());
        write_line(
            &mut stream,
            json!({
                "ok": true, "language": "french", "math_mode": "fast", "frames": 1,
                "samples": SAMPLES_PER_FRAME, "stop_reason": "end_of_speech",
                "frame_limit": 32, "prepared_token_count": 19, "ttfa_ms": 0,
            }),
        );
        stream
            .write_all(&1.0_f32.to_le_bytes().repeat(SAMPLES_PER_FRAME))
            .unwrap();
    });
    let output = Command::new(env!("CARGO_BIN_EXE_ftts"))
        .args([
            "--math-mode",
            "fast",
            "--normalize",
            "locale-aware",
            "say",
            "--robot",
            "--language",
            "french",
            "--text-locale",
            "en-GB",
            "--output",
        ])
        .arg(&wav)
        .arg("--model")
        .arg(&model)
        .arg("--voice")
        .arg(&voice)
        .arg(source)
        .env("FTTS_RESIDENT_DIR", &state)
        .env("FTTS_RESIDENT_BATCH_MAX", "2")
        .env("FTTS_RESIDENT_MAX_STREAMS", "1")
        .env_remove("FTTS_RESIDENT_MAX_CONNECTIONS")
        .env_remove("FTTS_RESIDENT_QUEUE_MS")
        .env_remove("FTTS_RESIDENT_QUEUE_TIMEOUT_SECS")
        .env_remove("FTTS_CANONICAL_NORM")
        .env_remove("FTTS_MATH_MODE")
        .env_remove("FTTS_MEMORY_BUDGET_MB")
        .env_remove("FTTS_MAX_FRAMES")
        .env("FTTS_NO_RESIDENT", "0")
        .env("FTTS_TRIM_TAIL", "0")
        .env("FTTS_RESIDENT_SPAWN_WAIT_SECS", "1")
        .env("FTTS_RESIDENT_CLIENT_TIMEOUT_SECS", "10")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    server
        .join()
        .unwrap_or_else(|_| panic!("locale resident exchange failed: {stderr}"));
    assert!(output.status.success(), "{stderr}");
    let bytes = fs::read(&wav).unwrap();
    assert_eq!(&bytes[..4], b"RIFF");
    assert_eq!(bytes.len(), 44 + SAMPLES_PER_FRAME * 2);
    assert_eq!(
        &bytes[44..],
        i16::MAX.to_le_bytes().repeat(SAMPLES_PER_FRAME)
    );
    let diagnostics = String::from_utf8(output.stdout).unwrap() + &stderr;
    assert!(!diagnostics.contains(source));
    assert!(!diagnostics.contains(expected));
    let events: Vec<Value> = diagnostics
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    for event in &events {
        assert!(ftts_cli::validate_event(event).is_empty(), "{event}");
    }
    assert!(events.iter().any(|event| event["event"] == "stage"
        && event["name"] == "resident-hit"
        && event["state"] == "end"));
    let prepared = events
        .iter()
        .find(|event| event["event"] == "text_prepared")
        .unwrap();
    assert_eq!(prepared["char_count"], expected.chars().count());
    let last = events.last().unwrap();
    assert_eq!(last["event"], "run_complete");
    assert_eq!(last["prepared_token_count"], 19);
    assert_eq!(last["samples"], SAMPLES_PER_FRAME);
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

/// Saturate the real pipe while retaining its original flags and both live endpoints.
/// Filling its last few bytes also prevents a short event from fitting.
#[cfg(unix)]
fn fill_pipe(pipe: &std::io::PipeWriter) {
    use rustix::fs::{OFlags, fcntl_getfl, fcntl_setfl};
    use rustix::io::{Errno, write};
    let flags = fcntl_getfl(pipe).unwrap();
    fcntl_setfl(pipe, flags | OFlags::NONBLOCK).unwrap();
    for bytes in [&[0; 4096][..], &[0][..]] {
        loop {
            match write(pipe, bytes) {
                Ok(n) => assert!(n > 0),
                Err(Errno::AGAIN) => break,
                Err(error) => panic!("filling pipe: {error}"),
            }
        }
    }
    fcntl_setfl(pipe, flags).unwrap();
}

#[cfg(unix)]
fn cancel_and_reap(child: &mut std::process::Child) {
    assert!(
        Command::new("kill")
            .args(["-INT", &child.id().to_string()])
            .status()
            .unwrap()
            .success()
    );
    reap_by(child, 6, Duration::from_secs(2));
}

#[cfg(unix)]
fn reap_by(child: &mut std::process::Child, expected_code: i32, limit: Duration) {
    let deadline = Instant::now() + limit;
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            assert_eq!(status.code(), Some(expected_code));
            return;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("stalled synthesis did not exit with {expected_code} within {limit:?}");
        }
        thread::sleep(Duration::from_millis(10));
    }
}

#[cfg(unix)]
fn read_run_start(
    reader: std::io::PipeReader,
    child: &mut std::process::Child,
) -> BufReader<std::io::PipeReader> {
    let deadline = rustix::event::Timespec::try_from(DEADLINE).unwrap();
    let ready = rustix::event::poll(
        &mut [rustix::event::PollFd::new(
            &reader,
            rustix::event::PollFlags::IN,
        )],
        Some(&deadline),
    )
    .unwrap();
    if ready == 0 {
        let _ = child.kill();
        let _ = child.wait();
        panic!("inline child emitted no startup event");
    }
    let mut reader = BufReader::new(reader);
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&line).unwrap()["event"],
        "run_start"
    );
    reader
}

#[cfg(unix)]
#[test]
fn first_signal_cancels_cold_resident_startup_without_loading_inline() {
    let Fixture {
        root, model, voice, ..
    } = register_fixture("cold-cancel", "fast");
    let events = root.join("cold-events.ndjson");
    // An existing file cannot hold the daemon's state file. The client will
    // enter its startup wait even if the daemon process starts immediately.
    let mut child = Command::new(env!("CARGO_BIN_EXE_ftts"))
        .args(["--math-mode", "fast", "say", "--stream", "raw", "--model"])
        .arg(&model)
        .arg("--voice")
        .arg(&voice)
        .arg(TEXT)
        .env("FTTS_RESIDENT_DIR", &voice)
        .env("FTTS_NO_RESIDENT", "0")
        .env("FTTS_RESIDENT_SPAWN_WAIT_SECS", "20")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(fs::File::create(&events).unwrap())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + DEADLINE;
    loop {
        let started = fs::read_to_string(&events).unwrap().lines().any(|line| {
            serde_json::from_str::<Value>(line).is_ok_and(|event| {
                event["event"] == "stage"
                    && event["name"] == "synthesis"
                    && event["state"] == "begin"
            })
        });
        if started {
            break;
        }
        if Instant::now() >= deadline || child.try_wait().unwrap().is_some() {
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "client did not begin resident synthesis: {}",
                fs::read_to_string(&events).unwrap()
            );
        }
        thread::sleep(Duration::from_millis(10));
    }
    // Let the client enter the twenty-second wait before testing its exit bound.
    thread::sleep(Duration::from_millis(200));
    cancel_and_reap(&mut child);
    let events: Vec<Value> = fs::read_to_string(events)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(events.last().unwrap()["kind"], "cancelled", "{events:?}");
    assert!(events.iter().all(|event| event["event"] != "run_complete"));
}

#[cfg(unix)]
#[test]
fn first_signal_cancels_unfinished_raw_stdin_before_model_lookup() {
    for text_args in [vec!["-"], vec!["--file", "-"]] {
        let (reader, events) = std::io::pipe().unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_ftts"))
            .args(["say", "--stream", "raw", "--no-resident"])
            .args(text_args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(events)
            .spawn()
            .unwrap();
        let events = read_run_start(reader, &mut child);
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(b"partial text")
            .unwrap();
        // Keep the input pipe OPEN across the first SIGINT. EOF would mask a stuck reader.
        cancel_and_reap(&mut child);
        let records: Vec<Value> = events
            .lines()
            .map(|line| serde_json::from_str(&line.unwrap()).unwrap())
            .collect();
        assert!(
            records
                .iter()
                .all(|record| record["event"] != "run_complete")
        );
        assert_eq!(records.last().unwrap()["kind"], "cancelled");
    }
}

#[cfg(unix)]
#[test]
fn first_signal_cancels_unfinished_file_stdin_before_model_lookup() {
    for text_args in [vec!["-"], vec!["--file", "-"]] {
        let (reader, events) = std::io::pipe().unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_ftts"))
            .args(["say", "--robot", "--no-resident", "--check"])
            .args(text_args)
            .stdin(Stdio::piped())
            .stdout(events)
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let events = read_run_start(reader, &mut child);
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(b"partial text")
            .unwrap();
        // The writer stays open: EOF must not be what releases the input reader.
        cancel_and_reap(&mut child);
        let output = child.wait_with_output().unwrap();
        let errors: Vec<Value> = String::from_utf8(output.stderr)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert_eq!(errors[0]["event"], "run_error");
        assert_eq!(errors[0]["kind"], "cancelled");
        assert!(events.lines().all(|line| {
            serde_json::from_str::<Value>(&line.unwrap()).unwrap()["event"] != "run_complete"
        }));
    }
}

#[cfg(unix)]
#[test]
fn first_signal_survives_unread_file_progress_and_terminal_pipes() {
    for terminal_error in [false, true] {
        unread_file_events(terminal_error, true);
    }
}

#[cfg(unix)]
#[test]
fn unread_file_progress_and_terminal_pipes_time_out_without_a_signal() {
    for terminal_error in [false, true] {
        unread_file_events(terminal_error, false);
    }
}

#[cfg(unix)]
fn unread_file_events(terminal_error: bool, interrupt: bool) {
    let Fixture { model, voice, .. } = register_fixture("file-events", "fast");
    let (reader, progress) = std::io::pipe().unwrap();
    let (errors, terminal) = std::io::pipe().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_ftts"))
        .args(["say", "--robot", "--no-resident", "--check", "--model"])
        .arg(model)
        .arg("--voice")
        .arg(voice)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(progress.try_clone().unwrap())
        .stderr(terminal.try_clone().unwrap())
        .spawn()
        .unwrap();
    let reader = read_run_start(reader, &mut child);
    // Wait for input before saturating the selected output. A valid explicit
    // model directory guarantees another progress event after nonempty text.
    fill_pipe(if terminal_error { &terminal } else { &progress });
    let mut input = child.stdin.take().unwrap();
    if !terminal_error {
        input.write_all(b"hello").unwrap();
    }
    // Empty input produces a terminal run_error; nonempty input resumes progress.
    drop(input);
    if interrupt {
        cancel_and_reap(&mut child);
    } else {
        reap_by(&mut child, 5, Duration::from_secs(8));
    }
    // Both readers and writers remain live until after exit. Closing an endpoint
    // would mask the stall by turning it into BrokenPipe or EOF.
    drop((reader, errors, progress, terminal));
}

#[cfg(unix)]
#[test]
fn first_signal_finalizes_a_partial_wav_when_file_progress_stalls() {
    let Fixture {
        root,
        model,
        state,
        voice,
        listener,
    } = register_fixture("file-progress", "fast");
    let wav = root.join("partial.wav");
    let error_path = root.join("errors.ndjson");
    let (reader, progress) = std::io::pipe().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_ftts"))
        .args([
            "--math-mode",
            "fast",
            "say",
            "--robot",
            "--packet-frames",
            "2",
            "--model",
        ])
        .arg(model)
        .arg("--voice")
        .arg(voice)
        .arg("--output")
        .arg(&wav)
        .arg(TEXT)
        .env("FTTS_RESIDENT_DIR", state)
        .env("FTTS_NO_RESIDENT", "0")
        .env("FTTS_TRIM_TAIL", "0")
        .stdin(Stdio::null())
        .stdout(progress.try_clone().unwrap())
        .stderr(fs::File::create(&error_path).unwrap())
        .spawn()
        .unwrap();
    let mut reader = read_run_start(reader, &mut child);
    let (mut stream, _) = receive_request(listener);
    write_line(
        &mut stream,
        json!({"ok": true, "stream": true, "language": "english", "math_mode": "fast"}),
    );
    write_line(&mut stream, json!({"packet_frames": FIRST_FRAMES}));
    stream
        .write_all(
            &1.0_f32
                .to_le_bytes()
                .repeat(FIRST_FRAMES * SAMPLES_PER_FRAME),
        )
        .unwrap();
    let mut saw_chunk = false;
    loop {
        let mut line = String::new();
        assert!(reader.read_line(&mut line).unwrap() > 0);
        let event: Value = serde_json::from_str(&line).unwrap();
        saw_chunk |= event["event"] == "audio_chunk";
        // The first packet's frame progress follows its audio receipt. Drain
        // both before stalling, so the next packet can reach the file writer.
        if saw_chunk && event["event"] == "frame" {
            break;
        }
    }
    fill_pipe(&progress);
    write_line(&mut stream, json!({"packet_frames": 1}));
    stream
        .write_all(&(-1.0_f32).to_le_bytes().repeat(SAMPLES_PER_FRAME))
        .unwrap();
    let expected_pcm_bytes = 3 * SAMPLES_PER_FRAME * 2;
    let deadline = Instant::now() + DEADLINE;
    while fs::metadata(&wav).unwrap().len() < (44 + expected_pcm_bytes) as u64 {
        if Instant::now() >= deadline || child.try_wait().unwrap().is_some() {
            let _ = child.kill();
            let _ = child.wait();
            panic!("file delivery did not commit its second packet");
        }
        thread::sleep(Duration::from_millis(10));
    }
    cancel_and_reap(&mut child);
    let bytes = fs::read(&wav).unwrap();
    assert_eq!(bytes.len(), 44 + expected_pcm_bytes);
    assert_eq!(&bytes[..4], b"RIFF");
    assert_eq!(
        u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize,
        bytes.len() - 8
    );
    assert_eq!(
        u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize,
        expected_pcm_bytes
    );
    let errors = fs::read_to_string(error_path).unwrap();
    let events: Vec<Value> = errors
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(events.len(), 1, "{events:?}");
    assert_eq!(events[0]["kind"], "cancelled");
    assert!(
        events[0]["message"]
            .as_str()
            .unwrap()
            .contains("partial WAV")
    );
    drop((reader, progress));
}

#[cfg(unix)]
#[test]
fn first_signal_survives_an_unread_inline_event_pipe() {
    unread_inline_events(true);
}

#[cfg(unix)]
#[test]
fn unread_inline_event_pipe_times_out_without_a_signal() {
    unread_inline_events(false);
}

#[cfg(unix)]
fn unread_inline_events(interrupt: bool) {
    let (reader, writer) = std::io::pipe().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_ftts"))
        .args(["say", "--stream", "raw", "--no-resident", "--check", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(writer.try_clone().unwrap())
        .spawn()
        .unwrap();
    let reader = read_run_start(reader, &mut child);
    fill_pipe(&writer);
    // The child has registered the signal handler and cannot get past its next event.
    child.stdin.take().unwrap().write_all(b"hello").unwrap();
    if interrupt {
        cancel_and_reap(&mut child);
    } else {
        reap_by(&mut child, 5, Duration::from_secs(8));
    }
    drop(reader);
}

#[cfg(unix)]
#[test]
fn first_signal_survives_an_unread_resident_pcm_pipe() {
    unread_resident_pcm(true);
}

#[cfg(unix)]
#[test]
fn unread_resident_pcm_pipe_times_out_without_a_signal() {
    unread_resident_pcm(false);
}

#[cfg(unix)]
fn unread_resident_pcm(interrupt: bool) {
    let Fixture {
        root,
        model,
        state,
        voice,
        listener,
    } = register_fixture("stalled", "fast");
    let (reader, writer) = std::io::pipe().unwrap();
    fill_pipe(&writer);
    let events = root.join("events.ndjson");
    let mut child = Command::new(env!("CARGO_BIN_EXE_ftts"))
        .args([
            "--math-mode",
            "fast",
            "say",
            "--stream",
            "raw",
            "--packet-frames",
            "2",
            "--model",
        ])
        .arg(model)
        .arg("--voice")
        .arg(voice)
        .arg(TEXT)
        .env("FTTS_RESIDENT_DIR", state)
        .env("FTTS_NO_RESIDENT", "0")
        .stdin(Stdio::null())
        .stdout(writer)
        .stderr(fs::File::create(&events).unwrap())
        .spawn()
        .unwrap();
    let (mut stream, _) = receive_request(listener);
    write_line(
        &mut stream,
        json!({"ok": true, "stream": true, "language": "english", "math_mode": "fast"}),
    );
    write_line(&mut stream, json!({"packet_frames": FIRST_FRAMES}));
    stream
        .write_all(
            &1.0_f32
                .to_le_bytes()
                .repeat(FIRST_FRAMES * SAMPLES_PER_FRAME),
        )
        .unwrap();
    let deadline = Instant::now() + DEADLINE;
    loop {
        let log = fs::read_to_string(&events).unwrap();
        if log
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .any(|e| e["name"] == "output" && e["state"] == "begin")
        {
            break;
        }
        if Instant::now() >= deadline || child.try_wait().unwrap().is_some() {
            let _ = child.kill();
            let _ = child.wait();
            panic!("child failed to reach raw output: {log}");
        }
        thread::sleep(Duration::from_millis(10));
    }
    if interrupt {
        cancel_and_reap(&mut child);
    } else {
        reap_by(&mut child, 5, Duration::from_secs(8));
    }
    let log = fs::read_to_string(events).unwrap();
    let events: Vec<Value> = log
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert!(
        events
            .iter()
            .all(|e| e["event"] != "audio_chunk" && e["event"] != "run_complete")
    );
    let terminal = events.last().unwrap();
    assert_eq!(terminal["event"], "run_error");
    assert_eq!(terminal["exit_code"], if interrupt { 6 } else { 5 });
    assert!(
        terminal["message"]
            .as_str()
            .unwrap()
            .contains("0 raw PCM bytes")
    );
    drop(reader);
}

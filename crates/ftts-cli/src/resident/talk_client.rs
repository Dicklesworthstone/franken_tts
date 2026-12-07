//! Duplex resident transport for one `talk` utterance. The talk router retains
//! tokenization, text accounting, and output ownership; only inference moves to
//! the daemon. One append/finish is in flight at a time, and only the model
//! owner's acknowledgement commits that append to the caller's text ledger.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::time::{Duration, Instant};

use ftts_core::{
    BoundedReceiver, CancellationToken, SynthesisEvent, SynthesisObserver, SynthesisRequest,
    TextControl,
};
use serde_json::{Value, json};

use super::client_io::{configure_socket, retryable, write_line};
use super::{
    MAX_REQUEST_BYTES, ResidentConnection, WireRequest, client_read_timeout, connect_interruptible,
    finite_cohorts, reply, request_line, serving, streaming, synthesis_error, wire_error,
};
use crate::error::{FttsError, FttsExitCode};
use crate::pronunciation::PronunciationOverride;
use crate::synth::{
    AUDIBLE_FLOOR, ModelBundle, PcmPacketSink, SynthesizedAudio, VoiceConditioning,
};

const CONTROL_DEADLINE: Duration = Duration::from_secs(5);

pub(crate) fn validate_configuration(bundle: &ModelBundle) -> Result<(), FttsError> {
    serving::ServingConfig::from_environment()?;
    if finite_cohorts() {
        return Err(FttsError::Usage(
            "talk --resident cannot use finite-cohort batching; unset FTTS_RESIDENT_BATCH_MAX and use FTTS_RESIDENT_MAX_STREAMS instead".into(),
        ));
    }
    if !bundle.uses_directory_default() {
        return Err(FttsError::Usage(
            "talk --resident requires the directory's default model; use the model directory or omit --resident for an explicitly selected alternative checkpoint".into(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn synthesize(
    bundle: &ModelBundle,
    request: &SynthesisRequest,
    voice: &VoiceConditioning,
    seed: u64,
    tokenizer_sha256: &[u8; 32],
    cancellation: &CancellationToken,
    observer: &dyn SynthesisObserver,
    feed: Option<&BoundedReceiver<TextControl>>,
    sink: &mut dyn PcmPacketSink,
) -> Result<SynthesizedAudio, FttsError> {
    validate_configuration(bundle)?;
    if cancellation.is_cancelled() {
        return Err(cancelled());
    }
    let options = &request.normalization_options;
    if !options.language_spans.is_empty()
        || options
            .pronunciation_lexicon
            .iter()
            .any(|entry| entry.language != "und")
    {
        return Err(FttsError::Input(
            "resident talk requires session-wide pronunciation rules without byte-offset language spans".into(),
        ));
    }
    if voice.embedding().len() != 1024 || voice.embedding().iter().any(|value| !value.is_finite()) {
        return Err(FttsError::Input(
            "resident talk requires 1,024 finite speaker values".into(),
        ));
    }
    let wire = WireRequest {
        language: request.language,
        text: &request.text,
        normalize: match options.mode {
            ftts_core::NormalizationMode::Verbatim => "verbatim",
            ftts_core::NormalizationMode::Conservative => "conservative",
            ftts_core::NormalizationMode::LocaleAware => "locale-aware",
        },
        text_locale: options.locale.as_deref(),
        trace: request.trace_normalization,
        speaker: voice.embedding(),
        seed,
    };
    let rules: Vec<_> = options
        .pronunciation_lexicon
        .iter()
        .map(|entry| PronunciationOverride {
            surface: entry.surface.clone(),
            spoken: entry.spoken.clone(),
        })
        .collect();
    let reference = match voice {
        VoiceConditioning::XVector(_) => None,
        VoiceConditioning::Icl {
            transcript,
            codec_codes,
            ..
        } => Some((transcript.as_str(), codec_codes.as_slice())),
    };
    let ResidentConnection { mut stream, token } = connect_interruptible(bundle, &|| cancellation.is_cancelled())
        .ok_or_else(|| {
            if cancellation.is_cancelled() {
                cancelled()
            } else {
                FttsError::Generic(
                    "cannot connect to the resident model; retry this utterance or restart without --resident".into(),
                )
            }
        })?;
    let line =
        request_line(bundle, &wire, &rules, reference, Some(1), &token).ok_or_else(|| {
            FttsError::Input("resident talk request exceeds the 1 MiB wire limit".into())
        })?;
    let mut header: Value = serde_json::from_slice(&line).map_err(|error| {
        FttsError::Generic(format!("cannot prepare resident talk request: {error}"))
    })?;
    header["talk"] = json!(true);
    header["live_text"] = json!(feed.is_some());
    header["tokenizer_sha256"] = json!(ftts_artifacts::sha256::to_hex(tokenizer_sha256));
    let mut line = serde_json::to_vec(&header).map_err(|error| {
        FttsError::Generic(format!("cannot encode resident talk request: {error}"))
    })?;
    if line.len() >= MAX_REQUEST_BYTES {
        return Err(FttsError::Input(
            "resident talk request exceeds the 1 MiB wire limit".into(),
        ));
    }
    line.push(b'\n');
    configure_socket(&stream).map_err(transport_error)?;
    write_line(&mut stream, &line, &|| cancellation.is_cancelled()).map_err(|error| {
        if cancellation.is_cancelled() {
            cancelled()
        } else {
            transport_error(error)
        }
    })?;
    receive(stream, &wire, cancellation, observer, feed, sink)
}

fn cancelled() -> FttsError {
    FttsError::Cancelled("resident talk utterance cancelled".into())
}

fn transport_error(error: io::Error) -> FttsError {
    FttsError::SessionTransport(format!(
        "resident talk stream failed: {error}; the utterance was not replayed"
    ))
}

#[derive(Clone, Copy, Debug)]
enum Pending {
    Append { sequence: u64, tokens: u64 },
    Finish { sequence: u64 },
}

struct ControlInput<'a, S> {
    stream: S,
    cancellation: &'a CancellationToken,
    feed: Option<&'a BoundedReceiver<TextControl>>,
    enabled: bool,
    finished: bool,
    sequence: u64,
    pending: Option<Pending>,
    accepted_append_tokens: u64,
    cancelled_at: Option<Instant>,
    started: Instant,
}

impl<'a, S: Read + Write> ControlInput<'a, S> {
    fn new(
        stream: S,
        cancellation: &'a CancellationToken,
        feed: Option<&'a BoundedReceiver<TextControl>>,
    ) -> Self {
        Self {
            stream,
            cancellation,
            feed,
            enabled: false,
            finished: feed.is_none(),
            sequence: 1,
            pending: None,
            accepted_append_tokens: 0,
            cancelled_at: None,
            started: Instant::now(),
        }
    }

    fn send(&mut self, control: Value) -> io::Result<()> {
        let mut bytes = serde_json::to_vec(&control).map_err(io::Error::other)?;
        if bytes.len() >= MAX_REQUEST_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "resident text control exceeds the wire limit",
            ));
        }
        bytes.push(b'\n');
        // Finish an in-flight control line before sending the cancel record.
        // Truncating an append here would corrupt the next NDJSON record.
        write_line(&mut self.stream, &bytes, &|| false)
    }

    fn pump(&mut self) -> io::Result<()> {
        if let Some(started) = self.cancelled_at {
            if started.elapsed() >= CONTROL_DEADLINE {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "resident cancellation receipt did not arrive within five seconds",
                ));
            }
            return Ok(());
        }
        if self.cancellation.is_cancelled() {
            if !self.enabled {
                return Err(io::ErrorKind::ConnectionAborted.into());
            }
            // Cancellation bypasses the one-in-flight text control. Keep reading
            // acknowledgements already accepted by the model, but publish no PCM.
            self.cancelled_at = Some(Instant::now());
            return self.send(json!({"op": "cancel"}));
        }
        if !self.enabled || self.finished || self.pending.is_some() {
            return Ok(());
        }
        let Some(feed) = self.feed else { return Ok(()) };
        let control = match feed.try_next() {
            Ok(Some(control)) => control,
            Ok(None) => return Ok(()),
            Err(_) => TextControl::Finish,
        };
        let sequence = self.sequence;
        self.sequence = self.sequence.checked_add(1).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "resident text sequence overflow",
            )
        })?;
        match control {
            TextControl::Append(prepared) => {
                if prepared.token_ids.len() as u64 > ftts_core::admission::MAX_CONTEXT_TOKENS {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "resident text control exceeds the token limit",
                    ));
                }
                let (tokens, _) =
                    ftts_model_qwen::prompt::prompt_text_lengths(&prepared.token_ids, None)
                        .map_err(io::Error::other)?;
                self.send(
                    json!({"op": "append", "sequence": sequence, "token_ids": prepared.token_ids}),
                )?;
                self.pending = Some(Pending::Append {
                    sequence,
                    tokens: tokens as u64,
                });
            }
            TextControl::Finish => {
                self.send(json!({"op": "finish", "sequence": sequence}))?;
                self.pending = Some(Pending::Finish { sequence });
                self.finished = true;
            }
        }
        Ok(())
    }

    fn acknowledge(&mut self, record: &Value) -> Result<SynthesisEvent, FttsError> {
        let sequence = record["sequence"].as_u64();
        let invalid = || {
            FttsError::SessionTransport(
                "resident text acknowledgement does not match the pending control".into(),
            )
        };
        let event = match (record["event"].as_str(), self.pending) {
            (
                Some("text_append_accepted"),
                Some(Pending::Append {
                    sequence: expected,
                    tokens,
                }),
            ) if sequence == Some(expected) && record["added_tokens"].as_u64() == Some(tokens) => {
                SynthesisEvent::TextAppendAccepted {
                    added_tokens: tokens,
                }
            }
            (
                Some("text_append_rejected"),
                Some(Pending::Append {
                    sequence: expected,
                    tokens,
                }),
            ) if sequence == Some(expected)
                && record["requested_tokens"].as_u64() == Some(tokens) =>
            {
                SynthesisEvent::TextAppendRejected {
                    requested_tokens: tokens,
                }
            }
            _ => return Err(invalid()),
        };
        if let SynthesisEvent::TextAppendAccepted { added_tokens } = &event {
            self.accepted_append_tokens = self
                .accepted_append_tokens
                .checked_add(*added_tokens)
                .ok_or_else(|| {
                    FttsError::SessionTransport("resident accepted text count overflow".into())
                })?;
        }
        self.pending = None;
        Ok(event)
    }

    fn acknowledge_finish(&mut self, record: &Value) -> Result<(), FttsError> {
        if !matches!(self.pending, Some(Pending::Finish { sequence }) if record["sequence"].as_u64() == Some(sequence))
        {
            return Err(FttsError::SessionTransport(
                "resident finish acknowledgement does not match the pending control".into(),
            ));
        }
        self.pending = None;
        Ok(())
    }
}

impl<S: Read + Write> Read for ControlInput<'_, S> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        loop {
            self.pump()?;
            if self.started.elapsed() >= client_read_timeout() {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "resident utterance deadline expired",
                ));
            }
            match self.stream.read(buffer) {
                Err(error) if retryable(&error) => {}
                result => return result,
            }
        }
    }
}

fn record(reader: &mut impl BufRead) -> Result<Value, FttsError> {
    let bytes = reply::header(reader).map_err(transport_error)?;
    serde_json::from_slice(&bytes).map_err(|error| {
        FttsError::SessionTransport(format!("invalid resident talk record: {error}"))
    })
}

fn receive(
    stream: impl Read + Write,
    request: &WireRequest<'_>,
    cancellation: &CancellationToken,
    observer: &dyn SynthesisObserver,
    feed: Option<&BoundedReceiver<TextControl>>,
    sink: &mut dyn PcmPacketSink,
) -> Result<SynthesizedAudio, FttsError> {
    let started = Instant::now();
    let mut reader = BufReader::new(ControlInput::new(stream, cancellation, feed));
    let header = match record(&mut reader) {
        Err(_) if cancellation.is_cancelled() => return Err(cancelled()),
        result => result?,
    };
    if let Some(error) = synthesis_error(&header) {
        return Err(error);
    }
    if !streaming::valid_handshake(&header, request)
        || header["talk"].as_bool() != Some(true)
        || header["live_text"].as_bool() != Some(feed.is_some())
    {
        return Err(FttsError::SessionTransport(
            "resident refused the duplex talk protocol; restart the daemon with this binary".into(),
        ));
    }
    reader.get_mut().enabled = true;
    let mut frames = 0_u64;
    let mut ttfa = None;
    let mut ttfa_audible = None;
    let mut rejection = None;
    loop {
        // BufReader may already hold the next record; pump even when no socket
        // read is needed so a full reply stream cannot starve new text or cancel.
        reader.get_mut().pump().map_err(transport_error)?;
        let value = record(&mut reader)?;
        if value.get("event").is_some() {
            if value.get("packet_frames").is_some()
                || value.get("ok").is_some()
                || value.get("kind").is_some()
            {
                return Err(FttsError::SessionTransport(
                    "ambiguous resident talk event".into(),
                ));
            }
            match value["event"].as_str() {
                Some("text_append_accepted" | "text_append_rejected") => {
                    let event = reader.get_mut().acknowledge(&value)?;
                    let refused = matches!(event, SynthesisEvent::TextAppendRejected { .. });
                    observer.on_event(event);
                    if refused {
                        cancellation.cancel();
                        rejection = Some(wire_error(
                            value["exit_code"].as_u64().unwrap_or(4),
                            value["message"]
                                .as_str()
                                .unwrap_or("resident refused appended text")
                                .to_owned(),
                        ));
                    }
                }
                Some("text_finished") => reader.get_mut().acknowledge_finish(&value)?,
                Some("text_underrun") => {
                    let waited = value["waited_ms"].as_u64().ok_or_else(|| {
                        FttsError::SessionTransport(
                            "invalid resident text-underrun duration".into(),
                        )
                    })?;
                    observer.on_event(SynthesisEvent::TextUnderrun {
                        waited: Duration::from_millis(waited),
                    });
                }
                _ => {
                    return Err(FttsError::SessionTransport(
                        "unknown resident talk event".into(),
                    ));
                }
            }
            continue;
        }
        if let Some(count) = value.get("packet_frames") {
            if value.get("ok").is_some()
                || value.get("kind").is_some()
                || count.as_u64() != Some(1)
                || frames >= ftts_core::admission::MAX_CONTEXT_TOKENS
            {
                return Err(FttsError::SessionTransport(
                    "invalid resident talk PCM packet".into(),
                ));
            }
            let pcm = reply::read_pcm(&mut reader, ftts_core::audio::SAMPLES_PER_FRAME)
                .map_err(transport_error)?;
            frames += 1;
            if !cancellation.is_cancelled() {
                crate::synth::validate_pcm(&pcm)
                    .map_err(|error| FttsError::SessionTransport(error.to_string()))?;
                match sink.deliver(&pcm, 1) {
                    Ok(()) => {}
                    Err(error)
                        if cancellation.is_cancelled()
                            && error.exit_code() == FttsExitCode::Cancelled =>
                    {
                        continue;
                    }
                    Err(error) => return Err(error),
                }
                let elapsed = started.elapsed();
                ttfa.get_or_insert(elapsed);
                if ttfa_audible.is_none() && pcm.iter().any(|sample| sample.abs() > AUDIBLE_FLOOR) {
                    ttfa_audible = Some(elapsed);
                }
            }
            continue;
        }
        if value["accepted_append_tokens"].as_u64() != Some(reader.get_ref().accepted_append_tokens)
        {
            return Err(FttsError::SessionTransport(
                "resident terminal does not confirm the acknowledged text; no trustworthy spoken-prefix receipt is available".into(),
            ));
        }
        if let Some(error) = synthesis_error(&value) {
            return Err(rejection.unwrap_or(error));
        }
        let mut audio = streaming::terminal_audio(&value, request, frames).ok_or_else(|| {
            FttsError::SessionTransport("invalid resident talk completion record".into())
        })?;
        if let Some(error) = rejection {
            return Err(error);
        }
        // The server may complete at the same instant as barge-in. Its ordered
        // terminal still settles all earlier text outcomes before cancellation.
        if cancellation.is_cancelled() {
            return Err(cancelled());
        }
        if matches!(reader.get_ref().pending, Some(Pending::Append { .. })) {
            return Err(FttsError::SessionTransport(
                "resident completed before acknowledging an appended text chunk".into(),
            ));
        }
        audio.utterance_start = if feed.is_some() {
            ftts_core::UtteranceStart::Continuation
        } else {
            ftts_core::UtteranceStart::Fresh
        };
        audio.ttfa = ttfa;
        audio.ttfa_audible = ttfa_audible;
        return Ok(audio);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::net::{Ipv4Addr, TcpListener, TcpStream};
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct Audio {
        pcm: Vec<f32>,
    }

    impl PcmPacketSink for Audio {
        fn retain_pcm(&self) -> bool {
            false
        }

        fn deliver(&mut self, pcm: &[f32], frames: usize) -> Result<(), FttsError> {
            assert_eq!(frames, 1);
            self.pcm.extend_from_slice(pcm);
            Ok(())
        }
    }

    struct CancelDuringDelivery(CancellationToken);

    impl PcmPacketSink for CancelDuringDelivery {
        fn retain_pcm(&self) -> bool {
            false
        }

        fn deliver(&mut self, _: &[f32], _: usize) -> Result<(), FttsError> {
            self.0.cancel();
            Err(cancelled())
        }
    }

    struct Wire {
        input: Cursor<Vec<u8>>,
        output: Arc<Mutex<Vec<u8>>>,
    }

    impl Read for Wire {
        fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
            let count = bytes.len().min(7);
            self.input.read(&mut bytes[..count])
        }
    }

    impl Write for Wire {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            let count = bytes.len().min(3);
            self.output
                .lock()
                .unwrap()
                .extend_from_slice(&bytes[..count]);
            Ok(count)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn wire(input: Vec<u8>) -> (Wire, Arc<Mutex<Vec<u8>>>) {
        let output = Arc::new(Mutex::new(Vec::new()));
        (
            Wire {
                input: Cursor::new(input),
                output: Arc::clone(&output),
            },
            output,
        )
    }

    fn request() -> WireRequest<'static> {
        WireRequest {
            language: ftts_core::SynthesisLanguage::English,
            text: "initial words",
            normalize: "verbatim",
            text_locale: None,
            trace: false,
            speaker: &[],
            seed: 73,
        }
    }

    fn handshake(live: bool) -> Value {
        json!({
            "ok": true, "stream": true, "talk": true, "live_text": live,
            "language": "english", "math_mode": super::super::process_math_mode(),
        })
    }

    fn terminal(frames: u64, accepted_append_tokens: u64) -> Value {
        json!({
            "ok": true, "language": "english", "math_mode": super::super::process_math_mode(),
            "frames": frames, "samples": frames * ftts_core::audio::SAMPLES_PER_FRAME as u64,
            "stop_reason": "end_of_speech", "frame_limit": 100, "prepared_token_count": 2,
            "accepted_append_tokens": accepted_append_tokens,
        })
    }

    fn write_record(writer: &mut impl Write, value: Value) {
        writeln!(writer, "{value}").unwrap();
    }

    fn prepared(ids: &[u32]) -> ftts_core::PreparedText {
        ftts_core::PreparedText::new(
            ftts_model_qwen::checkpoint::TalkerCheckpoint::wrap_target_ids(ids),
            ftts_core::NormalizationTrace {
                mode: ftts_core::NormalizationMode::Verbatim,
                unicode_version: String::new(),
                changes: Vec::new(),
            },
        )
    }

    fn packets(writer: &mut impl Write, value: f32) {
        write_record(writer, json!({"packet_frames": 1}));
        reply::write_pcm(writer, &vec![value; ftts_core::audio::SAMPLES_PER_FRAME]).unwrap();
    }

    fn sent(output: &Mutex<Vec<u8>>) -> Vec<Value> {
        String::from_utf8(output.lock().unwrap().clone())
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    #[test]
    fn duplex_client_rejects_non_finite_pcm_before_delivery() {
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for prefix in [false, true] {
                let mut input = Vec::new();
                write_record(&mut input, handshake(false));
                if prefix {
                    packets(&mut input, 0.25);
                }
                packets(&mut input, invalid);
                write_record(&mut input, terminal(if prefix { 2 } else { 1 }, 0));
                let (wire, _) = wire(input);
                let mut sink = Audio::default();
                let result = receive(
                    wire,
                    &request(),
                    &CancellationToken::new(),
                    &|_| {},
                    None,
                    &mut sink,
                );
                assert!(matches!(result, Err(FttsError::SessionTransport(message))
                    if message.contains("non-finite PCM")));
                assert_eq!(
                    sink.pcm,
                    if prefix {
                        vec![0.25; ftts_core::audio::SAMPLES_PER_FRAME]
                    } else {
                        Vec::new()
                    }
                );
            }
        }
    }

    #[test]
    fn duplex_client_preserves_prepared_ids_acknowledges_text_and_streams_packets() {
        let (sender, feed) = ftts_core::text_control_queue(2).unwrap();
        let ids = prepared(&[41, 42]);
        let wrapped = ids.token_ids.clone();
        sender.try_send(TextControl::Append(ids)).unwrap();
        sender.try_send(TextControl::Finish).unwrap();
        let mut bytes = Vec::new();
        write_record(&mut bytes, handshake(true));
        write_record(
            &mut bytes,
            json!({"event":"text_append_accepted", "sequence":1, "added_tokens":2}),
        );
        write_record(&mut bytes, json!({"event":"text_finished", "sequence":2}));
        packets(&mut bytes, 0.25);
        write_record(&mut bytes, terminal(1, 2));
        let (stream, output) = wire(bytes);
        let accepted = Mutex::new(Vec::new());
        let observer = |event| {
            if let SynthesisEvent::TextAppendAccepted { added_tokens } = event {
                accepted.lock().unwrap().push(added_tokens);
            }
        };
        let mut audio = Audio::default();
        let result = receive(
            stream,
            &request(),
            &CancellationToken::new(),
            &observer,
            Some(&feed),
            &mut audio,
        )
        .unwrap();
        assert_eq!(
            sent(&output),
            vec![
                json!({"op":"append", "sequence":1, "token_ids":wrapped}),
                json!({"op":"finish", "sequence":2}),
            ]
        );
        assert_eq!(*accepted.lock().unwrap(), vec![2]);
        assert_eq!(audio.pcm, vec![0.25; ftts_core::audio::SAMPLES_PER_FRAME]);
        assert_eq!(result.frames, 1);
        assert!(result.pcm.is_empty());
        assert_eq!(result.seed, 73);
        assert_eq!(
            result.utterance_start,
            ftts_core::UtteranceStart::Continuation
        );
    }

    #[test]
    fn duplex_client_refuses_wrong_sequence_count_and_unsolicited_receipts() {
        for receipt in [
            json!({"event":"text_append_accepted", "sequence":2, "added_tokens":2}),
            json!({"event":"text_append_accepted", "sequence":1, "added_tokens":3}),
            json!({"event":"text_append_rejected", "sequence":1, "requested_tokens":1}),
            json!({"event":"text_finished", "sequence":1}),
            json!({"event":"text_append_accepted", "sequence":1, "added_tokens":2, "packet_frames":1}),
        ] {
            let (sender, feed) = ftts_core::text_control_queue(1).unwrap();
            sender
                .try_send(TextControl::Append(prepared(&[41, 42])))
                .unwrap();
            let mut bytes = Vec::new();
            write_record(&mut bytes, handshake(true));
            write_record(&mut bytes, receipt);
            let (stream, _) = wire(bytes);
            let observer = |_: SynthesisEvent| {
                panic!("an invalid acknowledgement must not advance text accounting")
            };
            let result = receive(
                stream,
                &request(),
                &CancellationToken::new(),
                &observer,
                Some(&feed),
                &mut Audio::default(),
            );
            assert!(matches!(result, Err(FttsError::SessionTransport(_))));
        }
        let cancellation = CancellationToken::new();
        let mut input = ControlInput::new(Cursor::new(Vec::<u8>::new()), &cancellation, None);
        assert!(
            input
                .acknowledge(
                    &json!({"event":"text_append_accepted", "sequence":1, "added_tokens":0})
                )
                .is_err()
        );
    }

    #[test]
    fn duplex_client_waits_for_handshake_before_any_control() {
        let (sender, feed) = ftts_core::text_control_queue(1).unwrap();
        sender.try_send(TextControl::Finish).unwrap();
        let mut bytes = Vec::new();
        let mut old = handshake(true);
        old.as_object_mut().unwrap().remove("talk");
        write_record(&mut bytes, old);
        let (stream, output) = wire(bytes);
        assert!(
            receive(
                stream,
                &request(),
                &CancellationToken::new(),
                &|_| {},
                Some(&feed),
                &mut Audio::default()
            )
            .is_err()
        );
        assert!(sent(&output).is_empty());
    }

    #[test]
    fn duplex_client_partial_audio_failure_never_returns_completed_audio() {
        let mut bytes = Vec::new();
        write_record(&mut bytes, handshake(false));
        packets(&mut bytes, 0.5);
        let (stream, output) = wire(bytes);
        let mut audio = Audio::default();
        let result = receive(
            stream,
            &request(),
            &CancellationToken::new(),
            &|_| {},
            None,
            &mut audio,
        );
        assert!(matches!(result, Err(FttsError::SessionTransport(_))));
        assert_eq!(audio.pcm.len(), ftts_core::audio::SAMPLES_PER_FRAME);
        assert!(sent(&output).is_empty());
    }

    #[test]
    fn duplex_client_cancel_drains_accepted_text_without_delivering_late_pcm() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let mut server = listener.accept().unwrap().0;
        configure_socket(&client).unwrap();
        server
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        server
            .set_write_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let cancellation = CancellationToken::new();
        let peer_cancellation = cancellation.clone();
        let peer = std::thread::spawn(move || {
            write_record(&mut server, handshake(true));
            let mut reader = BufReader::new(server.try_clone().unwrap());
            let append = record(&mut reader).unwrap();
            assert_eq!(append["op"], "append");
            assert_eq!(append["sequence"], 1);
            // No PCM is available: the client must keep polling the text/cancel
            // lane while blocked reading the resident response.
            peer_cancellation.cancel();
            assert_eq!(record(&mut reader).unwrap(), json!({"op":"cancel"}));
            write_record(
                &mut server,
                json!({"event":"text_append_accepted", "sequence":1, "added_tokens":2}),
            );
            packets(&mut server, 0.75);
            write_record(
                &mut server,
                json!({"ok":false, "kind":"synthesis", "exit_code":6, "message":"cancelled", "accepted_append_tokens":2}),
            );
        });
        let (sender, feed) = ftts_core::text_control_queue(2).unwrap();
        sender
            .try_send(TextControl::Append(prepared(&[41, 42])))
            .unwrap();
        sender.try_send(TextControl::Finish).unwrap();
        let accepted = Mutex::new(Vec::new());
        let observer = |event| {
            if let SynthesisEvent::TextAppendAccepted { added_tokens } = event {
                accepted.lock().unwrap().push(added_tokens);
            }
        };
        let mut audio = Audio::default();
        let result = receive(
            client,
            &request(),
            &cancellation,
            &observer,
            Some(&feed),
            &mut audio,
        );
        peer.join().unwrap();
        assert!(matches!(result, Err(FttsError::Cancelled(_))));
        assert_eq!(*accepted.lock().unwrap(), vec![2]);
        assert!(audio.pcm.is_empty());
    }

    #[test]
    fn duplex_client_cancel_inside_delivery_still_drains_text_acknowledgements() {
        let cancellation = CancellationToken::new();
        let (sender, feed) = ftts_core::text_control_queue(1).unwrap();
        sender
            .try_send(TextControl::Append(prepared(&[41])))
            .unwrap();
        let mut bytes = Vec::new();
        write_record(&mut bytes, handshake(true));
        packets(&mut bytes, 0.75);
        write_record(
            &mut bytes,
            json!({"event":"text_append_accepted", "sequence":1, "added_tokens":1}),
        );
        write_record(
            &mut bytes,
            json!({"ok":false, "kind":"synthesis", "exit_code":6, "message":"cancelled", "accepted_append_tokens":1}),
        );
        let (stream, output) = wire(bytes);
        let accepted = Mutex::new(0);
        let observer = |event| {
            if let SynthesisEvent::TextAppendAccepted { added_tokens } = event {
                *accepted.lock().unwrap() += added_tokens;
            }
        };
        let result = receive(
            stream,
            &request(),
            &cancellation,
            &observer,
            Some(&feed),
            &mut CancelDuringDelivery(cancellation.clone()),
        );
        assert!(matches!(result, Err(FttsError::Cancelled(_))));
        assert_eq!(*accepted.lock().unwrap(), 1);
        assert_eq!(sent(&output).last(), Some(&json!({"op":"cancel"})));
    }

    #[test]
    fn duplex_client_reports_append_rejection_without_committing_text() {
        let cancellation = CancellationToken::new();
        let (sender, feed) = ftts_core::text_control_queue(1).unwrap();
        sender
            .try_send(TextControl::Append(prepared(&[41])))
            .unwrap();
        let mut bytes = Vec::new();
        write_record(&mut bytes, handshake(true));
        write_record(
            &mut bytes,
            json!({"event":"text_append_rejected", "sequence":1, "requested_tokens":1, "exit_code":4, "message":"aggregate admission refused"}),
        );
        write_record(
            &mut bytes,
            json!({"ok":false, "kind":"synthesis", "exit_code":6, "message":"cancelled", "accepted_append_tokens":0}),
        );
        let (stream, output) = wire(bytes);
        let rejected = Mutex::new(0);
        let observer = |event| match event {
            SynthesisEvent::TextAppendRejected { requested_tokens } => {
                *rejected.lock().unwrap() += requested_tokens
            }
            SynthesisEvent::TextAppendAccepted { .. } => panic!("refused text was accepted"),
            _ => {}
        };
        let result = receive(
            stream,
            &request(),
            &cancellation,
            &observer,
            Some(&feed),
            &mut Audio::default(),
        );
        assert!(
            matches!(result, Err(FttsError::Input(message)) if message == "aggregate admission refused")
        );
        assert_eq!(*rejected.lock().unwrap(), 1);
        assert_eq!(sent(&output).last(), Some(&json!({"op":"cancel"})));
    }

    #[test]
    fn duplex_client_bounds_cancellation_receipt_wait() {
        let cancellation = CancellationToken::new();
        let mut input = ControlInput::new(Cursor::new(Vec::<u8>::new()), &cancellation, None);
        input.enabled = true;
        input.cancelled_at = Some(Instant::now() - CONTROL_DEADLINE);
        assert_eq!(input.pump().unwrap_err().kind(), io::ErrorKind::TimedOut);
    }

    #[test]
    fn duplex_client_cancellation_requires_terminal_proof_for_every_accepted_append() {
        for proof in [None, Some(0_u64), Some(1), Some(2)] {
            for success_race in [false, true] {
                let cancellation = CancellationToken::new();
                let (sender, feed) = ftts_core::text_control_queue(1).unwrap();
                sender
                    .try_send(TextControl::Append(prepared(&[41])))
                    .unwrap();
                let mut bytes = Vec::new();
                write_record(&mut bytes, handshake(true));
                packets(&mut bytes, 0.25);
                write_record(
                    &mut bytes,
                    json!({"event":"text_append_accepted", "sequence":1, "added_tokens":1}),
                );
                let mut ending = if success_race {
                    terminal(1, 1)
                } else {
                    json!({"ok":false, "kind":"synthesis", "exit_code":6, "message":"cancelled"})
                };
                ending
                    .as_object_mut()
                    .unwrap()
                    .remove("accepted_append_tokens");
                if let Some(proof) = proof {
                    ending["accepted_append_tokens"] = json!(proof);
                }
                write_record(&mut bytes, ending);
                let (stream, _) = wire(bytes);
                let result = receive(
                    stream,
                    &request(),
                    &cancellation,
                    &|_| {},
                    Some(&feed),
                    &mut CancelDuringDelivery(cancellation.clone()),
                );
                if proof == Some(1) {
                    assert!(matches!(result, Err(FttsError::Cancelled(_))));
                } else {
                    assert!(
                        matches!(result, Err(FttsError::SessionTransport(_))),
                        "proof {proof:?}, success race {success_race}: error {:?}",
                        result.err()
                    );
                }
            }
        }
    }

    #[test]
    fn duplex_client_unprocessed_append_can_cancel_only_with_matching_terminal_proof() {
        for ending in [
            terminal(1, 0),
            json!({"ok":false, "kind":"synthesis", "exit_code":6, "message":"cancelled", "accepted_append_tokens":0}),
        ] {
            let cancellation = CancellationToken::new();
            let (sender, feed) = ftts_core::text_control_queue(1).unwrap();
            sender
                .try_send(TextControl::Append(prepared(&[41])))
                .unwrap();
            let mut bytes = Vec::new();
            write_record(&mut bytes, handshake(true));
            packets(&mut bytes, 0.25);
            write_record(&mut bytes, ending);
            let (stream, _) = wire(bytes);
            let result = receive(
                stream,
                &request(),
                &cancellation,
                &|_| panic!("unprocessed append has no acceptance receipt"),
                Some(&feed),
                &mut CancelDuringDelivery(cancellation.clone()),
            );
            assert!(matches!(result, Err(FttsError::Cancelled(_))));
        }

        // An EOF after a model acknowledgement cannot be relabeled cancellation:
        // the terminal's authoritative total was never received.
        let cancellation = CancellationToken::new();
        let (sender, feed) = ftts_core::text_control_queue(1).unwrap();
        sender
            .try_send(TextControl::Append(prepared(&[41])))
            .unwrap();
        let mut bytes = Vec::new();
        write_record(&mut bytes, handshake(true));
        packets(&mut bytes, 0.25);
        write_record(
            &mut bytes,
            json!({"event":"text_append_accepted", "sequence":1, "added_tokens":1}),
        );
        let (stream, _) = wire(bytes);
        let result = receive(
            stream,
            &request(),
            &cancellation,
            &|_| {},
            Some(&feed),
            &mut CancelDuringDelivery(cancellation.clone()),
        );
        assert!(matches!(result, Err(FttsError::SessionTransport(_))));
    }

    #[test]
    fn duplex_client_terminal_may_beat_finish_without_changing_accepted_text() {
        let (sender, feed) = ftts_core::text_control_queue(1).unwrap();
        sender.try_send(TextControl::Finish).unwrap();
        let mut bytes = Vec::new();
        write_record(&mut bytes, handshake(true));
        packets(&mut bytes, 0.25);
        write_record(&mut bytes, terminal(1, 0));
        let (stream, output) = wire(bytes);
        let result = receive(
            stream,
            &request(),
            &CancellationToken::new(),
            &|_| {},
            Some(&feed),
            &mut Audio::default(),
        )
        .unwrap();
        assert_eq!(result.frames, 1);
        assert_eq!(sent(&output), vec![json!({"op":"finish", "sequence":1})]);
    }
}

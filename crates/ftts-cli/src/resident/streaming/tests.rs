use super::*;
use ftts_core::{SynthesisLanguage, admission::StopReason};
use serde_json::json;
use std::cell::Cell;
use std::io::{BufReader, Cursor, Read};

fn request() -> WireRequest<'static> {
    WireRequest {
        language: SynthesisLanguage::French,
        text: "Bonjour.",
        normalize: "verbatim",
        text_locale: None,
        trace: false,
        speaker: &[0.5],
        seed: 27,
    }
}

fn terminal(frames: u64) -> Value {
    json!({
        "ok": true, "frames": frames, "samples": frames * SAMPLES_PER_FRAME as u64,
        "stop_reason": "end_of_speech", "frame_limit": 8, "language": "french",
        "math_mode": crate::resident::process_math_mode(),
        "prepared_token_count": 4
    })
}

fn packet_writer() -> PacketWriter<Vec<u8>> {
    PacketWriter {
        writer: Vec::new(),
        packet_frames: 2,
        sent_samples: 0,
        write_failed: false,
    }
}

fn read(
    bytes: &[u8],
    deliver: &mut StreamDelivery<'_>,
    tripped: &dyn Fn() -> bool,
) -> Result<Option<SynthesizedAudio>, FttsError> {
    // Small, unaligned reads also exercise headers and little-endian samples across refills.
    receive(
        &mut BufReader::with_capacity(53, Cursor::new(bytes)),
        &request(),
        StreamOutput {
            packet_frames: 2,
            deliver,
        },
        tripped,
        Instant::now(),
    )
}

fn read_buffered(
    bytes: &[u8],
    tripped: &dyn Fn() -> bool,
) -> Result<Option<SynthesizedAudio>, FttsError> {
    receive_buffered(
        &mut BufReader::with_capacity(53, Cursor::new(bytes)),
        &request(),
        tripped,
        Instant::now(),
    )
}

fn read_cohort(
    record: &Value,
    bytes: &[u8],
    tripped: &dyn Fn() -> bool,
) -> Result<Option<SynthesizedAudio>, FttsError> {
    receive_cohort(
        &mut BufReader::with_capacity(53, Cursor::new(bytes)),
        record,
        &request(),
        tripped,
    )
}

#[test]
fn handshake_requires_success_and_the_negotiated_language_and_arithmetic() {
    let valid = json!({
        "ok": true, "stream": true, "language": "french",
        "math_mode": crate::resident::process_math_mode(),
    });
    assert!(valid_handshake(&valid, &request()));
    for (field, invalid) in [
        ("ok", json!(false)),
        ("ok", json!("true")),
        ("ok", Value::Null),
        ("stream", json!(false)),
        ("stream", json!("true")),
        ("language", json!("english")),
        ("language", Value::Null),
        ("math_mode", json!("unsupported")),
        ("math_mode", Value::Null),
    ] {
        let mut record = valid.clone();
        record[field] = invalid;
        assert!(!valid_handshake(&record, &request()), "{field}");
    }
    for field in ["ok", "stream", "language", "math_mode"] {
        let mut record = valid.clone();
        record.as_object_mut().unwrap().remove(field);
        assert!(!valid_handshake(&record, &request()), "missing {field}");
    }
}

#[test]
fn buffered_requests_negotiate_four_frames_and_live_requests_keep_their_packet_size() {
    let root = std::path::PathBuf::from("model");
    let bundle = crate::synth::ModelBundle {
        main: root.join("main"),
        codec: root.join("codec"),
        canonical_main: None,
        root,
    };
    assert_eq!(request_packet_frames(None, false), Some(4));
    assert_eq!(request_packet_frames(None, true), None);
    for frames in [1, 2, 4] {
        for finite in [false, true] {
            assert_eq!(request_packet_frames(Some(frames), finite), Some(frames));
        }
    }
    for frames in [None, Some(1), Some(2), Some(4)] {
        let line =
            super::super::request_line(&bundle, &request(), &[], None, frames, "token").unwrap();
        let header: Value = serde_json::from_slice(&line).unwrap();
        let expected = request_packet_frames(frames, super::super::finite_cohorts());
        assert_eq!(header["stream_frames"].as_u64(), expected.map(u64::from));
        assert_eq!(header["protocol"], super::super::PROTOCOL);
        assert_eq!(header["text"], request().text);
        assert!(line.len() <= super::super::MAX_REQUEST_BYTES);
    }
}

#[test]
fn finite_cohort_buffer_preserves_exact_pcm_and_terminal_metadata() {
    let mut pcm = vec![-0.0; 2 * SAMPLES_PER_FRAME];
    pcm[0] = f32::from_bits(1);
    pcm[SAMPLES_PER_FRAME] = -0.75;
    let mut bytes = Vec::new();
    reply::write_pcm(&mut bytes, &pcm).unwrap();
    let mut record = terminal(2);
    record["frame_limit"] = json!(2);
    record["stop_reason"] = json!("frame_cap_reached");
    record["ttfa_ms"] = json!(23);
    let audio = read_cohort(&record, &bytes, &|| false).unwrap().unwrap();
    assert_eq!(
        audio
            .pcm
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        pcm.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(audio.frames, 2);
    assert_eq!(audio.frame_limit, 2);
    assert_eq!(audio.stop_reason, StopReason::FrameCapReached);
    assert_eq!(audio.language, request().language);
    assert_eq!(audio.seed, request().seed);
    assert_eq!(audio.prepared_token_count, 4);
    assert_eq!(audio.ttfa, Some(Duration::from_millis(23)));
    assert!(audio.ttfa_audible.is_none());

    let empty = read_cohort(&terminal(0), &[], &|| false).unwrap().unwrap();
    assert!(empty.pcm.is_empty());
    assert_eq!(empty.frames, 0);
}

#[test]
fn finite_cohort_rejects_unbounded_geometry_and_discards_incomplete_audio() {
    let bytes = 0.5_f32.to_le_bytes().repeat(2 * SAMPLES_PER_FRAME);
    for (field, invalid) in [
        ("frames", json!(u64::MAX)),
        ("frames", json!(1)),
        ("samples", json!(u64::MAX)),
        ("samples", json!(2 * SAMPLES_PER_FRAME - 1)),
        ("frame_limit", json!(1)),
        (
            "frame_limit",
            json!(ftts_core::admission::MAX_CONTEXT_TOKENS + 1),
        ),
        ("stop_reason", json!("frame_cap_reached")),
        ("ok", json!(false)),
        ("language", json!("english")),
        ("math_mode", json!("unsupported")),
    ] {
        let mut record = terminal(2);
        record[field] = invalid;
        assert!(
            read_cohort(&record, &bytes, &|| false).unwrap().is_none(),
            "{field}"
        );
    }
    for length in [0, 3, SAMPLES_PER_FRAME * 4, bytes.len() - 1] {
        assert!(
            read_cohort(&terminal(2), &bytes[..length], &|| false)
                .unwrap()
                .is_none()
        );
    }
}

#[test]
fn finite_cohort_keeps_synthesis_errors_and_cancellation_distinct_from_fallback() {
    for code in [1, 3, 4, 5, 6, 7, 8] {
        let record = json!({
            "ok": false, "kind": "synthesis", "exit_code": code,
            "message": "finite cohort failure",
        });
        let Err(error) = read_cohort(&record, &[], &|| false) else {
            panic!("synthesis failure {code} must not retry inline");
        };
        assert_eq!(error.exit_code().as_u8(), code);
        assert!(error.to_string().contains("finite cohort failure"));
    }
    assert!(matches!(
        read_cohort(&terminal(0), &[], &|| true),
        Err(FttsError::Cancelled(_))
    ));

    struct CancelOnRead<'a>(Cursor<Vec<u8>>, &'a Cell<bool>);
    impl Read for CancelOnRead<'_> {
        fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
            let count = self.0.read(bytes)?;
            self.1.set(true);
            Ok(count)
        }
    }
    let cancelled = Cell::new(false);
    let mut reader = BufReader::new(CancelOnRead(
        Cursor::new(0.5_f32.to_le_bytes().repeat(SAMPLES_PER_FRAME)),
        &cancelled,
    ));
    assert!(matches!(
        receive_cohort(&mut reader, &terminal(1), &request(), &|| cancelled.get()),
        Err(FttsError::Cancelled(_))
    ));
}

#[test]
fn buffered_packets_reconstruct_exact_pcm_and_preserve_terminal_metadata() {
    let mut writer = PacketWriter {
        packet_frames: BUFFERED_PACKET_FRAMES,
        ..packet_writer()
    };
    let head = vec![-0.0; usize::from(BUFFERED_PACKET_FRAMES) * SAMPLES_PER_FRAME];
    let mut tail = vec![0.; SAMPLES_PER_FRAME];
    tail[0] = f32::from_bits(1);
    tail[SAMPLES_PER_FRAME - 1] = -0.75;
    writer
        .deliver(&head, usize::from(BUFFERED_PACKET_FRAMES))
        .unwrap();
    writer.deliver(&tail, 1).unwrap();
    let mut record = terminal(5);
    record["ttfa_ms"] = json!(17);
    writeln!(writer.writer, "{record}").unwrap();

    let audio = read_buffered(&writer.writer, &|| false).unwrap().unwrap();
    let expected: Vec<_> = head
        .iter()
        .chain(&tail)
        .map(|sample| sample.to_bits())
        .collect();
    assert_eq!(
        audio
            .pcm
            .iter()
            .map(|sample| sample.to_bits())
            .collect::<Vec<_>>(),
        expected
    );
    assert_eq!(audio.frames, 5);
    assert_eq!(audio.frame_limit, 8);
    assert_eq!(audio.stop_reason, StopReason::EndOfSpeech);
    assert_eq!(audio.language, request().language);
    assert_eq!(audio.seed, request().seed);
    assert_eq!(audio.prepared_token_count, 4);
    assert_eq!(audio.ttfa, Some(Duration::from_millis(17)));
    assert!(
        audio.ttfa_audible.is_none(),
        "private receipt is not delivery"
    );

    let empty = format!("{}\n", terminal(0));
    let audio = read_buffered(empty.as_bytes(), &|| false).unwrap().unwrap();
    assert!(audio.pcm.is_empty());
    assert_eq!(audio.frames, 0);
    assert!(audio.ttfa.is_none());
    assert!(audio.ttfa_audible.is_none());
}

#[test]
fn broken_buffered_wire_discards_private_prefix_before_a_single_fallback_delivery() {
    let mut prefix = packet_writer();
    prefix.deliver(&vec![0.25; SAMPLES_PER_FRAME], 1).unwrap();
    let mut partial = format!("{}\n", json!({"packet_frames":2})).into_bytes();
    partial.extend_from_slice(&[0; 31]);
    let mut wrong_total = terminal(2);
    wrong_total["samples"] = json!(u64::MAX);
    for suffix in [
        Vec::new(),
        b"{broken json}\n".to_vec(),
        partial,
        format!("{wrong_total}\n").into_bytes(),
        vec![b' '; 65_536],
        format!("{}\n", json!({"packet_frames":5})).into_bytes(),
    ] {
        let mut wire = prefix.writer.clone();
        wire.extend_from_slice(&suffix);
        let result = read_buffered(&wire, &|| false).unwrap();
        assert!(
            result.is_none(),
            "unconfirmed private PCM must be discarded"
        );

        let fallback_pcm = vec![0.5; 2 * SAMPLES_PER_FRAME];
        let mut inline_calls = 0;
        let published = result.map(|audio| audio.pcm).unwrap_or_else(|| {
            inline_calls += 1;
            fallback_pcm.clone()
        });
        assert_eq!(inline_calls, 1);
        assert_eq!(published, fallback_pcm, "resident prefix was replayed");

        let mut delivered = 0;
        let live = read(
            &wire,
            &mut |samples, _| {
                delivered += samples.len();
                Ok(())
            },
            &|| false,
        );
        assert_eq!(delivered, SAMPLES_PER_FRAME);
        assert!(matches!(live, Err(FttsError::Generic(_))));
    }
}

#[test]
fn buffered_cancellation_discards_private_packets_at_the_terminal_boundary() {
    struct CancelAfterPrefix<'a> {
        source: Cursor<Vec<u8>>,
        prefix_bytes: u64,
        cancelled: &'a Cell<bool>,
    }
    impl Read for CancelAfterPrefix<'_> {
        fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
            // Do not let buffering read the terminal ahead of the first complete packet.
            let available = self.prefix_bytes.saturating_sub(self.source.position());
            let count = if available > 0 {
                let limit = bytes.len().min(available as usize);
                self.source.read(&mut bytes[..limit])?
            } else {
                self.source.read(bytes)?
            };
            if self.source.position() > self.prefix_bytes {
                self.cancelled.set(true);
            }
            Ok(count)
        }
    }

    let mut writer = packet_writer();
    writer.deliver(&vec![0.5; SAMPLES_PER_FRAME], 1).unwrap();
    let prefix_bytes = writer.writer.len() as u64;
    writeln!(writer.writer, "{}", terminal(1)).unwrap();
    assert!(matches!(
        read_buffered(&writer.writer, &|| true),
        Err(FttsError::Cancelled(_))
    ));
    let cancelled = Cell::new(false);
    let mut reader = BufReader::with_capacity(
        53,
        CancelAfterPrefix {
            source: Cursor::new(writer.writer),
            prefix_bytes,
            cancelled: &cancelled,
        },
    );
    let result = receive_buffered(&mut reader, &request(), &|| cancelled.get(), Instant::now());
    assert!(cancelled.get());
    assert!(matches!(result, Err(FttsError::Cancelled(_))));
}

#[test]
fn packet_writer_roundtrips_silent_head_and_audible_partial_tail() {
    let mut writer = packet_writer();
    let silent = vec![0.; 2 * SAMPLES_PER_FRAME];
    let mut tail = vec![0.; SAMPLES_PER_FRAME];
    tail[SAMPLES_PER_FRAME - 1] = -0.75;
    writer.deliver(&silent, 2).unwrap();
    writer.deliver(&tail, 1).unwrap();
    assert_eq!(writer.sent_samples, 3 * SAMPLES_PER_FRAME);
    assert!(!writer.write_failed);
    assert!(!writer.retain_pcm());
    writeln!(writer.writer, "{}", terminal(3)).unwrap();

    let mut delivered = Vec::new();
    let reply = read(
        &writer.writer,
        &mut |samples, frames| {
            delivered.push((frames, samples.to_vec()));
            Ok(())
        },
        &|| false,
    )
    .unwrap()
    .expect("complete packet sequence");
    assert_eq!(delivered, vec![(2, silent), (1, tail)]);
    assert_eq!(reply.frames, 3);
    assert!(reply.pcm.is_empty());
    assert_eq!(reply.stop_reason, StopReason::EndOfSpeech);
    assert_eq!(reply.frame_limit, 8);
    assert_eq!(reply.prepared_token_count, 4);
    assert_eq!(reply.seed, request().seed);
    assert_eq!(reply.language, request().language);
    assert!(reply.ttfa_audible.unwrap() >= reply.ttfa.unwrap());

    let mut silent_only = packet_writer();
    silent_only
        .deliver(&vec![0.; SAMPLES_PER_FRAME], 1)
        .unwrap();
    writeln!(silent_only.writer, "{}", terminal(1)).unwrap();
    let reply = read(&silent_only.writer, &mut |_, _| Ok(()), &|| false)
        .unwrap()
        .unwrap();
    assert!(reply.ttfa.is_some());
    assert!(reply.ttfa_audible.is_none());
}

#[test]
fn malformed_packet_can_fall_back_only_before_the_first_complete_delivery() {
    let mut bad_packets = vec![Vec::new(), b"{broken json}\n".to_vec(), b"{}".to_vec()];
    for count in [json!(0), json!(3), json!(-1), json!("1"), json!(u64::MAX)] {
        let mut bytes = format!("{}\n", json!({"packet_frames": count})).into_bytes();
        // A receiver that accidentally admits the oversized (3-frame) packet
        // would have enough bytes here to hand it to the output sink.
        bytes.resize(bytes.len() + 3 * SAMPLES_PER_FRAME * 4, 0);
        bad_packets.push(bytes);
    }
    for mixed in [
        json!({"packet_frames":1, "ok":true}),
        json!({"packet_frames":1, "kind":"synthesis", "exit_code":4}),
    ] {
        let mut bytes = format!("{mixed}\n").into_bytes();
        bytes.resize(bytes.len() + SAMPLES_PER_FRAME * 4, 0);
        bad_packets.push(bytes);
    }
    let mut truncated = packet_writer();
    truncated.deliver(&vec![0.; SAMPLES_PER_FRAME], 1).unwrap();
    truncated.writer.pop().unwrap();
    bad_packets.push(truncated.writer);

    for bad in bad_packets {
        for already_delivered in [false, true] {
            let mut prefix = packet_writer();
            if already_delivered {
                prefix.deliver(&vec![0.; SAMPLES_PER_FRAME], 1).unwrap();
            }
            prefix.writer.extend_from_slice(&bad);
            let mut calls = 0;
            let result = read(
                &prefix.writer,
                &mut |_, _| {
                    calls += 1;
                    Ok(())
                },
                &|| false,
            );
            assert_eq!(calls, usize::from(already_delivered));
            if already_delivered {
                assert!(matches!(result, Err(FttsError::Generic(_))));
            } else {
                assert!(matches!(result, Ok(None)));
            }
        }
    }
}

#[test]
fn invalid_terminal_never_certifies_the_delivered_waveform() {
    for (field, bad) in [
        ("ok", json!(false)),
        ("frames", json!(2)),
        ("samples", json!(SAMPLES_PER_FRAME - 1)),
        ("samples", json!("1920")),
        ("frame_limit", json!(0)),
        (
            "frame_limit",
            json!(ftts_core::admission::MAX_CONTEXT_TOKENS + 1),
        ),
        ("stop_reason", json!("frame_cap_reached")),
        ("language", json!("english")),
        ("math_mode", json!("unsupported")),
        ("math_mode", Value::Null),
        ("stop_reason", json!("unknown")),
    ] {
        let mut record = terminal(1);
        record[field] = bad;
        let mut writer = packet_writer();
        writer.deliver(&vec![0.; SAMPLES_PER_FRAME], 1).unwrap();
        writeln!(writer.writer, "{record}").unwrap();
        let mut calls = 0;
        let result = read(
            &writer.writer,
            &mut |_, _| {
                calls += 1;
                Ok(())
            },
            &|| false,
        );
        assert_eq!(calls, 1, "{field}");
        assert!(matches!(result, Err(FttsError::Generic(_))), "{field}");
        assert!(
            read_buffered(&writer.writer, &|| false).unwrap().is_none(),
            "{field}"
        );
    }
    let mut writer = packet_writer();
    writer.deliver(&vec![0.; 2 * SAMPLES_PER_FRAME], 2).unwrap();
    let mut record = terminal(2);
    record["frame_limit"] = json!(1);
    writeln!(writer.writer, "{record}").unwrap();
    assert!(matches!(
        read(&writer.writer, &mut |_, _| Ok(()), &|| false),
        Err(FttsError::Generic(_))
    ));
}

#[test]
fn terminal_preserves_immediate_eos_and_an_exactly_exhausted_cap() {
    let zero = format!("{}\n", terminal(0));
    let silent = read(
        zero.as_bytes(),
        &mut |_, _| panic!("no audio expected"),
        &|| false,
    )
    .unwrap()
    .unwrap();
    assert_eq!(silent.frames, 0);
    assert!(silent.ttfa.is_none());
    assert!(silent.ttfa_audible.is_none());

    let mut writer = packet_writer();
    writer.deliver(&vec![0.5; SAMPLES_PER_FRAME], 1).unwrap();
    let mut record = terminal(1);
    record["frame_limit"] = json!(1);
    record["stop_reason"] = json!("frame_cap_reached");
    writeln!(writer.writer, "{record}").unwrap();
    let capped = read(&writer.writer, &mut |_, _| Ok(()), &|| false)
        .unwrap()
        .unwrap();
    assert_eq!(capped.stop_reason, StopReason::FrameCapReached);
    assert_eq!(capped.frame_limit, capped.frames);
}

#[test]
fn cancellation_before_or_after_delivery_retains_its_class() {
    for initially_cancelled in [false, true] {
        let cancelled = Cell::new(initially_cancelled);
        let mut writer = packet_writer();
        writer.deliver(&vec![0.; SAMPLES_PER_FRAME], 1).unwrap();
        writeln!(writer.writer, "{}", terminal(1)).unwrap();
        let mut calls = 0;
        let result = read(
            &writer.writer,
            &mut |_, _| {
                calls += 1;
                cancelled.set(true);
                Ok(())
            },
            &|| cancelled.get(),
        );
        assert!(matches!(result, Err(FttsError::Cancelled(_))));
        assert_eq!(calls, usize::from(!initially_cancelled));
    }
}

#[test]
fn failed_first_output_write_is_propagated_even_after_a_partial_write() {
    let mut writer = packet_writer();
    writer.deliver(&vec![0.5; SAMPLES_PER_FRAME], 1).unwrap();
    writeln!(writer.writer, "{}", terminal(1)).unwrap();
    let mut published = Vec::new();
    let result = read(
        &writer.writer,
        &mut |pcm, _| {
            published.extend_from_slice(&pcm[..3]);
            Err(FttsError::Generic("test output disconnected".into()))
        },
        &|| false,
    );
    assert_eq!(published, [0.5; 3]);
    assert!(matches!(result, Err(FttsError::Generic(m)) if m == "test output disconnected"));
}

#[test]
fn backend_synthesis_errors_keep_their_code_and_message_at_either_boundary() {
    for code in [1, 3, 4, 5, 6, 7, 8] {
        for prefix in [false, true] {
            let mut writer = packet_writer();
            if prefix {
                writer.deliver(&vec![0.; SAMPLES_PER_FRAME], 1).unwrap();
            }
            writeln!(writer.writer, "{}", json!({
                "ok":false, "kind":"synthesis", "exit_code":code, "message":"backend test detail"
            })).unwrap();
            let mut calls = 0;
            let result = read(
                &writer.writer,
                &mut |_, _| {
                    calls += 1;
                    Ok(())
                },
                &|| false,
            );
            let Err(error) = result else {
                panic!("expected backend error {code}")
            };
            assert_eq!(calls, usize::from(prefix));
            assert_eq!(error.exit_code().as_u8(), code);
            assert!(error.to_string().contains("backend test detail"));
            let Err(error) = read_buffered(&writer.writer, &|| false) else {
                panic!("buffered synthesis must retain backend error {code}");
            };
            assert_eq!(error.exit_code().as_u8(), code);
            assert!(error.to_string().contains("backend test detail"));
        }
    }
}

#[test]
fn non_finite_packets_are_refused_before_wire_headers_and_receiver_delivery() {
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut corrupt = vec![0.5; SAMPLES_PER_FRAME];
        corrupt[SAMPLES_PER_FRAME - 1] = invalid;
        for valid_prefix in [false, true] {
            let mut writer = packet_writer();
            if valid_prefix {
                writer.deliver(&vec![0.25; SAMPLES_PER_FRAME], 1).unwrap();
            }
            let before = writer.writer.clone();
            let samples_before = writer.sent_samples;
            assert!(writer.deliver(&corrupt, 1).is_err());
            assert_eq!(writer.writer, before, "bad PCM emitted a packet header");
            assert_eq!(writer.sent_samples, samples_before);
            assert!(!writer.write_failed, "the refusal preceded any I/O");

            // A malformed peer bypasses PacketWriter. Receipt validation must
            // defend every caller before its first callback or waveform return.
            let mut wire = before;
            writeln!(wire, "{{\"packet_frames\":1}}").unwrap();
            reply::write_pcm(&mut wire, &corrupt).unwrap();
            let mut delivered = Vec::new();
            let error = read(
                &wire,
                &mut |samples, _| {
                    delivered.extend_from_slice(samples);
                    Ok(())
                },
                &|| false,
            )
            .err()
            .expect("numeric failures must not replay inline");
            assert!(error.to_string().contains("non-finite PCM"));
            assert_eq!(
                delivered,
                if valid_prefix {
                    vec![0.25; SAMPLES_PER_FRAME]
                } else {
                    Vec::new()
                }
            );
            assert!(read_buffered(&wire, &|| false).is_err());
        }
        let mut wire = Vec::new();
        reply::write_pcm(&mut wire, &corrupt).unwrap();
        assert!(read_cohort(&terminal(1), &wire, &|| false).is_err());
    }
}

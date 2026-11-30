use super::*;
use ftts_core::{SynthesisLanguage, admission::StopReason};
use serde_json::json;
use std::cell::Cell;
use std::io::{BufReader, Cursor};

fn request() -> WireRequest<'static> {
    WireRequest {
        language: SynthesisLanguage::French,
        text: "Bonjour.",
        normalize: "verbatim",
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
    deliver: &mut dyn FnMut(&[f32], u8) -> Result<(), FttsError>,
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
        }
    }
}

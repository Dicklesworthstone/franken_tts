use super::*;
use std::io::{BufRead, BufReader, Cursor};
use std::net::Ipv4Addr;
use std::path::PathBuf;

fn config() -> ServingConfig {
    ServingConfig::from_values(|_| None).unwrap()
}

fn bundle() -> ModelBundle {
    let root = PathBuf::from("missing-resident-io-test-model");
    ModelBundle {
        main: root.join("model.safetensors"),
        codec: root.join("codec"),
        canonical_main: None,
        root,
    }
}

fn header(reader: &mut impl BufRead) -> Value {
    serde_json::from_slice(&super::super::reply::header(reader).unwrap()).unwrap()
}

#[test]
fn configuration_is_explicit_and_bounded() {
    let default = config();
    assert_eq!(default.max_streams, 1);
    assert_eq!(default.max_connections, 16);
    assert_eq!(default.queue_delay, Duration::from_millis(2));
    assert_eq!(default.queue_timeout, Duration::from_secs(30));
    for (name, value) in [
        ("FTTS_RESIDENT_MAX_STREAMS", "0"),
        ("FTTS_RESIDENT_MAX_STREAMS", "33"),
        ("FTTS_RESIDENT_MAX_CONNECTIONS", "129"),
        ("FTTS_RESIDENT_QUEUE_MS", "101"),
        ("FTTS_RESIDENT_QUEUE_TIMEOUT_SECS", "0"),
        ("FTTS_RESIDENT_QUEUE_TIMEOUT_SECS", "601"),
        ("FTTS_RESIDENT_MAX_STREAMS", "nonsense"),
    ] {
        assert!(ServingConfig::from_values(|key| (key == name).then(|| value.into())).is_err());
    }
    assert!(
        ServingConfig::from_values(|key| match key {
            "FTTS_RESIDENT_MAX_STREAMS" => Some("3".into()),
            "FTTS_RESIDENT_MAX_CONNECTIONS" => Some("2".into()),
            _ => None,
        })
        .is_err()
    );
    let explicit = ServingConfig::from_values(|key| match key {
        "FTTS_RESIDENT_MAX_STREAMS" => Some("4".into()),
        "FTTS_RESIDENT_QUEUE_MS" => Some("0".into()),
        _ => None,
    })
    .unwrap();
    assert_eq!(explicit.max_streams, 4);
    assert_eq!(explicit.queue_delay, Duration::ZERO);
}

#[test]
fn connection_slots_bound_workers_and_release_on_unwind() {
    let count = AtomicUsize::new(0);
    let first = ConnectionSlot::take(&count, 2).unwrap();
    assert!(
        std::panic::catch_unwind(|| {
            let _second = ConnectionSlot::take(&count, 2).unwrap();
            assert!(ConnectionSlot::take(&count, 2).is_none());
            panic!("connection worker failed");
        })
        .is_err()
    );
    assert_eq!(count.load(Ordering::Acquire), 1);
    drop(first);
    assert_eq!(count.load(Ordering::Acquire), 0);
    assert!(ConnectionSlot::take(&count, 2).is_some());
}

#[test]
fn full_output_queue_only_cancels_its_row_and_preserves_terminal_error() {
    let slow_cancel = CancellationToken::new();
    let peer_cancel = CancellationToken::new();
    let (mut slow, receive_slow) = ReplySink::channel(1, slow_cancel.clone());
    let (mut peer, receive_peer) = ReplySink::channel(1, peer_cancel.clone());
    slow.begin(SynthesisLanguage::English).unwrap();
    peer.begin(SynthesisLanguage::French).unwrap();
    let pcm = vec![0.25; SAMPLES_PER_FRAME];
    for _ in 1..OUTPUT_QUEUE_PACKETS {
        slow.packet(&pcm, 1).unwrap();
    }
    assert!(matches!(
        slow.packet(&pcm, 1),
        Err(FttsError::BudgetTimeout(_))
    ));
    assert!(slow_cancel.is_cancelled());
    assert!(!peer_cancel.is_cancelled());
    peer.packet(&pcm, 1).unwrap();
    slow.fail(FttsError::Cancelled("engine observed cancellation".into()));
    peer.finish(json!({"ok": true, "samples": SAMPLES_PER_FRAME}));
    assert_eq!(
        slow.samples(),
        ((OUTPUT_QUEUE_PACKETS - 1) * SAMPLES_PER_FRAME) as u64
    );
    drop(slow);
    drop(peer);

    let shared = Shared::default();
    let mut slow_wire = Vec::new();
    write_replies(
        &mut slow_wire,
        receive_slow,
        1,
        Instant::now(),
        Duration::from_secs(1),
        &shared,
        &slow_cancel,
    )
    .unwrap();
    let mut reader = Cursor::new(slow_wire);
    assert_eq!(header(&mut reader)["stream"], true);
    for _ in 1..OUTPUT_QUEUE_PACKETS {
        assert_eq!(header(&mut reader)["packet_frames"], 1);
        assert_eq!(
            super::super::reply::read_pcm(&mut reader, SAMPLES_PER_FRAME).unwrap(),
            pcm
        );
    }
    let terminal = header(&mut reader);
    assert_eq!(terminal["exit_code"], 5);
    assert!(
        terminal["message"]
            .as_str()
            .unwrap()
            .contains("output queue")
    );

    let mut peer_wire = Vec::new();
    write_replies(
        &mut peer_wire,
        receive_peer,
        1,
        Instant::now(),
        Duration::from_secs(1),
        &shared,
        &peer_cancel,
    )
    .unwrap();
    let mut reader = Cursor::new(peer_wire);
    assert_eq!(header(&mut reader)["language"], "french");
    assert_eq!(header(&mut reader)["packet_frames"], 1);
    assert_eq!(
        super::super::reply::read_pcm(&mut reader, SAMPLES_PER_FRAME).unwrap(),
        pcm
    );
    assert_eq!(header(&mut reader)["ok"], true);
}

#[test]
fn queued_request_expires_without_waiting_for_the_model_owner() {
    let cancellation = CancellationToken::new();
    let (_owner, receiver) = ReplySink::channel(1, cancellation.clone());
    let mut wire = Vec::new();
    write_replies(
        &mut wire,
        receiver,
        1,
        Instant::now(),
        Duration::from_millis(1),
        &Shared::default(),
        &cancellation,
    )
    .unwrap();
    assert!(cancellation.is_cancelled());
    let response = header(&mut Cursor::new(wire));
    assert_eq!(response["kind"], "synthesis");
    assert_eq!(response["exit_code"], 5);
}

#[test]
fn begun_model_load_is_not_limited_by_queue_deadline() {
    let cancellation = CancellationToken::new();
    let (mut owner, receiver) = ReplySink::channel(1, cancellation.clone());
    owner.begin(SynthesisLanguage::English).unwrap();
    // Beginning twice must not produce a duplicate header during cold loading.
    owner.begin(SynthesisLanguage::English).unwrap();
    owner.finish(json!({"ok": true, "samples": 0}));
    drop(owner);
    let mut wire = Vec::new();
    write_replies(
        &mut wire,
        receiver,
        1,
        Instant::now() - Duration::from_secs(60),
        Duration::from_millis(1),
        &Shared::default(),
        &cancellation,
    )
    .unwrap();
    let mut reader = Cursor::new(wire);
    assert_eq!(header(&mut reader)["stream"], true);
    assert_eq!(header(&mut reader)["ok"], true);
    assert!(!cancellation.is_cancelled());
}

#[test]
fn abandoned_owner_closes_reply_with_error_instead_of_hanging() {
    let cancellation = CancellationToken::new();
    let (owner, receiver) = ReplySink::channel(1, cancellation.clone());
    drop(owner);
    let mut wire = Vec::new();
    write_replies(
        &mut wire,
        receiver,
        1,
        Instant::now(),
        Duration::from_secs(1),
        &Shared::default(),
        &cancellation,
    )
    .unwrap();
    assert_eq!(header(&mut Cursor::new(wire))["exit_code"], 1);
}

#[test]
fn shutdown_is_a_terminal_write_error_and_cancels_model_work() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let _client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (server, _) = listener.accept().unwrap();
    let shared = Shared::default();
    shared.stopping.store(true, Ordering::Release);
    let cancellation = CancellationToken::new();
    let mut writer = SocketWriter {
        stream: &server,
        shared: &shared,
        cancellation: &cancellation,
    };
    assert_eq!(
        writer
            .write_all(b"must not retry Interrupted forever")
            .unwrap_err()
            .kind(),
        io::ErrorKind::BrokenPipe
    );
    assert!(cancellation.is_cancelled());
}

#[test]
fn unfinished_header_does_not_block_other_connections_or_shutdown() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = listener.local_addr().unwrap();
    let bundle = bundle();
    let shared = Shared::default();
    let (tx, rx) = mpsc::sync_channel(2);
    let mut config = config();
    config.max_connections = 2;
    thread::scope(|scope| {
        let _stop = StopOnDrop(&shared.stopping);
        let acceptor = scope.spawn(|| {
            accept_connections(
                scope,
                &listener,
                &bundle,
                "token",
                address.port(),
                config,
                &shared,
                &tx,
            )
        });
        let mut unfinished = TcpStream::connect(address).unwrap();
        unfinished.write_all(b"{\"token\":").unwrap();
        let mut other = TcpStream::connect(address).unwrap();
        other
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        writeln!(other, "{{\"token\":\"wrong\"}}").unwrap();
        assert_eq!(header(&mut BufReader::new(other))["kind"], "auth");
        assert!(
            rx.try_recv().is_err(),
            "unauthenticated requests must never reach compute"
        );
        shared.stopping.store(true, Ordering::Release);
        acceptor.join().unwrap().unwrap();
    });
    assert_eq!(shared.connections.load(Ordering::Acquire), 0);
}

#[test]
fn connection_limit_refuses_overload_without_an_unbounded_worker() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = listener.local_addr().unwrap();
    let bundle = bundle();
    let shared = Shared::default();
    let (tx, _rx) = mpsc::sync_channel(1);
    let mut config = config();
    config.max_connections = 1;
    thread::scope(|scope| {
        let _stop = StopOnDrop(&shared.stopping);
        let acceptor = scope.spawn(|| {
            accept_connections(
                scope,
                &listener,
                &bundle,
                "token",
                address.port(),
                config,
                &shared,
                &tx,
            )
        });
        let _unfinished = TcpStream::connect(address).unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while shared.connections.load(Ordering::Acquire) == 0 {
            assert!(Instant::now() < deadline, "listener did not accept");
            thread::sleep(Duration::from_millis(5));
        }
        let other = TcpStream::connect(address).unwrap();
        other
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let response = header(&mut BufReader::new(other));
        assert_eq!(response["kind"], "synthesis");
        assert_eq!(response["exit_code"], 5);
        assert_eq!(shared.connections.load(Ordering::Acquire), 1);
        shared.stopping.store(true, Ordering::Release);
        acceptor.join().unwrap().unwrap();
    });
    assert_eq!(shared.connections.load(Ordering::Acquire), 0);
}

#[test]
fn disconnected_peer_releases_its_slot_before_a_cold_owner_finishes() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (server, _) = listener.accept().unwrap();
    let bundle = bundle();
    let shared = Shared::default();
    let (tx, rx) = mpsc::sync_channel(1);
    let speaker = vec![0.0; 1024];
    let request = super::super::WireRequest {
        language: SynthesisLanguage::English,
        text: "hello",
        normalize: "verbatim",
        text_locale: None,
        trace: false,
        speaker: &speaker,
        seed: 0,
    };
    let bytes = super::super::request_line(&bundle, &request, &[], None, Some(1), "token").unwrap();
    thread::scope(|scope| {
        let _stop = StopOnDrop(&shared.stopping);
        let slot = ConnectionSlot::take(&shared.connections, 1).unwrap();
        scope.spawn(|| {
            let _slot = slot;
            connection(server, &bundle, "token", 0, config(), &shared, &tx);
        });
        client.write_all(&bytes).unwrap();
        let still_loading = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        drop(client);
        let deadline = Instant::now() + Duration::from_secs(2);
        while shared.connections.load(Ordering::Acquire) != 0 {
            assert!(
                Instant::now() < deadline,
                "disconnected slot retained until hydration completes"
            );
            thread::sleep(Duration::from_millis(5));
        }
        assert!(still_loading.cancellation.is_cancelled());
        // The queued ReplySink remains live here: releasing the IO slot must not
        // depend on the synchronous model loader returning first.
        assert_eq!(still_loading.reply.samples(), 0);
    });
}

#[test]
fn retirement_flushes_finished_audio_before_stopping_writers() {
    let shared = Shared::default();
    let cancellation = CancellationToken::new();
    let (mut owner, receiver) = ReplySink::channel(1, cancellation.clone());
    owner.begin(SynthesisLanguage::English).unwrap();
    owner.packet(&vec![0.125; SAMPLES_PER_FRAME], 1).unwrap();
    owner.finish(json!({"ok": true, "samples": SAMPLES_PER_FRAME}));
    drop(owner);
    let (_tx, pending) = mpsc::sync_channel(1);
    let bytes = thread::scope(|scope| {
        let _stop = StopOnDrop(&shared.stopping);
        let slot = ConnectionSlot::take(&shared.connections, 1).unwrap();
        let writer = scope.spawn(|| {
            let _slot = slot;
            while !shared.retiring.load(Ordering::Acquire) {
                thread::yield_now();
            }
            let mut bytes = Vec::new();
            write_replies(
                &mut bytes,
                receiver,
                1,
                Instant::now(),
                Duration::from_secs(1),
                &shared,
                &cancellation,
            )
            .unwrap();
            bytes
        });
        drain_replies(&pending, &shared, 1, Duration::from_secs(2));
        assert_eq!(shared.connections.load(Ordering::Acquire), 0);
        assert!(!shared.stopping.load(Ordering::Acquire));
        writer.join().unwrap()
    });
    let mut reader = Cursor::new(bytes);
    assert_eq!(header(&mut reader)["stream"], true);
    assert_eq!(header(&mut reader)["packet_frames"], 1);
    assert_eq!(
        super::super::reply::read_pcm(&mut reader, SAMPLES_PER_FRAME).unwrap(),
        vec![0.125; SAMPLES_PER_FRAME]
    );
    assert_eq!(header(&mut reader)["ok"], true);
}

#[test]
fn retirement_drain_has_a_deadline_for_unresponsive_writers() {
    let shared = Shared::default();
    let _slot = ConnectionSlot::take(&shared.connections, 1).unwrap();
    let (_tx, pending) = mpsc::sync_channel(1);
    drain_replies(&pending, &shared, 1, Duration::ZERO);
    assert!(shared.retiring.load(Ordering::Acquire));
    assert_eq!(shared.connections.load(Ordering::Acquire), 1);
}

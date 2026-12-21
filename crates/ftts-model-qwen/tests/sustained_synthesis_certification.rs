//! Integration certification suite for FrankenOS audit #17:
//! sustained synthesis, first-audio latency, slow-consumer backpressure isolation,
//! cancellation during continuous batching, idle vs contended thread-grant scaling,
//! zero orphan workers, and exact PCM parity against the independent isolated reference.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use ftts_core::CancellationToken;
use ftts_core::audio::SAMPLES_PER_FRAME;
use ftts_model_qwen::certification::{
    BackpressureMode, ComputeRoute, ConcurrentStreamSpec, LoadedCertModel, compare_pcm_quality,
    run_concurrent_paragraphs, write_pinned_cert_model_fixture,
};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_dir(tag: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "ftts-audit17-{tag}-{}-{stamp}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn paragraph_spec(
    label: &str,
    text: &str,
    voice_seed: u64,
    max_frames: u64,
    packet_frames: usize,
    initial_packet_frames: Option<usize>,
) -> ConcurrentStreamSpec {
    ConcurrentStreamSpec {
        label: label.to_owned(),
        text: text.to_owned(),
        voice_seed,
        max_frames,
        packet_frames,
        initial_packet_frames,
        slow_consumer_interval: None,
        cancel_after_packets: None,
    }
}

#[test]
fn cold_vs_warm_and_default_vs_f32_reference_emit_complete_stage_telemetry_and_valid_pcm() {
    let dir = unique_dir("cold-warm-routes");
    let path = dir.join("cert_model.fttsq");
    let (digest, byte_len) = write_pinned_cert_model_fixture(&path, 0x1701).expect("write fixture");
    let cancel = CancellationToken::new();

    let (int8_model, int8_cold_load) =
        LoadedCertModel::load_cold(&path, &digest, ComputeRoute::OptimizedInt8Default, &cancel)
            .expect("load int8 default");
    let (f32_model, f32_cold_load) =
        LoadedCertModel::load_cold(&path, &digest, ComputeRoute::F32Reference, &cancel)
            .expect("load f32 reference");

    assert_eq!(int8_model.artifact_bytes(), byte_len);
    assert!(int8_cold_load > Duration::ZERO);
    assert!(f32_cold_load > Duration::ZERO);

    let spec = paragraph_spec(
        "utterance-short",
        "Sustained speech synthesis must keep first audio fast and stage telemetry honest.",
        0xAA17,
        6,
        3,
        Some(1),
    );

    let cold_int8 = run_concurrent_paragraphs(
        &int8_model,
        std::slice::from_ref(&spec),
        2,
        0,
        BackpressureMode::NonBlockingIsolated,
        int8_cold_load,
    )
    .expect("cold int8 run");
    let warm_int8 = run_concurrent_paragraphs(
        &int8_model,
        std::slice::from_ref(&spec),
        2,
        0,
        BackpressureMode::NonBlockingIsolated,
        Duration::ZERO,
    )
    .expect("warm int8 run");
    let warm_f32 = run_concurrent_paragraphs(
        &f32_model,
        std::slice::from_ref(&spec),
        2,
        0,
        BackpressureMode::NonBlockingIsolated,
        Duration::ZERO,
    )
    .expect("warm f32 reference run");

    assert!(cold_int8.worker_budget_respected);
    assert!(warm_int8.worker_budget_respected);
    assert!(warm_f32.worker_budget_respected);
    assert_eq!(cold_int8.orphan_workers, 0);
    assert_eq!(warm_int8.orphan_workers, 0);
    assert_eq!(warm_f32.orphan_workers, 0);
    assert!(
        warm_int8.worker_accounting.dispatches_completed > 0,
        "default W8A8 route must dispatch real parallel kernel work through HostWorkerPool"
    );
    assert!(
        warm_f32.worker_accounting.dispatches_completed > 0,
        "f32 reference route must dispatch real parallel kernel work through HostWorkerPool"
    );

    let s_cold = &cold_int8.streams[0];
    let s_warm = &warm_int8.streams[0];
    let s_ref = &warm_f32.streams[0];

    assert!(s_cold.completed_ok && s_warm.completed_ok && s_ref.completed_ok);
    assert_eq!(s_cold.sample_count as usize, 6 * SAMPLES_PER_FRAME);
    assert_eq!(s_warm.sample_count as usize, 6 * SAMPLES_PER_FRAME);
    assert_eq!(s_ref.sample_count as usize, 6 * SAMPLES_PER_FRAME);
    assert_eq!(s_warm.telemetry.first_packet_frames, Some(1));
    assert!(s_warm.telemetry.first_audio_latency.is_some());
    assert!(s_warm.telemetry.token_generation_time > Duration::ZERO);
    assert!(s_warm.telemetry.codec_time > Duration::ZERO);
    assert!(s_warm.telemetry.rtf().is_some());
    assert!(
        cold_int8.first_audio_distribution_ms.p50_ms > warm_int8.first_audio_distribution_ms.p50_ms,
        "cold TTFA must reflect model load overhead above warm TTFA"
    );

    let cold_vs_warm = compare_pcm_quality(&s_cold.pcm, &s_warm.pcm);
    assert!(
        cold_vs_warm.bit_identical,
        "cold and warm runs of the same route must produce bit-identical PCM"
    );
    assert!(
        s_warm.pcm.iter().any(|&v| v.abs() > 1e-6),
        "synthesized PCM must carry non-zero finite waveform"
    );

    let route_cmp = compare_pcm_quality(&s_ref.pcm, &s_warm.pcm);
    assert!(route_cmp.same_length);
    assert!(route_cmp.all_finite);
}

#[test]
fn fast_first_packet_reduces_first_audio_wait_with_bit_identical_pcm() {
    let dir = unique_dir("fast-first-packet");
    let path = dir.join("cert_model.fttsq");
    let (digest, _) = write_pinned_cert_model_fixture(&path, 0x1702).expect("write fixture");
    let cancel = CancellationToken::new();
    let (model, _) =
        LoadedCertModel::load_cold(&path, &digest, ComputeRoute::OptimizedInt8Default, &cancel)
            .expect("load model");

    let uniform_spec = paragraph_spec(
        "uniform-p4",
        "Fast first packet must preserve bit-identical streaming codec output.",
        0xBB17,
        8,
        4,
        None,
    );
    let fast_first_spec = paragraph_spec(
        "fast-first-p1-p4",
        "Fast first packet must preserve bit-identical streaming codec output.",
        0xBB17,
        8,
        4,
        Some(1),
    );

    let uniform = run_concurrent_paragraphs(
        &model,
        &[uniform_spec],
        2,
        0,
        BackpressureMode::NonBlockingIsolated,
        Duration::ZERO,
    )
    .expect("uniform run");
    let fast = run_concurrent_paragraphs(
        &model,
        &[fast_first_spec],
        2,
        0,
        BackpressureMode::NonBlockingIsolated,
        Duration::ZERO,
    )
    .expect("fast-first run");

    assert_eq!(uniform.streams[0].telemetry.first_packet_frames, Some(4));
    assert_eq!(fast.streams[0].telemetry.first_packet_frames, Some(1));
    assert!(
        fast.first_audio_distribution_ms.p50_ms < uniform.first_audio_distribution_ms.p50_ms,
        "initial_packet_frames=1 ({:.2} ms) must deliver first audio earlier than uniform packet_frames=4 ({:.2} ms)",
        fast.first_audio_distribution_ms.p50_ms,
        uniform.first_audio_distribution_ms.p50_ms
    );

    let cmp = compare_pcm_quality(&uniform.streams[0].pcm, &fast.streams[0].pcm);
    assert!(
        cmp.bit_identical,
        "changing initial_packet_frames from 4 to 1 must produce bit-identical 24 kHz PCM"
    );
}

#[test]
fn non_blocking_backpressure_eliminates_slow_consumer_peer_underruns_without_starvation() {
    let dir = unique_dir("slow-consumer-backpressure");
    let path = dir.join("cert_model.fttsq");
    let (digest, _) = write_pinned_cert_model_fixture(&path, 0x1703).expect("write fixture");
    let cancel = CancellationToken::new();
    let (model, _) =
        LoadedCertModel::load_cold(&path, &digest, ComputeRoute::OptimizedInt8Default, &cancel)
            .expect("load model");

    let mut specs = vec![
        ConcurrentStreamSpec {
            slow_consumer_interval: Some(Duration::from_millis(140)),
            ..paragraph_spec(
                "slow-consumer",
                "Slow downstream audio consumer must not starve healthy peers.",
                0xC001,
                5,
                2,
                Some(1),
            )
        },
        paragraph_spec(
            "healthy-peer-a",
            "First healthy concurrent paragraph stream must stay underrun-free.",
            0xC002,
            5,
            2,
            Some(1),
        ),
        paragraph_spec(
            "healthy-peer-b",
            "Second healthy concurrent paragraph stream must finish promptly.",
            0xC003,
            5,
            2,
            Some(1),
        ),
    ];

    // Capture isolated single-stream reference waveforms for bit-exact batch parity check.
    let mut isolated_refs = Vec::new();
    for spec in &specs {
        let mut solo = spec.clone();
        solo.slow_consumer_interval = None;
        let solo_run = run_concurrent_paragraphs(
            &model,
            &[solo],
            2,
            0,
            BackpressureMode::NonBlockingIsolated,
            Duration::ZERO,
        )
        .expect("solo reference");
        isolated_refs.push(solo_run.streams[0].pcm.clone());
    }

    // Legacy blocking mode: slow consumer sleeps 140ms per packet inside consume_pcm -> stalls
    // the shared cohort thread so healthy peers miss their 80ms first-packet playout deadline!
    let before = run_concurrent_paragraphs(
        &model,
        &specs,
        2,
        0,
        BackpressureMode::BlockingLegacy,
        Duration::ZERO,
    )
    .expect("before blocking baseline");

    // Fixed non-blocking isolated backpressure mode: slow consumer returns Backpressured while
    // peers stream unobstructed!
    let after = run_concurrent_paragraphs(
        &model,
        &specs,
        2,
        0,
        BackpressureMode::NonBlockingIsolated,
        Duration::ZERO,
    )
    .expect("after non-blocking backpressure");

    assert!(
        before.healthy_peer_underruns > 0,
        "legacy blocking slow consumer must trigger measurable peer underruns (observed {})",
        before.healthy_peer_underruns
    );
    assert_eq!(
        after.healthy_peer_underruns, 0,
        "non-blocking per-stream backpressure must eliminate peer underruns (observed {})",
        after.healthy_peer_underruns
    );
    assert!(
        after.streams[0].completed_ok,
        "slow consumer must complete without starvation"
    );
    assert!(
        after.streams[0].telemetry.backpressure_events > 0,
        "slow consumer must record explicit backpressure events"
    );
    assert!(
        after.streams[0].telemetry.backpressure_wait_time > Duration::ZERO,
        "slow consumer must record explicit backpressure wait time"
    );

    // Every stream (including the slow consumer) must remain bit-identical to its isolated solo run.
    for (idx, (stream, ref_pcm)) in after.streams.iter().zip(&isolated_refs).enumerate() {
        let cmp = compare_pcm_quality(ref_pcm, &stream.pcm);
        assert!(
            cmp.bit_identical,
            "stream {idx} (`{}`) diverged from isolated reference",
            stream.label
        );
    }

    // Also confirm cancellation during continuous batching with a slow consumer leaves zero orphans.
    specs[1].cancel_after_packets = Some(1);
    let with_cancel = run_concurrent_paragraphs(
        &model,
        &specs,
        2,
        0,
        BackpressureMode::NonBlockingIsolated,
        Duration::ZERO,
    )
    .expect("concurrent batch with cancel");
    assert!(with_cancel.streams[0].completed_ok);
    assert!(with_cancel.streams[1].cancelled);
    assert!(
        with_cancel.streams[1].sample_count
            < with_cancel.streams[1].expected_samples_if_complete as u64
    );
    assert!(with_cancel.streams[2].completed_ok);
    assert!(compare_pcm_quality(&isolated_refs[2], &with_cancel.streams[2].pcm).bit_identical);
    assert_eq!(with_cancel.orphan_workers, 0);
    assert!(with_cancel.worker_budget_respected);
}

#[test]
fn varied_worker_grants_under_idle_and_real_contention_preserve_budget_and_bit_exact_pcm() {
    let dir = unique_dir("worker-grants-contention");
    let path = dir.join("cert_model.fttsq");
    let (digest, _) = write_pinned_cert_model_fixture(&path, 0x1704).expect("write fixture");
    let cancel = CancellationToken::new();
    let (model, _) =
        LoadedCertModel::load_cold(&path, &digest, ComputeRoute::OptimizedInt8Default, &cancel)
            .expect("load model");

    let specs = vec![
        paragraph_spec(
            "para-1",
            "Contended worker grant paragraph one.",
            0xD001,
            4,
            2,
            Some(1),
        ),
        paragraph_spec(
            "para-2",
            "Contended worker grant paragraph two.",
            0xD002,
            4,
            2,
            Some(1),
        ),
    ];

    let mut reference_pcms: Option<Vec<Vec<f32>>> = None;
    for &(workers, contenders) in &[(1_usize, 0_usize), (2, 0), (4, 0), (1, 2), (2, 2), (4, 2)] {
        let run = run_concurrent_paragraphs(
            &model,
            &specs,
            workers,
            contenders,
            BackpressureMode::NonBlockingIsolated,
            Duration::ZERO,
        )
        .expect("grant run");
        assert!(
            run.worker_budget_respected,
            "worker budget violated for grant={workers}, contenders={contenders}: {:?}",
            run.worker_accounting
        );
        assert!(run.worker_accounting.peak_active_workers <= workers);
        assert_eq!(run.orphan_workers, 0);
        assert!(run.worker_accounting.dispatches_completed > 0);
        for stream in &run.streams {
            assert!(stream.completed_ok);
            assert_eq!(stream.sample_count as usize, 4 * SAMPLES_PER_FRAME);
        }
        let pcms: Vec<Vec<f32>> = run.streams.iter().map(|s| s.pcm.clone()).collect();
        if let Some(expected) = &reference_pcms {
            for (a, b) in expected.iter().zip(&pcms) {
                assert!(
                    compare_pcm_quality(a, b).bit_identical,
                    "PCM must be bit-identical across worker_grant={workers}, contenders={contenders}"
                );
            }
        } else {
            reference_pcms = Some(pcms);
        }
    }
}

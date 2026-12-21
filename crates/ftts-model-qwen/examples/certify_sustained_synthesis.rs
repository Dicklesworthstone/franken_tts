//! Reproducible `--release` certification harness for FrankenOS audit #17:
//! sustained synthesis, first-audio latency, contention across varied worker grants,
//! before-vs-after slow-consumer underrun elimination, mid-batch cancellation, and
//! independent reference PCM comparison.
//!
//! Normal replay:
//! ```sh
//! cargo run --locked --release -p ftts-model-qwen --example certify_sustained_synthesis
//! ```
//!
//! Failing controls (each MUST exit nonzero):
//! ```sh
//! cargo run --locked --release -p ftts-model-qwen --example certify_sustained_synthesis -- --failing-control=underrun-gate
//! cargo run --locked --release -p ftts-model-qwen --example certify_sustained_synthesis -- --failing-control=worker-budget
//! cargo run --locked --release -p ftts-model-qwen --example certify_sustained_synthesis -- --failing-control=pcm-divergence
//! ```

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use ftts_core::CancellationToken;
use ftts_core::audio::SAMPLES_PER_FRAME;
use ftts_kernels::compute::WorkerGrant;
use ftts_model_qwen::certification::{
    BackpressureMode, ComputeRoute, ConcurrentRunReport, ConcurrentStreamSpec, LoadedCertModel,
    PINNED_CERT_MODEL_FAMILY, RTF_CONVENTION, compare_pcm_quality, dispatched_int8_tier,
    read_process_memory, run_concurrent_paragraphs, write_pinned_cert_model_fixture,
};
use serde_json::{Value, json};

const FIXTURE_SEED: u64 = 0x17_2026;

fn work_dir(tag: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "ftts-audit17-cert-{tag}-{}-{stamp}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create cert work dir");
    dir
}

fn dur_ms(d: Duration) -> f64 {
    (d.as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0
}

fn summarize_run(report: &ConcurrentRunReport) -> Value {
    let stream_rows: Vec<Value> = report
        .streams
        .iter()
        .map(|s| {
            json!({
                "label": s.label,
                "completed_ok": s.completed_ok,
                "cancelled": s.cancelled,
                "is_slow_consumer": s.is_slow_consumer,
                "planned_cancel": s.planned_cancel,
                "packet_count": s.packet_count,
                "sample_count": s.sample_count,
                "first_packet_frames": s.telemetry.first_packet_frames,
                "pcm_sha256": s.pcm_sha256,
                "stages_ms": {
                    "queue": dur_ms(s.telemetry.queue_time),
                    "prefill": dur_ms(s.telemetry.prefill_time),
                    "token_generation": dur_ms(s.telemetry.token_generation_time),
                    "codec": dur_ms(s.telemetry.codec_time),
                    "backpressure_wait": dur_ms(s.telemetry.backpressure_wait_time),
                    "delivery": dur_ms(s.telemetry.delivery_time),
                    "first_audio": s.telemetry.first_audio_latency.map(dur_ms),
                    "total_wall": dur_ms(s.telemetry.total_wall_time),
                    "audio_duration": dur_ms(s.telemetry.audio_duration),
                },
                "rtf": s.telemetry.rtf(),
                "realtime_x": s.telemetry.realtime_x(),
                "underrun_count": s.telemetry.underrun_count,
                "max_underrun_stall_ms": dur_ms(s.telemetry.max_underrun_stall),
                "total_underrun_stall_ms": dur_ms(s.telemetry.total_underrun_stall),
                "backpressure_events": s.telemetry.backpressure_events,
            })
        })
        .collect();
    json!({
        "route": report.route.as_str(),
        "int8_tier": format!("{:?}", report.int8_tier),
        "backpressure_mode": report.backpressure_mode.as_str(),
        "worker_grant": report.worker_grant,
        "contender_threads": report.contender_threads,
        "model_load_ms": dur_ms(report.model_load_time),
        "total_wall_ms": dur_ms(report.total_batch_wall_time),
        "total_audio_duration_ms": dur_ms(report.total_audio_duration),
        "aggregate_rtf": report.aggregate_rtf,
        "rtf_convention": RTF_CONVENTION,
        "first_audio_ms": {
            "count": report.first_audio_distribution_ms.count,
            "min": report.first_audio_distribution_ms.min_ms,
            "p50": report.first_audio_distribution_ms.p50_ms,
            "p95": report.first_audio_distribution_ms.p95_ms,
            "max": report.first_audio_distribution_ms.max_ms,
            "mean": report.first_audio_distribution_ms.mean_ms,
        },
        "healthy_peer_underruns": report.healthy_peer_underruns,
        "total_underruns": report.total_underruns,
        "max_peer_stall_ms": report.max_peer_stall_ms,
        "workers": {
            "grant": report.worker_grant,
            "spawned": report.worker_accounting.spawned_workers,
            "joined": report.worker_accounting.joined_workers,
            "active_after_shutdown": report.worker_accounting.active_workers,
            "peak_active": report.worker_accounting.peak_active_workers,
            "dispatches_completed": report.worker_accounting.dispatches_completed,
            "orphan_workers": report.orphan_workers,
            "budget_respected": report.worker_budget_respected,
        },
        "memory": {
            "model_artifact_bytes": report.model_artifact_bytes,
            "process_vm_rss_bytes": report.memory.vm_rss_bytes,
            "process_vm_hwm_bytes": report.memory.vm_hwm_bytes,
        },
        "streams": stream_rows,
    })
}

fn spec(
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

fn run_failing_control(mode: &str) -> ExitCode {
    match mode {
        "worker-budget" => {
            let err = WorkerGrant::new(0);
            match err {
                Ok(_) => {
                    println!(
                        "{}",
                        json!({"mode": "failing-control:worker-budget", "verdict": "UNEXPECTED_PASS"})
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    println!(
                        "{}",
                        json!({
                            "mode": "failing-control:worker-budget",
                            "verdict": "REJECTED_AS_EXPECTED",
                            "observed_error": e.to_string(),
                        })
                    );
                    ExitCode::from(1)
                }
            }
        }
        "underrun-gate" => {
            let dir = work_dir("ctrl-underrun");
            let path = dir.join("cert_model.fttsq");
            let (digest, _) =
                write_pinned_cert_model_fixture(&path, FIXTURE_SEED).expect("write fixture");
            let cancel = CancellationToken::new();
            let (model, _) = LoadedCertModel::load_cold(
                &path,
                &digest,
                ComputeRoute::OptimizedInt8Default,
                &cancel,
            )
            .expect("load model");
            let specs = vec![
                ConcurrentStreamSpec {
                    slow_consumer_interval: Some(Duration::from_millis(140)),
                    ..spec(
                        "slow-consumer",
                        "Slow consumer blocking baseline triggers peer underrun gate.",
                        0x1001,
                        5,
                        2,
                        Some(1),
                    )
                },
                spec(
                    "peer-a",
                    "Peer stream A exposed to legacy blocking consumer.",
                    0x1002,
                    5,
                    2,
                    Some(1),
                ),
            ];
            let report = run_concurrent_paragraphs(
                &model,
                &specs,
                2,
                0,
                BackpressureMode::BlockingLegacy,
                Duration::ZERO,
            )
            .expect("blocking baseline run");
            if report.healthy_peer_underruns > 0 {
                println!(
                    "{}",
                    json!({
                        "mode": "failing-control:underrun-gate",
                        "verdict": "REJECTED_AS_EXPECTED",
                        "expected_max_peer_underruns": 0,
                        "observed_peer_underruns": report.healthy_peer_underruns,
                        "observed_max_peer_stall_ms": report.max_peer_stall_ms,
                    })
                );
                ExitCode::from(1)
            } else {
                println!(
                    "{}",
                    json!({"mode": "failing-control:underrun-gate", "verdict": "UNEXPECTED_PASS"})
                );
                ExitCode::SUCCESS
            }
        }
        "pcm-divergence" => {
            let dir = work_dir("ctrl-pcm");
            let path = dir.join("cert_model.fttsq");
            let (digest, _) =
                write_pinned_cert_model_fixture(&path, FIXTURE_SEED).expect("write fixture");
            let cancel = CancellationToken::new();
            let (model, _) = LoadedCertModel::load_cold(
                &path,
                &digest,
                ComputeRoute::OptimizedInt8Default,
                &cancel,
            )
            .expect("load model");
            let s = spec(
                "pcm-check",
                "Bit exact parity gate check.",
                0x2001,
                3,
                2,
                Some(1),
            );
            let run = run_concurrent_paragraphs(
                &model,
                &[s],
                1,
                0,
                BackpressureMode::NonBlockingIsolated,
                Duration::ZERO,
            )
            .expect("run");
            let reference = &run.streams[0].pcm;
            let mut corrupted = reference.clone();
            corrupted[0] = f32::from_bits(corrupted[0].to_bits() ^ 1);
            let cmp = compare_pcm_quality(reference, &corrupted);
            if !cmp.bit_identical {
                println!(
                    "{}",
                    json!({
                        "mode": "failing-control:pcm-divergence",
                        "verdict": "REJECTED_AS_EXPECTED",
                        "expected_bit_identical": true,
                        "observed_bit_identical": false,
                        "max_abs_diff": cmp.max_abs_diff,
                    })
                );
                ExitCode::from(1)
            } else {
                println!(
                    "{}",
                    json!({"mode": "failing-control:pcm-divergence", "verdict": "UNEXPECTED_PASS"})
                );
                ExitCode::SUCCESS
            }
        }
        other => {
            eprintln!("unknown --failing-control `{other}`");
            ExitCode::from(2)
        }
    }
}

fn main() -> ExitCode {
    for arg in std::env::args().skip(1) {
        if let Some(mode) = arg.strip_prefix("--failing-control=") {
            return run_failing_control(mode);
        }
    }

    let dir = work_dir("verify");
    let path = dir.join("cert_model.fttsq");
    let (digest, byte_len) =
        write_pinned_cert_model_fixture(&path, FIXTURE_SEED).expect("write cert fixture");
    let cancel = CancellationToken::new();

    let mut passed = 0_u64;
    let mut failed = 0_u64;
    let mut unrun = 0_u64;
    let mut gate_checks: Vec<Value> = Vec::new();
    let mut check = |name: &str, ok: bool, detail: Value| {
        if ok {
            passed += 1;
        } else {
            failed += 1;
        }
        gate_checks.push(json!({
            "gate": name,
            "status": if ok { "pass" } else { "fail" },
            "detail": detail,
        }));
    };

    // 1. Cold vs Warm utterances: Default Optimized W8A8 Route vs Independent F32 Reference Route.
    let (int8_model, int8_cold_load) =
        LoadedCertModel::load_cold(&path, &digest, ComputeRoute::OptimizedInt8Default, &cancel)
            .expect("cold load int8");
    let (f32_model, f32_cold_load) =
        LoadedCertModel::load_cold(&path, &digest, ComputeRoute::F32Reference, &cancel)
            .expect("cold load f32");

    let para_utterance = spec(
        "sustained-paragraph",
        "When sunlight strikes raindrops in the air, they act as a prism and form a rainbow. \
         Sustained synthesis must keep first-audio latency bounded and waveforms clean under contention.",
        0xA170,
        16,
        4,
        Some(1),
    );

    let cold_int8 = run_concurrent_paragraphs(
        &int8_model,
        std::slice::from_ref(&para_utterance),
        2,
        0,
        BackpressureMode::NonBlockingIsolated,
        int8_cold_load,
    )
    .expect("cold int8");
    let warm_int8 = run_concurrent_paragraphs(
        &int8_model,
        std::slice::from_ref(&para_utterance),
        2,
        0,
        BackpressureMode::NonBlockingIsolated,
        Duration::ZERO,
    )
    .expect("warm int8");
    let cold_f32 = run_concurrent_paragraphs(
        &f32_model,
        std::slice::from_ref(&para_utterance),
        2,
        0,
        BackpressureMode::NonBlockingIsolated,
        f32_cold_load,
    )
    .expect("cold f32");
    let warm_f32 = run_concurrent_paragraphs(
        &f32_model,
        std::slice::from_ref(&para_utterance),
        2,
        0,
        BackpressureMode::NonBlockingIsolated,
        Duration::ZERO,
    )
    .expect("warm f32");

    let int8_cold_warm_cmp =
        compare_pcm_quality(&cold_int8.streams[0].pcm, &warm_int8.streams[0].pcm);
    let route_cmp = compare_pcm_quality(&warm_f32.streams[0].pcm, &warm_int8.streams[0].pcm);
    check(
        "cold_vs_warm_and_f32_reference_parity",
        cold_int8.streams[0].completed_ok
            && warm_int8.streams[0].completed_ok
            && warm_f32.streams[0].completed_ok
            && int8_cold_warm_cmp.bit_identical
            && route_cmp.same_length
            && route_cmp.all_finite
            && warm_int8.streams[0].sample_count as usize == 16 * SAMPLES_PER_FRAME
            && cold_int8.worker_budget_respected
            && warm_int8.worker_budget_respected
            && warm_f32.worker_budget_respected,
        json!({
            "int8_cold_vs_warm_bit_identical": int8_cold_warm_cmp.bit_identical,
            "int8_vs_f32_same_length": route_cmp.same_length,
            "int8_vs_f32_all_finite": route_cmp.all_finite,
            "int8_vs_f32_max_abs_diff": route_cmp.max_abs_diff,
            "int8_vs_f32_rms_diff": route_cmp.rms_diff,
            "int8_vs_f32_snr_db": route_cmp.snr_db,
        }),
    );

    // 2. Before vs After Fix: Slow consumer (260 ms drain/packet) + uniform packet_frames=4
    //    vs NonBlockingIsolated + geometric packet ramp (1 -> 2 -> 4).
    let before_specs = vec![
        ConcurrentStreamSpec {
            slow_consumer_interval: Some(Duration::from_millis(260)),
            ..spec(
                "slow-consumer",
                "Slow consumer stream zero draining audio slowly.",
                0xB001,
                12,
                4,
                None,
            )
        },
        spec(
            "healthy-peer-1",
            "Healthy concurrent paragraph one must stay smooth.",
            0xB002,
            12,
            4,
            None,
        ),
        spec(
            "healthy-peer-2",
            "Healthy concurrent paragraph two must stay smooth.",
            0xB003,
            12,
            4,
            None,
        ),
        spec(
            "healthy-peer-3",
            "Healthy concurrent paragraph three must stay smooth.",
            0xB004,
            12,
            4,
            None,
        ),
    ];
    let after_specs: Vec<ConcurrentStreamSpec> = before_specs
        .iter()
        .map(|s| {
            let mut next = s.clone();
            next.initial_packet_frames = Some(1);
            next
        })
        .collect();

    // Isolated solo reference per stream for exact batch-vs-isolated parity proof.
    let solo_refs: Vec<Vec<f32>> = after_specs
        .iter()
        .map(|s| {
            let mut solo = s.clone();
            solo.slow_consumer_interval = None;
            run_concurrent_paragraphs(
                &int8_model,
                &[solo],
                2,
                0,
                BackpressureMode::NonBlockingIsolated,
                Duration::ZERO,
            )
            .expect("solo ref")
            .streams[0]
                .pcm
                .clone()
        })
        .collect();

    let before_slow = run_concurrent_paragraphs(
        &int8_model,
        &before_specs,
        2,
        0,
        BackpressureMode::BlockingLegacy,
        Duration::ZERO,
    )
    .expect("before slow consumer");
    let after_slow = run_concurrent_paragraphs(
        &int8_model,
        &after_specs,
        2,
        0,
        BackpressureMode::NonBlockingIsolated,
        Duration::ZERO,
    )
    .expect("after slow consumer");

    let all_after_bit_exact = after_slow
        .streams
        .iter()
        .zip(&solo_refs)
        .all(|(s, r)| s.completed_ok && compare_pcm_quality(r, &s.pcm).bit_identical);
    check(
        "before_vs_after_slow_consumer_underrun_and_ttfa_fix",
        before_slow.healthy_peer_underruns > 0
            && after_slow.healthy_peer_underruns == 0
            && after_slow.first_audio_distribution_ms.p50_ms
                < before_slow.first_audio_distribution_ms.p50_ms
            && all_after_bit_exact
            && after_slow.streams[0].telemetry.backpressure_events > 0
            && after_slow.orphan_workers == 0
            && after_slow.worker_budget_respected,
        json!({
            "before_healthy_peer_underruns": before_slow.healthy_peer_underruns,
            "after_healthy_peer_underruns": after_slow.healthy_peer_underruns,
            "before_max_peer_stall_ms": before_slow.max_peer_stall_ms,
            "after_max_peer_stall_ms": after_slow.max_peer_stall_ms,
            "before_first_audio_p50_ms": before_slow.first_audio_distribution_ms.p50_ms,
            "after_first_audio_p50_ms": after_slow.first_audio_distribution_ms.p50_ms,
            "all_streams_bit_identical_to_isolated": all_after_bit_exact,
        }),
    );

    // 3. Idle vs Contended execution across varied worker grants (1, 2, 4).
    let sustained_specs: Vec<ConcurrentStreamSpec> = after_specs
        .iter()
        .map(|s| {
            let mut clean = s.clone();
            clean.slow_consumer_interval = None;
            clean
        })
        .collect();
    let mut matrix_cells: Vec<Value> = Vec::new();
    let mut matrix_ok = true;
    for &(workers, contenders) in &[(1_usize, 0_usize), (2, 0), (4, 0), (1, 4), (2, 4), (4, 4)] {
        let rep = run_concurrent_paragraphs(
            &int8_model,
            &sustained_specs,
            workers,
            contenders,
            BackpressureMode::NonBlockingIsolated,
            Duration::ZERO,
        )
        .expect("matrix cell");
        let cell_bit_exact = rep
            .streams
            .iter()
            .zip(&solo_refs)
            .all(|(s, r)| s.completed_ok && compare_pcm_quality(r, &s.pcm).bit_identical);
        let cell_ok = rep.worker_budget_respected
            && rep.orphan_workers == 0
            && rep.worker_accounting.dispatches_completed > 0
            && rep.healthy_peer_underruns == 0
            && cell_bit_exact;
        if !cell_ok {
            matrix_ok = false;
        }
        matrix_cells.push(json!({
            "cell": format!("workers={workers},contenders={contenders}"),
            "status": if cell_ok { "pass" } else { "fail" },
            "bit_exact_isolated": cell_bit_exact,
            "summary": summarize_run(&rep),
        }));
    }
    check(
        "idle_vs_contended_worker_grant_matrix_1_2_4",
        matrix_ok,
        json!({"cells_evaluated": matrix_cells.len()}),
    );

    // 4. Slow consumer + mid-batch cancellation during continuous batching.
    let mut cancel_specs = after_specs.clone();
    cancel_specs[1].cancel_after_packets = Some(1);
    let cancel_rep = run_concurrent_paragraphs(
        &int8_model,
        &cancel_specs,
        2,
        2,
        BackpressureMode::NonBlockingIsolated,
        Duration::ZERO,
    )
    .expect("cancel + slow + contention run");
    let cancel_ok = cancel_rep.streams[0].completed_ok
        && cancel_rep.streams[1].cancelled
        && cancel_rep.streams[1].sample_count
            < cancel_rep.streams[1].expected_samples_if_complete as u64
        && cancel_rep.streams[2].completed_ok
        && cancel_rep.streams[3].completed_ok
        && compare_pcm_quality(&solo_refs[0], &cancel_rep.streams[0].pcm).bit_identical
        && compare_pcm_quality(&solo_refs[2], &cancel_rep.streams[2].pcm).bit_identical
        && compare_pcm_quality(&solo_refs[3], &cancel_rep.streams[3].pcm).bit_identical
        && cancel_rep.healthy_peer_underruns == 0
        && cancel_rep.orphan_workers == 0
        && cancel_rep.worker_budget_respected;
    check(
        "continuous_batch_cancellation_with_slow_consumer_and_contention",
        cancel_ok,
        json!({
            "cancelled_stream_samples": cancel_rep.streams[1].sample_count,
            "cancelled_stream_expected_full": cancel_rep.streams[1].expected_samples_if_complete,
            "healthy_peer_underruns": cancel_rep.healthy_peer_underruns,
            "orphan_workers": cancel_rep.orphan_workers,
        }),
    );

    // 5. Retain unavailable external 0.6B checkpoint cell explicitly.
    let external_cell = match std::env::var("FTTS_MODEL_DIR").ok() {
        Some(dir_str)
            if PathBuf::from(&dir_str)
                .join("qwen3-tts-12hz-0.6b-base.fttsq")
                .is_file() =>
        {
            json!({
                "cell": "external_qwen3_tts_0.6b_base_fttsq",
                "status": "AVAILABLE_NOT_RUN_IN_OFFLINE_HARNESS",
                "reason": "External 2.5 GB checkpoint detected via FTTS_MODEL_DIR; run warm_engine_e2e for full 0.6B wall-clock certification.",
            })
        }
        _ => {
            unrun += 1;
            json!({
                "cell": "external_qwen3_tts_0.6b_base_fttsq",
                "status": "UNAVAILABLE",
                "reason": "Pinned 2.5 GB external Qwen3-TTS-12Hz-0.6B-Base checkpoint is not installed on this host; retained explicitly as unrun rather than omitted or approximated.",
            })
        }
    };

    let final_mem = read_process_memory();
    let report = json!({
        "schema_version": "ftts_audit17_certification/v1",
        "issue": "Dicklesworthstone/franken_tts#17",
        "target_arch": std::env::consts::ARCH,
        "target_os": std::env::consts::OS,
        "profile": if cfg!(debug_assertions) { "debug" } else { "release" },
        "features": "default",
        "dispatched_int8_tier": format!("{:?}", dispatched_int8_tier()),
        "rtf_convention": RTF_CONVENTION,
        "replay_command": "cargo run --locked --release -p ftts-model-qwen --example certify_sustained_synthesis",
        "fixture": {
            "model_family": PINNED_CERT_MODEL_FAMILY,
            "seed": FIXTURE_SEED,
            "sha256": digest.as_str(),
            "bytes": byte_len,
        },
        "counts": {
            "passed": passed,
            "failed": failed,
            "ignored": 0,
            "unrun": unrun,
        },
        "gate_checks": gate_checks,
        "cold_warm_and_reference": {
            "cold_int8_default": summarize_run(&cold_int8),
            "warm_int8_default": summarize_run(&warm_int8),
            "cold_f32_reference": summarize_run(&cold_f32),
            "warm_f32_reference": summarize_run(&warm_f32),
        },
        "before_vs_after_fix": {
            "before_blocking_legacy_p4": summarize_run(&before_slow),
            "after_non_blocking_isolated_p1_p4": summarize_run(&after_slow),
        },
        "idle_vs_contended_worker_matrix": matrix_cells,
        "cancellation_under_contention": summarize_run(&cancel_rep),
        "unavailable_cells": [external_cell],
        "final_process_memory": {
            "vm_rss_bytes": final_mem.vm_rss_bytes,
            "vm_hwm_bytes": final_mem.vm_hwm_bytes,
        },
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report).expect("serialize certification report")
    );

    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

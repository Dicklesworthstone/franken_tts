//! Standalone public-API consumer example for FrankenOS UCR-18.
//!
//! Exercises the public `ftts_model_qwen::driver` boundary end-to-end without any internal crate
//! access, ambient caches, or network downloads, and emits a structured JSON verification receipt
//! with expected-versus-observed outcomes and separate `passed`/`failed`/`ignored`/`unrun` counts.
//!
//! Normal replay:
//! ```sh
//! cargo run --locked -p ftts-model-qwen --example shared_store_consumer
//! ```
//!
//! Negative-control replays (each MUST exit nonzero):
//! ```sh
//! cargo run --locked -p ftts-model-qwen --example shared_store_consumer -- --failing-control=tampered-digest
//! cargo run --locked -p ftts-model-qwen --example shared_store_consumer -- --failing-control=withdrawn-grant
//! cargo run --locked -p ftts-model-qwen --example shared_store_consumer -- --failing-control=readwrite-policy
//! cargo run --locked -p ftts-model-qwen --example shared_store_consumer -- --failing-control=budget-breach
//! ```

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use ftts_core::{CancellationToken, SynthesisRequest};
use ftts_model_qwen::driver::{
    AdmissionGrantRequest, ArtifactId, DriverError, InMemoryPcmSink, IsolatedPinnedArtifact,
    MappingAccessMode, MappingPolicy, ModelStoreId, OverlapChargingPolicy,
    PINNED_MINI_MODEL_FAMILY, PcmSampleSink, PlacementPolicy, PrefetchPolicy, SharedModelStore,
    SharedStoreSpeechDriver, SynthesisBudget, VoiceIdentity, deterministic_speaker_xvector,
    render_isolated_from_pinned_artifact, write_pinned_mini_model_fixture,
};
use ftts_model_qwen::sampler::SamplingMode;
use serde_json::{Value, json};

const UTTERANCE: &str = "FrankenOS UCR-18 shared model store speech synthesis check.";
const FIXTURE_SEED: u64 = 0x18_0018;

fn make_work_dir(tag: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "ftts-ucr18-consumer-{tag}-{}-{stamp}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create consumer work dir");
    dir
}

struct CancelAfterFirstPacketSink {
    packets: AtomicUsize,
    samples: Vec<f32>,
    finished: bool,
    cancel: CancellationToken,
}

impl PcmSampleSink for CancelAfterFirstPacketSink {
    fn push_packet(&mut self, samples: &[f32], _frames: usize) -> Result<(), String> {
        self.samples.extend_from_slice(samples);
        if self.packets.fetch_add(1, Ordering::AcqRel) == 0 {
            self.cancel.cancel();
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), String> {
        self.finished = true;
        Ok(())
    }
}

fn run_failing_control(mode: &str) -> ExitCode {
    let dir = make_work_dir(&format!("ctrl-{mode}"));
    let artifact_path = dir.join("pinned_mini.fttsq");
    let (digest, byte_len) =
        write_pinned_mini_model_fixture(&artifact_path, FIXTURE_SEED).expect("write fixture");
    let artifact_id = ArtifactId::new("ucr18-consumer-artifact").expect("artifact id");
    let driver = SharedStoreSpeechDriver::new();
    let cancel = CancellationToken::new();
    let budget = SynthesisBudget {
        max_frames: 4,
        heuristic_eos_backstop: false,
        packet_frames: 1,
        sampling_mode: SamplingMode::CanonicalGreedy,
        seed: 7,
        ..SynthesisBudget::default()
    };

    let outcome: Result<&'static str, DriverError> = match mode {
        "tampered-digest" => {
            let store = SharedModelStore::new(
                ModelStoreId::new("ucr18-ctrl-store").expect("store id"),
                byte_len * 2,
                OverlapChargingPolicy::SharedOncePerPinnedArtifact,
            )
            .expect("store");
            store.register_pinned_artifact(artifact_id.clone(), &artifact_path, digest.clone());
            let mut bytes = std::fs::read(&artifact_path).expect("read artifact");
            let idx = bytes.len() - 1;
            bytes[idx] ^= 0xFF;
            std::fs::write(&artifact_path, &bytes).expect("tamper artifact");
            let (grant, _rev) = store
                .issue_grant(AdmissionGrantRequest {
                    artifact_id,
                    digest,
                    mapping_policy: MappingPolicy::read_only(
                        OverlapChargingPolicy::SharedOncePerPinnedArtifact,
                    ),
                    allowed_placement: PlacementPolicy::HostDefault,
                    max_resident_bytes: byte_len * 2,
                    synthesis_budget: budget,
                })
                .expect("grant");
            driver
                .open_session(&store, &grant, &cancel)
                .map(|_| "unexpectedly opened tampered artifact")
        }
        "withdrawn-grant" => {
            let store = SharedModelStore::new(
                ModelStoreId::new("ucr18-ctrl-store").expect("store id"),
                byte_len * 2,
                OverlapChargingPolicy::SharedOncePerPinnedArtifact,
            )
            .expect("store");
            store.register_pinned_artifact(artifact_id.clone(), &artifact_path, digest.clone());
            let (grant, revoker) = store
                .issue_grant(AdmissionGrantRequest {
                    artifact_id,
                    digest,
                    mapping_policy: MappingPolicy::read_only(
                        OverlapChargingPolicy::SharedOncePerPinnedArtifact,
                    ),
                    allowed_placement: PlacementPolicy::HostDefault,
                    max_resident_bytes: byte_len * 2,
                    synthesis_budget: budget,
                })
                .expect("grant");
            revoker.withdraw("negative-control withdrawal");
            driver
                .open_session(&store, &grant, &cancel)
                .map(|_| "unexpectedly opened withdrawn grant")
        }
        "readwrite-policy" => {
            let store = SharedModelStore::new(
                ModelStoreId::new("ucr18-ctrl-store").expect("store id"),
                byte_len * 2,
                OverlapChargingPolicy::SharedOncePerPinnedArtifact,
            )
            .expect("store");
            store.register_pinned_artifact(artifact_id.clone(), &artifact_path, digest.clone());
            store
                .issue_grant(AdmissionGrantRequest {
                    artifact_id,
                    digest,
                    mapping_policy: MappingPolicy {
                        access: MappingAccessMode::ReadWrite,
                        prefetch: PrefetchPolicy::OnDemandOnly,
                        placement: PlacementPolicy::HostDefault,
                        overlap_charging: OverlapChargingPolicy::SharedOncePerPinnedArtifact,
                    },
                    allowed_placement: PlacementPolicy::HostDefault,
                    max_resident_bytes: byte_len * 2,
                    synthesis_budget: budget,
                })
                .map(|_| "unexpectedly issued read_write grant")
        }
        "budget-breach" => {
            let store = SharedModelStore::new(
                ModelStoreId::new("ucr18-ctrl-store").expect("store id"),
                byte_len, // 1x budget: second ChargePerMapping overlap MUST fail
                OverlapChargingPolicy::ChargePerMapping,
            )
            .expect("store");
            store.register_pinned_artifact(artifact_id.clone(), &artifact_path, digest.clone());
            let mk = || {
                store
                    .issue_grant(AdmissionGrantRequest {
                        artifact_id: artifact_id.clone(),
                        digest: digest.clone(),
                        mapping_policy: MappingPolicy::read_only(
                            OverlapChargingPolicy::ChargePerMapping,
                        ),
                        allowed_placement: PlacementPolicy::HostDefault,
                        max_resident_bytes: byte_len,
                        synthesis_budget: budget,
                    })
                    .expect("grant")
            };
            let (g1, _r1) = mk();
            let (g2, _r2) = mk();
            let _s1 = driver
                .open_session(&store, &g1, &cancel)
                .expect("first open");
            driver
                .open_session(&store, &g2, &cancel)
                .map(|_| "unexpectedly admitted over-budget overlapping mapping")
        }
        other => {
            eprintln!("unknown --failing-control mode `{other}`");
            return ExitCode::from(2);
        }
    };

    match outcome {
        Ok(msg) => {
            println!(
                "{}",
                json!({
                    "schema_version": "ftts_ucr18_consumer/v1",
                    "mode": format!("failing-control:{mode}"),
                    "verdict": "UNEXPECTED_PASS",
                    "detail": msg,
                })
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            println!(
                "{}",
                json!({
                    "schema_version": "ftts_ucr18_consumer/v1",
                    "mode": format!("failing-control:{mode}"),
                    "verdict": "REJECTED_AS_EXPECTED",
                    "observed_error": err.to_string(),
                })
            );
            ExitCode::from(1)
        }
    }
}

fn main() -> ExitCode {
    for arg in std::env::args().skip(1) {
        if let Some(mode) = arg.strip_prefix("--failing-control=") {
            return run_failing_control(mode);
        }
    }

    let dir = make_work_dir("verify");
    let artifact_path = dir.join("pinned_mini.fttsq");
    let (digest, byte_len) =
        write_pinned_mini_model_fixture(&artifact_path, FIXTURE_SEED).expect("write fixture");
    let original_bytes = std::fs::read(&artifact_path).expect("read fixture bytes");

    let driver = SharedStoreSpeechDriver::new();
    let artifact_id = ArtifactId::new("ucr18-pinned-mini").expect("artifact id");
    let budget = SynthesisBudget {
        max_frames: 4,
        heuristic_eos_backstop: false,
        packet_frames: 1,
        sampling_mode: SamplingMode::CanonicalGreedy,
        seed: 7,
        ..SynthesisBudget::default()
    };
    let request = SynthesisRequest::new(UTTERANCE);
    let voice_a = VoiceIdentity::from_xvector("voice-a", deterministic_speaker_xvector(0x1111))
        .expect("voice a");
    let voice_b = VoiceIdentity::from_xvector("voice-b", deterministic_speaker_xvector(0x2222))
        .expect("voice b");
    let cancel = CancellationToken::new();

    // Independent isolated reference renders.
    let isolated_ref = IsolatedPinnedArtifact {
        path: &artifact_path,
        expected_digest: &digest,
        tokenizer_override: None,
    };
    let mut iso_a = InMemoryPcmSink::new();
    render_isolated_from_pinned_artifact(
        isolated_ref,
        &request,
        &voice_a,
        budget,
        &cancel,
        &mut iso_a,
    )
    .expect("isolated voice-a");
    let mut iso_b = InMemoryPcmSink::new();
    render_isolated_from_pinned_artifact(
        isolated_ref,
        &request,
        &voice_b,
        budget,
        &cancel,
        &mut iso_b,
    )
    .expect("isolated voice-b");

    let mut cases: Vec<Value> = Vec::new();
    let mut passed = 0u64;
    let mut failed = 0u64;
    let mut record = |name: &str, ok: bool, expected: Value, observed: Value| {
        if ok {
            passed += 1;
        } else {
            failed += 1;
        }
        cases.push(json!({
            "case": name,
            "status": if ok { "pass" } else { "fail" },
            "expected": expected,
            "observed": observed,
        }));
    };

    // Case 1: SharedOnce overlap charging + bit-identical PCM parity + voice switch + quiescence.
    let shared_store = SharedModelStore::new(
        ModelStoreId::new("frankenos-ucr18-shared").expect("store id"),
        byte_len,
        OverlapChargingPolicy::SharedOncePerPinnedArtifact,
    )
    .expect("shared store");
    shared_store.register_pinned_artifact(artifact_id.clone(), &artifact_path, digest.clone());

    let (ga, _ra) = shared_store
        .issue_grant(AdmissionGrantRequest {
            artifact_id: artifact_id.clone(),
            digest: digest.clone(),
            mapping_policy: MappingPolicy {
                access: MappingAccessMode::ReadOnly,
                prefetch: PrefetchPolicy::OnDemandOnly,
                placement: PlacementPolicy::SharedPool("pool-tts".to_owned()),
                overlap_charging: OverlapChargingPolicy::SharedOncePerPinnedArtifact,
            },
            allowed_placement: PlacementPolicy::SharedPool("pool-tts".to_owned()),
            max_resident_bytes: byte_len,
            synthesis_budget: budget,
        })
        .expect("grant a");
    let (gb, _rb) = shared_store
        .issue_grant(AdmissionGrantRequest {
            artifact_id: artifact_id.clone(),
            digest: digest.clone(),
            mapping_policy: MappingPolicy {
                access: MappingAccessMode::ReadOnly,
                prefetch: PrefetchPolicy::OnDemandOnly,
                placement: PlacementPolicy::SharedPool("pool-tts".to_owned()),
                overlap_charging: OverlapChargingPolicy::SharedOncePerPinnedArtifact,
            },
            allowed_placement: PlacementPolicy::SharedPool("pool-tts".to_owned()),
            max_resident_bytes: byte_len,
            synthesis_budget: budget,
        })
        .expect("grant b");

    let mut sa = driver
        .open_session(&shared_store, &ga, &cancel)
        .expect("open sa");
    let sb = driver
        .open_session(&shared_store, &gb, &cancel)
        .expect("open sb");
    let overlap_acc = shared_store.accounting();
    record(
        "shared_once_overlap_charging",
        overlap_acc.active_mappings == 2
            && overlap_acc.cached_artifacts == 1
            && overlap_acc.charged_resident_bytes == byte_len
            && sa.shares_readonly_mapping_with(&sb),
        json!({"active_mappings": 2, "cached_artifacts": 1, "charged_resident_bytes": byte_len, "shared_ptr": true}),
        json!({
            "active_mappings": overlap_acc.active_mappings,
            "cached_artifacts": overlap_acc.cached_artifacts,
            "charged_resident_bytes": overlap_acc.charged_resident_bytes,
            "shared_ptr": sa.shares_readonly_mapping_with(&sb),
        }),
    );

    let bound_a = sa.bind_voice(voice_a).expect("bind a");
    let prep_a = sa
        .prepare_acoustic_input(&request, &bound_a)
        .expect("prepare a");
    let mut shared_a = InMemoryPcmSink::new();
    let rep_a = sa
        .render_to_pcm_sink(&prep_a, &cancel, &mut shared_a)
        .expect("render a");
    record(
        "pinned_utterance_parity_voice_a",
        shared_a.is_finished()
            && shared_a.pcm_sha256() == iso_a.pcm_sha256()
            && shared_a.samples().len() == iso_a.samples().len(),
        json!({"pcm_sha256": iso_a.pcm_sha256(), "samples": iso_a.samples().len()}),
        json!({
            "pcm_sha256": shared_a.pcm_sha256(),
            "samples": shared_a.samples().len(),
            "frames": rep_a.synthesis.synthesis.generated_frames,
        }),
    );

    let bound_b = sa.bind_voice(voice_b).expect("switch to b");
    let prep_b = sa
        .prepare_acoustic_input(&request, &bound_b)
        .expect("prepare b");
    let mut shared_b = InMemoryPcmSink::new();
    sa.render_to_pcm_sink(&prep_b, &cancel, &mut shared_b)
        .expect("render b");
    record(
        "voice_switch_parity_voice_b",
        shared_b.is_finished()
            && shared_b.pcm_sha256() == iso_b.pcm_sha256()
            && shared_b.pcm_sha256() != shared_a.pcm_sha256(),
        json!({"pcm_sha256": iso_b.pcm_sha256(), "distinct_from_voice_a": true}),
        json!({
            "pcm_sha256": shared_b.pcm_sha256(),
            "distinct_from_voice_a": shared_b.pcm_sha256() != shared_a.pcm_sha256(),
        }),
    );

    // Teardown cancellation mid-render.
    let td_cancel = CancellationToken::new();
    let mut td_sink = CancelAfterFirstPacketSink {
        packets: AtomicUsize::new(0),
        samples: Vec::new(),
        finished: false,
        cancel: td_cancel.clone(),
    };
    let td_err = sa.render_to_pcm_sink(&prep_b, &td_cancel, &mut td_sink);
    record(
        "teardown_mid_render_cancel",
        matches!(td_err, Err(DriverError::Cancelled))
            && !td_sink.finished
            && !td_sink.samples.is_empty()
            && td_sink.samples.len() < iso_b.samples().len(),
        json!({"error": "Cancelled", "finished": false, "partial_samples": true}),
        json!({
            "error": td_err.err().map(|e| e.to_string()),
            "finished": td_sink.finished,
            "samples_before_stop": td_sink.samples.len(),
            "full_samples": iso_b.samples().len(),
        }),
    );

    // Drop sessions -> verify quiescence.
    drop(sb);
    let mid_quiesce = shared_store.accounting();
    drop(sa);
    let post_quiesce = shared_store.accounting();
    record(
        "resident_bytes_through_quiescence",
        mid_quiesce.active_mappings == 1
            && mid_quiesce.charged_resident_bytes == byte_len
            && post_quiesce.quiesced
            && post_quiesce.charged_resident_bytes == 0
            && post_quiesce.cached_artifacts == 0,
        json!({"mid_charged": byte_len, "post_charged": 0, "quiesced": true}),
        json!({
            "mid_charged": mid_quiesce.charged_resident_bytes,
            "post_charged": post_quiesce.charged_resident_bytes,
            "quiesced": post_quiesce.quiesced,
        }),
    );

    // Case 2: ChargePerMapping overlap charging + budget ceiling enforcement.
    let per_map_store = SharedModelStore::new(
        ModelStoreId::new("frankenos-ucr18-per-mapping").expect("store id"),
        byte_len * 2,
        OverlapChargingPolicy::ChargePerMapping,
    )
    .expect("per-map store");
    per_map_store.register_pinned_artifact(artifact_id.clone(), &artifact_path, digest.clone());
    let mk_pm = || {
        per_map_store
            .issue_grant(AdmissionGrantRequest {
                artifact_id: artifact_id.clone(),
                digest: digest.clone(),
                mapping_policy: MappingPolicy::read_only(OverlapChargingPolicy::ChargePerMapping),
                allowed_placement: PlacementPolicy::HostDefault,
                max_resident_bytes: byte_len,
                synthesis_budget: budget,
            })
            .expect("pm grant")
    };
    let (pm_g1, _r1) = mk_pm();
    let (pm_g2, _r2) = mk_pm();
    let (pm_g3, _r3) = mk_pm();
    let pm_s1 = driver
        .open_session(&per_map_store, &pm_g1, &cancel)
        .expect("pm s1");
    let pm_s2 = driver
        .open_session(&per_map_store, &pm_g2, &cancel)
        .expect("pm s2");
    let pm_two = per_map_store.accounting();
    let pm_s3_err = driver.open_session(&per_map_store, &pm_g3, &cancel);
    drop(pm_s1);
    drop(pm_s2);
    let pm_end = per_map_store.accounting();
    record(
        "charge_per_mapping_overlap_and_ceiling",
        pm_two.charged_resident_bytes == byte_len * 2
            && matches!(pm_s3_err, Err(DriverError::BudgetExceeded { .. }))
            && pm_end.quiesced,
        json!({"two_users_charged": byte_len * 2, "third_user": "BudgetExceeded", "quiesced": true}),
        json!({
            "two_users_charged": pm_two.charged_resident_bytes,
            "third_user": pm_s3_err.err().map(|e| e.to_string()),
            "quiesced": pm_end.quiesced,
        }),
    );

    // Case 3: Tampered digest + withdrawn admission retain zero stale cache entries.
    let mut tampered = original_bytes.clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 0x01;
    std::fs::write(&artifact_path, &tampered).expect("tamper bytes");
    let (gt, _rt) = shared_store
        .issue_grant(AdmissionGrantRequest {
            artifact_id: artifact_id.clone(),
            digest: digest.clone(),
            mapping_policy: MappingPolicy::read_only(
                OverlapChargingPolicy::SharedOncePerPinnedArtifact,
            ),
            allowed_placement: PlacementPolicy::HostDefault,
            max_resident_bytes: byte_len,
            synthesis_budget: budget,
        })
        .expect("grant for tamper check");
    let tamper_err = driver.open_session(&shared_store, &gt, &cancel);
    let after_tamper = shared_store.accounting();
    std::fs::write(&artifact_path, &original_bytes).expect("restore bytes");

    let (gw, rw) = shared_store
        .issue_grant(AdmissionGrantRequest {
            artifact_id,
            digest: digest.clone(),
            mapping_policy: MappingPolicy::read_only(
                OverlapChargingPolicy::SharedOncePerPinnedArtifact,
            ),
            allowed_placement: PlacementPolicy::HostDefault,
            max_resident_bytes: byte_len,
            synthesis_budget: budget,
        })
        .expect("grant for withdraw check");
    rw.withdraw("consumer revocation test");
    let withdraw_err = driver.open_session(&shared_store, &gw, &cancel);
    let after_withdraw = shared_store.accounting();

    record(
        "tamper_and_withdraw_zero_stale_cache",
        matches!(tamper_err, Err(DriverError::DigestMismatch { .. }))
            && after_tamper.cached_artifacts == 0
            && matches!(withdraw_err, Err(DriverError::AdmissionWithdrawn { .. }))
            && after_withdraw.cached_artifacts == 0
            && after_withdraw.quiesced,
        json!({"tamper_error": "DigestMismatch", "withdraw_error": "AdmissionWithdrawn", "cached_artifacts": 0}),
        json!({
            "tamper_error": tamper_err.err().map(|e| e.to_string()),
            "withdraw_error": withdraw_err.err().map(|e| e.to_string()),
            "cached_after_tamper": after_tamper.cached_artifacts,
            "cached_after_withdraw": after_withdraw.cached_artifacts,
        }),
    );

    let receipt = json!({
        "schema_version": "ftts_ucr18_consumer/v1",
        "ucr": "UCR-18",
        "mode": "verify",
        "target_arch": std::env::consts::ARCH,
        "target_os": std::env::consts::OS,
        "features": "default",
        "replay_command": "cargo run --locked -p ftts-model-qwen --example shared_store_consumer",
        "fixture": {
            "model_family": PINNED_MINI_MODEL_FAMILY,
            "seed": FIXTURE_SEED,
            "sha256": digest.as_str(),
            "bytes": byte_len,
        },
        "counts": {
            "passed": passed,
            "failed": failed,
            "ignored": 0,
            "unrun": 0,
        },
        "cases": cases,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&receipt).expect("format receipt")
    );

    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

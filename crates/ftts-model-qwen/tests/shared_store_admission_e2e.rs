//! End-to-end acceptance tests for FrankenOS UCR-18:
//! shared model store, revocable admission grants, read-only mapping & placement policy,
//! private voice/request isolation, exact PCM parity with the isolated path, teardown
//! cancellation, and overlap resident-byte charging through quiescence.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use ftts_artifacts::voice::{ConsentAttestation, ConsentMethod, VoicePack, serialize_voice_pack};
use ftts_core::audio::SAMPLES_PER_FRAME;
use ftts_core::{CancellationToken, SynthesisRequest};
use ftts_kernels::mmap::MemoryAdvice;
use ftts_model_qwen::driver::{
    AdmissionGrantRequest, AdmissionRevoker, ArtifactId, DriverError, InMemoryPcmSink,
    IsolatedPinnedArtifact, MappingAccessMode, MappingPolicy, ModelStoreId, OverlapChargingPolicy,
    PcmSampleSink, PinnedDigest, PlacementPolicy, PrefetchPolicy, SharedModelStore,
    SharedStoreSpeechDriver, SynthesisBudget, VoiceIdentity, deterministic_speaker_xvector,
    render_isolated_from_pinned_artifact, write_pinned_mini_model_fixture,
};
use ftts_model_qwen::sampler::SamplingMode;

static TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

fn unique_test_dir(label: &str) -> PathBuf {
    let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "ftts-ucr18-{label}-{}-{stamp}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create test temp dir");
    dir
}

fn make_voice_pack_bytes(name: &str, seed: u64) -> Vec<u8> {
    let embedding = deterministic_speaker_xvector(seed);
    let pack = VoicePack::from_quick_enrollment(
        &embedding,
        &"a".repeat(64),
        24_000,
        ConsentAttestation {
            attested: true,
            method: ConsentMethod::Flag,
        },
        &format!("ftts-ucr18-test-{name}"),
    )
    .expect("construct quick voice pack");
    serialize_voice_pack(&pack).expect("serialize voice pack")
}

fn test_budget(max_frames: u64, packet_frames: usize) -> SynthesisBudget {
    SynthesisBudget {
        max_frames,
        heuristic_eos_backstop: false,
        packet_frames,
        sampling_mode: SamplingMode::CanonicalGreedy,
        seed: 42,
        ..SynthesisBudget::default()
    }
}

fn same_f32_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn pinned_readonly_mapping_rejects_readwrite_placement_and_unregistered_without_fallback() {
    let dir = unique_test_dir("policy-boundary");
    let artifact_path = dir.join("pinned_mini.fttsq");
    let (digest, byte_len) =
        write_pinned_mini_model_fixture(&artifact_path, 0x1801).expect("write fixture");

    let store_id = ModelStoreId::new("frankenos-store-alpha").expect("store id");
    let artifact_id = ArtifactId::new("tts-mini-pinned").expect("artifact id");
    let store = SharedModelStore::new(
        store_id.clone(),
        byte_len * 4,
        OverlapChargingPolicy::SharedOncePerPinnedArtifact,
    )
    .expect("create store");
    store.register_pinned_artifact(artifact_id.clone(), &artifact_path, digest.clone());

    let driver = SharedStoreSpeechDriver::new();
    let cancel = CancellationToken::new();

    // 1. Read-write mapping policy MUST be rejected fail-closed.
    let rw_err = store
        .issue_grant(AdmissionGrantRequest {
            artifact_id: artifact_id.clone(),
            digest: digest.clone(),
            mapping_policy: MappingPolicy {
                access: MappingAccessMode::ReadOnly,
                prefetch: PrefetchPolicy::OnDemandOnly,
                placement: PlacementPolicy::NumaNode(0),
                overlap_charging: OverlapChargingPolicy::SharedOncePerPinnedArtifact,
            },
            allowed_placement: PlacementPolicy::NumaNode(1),
            max_resident_bytes: byte_len * 2,
            synthesis_budget: test_budget(4, 2),
        })
        .err()
        .expect("mismatched placement must fail");
    assert!(matches!(
        rw_err,
        DriverError::PlacementPolicyViolation { .. }
    ));

    let rw_policy_err = store
        .issue_grant(AdmissionGrantRequest {
            artifact_id: artifact_id.clone(),
            digest: digest.clone(),
            mapping_policy: MappingPolicy {
                access: MappingAccessMode::ReadWrite,
                prefetch: PrefetchPolicy::OnDemandOnly,
                placement: PlacementPolicy::HostDefault,
                overlap_charging: OverlapChargingPolicy::SharedOncePerPinnedArtifact,
            },
            allowed_placement: PlacementPolicy::HostDefault,
            max_resident_bytes: byte_len * 2,
            synthesis_budget: test_budget(4, 2),
        })
        .err()
        .expect("read_write mapping must fail closed");
    assert!(matches!(
        rw_policy_err,
        DriverError::MappingPolicyViolation(_)
    ));

    // 2. Unregistered artifact MUST fail closed without falling back to ambient cache or download.
    let unknown_id = ArtifactId::new("qwen3-tts-12hz-0.6b-base").expect("unknown id");
    let missing_err = store
        .issue_grant(AdmissionGrantRequest {
            artifact_id: unknown_id,
            digest: digest.clone(),
            mapping_policy: MappingPolicy::read_only(
                OverlapChargingPolicy::SharedOncePerPinnedArtifact,
            ),
            allowed_placement: PlacementPolicy::HostDefault,
            max_resident_bytes: byte_len * 2,
            synthesis_budget: test_budget(4, 2),
        })
        .err()
        .expect("unregistered artifact must fail closed");
    assert!(matches!(
        missing_err,
        DriverError::ArtifactNotRegistered { .. }
    ));

    // 3. Grant issued by Store A MUST be rejected by Store B.
    let (grant, _revoker) = store
        .issue_grant(AdmissionGrantRequest {
            artifact_id: artifact_id.clone(),
            digest: digest.clone(),
            mapping_policy: MappingPolicy {
                access: MappingAccessMode::ReadOnly,
                prefetch: PrefetchPolicy::OnDemandOnly,
                placement: PlacementPolicy::SharedPool("pool-tts-0".to_owned()),
                overlap_charging: OverlapChargingPolicy::SharedOncePerPinnedArtifact,
            },
            allowed_placement: PlacementPolicy::SharedPool("pool-tts-0".to_owned()),
            max_resident_bytes: byte_len * 2,
            synthesis_budget: test_budget(4, 2),
        })
        .expect("valid grant");

    let other_store = SharedModelStore::new(
        ModelStoreId::new("frankenos-store-beta").expect("other store id"),
        byte_len * 4,
        OverlapChargingPolicy::SharedOncePerPinnedArtifact,
    )
    .expect("create other store");
    other_store.register_pinned_artifact(artifact_id, &artifact_path, digest);
    let cross_store_err = driver
        .open_session(&other_store, &grant, &cancel)
        .err()
        .expect("grant from store A must fail against store B");
    assert!(matches!(
        cross_store_err,
        DriverError::StoreIdentityMismatch { .. }
    ));
    assert!(other_store.accounting().quiesced);

    // 4. Valid read-only OnDemandOnly mapping succeeds and issues zero MADV_WILLNEED hints.
    let session = driver
        .open_session(&store, &grant, &cancel)
        .expect("open valid read-only session");
    assert_eq!(session.mapped_bytes(), byte_len);
    assert!(
        session
            .page_advice()
            .iter()
            .all(|advice| advice.requested != Some(MemoryAdvice::WillNeed)),
        "OnDemandOnly policy must never issue MADV_WILLNEED"
    );
    drop(session);
    assert!(store.accounting().quiesced);
}

#[test]
fn tampered_digest_and_withdrawn_admission_fail_without_retaining_stale_cache() {
    let dir = unique_test_dir("tamper-and-withdraw");
    let artifact_path = dir.join("pinned_mini.fttsq");
    let (digest, byte_len) =
        write_pinned_mini_model_fixture(&artifact_path, 0x1802).expect("write fixture");
    let original_bytes = std::fs::read(&artifact_path).expect("read original bytes");

    let store = SharedModelStore::new(
        ModelStoreId::new("frankenos-tamper-store").expect("store id"),
        byte_len * 4,
        OverlapChargingPolicy::SharedOncePerPinnedArtifact,
    )
    .expect("create store");
    let artifact_id = ArtifactId::new("tts-pinned-v1").expect("artifact id");
    store.register_pinned_artifact(artifact_id.clone(), &artifact_path, digest.clone());

    let driver = SharedStoreSpeechDriver::new();
    let cancel = CancellationToken::new();

    // 1. Wrong pinned digest in grant request fails closed and leaves zero cache entries.
    let wrong_digest = PinnedDigest::parse("0".repeat(64)).expect("parse hex");
    let wrong_err = store
        .issue_grant(AdmissionGrantRequest {
            artifact_id: artifact_id.clone(),
            digest: wrong_digest,
            mapping_policy: MappingPolicy::read_only(
                OverlapChargingPolicy::SharedOncePerPinnedArtifact,
            ),
            allowed_placement: PlacementPolicy::HostDefault,
            max_resident_bytes: byte_len * 2,
            synthesis_budget: test_budget(4, 2),
        })
        .err()
        .expect("mismatched digest must fail");
    assert!(matches!(wrong_err, DriverError::DigestMismatch { .. }));
    let acc = store.accounting();
    assert_eq!(acc.cached_artifacts, 0);
    assert_eq!(acc.charged_resident_bytes, 0);
    assert_eq!(acc.total_digest_mismatches, 1);

    // 2. Tamper with 1 byte on disk after registration -> mapping MUST fail closed with zero cache.
    let mut tampered_bytes = original_bytes.clone();
    let last_idx = tampered_bytes.len() - 1;
    tampered_bytes[last_idx] ^= 0x01;
    std::fs::write(&artifact_path, &tampered_bytes).expect("write tampered bytes");

    let (grant_tampered, _revoker_tampered) = store
        .issue_grant(AdmissionGrantRequest {
            artifact_id: artifact_id.clone(),
            digest: digest.clone(),
            mapping_policy: MappingPolicy::read_only(
                OverlapChargingPolicy::SharedOncePerPinnedArtifact,
            ),
            allowed_placement: PlacementPolicy::HostDefault,
            max_resident_bytes: byte_len * 2,
            synthesis_budget: test_budget(4, 2),
        })
        .expect("grant issued against registered digest");
    let tamper_open_err = driver
        .open_session(&store, &grant_tampered, &cancel)
        .err()
        .expect("on-disk tampered artifact must fail digest check");
    assert!(matches!(
        tamper_open_err,
        DriverError::DigestMismatch { .. }
    ));
    let acc = store.accounting();
    assert_eq!(
        acc.cached_artifacts, 0,
        "tampered open must retain no cache"
    );
    assert_eq!(acc.active_mappings, 0);
    assert_eq!(acc.charged_resident_bytes, 0);
    assert!(acc.quiesced);

    // Restore untampered bytes.
    std::fs::write(&artifact_path, &original_bytes).expect("restore original bytes");

    // 3. Withdraw admission BEFORE mapping -> mapping MUST fail without retaining cache.
    let (grant_pre_revoked, revoker_pre) = store
        .issue_grant(AdmissionGrantRequest {
            artifact_id: artifact_id.clone(),
            digest: digest.clone(),
            mapping_policy: MappingPolicy::read_only(
                OverlapChargingPolicy::SharedOncePerPinnedArtifact,
            ),
            allowed_placement: PlacementPolicy::HostDefault,
            max_resident_bytes: byte_len * 2,
            synthesis_budget: test_budget(4, 2),
        })
        .expect("issue pre-revoked grant");
    revoker_pre.withdraw("policy revoked prior to mapping");
    let revoked_open_err = driver
        .open_session(&store, &grant_pre_revoked, &cancel)
        .err()
        .expect("withdrawn grant must fail open");
    assert!(matches!(
        revoked_open_err,
        DriverError::AdmissionWithdrawn { .. }
    ));
    let acc = store.accounting();
    assert_eq!(acc.cached_artifacts, 0);
    assert_eq!(acc.charged_resident_bytes, 0);
    assert!(acc.quiesced);

    // 4. Open valid session (cache populated), THEN withdraw admission:
    //    cache entry MUST be evicted immediately, all session operations MUST fail closed,
    //    and dropping the session MUST return resident bytes to zero (quiesced).
    let (grant_live, revoker_live) = store
        .issue_grant(AdmissionGrantRequest {
            artifact_id,
            digest,
            mapping_policy: MappingPolicy::read_only(
                OverlapChargingPolicy::SharedOncePerPinnedArtifact,
            ),
            allowed_placement: PlacementPolicy::HostDefault,
            max_resident_bytes: byte_len * 2,
            synthesis_budget: test_budget(4, 2),
        })
        .expect("issue live grant");
    let mut session = driver
        .open_session(&store, &grant_live, &cancel)
        .expect("open valid session");
    let voice = session
        .bind_voice(
            VoiceIdentity::from_xvector("private-voice-1", deterministic_speaker_xvector(0x5001))
                .expect("voice"),
        )
        .expect("bind voice");
    let prepared = session
        .prepare_acoustic_input(
            &SynthesisRequest::new("Hello under admitted budget."),
            &voice,
        )
        .expect("prepare input");

    let before_withdraw = store.accounting();
    assert_eq!(before_withdraw.cached_artifacts, 1);
    assert_eq!(before_withdraw.active_mappings, 1);
    assert_eq!(before_withdraw.charged_resident_bytes, byte_len);

    revoker_live.withdraw("memory pressure eviction");

    let after_withdraw = store.accounting();
    assert_eq!(
        after_withdraw.cached_artifacts, 0,
        "withdrawing admission must immediately evict cached mapping so no stale entry remains"
    );
    assert_eq!(
        after_withdraw.active_mappings, 1,
        "live session still holds mapping until dropped"
    );
    assert_eq!(
        after_withdraw.charged_resident_bytes, byte_len,
        "resident bytes stay tracked until active session drops"
    );

    // Every session operation now fails closed.
    let mut sink = InMemoryPcmSink::new();
    assert!(matches!(
        session.render_to_pcm_sink(&prepared, &cancel, &mut sink),
        Err(DriverError::AdmissionWithdrawn { .. })
    ));
    assert!(!sink.is_finished());
    assert!(sink.samples().is_empty());
    assert!(matches!(
        session.bind_voice(
            VoiceIdentity::from_xvector("private-voice-2", deterministic_speaker_xvector(0x5002))
                .expect("voice 2"),
        ),
        Err(DriverError::AdmissionWithdrawn { .. })
    ));

    // Opening again with the withdrawn grant fails closed with zero cache retained.
    assert!(matches!(
        driver.open_session(&store, &grant_live, &cancel),
        Err(DriverError::AdmissionWithdrawn { .. })
    ));
    assert_eq!(store.accounting().cached_artifacts, 0);

    // Once the live session drops, all users have quiesced.
    drop(session);
    let quiesced = store.accounting();
    assert_eq!(quiesced.active_mappings, 0);
    assert_eq!(quiesced.cached_artifacts, 0);
    assert_eq!(quiesced.charged_resident_bytes, 0);
    assert!(quiesced.quiesced);
}

#[test]
fn render_pinned_utterance_matches_isolated_path_and_switches_voices_privately() {
    let dir = unique_test_dir("parity-and-voices");
    let artifact_path = dir.join("pinned_mini.fttsq");
    let (digest, byte_len) =
        write_pinned_mini_model_fixture(&artifact_path, 0x1803).expect("write fixture");

    let store = SharedModelStore::new(
        ModelStoreId::new("frankenos-parity-store").expect("store id"),
        byte_len * 4,
        OverlapChargingPolicy::SharedOncePerPinnedArtifact,
    )
    .expect("create store");
    let artifact_id = ArtifactId::new("tts-mini-parity").expect("artifact id");
    store.register_pinned_artifact(artifact_id.clone(), &artifact_path, digest.clone());

    let budget = test_budget(4, 2);
    let request = SynthesisRequest::new("FrankenOS shared store speech parity check.");
    let voice_alpha =
        VoiceIdentity::from_xvector("voice-alpha", deterministic_speaker_xvector(0xAA01))
            .expect("voice alpha");
    let voice_beta = VoiceIdentity::from_voice_pack_bytes(
        "voice-beta-pack",
        make_voice_pack_bytes("Beta", 0xBB02),
    )
    .expect("voice beta pack");

    let cancel = CancellationToken::new();

    // 1. Render isolated reference outputs for both voices.
    let isolated_ref = IsolatedPinnedArtifact {
        path: &artifact_path,
        expected_digest: &digest,
        tokenizer_override: None,
    };
    let mut iso_alpha = InMemoryPcmSink::new();
    let iso_alpha_res = render_isolated_from_pinned_artifact(
        isolated_ref,
        &request,
        &voice_alpha,
        budget,
        &cancel,
        &mut iso_alpha,
    )
    .expect("isolated alpha render");
    assert!(iso_alpha.is_finished());
    assert_eq!(iso_alpha_res.synthesis.generated_frames, 4);
    assert_eq!(iso_alpha.samples().len(), 4 * SAMPLES_PER_FRAME);
    assert!(iso_alpha.samples().iter().all(|s| s.is_finite()));
    assert!(
        iso_alpha.samples().iter().any(|&s| s.abs() > 1e-6),
        "isolated alpha must produce real non-zero PCM"
    );

    let mut iso_beta = InMemoryPcmSink::new();
    let iso_beta_res = render_isolated_from_pinned_artifact(
        isolated_ref,
        &request,
        &voice_beta,
        budget,
        &cancel,
        &mut iso_beta,
    )
    .expect("isolated beta render");
    assert!(iso_beta.is_finished());
    assert_eq!(iso_beta_res.synthesis.generated_frames, 4);
    assert_eq!(iso_beta.samples().len(), 4 * SAMPLES_PER_FRAME);
    assert_ne!(
        iso_alpha.pcm_sha256(),
        iso_beta.pcm_sha256(),
        "distinct voice conditionings must produce distinct waveforms"
    );

    // 2. Render through the shared-store admitted driver, switch voices, and switch back.
    let driver = SharedStoreSpeechDriver::new();
    let (grant_a, _rev_a) = store
        .issue_grant(AdmissionGrantRequest {
            artifact_id: artifact_id.clone(),
            digest: digest.clone(),
            mapping_policy: MappingPolicy::read_only(
                OverlapChargingPolicy::SharedOncePerPinnedArtifact,
            ),
            allowed_placement: PlacementPolicy::HostDefault,
            max_resident_bytes: byte_len * 2,
            synthesis_budget: budget,
        })
        .expect("grant A");
    let (grant_b, _rev_b) = store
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
        .expect("grant B");

    let mut session_a = driver
        .open_session(&store, &grant_a, &cancel)
        .expect("open session A");
    let session_b = driver
        .open_session(&store, &grant_b, &cancel)
        .expect("open session B");

    let bound_alpha = session_a
        .bind_voice(voice_alpha.clone())
        .expect("bind alpha");
    let prep_alpha = session_a
        .prepare_acoustic_input(&request, &bound_alpha)
        .expect("prepare alpha");

    // Privacy check: Session B MUST reject Session A's BoundVoice and PreparedAcousticInput.
    assert!(matches!(
        session_b.prepare_acoustic_input(&request, &bound_alpha),
        Err(DriverError::GrantBindingMismatch { .. })
    ));
    let mut leaked_sink = InMemoryPcmSink::new();
    assert!(matches!(
        session_b.render_to_pcm_sink(&prep_alpha, &cancel, &mut leaked_sink),
        Err(DriverError::GrantBindingMismatch { .. })
    ));
    assert!(leaked_sink.samples().is_empty());

    // Render Alpha on Session A -> bit-identical to isolated Alpha.
    let mut shared_alpha = InMemoryPcmSink::new();
    let report_alpha = session_a
        .render_to_pcm_sink(&prep_alpha, &cancel, &mut shared_alpha)
        .expect("shared alpha render");
    assert!(shared_alpha.is_finished());
    assert_eq!(report_alpha.voice_id, "voice-alpha");
    assert_eq!(report_alpha.sample_rate_hz, 24_000);
    assert!(
        same_f32_bits(shared_alpha.samples(), iso_alpha.samples()),
        "shared-store Alpha PCM must be bit-identical to isolated path"
    );

    // Switch Session A to Beta -> bit-identical to isolated Beta (Session B stays unaffected).
    let bound_beta = session_a.bind_voice(voice_beta).expect("switch to beta");
    assert_eq!(session_a.active_voice_id(), Some("voice-beta-pack"));
    assert_eq!(session_b.active_voice_id(), None);
    let prep_beta = session_a
        .prepare_acoustic_input(&request, &bound_beta)
        .expect("prepare beta");
    let mut shared_beta = InMemoryPcmSink::new();
    let report_beta = session_a
        .render_to_pcm_sink(&prep_beta, &cancel, &mut shared_beta)
        .expect("shared beta render");
    assert!(shared_beta.is_finished());
    assert_eq!(report_beta.voice_id, "voice-beta-pack");
    assert!(
        same_f32_bits(shared_beta.samples(), iso_beta.samples()),
        "switched Beta PCM must be bit-identical to isolated Beta"
    );

    // Switch Session A back to Alpha -> bit-identical to first Alpha render (no state bleed).
    let bound_alpha_again = session_a
        .bind_voice(voice_alpha)
        .expect("switch back to alpha");
    let prep_alpha_again = session_a
        .prepare_acoustic_input(&request, &bound_alpha_again)
        .expect("prepare alpha again");
    let mut shared_alpha_again = InMemoryPcmSink::new();
    session_a
        .render_to_pcm_sink(&prep_alpha_again, &cancel, &mut shared_alpha_again)
        .expect("render alpha again");
    assert!(same_f32_bits(
        shared_alpha_again.samples(),
        iso_alpha.samples()
    ));

    drop(session_a);
    drop(session_b);
    assert!(store.accounting().quiesced);
}

struct TeardownInterruptSink {
    packets_before_trigger: usize,
    seen_packets: AtomicUsize,
    samples: Vec<f32>,
    finished: bool,
    on_trigger: Option<Box<dyn FnMut()>>,
}

impl TeardownInterruptSink {
    fn new(packets_before_trigger: usize, on_trigger: impl FnMut() + 'static) -> Self {
        Self {
            packets_before_trigger,
            seen_packets: AtomicUsize::new(0),
            samples: Vec::new(),
            finished: false,
            on_trigger: Some(Box::new(on_trigger)),
        }
    }
}

impl PcmSampleSink for TeardownInterruptSink {
    fn push_packet(&mut self, samples: &[f32], _frames: usize) -> Result<(), String> {
        self.samples.extend_from_slice(samples);
        let count = self.seen_packets.fetch_add(1, Ordering::AcqRel) + 1;
        if count == self.packets_before_trigger
            && let Some(mut trigger) = self.on_trigger.take()
        {
            trigger();
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), String> {
        self.finished = true;
        Ok(())
    }
}

#[test]
fn cancel_render_during_teardown_and_mid_render_withdrawal_clean_up_to_quiescence() {
    let dir = unique_test_dir("teardown-cancel");
    let artifact_path = dir.join("pinned_mini.fttsq");
    let (digest, byte_len) =
        write_pinned_mini_model_fixture(&artifact_path, 0x1804).expect("write fixture");

    let store = SharedModelStore::new(
        ModelStoreId::new("frankenos-teardown-store").expect("store id"),
        byte_len * 4,
        OverlapChargingPolicy::SharedOncePerPinnedArtifact,
    )
    .expect("create store");
    let artifact_id = ArtifactId::new("tts-mini-teardown").expect("artifact id");
    store.register_pinned_artifact(artifact_id.clone(), &artifact_path, digest.clone());

    // 6 frames at 1 frame per packet -> 6 packets so packet 1 triggers mid-render interruption.
    let budget = test_budget(6, 1);
    let request = SynthesisRequest::new("Teardown cancellation must stop mid-utterance cleanly.");
    let voice =
        VoiceIdentity::from_xvector("teardown-voice", deterministic_speaker_xvector(0xCC03))
            .expect("voice");

    let driver = SharedStoreSpeechDriver::new();
    let (grant, revoker) = store
        .issue_grant(AdmissionGrantRequest {
            artifact_id,
            digest: digest.clone(),
            mapping_policy: MappingPolicy::read_only(
                OverlapChargingPolicy::SharedOncePerPinnedArtifact,
            ),
            allowed_placement: PlacementPolicy::HostDefault,
            max_resident_bytes: byte_len * 2,
            synthesis_budget: budget,
        })
        .expect("grant");

    let open_cancel = CancellationToken::new();
    let mut session = driver
        .open_session(&store, &grant, &open_cancel)
        .expect("open session");
    let bound = session.bind_voice(voice.clone()).expect("bind voice");
    let prepared = session
        .prepare_acoustic_input(&request, &bound)
        .expect("prepare input");

    // 1. Cancel mid-render via CancellationToken after packet 1.
    let render_cancel = CancellationToken::new();
    let cancel_trigger = render_cancel.clone();
    let mut cancel_sink = TeardownInterruptSink::new(1, move || cancel_trigger.cancel());
    let cancel_err = session
        .render_to_pcm_sink(&prepared, &render_cancel, &mut cancel_sink)
        .expect_err("cancelled render must fail");
    assert_eq!(cancel_err, DriverError::Cancelled);
    assert!(
        !cancel_sink.finished,
        "cancelled teardown must never finalize PCM sink"
    );
    assert!(
        cancel_sink.samples.len() < 6 * SAMPLES_PER_FRAME,
        "cancelled render must stop before emitting all 6 frames"
    );
    assert!(
        !cancel_sink.samples.is_empty(),
        "packet 1 should have delivered before mid-render cancel fired"
    );

    // 2. Subsequent healthy render on the same session still matches isolated path bit-for-bit.
    let mut full_shared = InMemoryPcmSink::new();
    let fresh_cancel = CancellationToken::new();
    session
        .render_to_pcm_sink(&prepared, &fresh_cancel, &mut full_shared)
        .expect("post-cancel render succeeds");
    let mut full_isolated = InMemoryPcmSink::new();
    render_isolated_from_pinned_artifact(
        IsolatedPinnedArtifact {
            path: &artifact_path,
            expected_digest: &digest,
            tokenizer_override: None,
        },
        &request,
        &voice,
        budget,
        &fresh_cancel,
        &mut full_isolated,
    )
    .expect("isolated full render");
    assert!(same_f32_bits(
        full_shared.samples(),
        full_isolated.samples()
    ));

    // 3. Withdraw admission mid-render during service teardown after packet 1.
    let revoker_trigger: AdmissionRevoker = revoker.clone();
    let mut revoke_sink = TeardownInterruptSink::new(1, move || {
        revoker_trigger.withdraw("service teardown mid-render");
    });
    let withdraw_err = session
        .render_to_pcm_sink(&prepared, &fresh_cancel, &mut revoke_sink)
        .expect_err("mid-render admission withdrawal must abort render");
    assert!(matches!(
        withdraw_err,
        DriverError::AdmissionWithdrawn { .. }
    ));
    assert!(!revoke_sink.finished);
    assert_eq!(store.accounting().cached_artifacts, 0);

    drop(session);
    let final_acc = store.accounting();
    assert_eq!(final_acc.active_mappings, 0);
    assert_eq!(final_acc.cached_artifacts, 0);
    assert_eq!(final_acc.charged_resident_bytes, 0);
    assert!(final_acc.quiesced);
}

#[test]
fn overlapping_mappings_obey_shared_vs_per_mapping_charging_until_quiescence() {
    let dir = unique_test_dir("overlap-charging");
    let artifact_path = dir.join("pinned_mini.fttsq");
    let (digest, byte_len) =
        write_pinned_mini_model_fixture(&artifact_path, 0x1805).expect("write fixture");
    let driver = SharedStoreSpeechDriver::new();
    let cancel = CancellationToken::new();
    let artifact_id = ArtifactId::new("tts-mini-overlap").expect("artifact id");

    // --- Policy A: SharedOncePerPinnedArtifact ---
    let shared_store = SharedModelStore::new(
        ModelStoreId::new("store-shared-once").expect("store id"),
        byte_len, // tight budget equal to 1x artifact size: 2 overlapping users MUST fit!
        OverlapChargingPolicy::SharedOncePerPinnedArtifact,
    )
    .expect("shared store");
    shared_store.register_pinned_artifact(artifact_id.clone(), &artifact_path, digest.clone());

    let mk_shared_grant = || {
        shared_store
            .issue_grant(AdmissionGrantRequest {
                artifact_id: artifact_id.clone(),
                digest: digest.clone(),
                mapping_policy: MappingPolicy::read_only(
                    OverlapChargingPolicy::SharedOncePerPinnedArtifact,
                ),
                allowed_placement: PlacementPolicy::HostDefault,
                max_resident_bytes: byte_len,
                synthesis_budget: test_budget(2, 1),
            })
            .expect("shared grant")
    };
    let (g1, _r1) = mk_shared_grant();
    let (g2, _r2) = mk_shared_grant();

    assert!(shared_store.accounting().quiesced);
    let s1 = driver
        .open_session(&shared_store, &g1, &cancel)
        .expect("open s1");
    let a1 = shared_store.accounting();
    assert_eq!(a1.active_mappings, 1);
    assert_eq!(a1.cached_artifacts, 1);
    assert_eq!(a1.charged_resident_bytes, byte_len);
    assert!(!a1.quiesced);

    let s2 = driver
        .open_session(&shared_store, &g2, &cancel)
        .expect("overlapping s2 must succeed under 1x budget with SharedOncePerPinnedArtifact");
    assert!(
        s1.shares_readonly_mapping_with(&s2),
        "overlapping users must share one read-only MappedFttsq"
    );
    let a2 = shared_store.accounting();
    assert_eq!(a2.active_mappings, 2);
    assert_eq!(a2.cached_artifacts, 1);
    assert_eq!(a2.charged_resident_bytes, byte_len);
    assert_eq!(a2.peak_charged_resident_bytes, byte_len);

    drop(s1);
    let a3 = shared_store.accounting();
    assert_eq!(a3.active_mappings, 1);
    assert_eq!(a3.cached_artifacts, 1);
    assert_eq!(a3.charged_resident_bytes, byte_len);
    assert!(!a3.quiesced);

    drop(s2);
    let a4 = shared_store.accounting();
    assert_eq!(a4.active_mappings, 0);
    assert_eq!(a4.cached_artifacts, 0);
    assert_eq!(a4.charged_resident_bytes, 0);
    assert!(a4.quiesced);

    // --- Policy B: ChargePerMapping ---
    let per_map_store = SharedModelStore::new(
        ModelStoreId::new("store-per-mapping").expect("store id"),
        byte_len * 2, // budget fits 2 overlapping mappings, MUST reject 3rd!
        OverlapChargingPolicy::ChargePerMapping,
    )
    .expect("per-mapping store");
    per_map_store.register_pinned_artifact(artifact_id.clone(), &artifact_path, digest.clone());

    let mk_per_map_grant = || {
        per_map_store
            .issue_grant(AdmissionGrantRequest {
                artifact_id: artifact_id.clone(),
                digest: digest.clone(),
                mapping_policy: MappingPolicy::read_only(OverlapChargingPolicy::ChargePerMapping),
                allowed_placement: PlacementPolicy::HostDefault,
                max_resident_bytes: byte_len,
                synthesis_budget: test_budget(2, 1),
            })
            .expect("per-map grant")
    };
    let (p1, _pr1) = mk_per_map_grant();
    let (p2, _pr2) = mk_per_map_grant();
    let (p3, _pr3) = mk_per_map_grant();

    let m1 = driver
        .open_session(&per_map_store, &p1, &cancel)
        .expect("open m1");
    assert_eq!(per_map_store.accounting().charged_resident_bytes, byte_len);

    let m2 = driver
        .open_session(&per_map_store, &p2, &cancel)
        .expect("open m2");
    assert!(m1.shares_readonly_mapping_with(&m2));
    let pm2 = per_map_store.accounting();
    assert_eq!(pm2.active_mappings, 2);
    assert_eq!(pm2.charged_resident_bytes, byte_len * 2);
    assert_eq!(pm2.peak_charged_resident_bytes, byte_len * 2);

    // 3rd overlapping mapping exceeds 2x budget -> MUST fail closed!
    let over_err = driver
        .open_session(&per_map_store, &p3, &cancel)
        .err()
        .expect("3rd overlapping mapping must exceed 2x per-mapping budget");
    assert!(matches!(over_err, DriverError::BudgetExceeded { .. }));
    assert_eq!(per_map_store.accounting().active_mappings, 2);
    assert_eq!(
        per_map_store.accounting().charged_resident_bytes,
        byte_len * 2
    );

    drop(m1);
    assert_eq!(per_map_store.accounting().active_mappings, 1);
    assert_eq!(per_map_store.accounting().charged_resident_bytes, byte_len);

    drop(m2);
    let pm_end = per_map_store.accounting();
    assert_eq!(pm_end.active_mappings, 0);
    assert_eq!(pm_end.cached_artifacts, 0);
    assert_eq!(pm_end.charged_resident_bytes, 0);
    assert!(pm_end.quiesced);
}

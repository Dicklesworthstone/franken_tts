//! Acceptance audit suite for issue #18:
//! separating kernel math from host affinity, mapping, and persistent worker ownership.
//!
//! Runs under BOTH `--no-default-features` (portable host-free profile) and default features
//! (including `host-adapter` + `HostWorkerPool` + `HostMappingAdapter`).

use ftts_kernels::compute::{
    CancellationToken, ComputeError, ComputeMathProfile, ComputeSession, F32WeightMapping,
    MappingHandle, Q8WeightMapping, ScratchBuffer, SerialExecutor, StageHooks, StageKind,
    WorkExecutor, WorkerGrant, required_scratch_gelu, required_scratch_gqa_attention,
    required_scratch_linear_f32, required_scratch_linear_q8_dynamic, required_scratch_linear_w8a16,
    required_scratch_rms_norm,
};
use ftts_kernels::f32ref;
use ftts_kernels::int8::{self, Int8Tier, QuantizedMatrix};
use ftts_kernels::profile::{
    KernelBuildProfile, MathImplementation, NativeProfileClaim, audit_undefined_symbols,
};
use std::sync::atomic::{AtomicUsize, Ordering};

const SENTINEL_BITS: u32 = 0xDEAD_BEEF;

fn deterministic_f32(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

struct PipelineFixture {
    m: usize,
    hidden: usize,
    proj_n: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    key_pos: usize,
    codec_out: usize,
    input: Vec<f32>,
    norm_w: Vec<f32>,
    q8_mat: QuantizedMatrix,
    q8_bias: Vec<f32>,
    q8_handle: MappingHandle,
    q8_map: Q8WeightMapping,
    w8a16_mat: QuantizedMatrix,
    w8a16_handle: MappingHandle,
    w8a16_map: Q8WeightMapping,
    keys: Vec<f32>,
    values: Vec<f32>,
    mask: Vec<f32>,
    f32_w: Vec<f32>,
    f32_bias: Vec<f32>,
    f32_handle: MappingHandle,
    f32_map: F32WeightMapping,
}

impl PipelineFixture {
    fn new() -> Self {
        let m = 3;
        let hidden = 64;
        // Multiple of 16 and 32 with >= 4 stripes so grants 1..=4 all engage distinct widths.
        let proj_n = 128;
        let q_heads = 8;
        let kv_heads = 4;
        let head_dim = 16;
        let key_pos = 11;
        let codec_out = 128;

        let input = deterministic_f32(m * hidden, 0xA001);
        let norm_w = deterministic_f32(hidden, 0xA002);

        let q8_raw = deterministic_f32(proj_n * hidden, 0xA003);
        let q8_bias = deterministic_f32(proj_n, 0xA004);
        let q8_mat = QuantizedMatrix::quantize(&q8_raw, proj_n, hidden);
        let (q8_handle, q8_map) = Q8WeightMapping::from_quantized(101, &q8_mat, Some(&q8_bias));

        let w8a16_raw = deterministic_f32(proj_n * proj_n, 0xA005);
        let w8a16_mat = QuantizedMatrix::quantize(&w8a16_raw, proj_n, proj_n);
        let (w8a16_handle, w8a16_map) = Q8WeightMapping::from_quantized(102, &w8a16_mat, None);

        let keys = deterministic_f32(key_pos * kv_heads * head_dim, 0xA006);
        let values = deterministic_f32(key_pos * kv_heads * head_dim, 0xA007);
        let mut mask = vec![0.0_f32; m * key_pos];
        for row in 0..m {
            for key in (row + 7)..key_pos {
                mask[row * key_pos + key] = f32::NEG_INFINITY;
            }
        }

        let f32_w = deterministic_f32(codec_out * (q_heads * head_dim), 0xA008);
        let f32_bias = deterministic_f32(codec_out, 0xA009);
        let (f32_handle, f32_map) = F32WeightMapping::from_slices(
            103,
            &f32_w,
            Some(&f32_bias),
            codec_out,
            q_heads * head_dim,
        );

        Self {
            m,
            hidden,
            proj_n,
            q_heads,
            kv_heads,
            head_dim,
            key_pos,
            codec_out,
            input,
            norm_w,
            q8_mat,
            q8_bias,
            q8_handle,
            q8_map,
            w8a16_mat,
            w8a16_handle,
            w8a16_map,
            keys,
            values,
            mask,
            f32_w,
            f32_bias,
            f32_handle,
            f32_map,
        }
    }

    fn max_scratch_bytes(&self, max_workers: usize, profile: ComputeMathProfile) -> usize {
        [
            required_scratch_rms_norm(self.m, self.hidden),
            required_scratch_linear_q8_dynamic(self.m, self.proj_n, self.hidden, max_workers),
            required_scratch_linear_w8a16(self.m, self.proj_n, self.proj_n, max_workers),
            required_scratch_gqa_attention(
                self.m,
                self.key_pos,
                self.q_heads,
                self.head_dim,
                max_workers,
            ),
            required_scratch_linear_f32(
                self.m,
                self.q_heads * self.head_dim,
                self.codec_out,
                max_workers,
                profile,
            ),
            required_scratch_gelu(self.m * self.codec_out),
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    }

    /// Independent direct reference run using the crate's serial scalar entrypoints.
    fn direct_scalar_oracle(&self) -> Vec<f32> {
        ftts_kernels::team::with_team_bypassed(|| {
            let mut normed = vec![0.0_f32; self.m * self.hidden];
            f32ref::rms_norm(
                &self.input,
                &self.norm_w,
                1e-6,
                self.m,
                self.hidden,
                &mut normed,
            );

            let mut q8_out = vec![0.0_f32; self.m * self.proj_n];
            int8::linear_q8_dynamic(
                &normed,
                &self.q8_mat,
                Some(&self.q8_bias),
                self.m,
                &mut q8_out,
                Int8Tier::Scalar,
            );

            let mut w8a16_out = vec![0.0_f32; self.m * self.proj_n];
            int8::linear_w8a16(&q8_out, &self.w8a16_mat, None, self.m, &mut w8a16_out);

            let mut attn_out = vec![0.0_f32; self.m * self.q_heads * self.head_dim];
            f32ref::gqa_attention(
                &w8a16_out,
                &self.keys,
                &self.values,
                &self.mask,
                self.m,
                self.key_pos,
                self.q_heads,
                self.kv_heads,
                self.head_dim,
                &mut attn_out,
            );

            let mut f32_out = vec![0.0_f32; self.m * self.codec_out];
            f32ref::linear(
                &attn_out,
                &self.f32_w,
                Some(&self.f32_bias),
                self.m,
                self.q_heads * self.head_dim,
                self.codec_out,
                &mut f32_out,
            );

            f32_out
                .into_iter()
                .map(f32ref::portable_gelu_f32)
                .collect::<Vec<_>>()
        })
    }

    /// Runs the 6-stage synthesis pipeline with per-stage worker grants for the 4 parallel stages:
    /// `[linear_q8_dynamic, linear_w8a16, gqa_attention, linear_f32]`.
    fn run_with_grants<E: WorkExecutor + ?Sized>(
        &self,
        executor: &E,
        scratch: &mut ScratchBuffer,
        cancel: CancellationToken,
        profile: ComputeMathProfile,
        stage_grants: [usize; 4],
    ) -> Result<(Vec<f32>, [usize; 4]), ComputeError> {
        let mut session = ComputeSession::new(executor, scratch, cancel, profile);
        let mut normed = vec![0.0_f32; self.m * self.hidden];
        let mut q8_out = vec![0.0_f32; self.m * self.proj_n];
        let mut w8a16_out = vec![0.0_f32; self.m * self.proj_n];
        let mut attn_out = vec![0.0_f32; self.m * self.q_heads * self.head_dim];
        let mut f32_out = vec![0.0_f32; self.m * self.codec_out];
        let mut final_out = vec![0.0_f32; self.m * self.codec_out];

        session.rms_norm(
            &self.input,
            &self.norm_w,
            1e-6,
            self.m,
            self.hidden,
            &mut normed,
        )?;
        let r_q8 = session.linear_q8_dynamic(
            &normed,
            &self.q8_map,
            self.m,
            WorkerGrant::new(stage_grants[0])?,
            &mut q8_out,
        )?;
        let r_w8a16 = session.linear_w8a16(
            &q8_out,
            &self.w8a16_map,
            self.m,
            WorkerGrant::new(stage_grants[1])?,
            &mut w8a16_out,
        )?;
        let r_attn = session.gqa_attention(
            &w8a16_out,
            &self.keys,
            &self.values,
            &self.mask,
            self.m,
            self.key_pos,
            self.q_heads,
            self.kv_heads,
            self.head_dim,
            WorkerGrant::new(stage_grants[2])?,
            &mut attn_out,
        )?;
        let r_f32 = session.linear_f32(
            &attn_out,
            &self.f32_map,
            self.m,
            WorkerGrant::new(stage_grants[3])?,
            &mut f32_out,
        )?;
        session.gelu(&f32_out, &mut final_out)?;

        Ok((
            final_out,
            [
                r_q8.actual_workers,
                r_w8a16.actual_workers,
                r_attn.actual_workers,
                r_f32.actual_workers,
            ],
        ))
    }
}

fn assert_bits_eq(label: &str, expected: &[f32], actual: &[f32]) {
    assert_eq!(expected.len(), actual.len(), "{label}: length mismatch");
    for (idx, (a, b)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}: element {idx} bit mismatch ({a} vs {b})"
        );
    }
}

#[test]
fn acceptance_1_portable_serial_matches_scalar_oracle_and_cleans_up_on_cancel() {
    let fixture = PipelineFixture::new();
    let oracle = fixture.direct_scalar_oracle();

    let executor = SerialExecutor::new();
    let cap = fixture.max_scratch_bytes(1, ComputeMathProfile::Dispatched);
    let mut scratch = ScratchBuffer::new(cap);

    for profile in [
        ComputeMathProfile::ScalarReference,
        ComputeMathProfile::Dispatched,
    ] {
        let (out, actual) = fixture
            .run_with_grants(
                &executor,
                &mut scratch,
                CancellationToken::new(),
                profile,
                [1, 1, 1, 1],
            )
            .expect("serial pipeline must succeed");
        assert_eq!(actual, [1, 1, 1, 1]);
        assert_bits_eq(profile.as_str(), &oracle, &out);
    }

    // Mid-stage cancellation on linear_q8_dynamic: must leave sentinel output untouched and
    // restore scratch, mapping, and worker accounting to zero.
    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();
    let chunks_seen = AtomicUsize::new(0);
    let on_chunk = move |_stage: StageKind, _chunk: usize| {
        if chunks_seen.fetch_add(1, Ordering::AcqRel) == 1 {
            cancel_trigger.cancel();
        }
    };

    let mut out = vec![f32::from_bits(SENTINEL_BITS); fixture.m * fixture.proj_n];
    {
        let mut session = ComputeSession::new(
            &executor,
            &mut scratch,
            cancel,
            ComputeMathProfile::Dispatched,
        )
        .with_hooks(StageHooks {
            on_chunk_complete: Some(&on_chunk),
        });
        let err = session
            .linear_q8_dynamic(
                &fixture.input,
                &fixture.q8_map,
                fixture.m,
                WorkerGrant::serial(),
                &mut out,
            )
            .expect_err("mid-stage cancel must abort");
        assert!(matches!(
            err,
            ComputeError::Cancelled {
                stage: StageKind::LinearQ8Dynamic,
                ..
            }
        ));
    }
    assert!(
        out.iter().all(|v| v.to_bits() == SENTINEL_BITS),
        "cancelled stage must not commit partial writes into caller output"
    );
    let sa = scratch.accounting();
    assert_eq!(sa.active_bytes, 0);
    assert_eq!(sa.allocations_total, sa.releases_total);
    assert_eq!(fixture.q8_handle.accounting().active_leases, 0);
    assert_eq!(executor.accounting().active_workers, 0);

    // Follow-up uncancelled job on the exact same scratch, mapping, and executor succeeds bit-exact.
    let (after_cancel, _) = fixture
        .run_with_grants(
            &executor,
            &mut scratch,
            CancellationToken::new(),
            ComputeMathProfile::Dispatched,
            [1, 1, 1, 1],
        )
        .expect("follow-up run after cancellation must succeed");
    assert_bits_eq("post-cancel recovery", &oracle, &after_cancel);
}

#[cfg(feature = "host-adapter")]
#[test]
fn acceptance_1_host_pool_one_several_and_changing_worker_grants_plus_cancel_cleanup() {
    use ftts_kernels::host::HostWorkerPool;

    let fixture = PipelineFixture::new();
    let oracle = fixture.direct_scalar_oracle();

    let pool = HostWorkerPool::new(6).expect("create 6-slot bounded pool");
    let cap = fixture.max_scratch_bytes(6, ComputeMathProfile::Dispatched);
    let mut scratch = ScratchBuffer::new(cap);

    // 1. Single worker grant (1), multi-worker grant (4), and dynamically changing grants
    //    (1 -> 4 -> 2 -> 1 and 4 -> 1 -> 3 -> 2) on the exact same pool.
    let grant_schedules = [
        ([1, 1, 1, 1], [1, 1, 1, 1]),
        ([4, 4, 4, 4], [4, 4, 4, 4]),
        ([1, 4, 2, 1], [1, 4, 2, 1]),
        ([4, 1, 3, 2], [4, 1, 3, 2]),
    ];

    for (requested, expected_actual) in grant_schedules {
        for profile in [
            ComputeMathProfile::ScalarReference,
            ComputeMathProfile::Dispatched,
        ] {
            let (out, actual) = fixture
                .run_with_grants(
                    &pool,
                    &mut scratch,
                    CancellationToken::new(),
                    profile,
                    requested,
                )
                .expect("pipeline must succeed for every worker grant schedule");
            assert_eq!(
                actual, expected_actual,
                "actual engaged worker counts must match bounded grant schedule {requested:?}"
            );
            assert_bits_eq(
                &format!("{}:{requested:?}", profile.as_str()),
                &oracle,
                &out,
            );
        }
    }

    // 2. Cancel mid-stage under a 4-worker grant and prove clean worker/scratch/mapping recovery.
    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();
    let chunks_seen = AtomicUsize::new(0);
    let on_chunk = move |_stage: StageKind, _chunk: usize| {
        if chunks_seen.fetch_add(1, Ordering::AcqRel) == 0 {
            cancel_trigger.cancel();
        }
    };
    let mut out = vec![f32::from_bits(SENTINEL_BITS); fixture.m * fixture.codec_out];
    let attn_in = deterministic_f32(fixture.m * fixture.q_heads * fixture.head_dim, 0xB001);
    {
        let mut session =
            ComputeSession::new(&pool, &mut scratch, cancel, ComputeMathProfile::Dispatched)
                .with_hooks(StageHooks {
                    on_chunk_complete: Some(&on_chunk),
                });
        let err = session
            .linear_f32(
                &attn_in,
                &fixture.f32_map,
                fixture.m,
                WorkerGrant::new(4).expect("grant 4"),
                &mut out,
            )
            .expect_err("mid-stage cancel on 4-worker dispatch must abort");
        assert!(matches!(
            err,
            ComputeError::Cancelled {
                stage: StageKind::LinearF32,
                ..
            }
        ));
    }
    assert!(
        out.iter().all(|v| v.to_bits() == SENTINEL_BITS),
        "4-worker cancelled stage must never expose partial writes"
    );
    let sa = scratch.accounting();
    assert_eq!(sa.active_bytes, 0);
    assert_eq!(sa.allocations_total, sa.releases_total);
    assert_eq!(fixture.f32_handle.accounting().active_leases, 0);
    assert_eq!(pool.accounting().active_workers, 0);
    assert!(pool.accounting().peak_active_workers >= 4);

    // Follow-up run on the exact same pool still produces bit-exact results.
    let (after_cancel, actual) = fixture
        .run_with_grants(
            &pool,
            &mut scratch,
            CancellationToken::new(),
            ComputeMathProfile::Dispatched,
            [2, 4, 2, 1],
        )
        .expect("pool must remain healthy after cancellation");
    assert_eq!(actual, [2, 4, 2, 1]);
    assert_bits_eq("host-pool post-cancel", &oracle, &after_cancel);

    pool.shutdown();
    let wa = pool.accounting();
    assert!(wa.shutdown);
    assert_eq!(wa.spawned_workers, 5);
    assert_eq!(wa.joined_workers, 5);
    assert_eq!(wa.active_workers, 0);
}

#[test]
fn acceptance_2_profile_introspection_and_portable_host_free_invariants() {
    let profile = KernelBuildProfile::inspect();
    assert!(profile.math_components.scalar_reference_available);
    assert_eq!(
        profile.math_components.transcendentals_erf,
        MathImplementation::PureRust
    );
    assert_eq!(
        profile.math_components.transcendentals_sleef,
        MathImplementation::PureRust
    );

    if cfg!(not(any(target_os = "macos", target_os = "ios"))) {
        assert!(
            !profile.external_native_math_linked,
            "non-Apple targets must never claim external native Accelerate linkage"
        );
        assert_ne!(profile.claim, NativeProfileClaim::ExternalNativeMathLinked);
    }

    if cfg!(not(feature = "host-adapter")) {
        assert!(
            ftts_kernels::team::armed().is_none(),
            "portable profile without host-adapter must never arm persistent global worker team"
        );
        assert_eq!(ftts_kernels::team::partitions(), 1);
        assert_eq!(ftts_kernels::team::codec_partitions(), 1);
        assert_eq!(
            ftts_kernels::int8::plan_source(),
            ftts_kernels::int8::PlanSource::Pinned
        );
    }

    if cfg!(all(
        not(feature = "host-adapter"),
        not(feature = "native-mmap"),
        not(feature = "accelerate-sgemm"),
        not(feature = "neon-dotprod"),
        not(feature = "x86-int8"),
        not(feature = "x86-f32"),
    )) {
        assert!(profile.is_portable_host_free());
        assert_eq!(profile.claim, NativeProfileClaim::PortablePureRust);
        assert!(!profile.libc_crate_linked);
        assert!(profile.declared_foreign_symbols.is_empty());

        let audit = audit_undefined_symbols(
            ["_ZN4libm4math4erff4erff17h1234567890abcdefE", "memcpy"],
            &profile,
        );
        assert!(audit.passed());
        assert_eq!(audit.pure_rust_math_symbols.len(), 1);

        let violation = audit_undefined_symbols(["mmap", "pthread_create", "openat"], &profile);
        assert!(!violation.passed());
        assert_eq!(
            violation.undeclared_forbidden_symbols,
            vec!["mmap", "pthread_create", "openat"]
        );
    }
}

#[test]
fn acceptance_3_mapping_loss_pre_and_mid_stage_prevents_stale_accesses() {
    let fixture = PipelineFixture::new();
    let executor = SerialExecutor::new();
    let cap = fixture.max_scratch_bytes(1, ComputeMathProfile::Dispatched);
    let mut scratch = ScratchBuffer::new(cap);

    // Case A: Mid-stage revocation on linear_q8_dynamic.
    let q8_handle = fixture.q8_handle.clone();
    let chunks_seen = AtomicUsize::new(0);
    let revoke_mid_q8 = move |_stage: StageKind, _chunk: usize| {
        if chunks_seen.fetch_add(1, Ordering::AcqRel) == 0 {
            let _ = q8_handle.revoke();
        }
    };
    let mut out = vec![f32::from_bits(SENTINEL_BITS); fixture.m * fixture.proj_n];
    {
        let mut session = ComputeSession::new(
            &executor,
            &mut scratch,
            CancellationToken::new(),
            ComputeMathProfile::Dispatched,
        )
        .with_hooks(StageHooks {
            on_chunk_complete: Some(&revoke_mid_q8),
        });
        let err = session
            .linear_q8_dynamic(
                &fixture.input,
                &fixture.q8_map,
                fixture.m,
                WorkerGrant::serial(),
                &mut out,
            )
            .expect_err("mid-stage mapping revocation must fail with MappingLost");
        assert_eq!(
            err,
            ComputeError::MappingLost {
                mapping_id: 101,
                expected_generation: 1,
                observed_generation: 2,
            }
        );
    }
    assert!(out.iter().all(|v| v.to_bits() == SENTINEL_BITS));
    let ma = fixture.q8_handle.accounting();
    assert!(!ma.active);
    assert!(ma.backing_dropped);
    assert_eq!(ma.active_leases, 0);
    assert!(ma.mapping_loss_rejections >= 1);
    assert_eq!(scratch.accounting().active_bytes, 0);

    // Case B: Subsequent access to the revoked mapping fails immediately before worker dispatch.
    let dispatches_before = executor.accounting().dispatches_completed;
    {
        let mut session = ComputeSession::new(
            &executor,
            &mut scratch,
            CancellationToken::new(),
            ComputeMathProfile::Dispatched,
        );
        let err = session
            .linear_q8_dynamic(
                &fixture.input,
                &fixture.q8_map,
                fixture.m,
                WorkerGrant::serial(),
                &mut out,
            )
            .expect_err("revoked mapping must reject all future accesses");
        assert!(matches!(
            err,
            ComputeError::MappingLost {
                mapping_id: 101,
                ..
            }
        ));
    }
    assert_eq!(
        executor.accounting().dispatches_completed,
        dispatches_before
    );

    // Case C: Mid-stage revocation on linear_f32.
    let f32_handle = fixture.f32_handle.clone();
    let f32_chunks = AtomicUsize::new(0);
    let revoke_mid_f32 = move |_stage: StageKind, _chunk: usize| {
        if f32_chunks.fetch_add(1, Ordering::AcqRel) == 0 {
            let _ = f32_handle.revoke();
        }
    };
    let attn_in = deterministic_f32(fixture.m * fixture.q_heads * fixture.head_dim, 0xC001);
    let mut f32_out = vec![f32::from_bits(SENTINEL_BITS); fixture.m * fixture.codec_out];
    {
        let mut session = ComputeSession::new(
            &executor,
            &mut scratch,
            CancellationToken::new(),
            ComputeMathProfile::Dispatched,
        )
        .with_hooks(StageHooks {
            on_chunk_complete: Some(&revoke_mid_f32),
        });
        let err = session
            .linear_f32(
                &attn_in,
                &fixture.f32_map,
                fixture.m,
                WorkerGrant::serial(),
                &mut f32_out,
            )
            .expect_err("mid-stage f32 mapping revocation must fail with MappingLost");
        assert_eq!(
            err,
            ComputeError::MappingLost {
                mapping_id: 103,
                expected_generation: 1,
                observed_generation: 2,
            }
        );
    }
    // Case D: Mid-stage revocation on linear_w8a16.
    let w8a16_handle = fixture.w8a16_handle.clone();
    let w8a16_chunks = AtomicUsize::new(0);
    let revoke_mid_w8a16 = move |_stage: StageKind, _chunk: usize| {
        if w8a16_chunks.fetch_add(1, Ordering::AcqRel) == 0 {
            let _ = w8a16_handle.revoke();
        }
    };
    let w8a16_in = deterministic_f32(fixture.m * fixture.proj_n, 0xC002);
    let mut w8a16_out = vec![f32::from_bits(SENTINEL_BITS); fixture.m * fixture.proj_n];
    {
        let mut session = ComputeSession::new(
            &executor,
            &mut scratch,
            CancellationToken::new(),
            ComputeMathProfile::Dispatched,
        )
        .with_hooks(StageHooks {
            on_chunk_complete: Some(&revoke_mid_w8a16),
        });
        let err = session
            .linear_w8a16(
                &w8a16_in,
                &fixture.w8a16_map,
                fixture.m,
                WorkerGrant::serial(),
                &mut w8a16_out,
            )
            .expect_err("mid-stage w8a16 mapping revocation must fail with MappingLost");
        assert_eq!(
            err,
            ComputeError::MappingLost {
                mapping_id: 102,
                expected_generation: 1,
                observed_generation: 2,
            }
        );
    }
    assert!(w8a16_out.iter().all(|v| v.to_bits() == SENTINEL_BITS));
    assert!(fixture.w8a16_handle.is_backing_dropped());
    assert_eq!(fixture.w8a16_handle.accounting().active_leases, 0);

    assert!(f32_out.iter().all(|v| v.to_bits() == SENTINEL_BITS));
    assert!(fixture.f32_handle.is_backing_dropped());
    assert_eq!(fixture.f32_handle.accounting().active_leases, 0);
    assert_eq!(scratch.accounting().active_bytes, 0);
    assert_eq!(
        scratch.accounting().allocations_total,
        scratch.accounting().releases_total
    );
}

#[test]
fn acceptance_3_insufficient_scratch_fails_closed_with_exact_accounting() {
    let fixture = PipelineFixture::new();
    let executor = SerialExecutor::new();

    // Test exact boundary (required - 1 fails, required succeeds) for linear_q8_dynamic,
    // linear_w8a16, gqa_attention, and linear_f32.
    let q8_req = required_scratch_linear_q8_dynamic(fixture.m, fixture.proj_n, fixture.hidden, 1);
    let mut small = ScratchBuffer::new(q8_req - 1);
    let mut out = vec![f32::from_bits(SENTINEL_BITS); fixture.m * fixture.proj_n];
    {
        let mut session = ComputeSession::new(
            &executor,
            &mut small,
            CancellationToken::new(),
            ComputeMathProfile::Dispatched,
        );
        let err = session
            .linear_q8_dynamic(
                &fixture.input,
                &fixture.q8_map,
                fixture.m,
                WorkerGrant::serial(),
                &mut out,
            )
            .expect_err("q8_req - 1 must fail with InsufficientScratch");
        assert_eq!(
            err,
            ComputeError::InsufficientScratch {
                stage: StageKind::LinearQ8Dynamic,
                required_bytes: q8_req,
                available_bytes: q8_req - 1,
            }
        );
    }
    assert!(out.iter().all(|v| v.to_bits() == SENTINEL_BITS));
    let sa = small.accounting();
    assert_eq!(sa.active_bytes, 0);
    assert_eq!(sa.peak_bytes, 0);
    assert_eq!(sa.last_requested_bytes, q8_req);
    assert_eq!(sa.insufficient_rejections, 1);
    assert_eq!(executor.accounting().dispatches_completed, 0);

    // Exact capacity succeeds cleanly.
    let mut exact = ScratchBuffer::new(q8_req);
    {
        let mut session = ComputeSession::new(
            &executor,
            &mut exact,
            CancellationToken::new(),
            ComputeMathProfile::Dispatched,
        );
        let report = session
            .linear_q8_dynamic(
                &fixture.input,
                &fixture.q8_map,
                fixture.m,
                WorkerGrant::serial(),
                &mut out,
            )
            .expect("exact scratch capacity must succeed");
        assert_eq!(report.scratch_bytes_used, q8_req);
    }
    assert_eq!(exact.accounting().active_bytes, 0);
    assert_eq!(exact.accounting().peak_bytes, q8_req);
    assert_eq!(exact.accounting().allocations_total, 1);
    assert_eq!(exact.accounting().releases_total, 1);

    // Also verify insufficient scratch on linear_f32 and gqa_attention.
    let f32_req = required_scratch_linear_f32(
        fixture.m,
        fixture.q_heads * fixture.head_dim,
        fixture.codec_out,
        1,
        ComputeMathProfile::Dispatched,
    );
    let mut small_f32 = ScratchBuffer::new(f32_req - 1);
    let attn_in = deterministic_f32(fixture.m * fixture.q_heads * fixture.head_dim, 0xD001);
    let mut f32_out = vec![f32::from_bits(SENTINEL_BITS); fixture.m * fixture.codec_out];
    {
        let mut session = ComputeSession::new(
            &executor,
            &mut small_f32,
            CancellationToken::new(),
            ComputeMathProfile::Dispatched,
        );
        let err = session
            .linear_f32(
                &attn_in,
                &fixture.f32_map,
                fixture.m,
                WorkerGrant::serial(),
                &mut f32_out,
            )
            .expect_err("f32_req - 1 must fail");
        assert_eq!(
            err,
            ComputeError::InsufficientScratch {
                stage: StageKind::LinearF32,
                required_bytes: f32_req,
                available_bytes: f32_req - 1,
            }
        );
    }
    assert!(f32_out.iter().all(|v| v.to_bits() == SENTINEL_BITS));
    assert_eq!(small_f32.accounting().active_bytes, 0);
    assert_eq!(small_f32.accounting().insufficient_rejections, 1);

    let attn_req = required_scratch_gqa_attention(
        fixture.m,
        fixture.key_pos,
        fixture.q_heads,
        fixture.head_dim,
        1,
    );
    let mut small_attn = ScratchBuffer::new(attn_req - 1);
    let mut attn_out =
        vec![f32::from_bits(SENTINEL_BITS); fixture.m * fixture.q_heads * fixture.head_dim];
    {
        let mut session = ComputeSession::new(
            &executor,
            &mut small_attn,
            CancellationToken::new(),
            ComputeMathProfile::Dispatched,
        );
        let err = session
            .gqa_attention(
                &attn_in,
                &fixture.keys,
                &fixture.values,
                &fixture.mask,
                fixture.m,
                fixture.key_pos,
                fixture.q_heads,
                fixture.kv_heads,
                fixture.head_dim,
                WorkerGrant::serial(),
                &mut attn_out,
            )
            .expect_err("attn_req - 1 must fail");
        assert_eq!(
            err,
            ComputeError::InsufficientScratch {
                stage: StageKind::GqaAttention,
                required_bytes: attn_req,
                available_bytes: attn_req - 1,
            }
        );
    }
    assert!(attn_out.iter().all(|v| v.to_bits() == SENTINEL_BITS));
    assert_eq!(small_attn.accounting().active_bytes, 0);
    assert_eq!(small_attn.accounting().insufficient_rejections, 1);

    // Zero worker grant is also rejected cleanly.
    assert_eq!(
        WorkerGrant::new(0),
        Err(ComputeError::InvalidWorkerGrant { requested: 0 })
    );
}

#[test]
fn acceptance_3_serial_executor_shutdown_returns_bounded_error_with_accounting() {
    let fixture = PipelineFixture::new();
    let executor = SerialExecutor::new();
    let cap = fixture.max_scratch_bytes(1, ComputeMathProfile::Dispatched);
    let mut scratch = ScratchBuffer::new(cap);
    executor.shutdown();

    let mut out = vec![f32::from_bits(SENTINEL_BITS); fixture.m * fixture.proj_n];
    {
        let mut session = ComputeSession::new(
            &executor,
            &mut scratch,
            CancellationToken::new(),
            ComputeMathProfile::Dispatched,
        );
        let err = session
            .linear_q8_dynamic(
                &fixture.input,
                &fixture.q8_map,
                fixture.m,
                WorkerGrant::serial(),
                &mut out,
            )
            .expect_err("shut-down serial executor must return ExecutorShutdown");
        assert_eq!(err, ComputeError::ExecutorShutdown);
    }
    assert!(out.iter().all(|v| v.to_bits() == SENTINEL_BITS));
    assert_eq!(scratch.accounting().active_bytes, 0);
    let wa = executor.accounting();
    assert!(wa.shutdown);
    assert_eq!(wa.active_workers, 0);
    assert_eq!(wa.rejected_after_shutdown, 1);
}

#[cfg(feature = "host-adapter")]
#[test]
fn acceptance_3_host_pool_shutdown_while_workers_and_callers_wait_joins_cleanly() {
    use ftts_kernels::host::HostWorkerPool;
    use std::sync::{Arc, Condvar, Mutex};

    let fixture = Arc::new(PipelineFixture::new());
    let pool = Arc::new(HostWorkerPool::new(4).expect("create 4-slot pool"));
    let cap = fixture.max_scratch_bytes(4, ComputeMathProfile::Dispatched);

    // 0. Shutdown while all background workers are parked idle waiting for work.
    {
        let idle_pool = HostWorkerPool::new(4).expect("create idle 4-slot pool");
        let mut idle_scratch = ScratchBuffer::new(cap);
        let _ = fixture
            .run_with_grants(
                &idle_pool,
                &mut idle_scratch,
                CancellationToken::new(),
                ComputeMathProfile::Dispatched,
                [4, 4, 4, 4],
            )
            .expect("idle pool warm run");
        while idle_pool.parked_workers() < 3 {
            std::thread::yield_now();
        }
        idle_pool.shutdown();
        let ia = idle_pool.accounting();
        assert!(ia.shutdown);
        assert_eq!(ia.spawned_workers, 3);
        assert_eq!(ia.joined_workers, 3);
        assert_eq!(ia.active_workers, 0);
        assert_eq!(idle_pool.parked_workers(), 0);
    }

    // 1. Run one warm dispatch and wait until all 3 background workers are parked idle, then
    //    exercise concurrent shutdown while a dispatch is running AND another caller waits.
    let mut warm_scratch = ScratchBuffer::new(cap);
    let _ = fixture
        .run_with_grants(
            pool.as_ref(),
            &mut warm_scratch,
            CancellationToken::new(),
            ComputeMathProfile::Dispatched,
            [4, 4, 4, 4],
        )
        .expect("warm dispatch must succeed");

    // Gate that pauses Job A mid-dispatch until Job B is queued on `gate_cv` and `shutdown()`
    // has been initiated.
    let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let gate_a = Arc::clone(&gate);
    let pool_a = Arc::clone(&pool);
    let fixture_a = Arc::clone(&fixture);

    let job_a = std::thread::spawn(move || {
        let mut scratch = ScratchBuffer::new(cap);
        let mut out = vec![0.0_f32; fixture_a.m * fixture_a.proj_n];
        let entered = AtomicUsize::new(0);
        let on_chunk = move |_stage: StageKind, _chunk: usize| {
            if entered.fetch_add(1, Ordering::AcqRel) == 0 {
                let (lock, cv) = &*gate_a;
                let mut state = lock.lock().unwrap();
                state.0 = true; // Job A has entered execution while holding the pool gate.
                cv.notify_all();
                while !state.1 {
                    state = cv.wait(state).unwrap();
                }
            }
        };
        let mut session = ComputeSession::new(
            pool_a.as_ref(),
            &mut scratch,
            CancellationToken::new(),
            ComputeMathProfile::Dispatched,
        )
        .with_hooks(StageHooks {
            on_chunk_complete: Some(&on_chunk),
        });
        let res = session.linear_q8_dynamic(
            &fixture_a.input,
            &fixture_a.q8_map,
            fixture_a.m,
            WorkerGrant::new(4).expect("grant 4"),
            &mut out,
        );
        assert_eq!(scratch.accounting().active_bytes, 0);
        res
    });

    // Wait until Job A is actively executing inside the pool.
    {
        let (lock, cv) = &*gate;
        let mut state = lock.lock().unwrap();
        while !state.0 {
            state = cv.wait(state).unwrap();
        }
    }

    // Launch Job B, which will park waiting on `gate_cv` because Job A holds the pool busy.
    let pool_b = Arc::clone(&pool);
    let fixture_b = Arc::clone(&fixture);
    let job_b = std::thread::spawn(move || {
        let mut scratch = ScratchBuffer::new(cap);
        let mut out = vec![f32::from_bits(SENTINEL_BITS); fixture_b.m * fixture_b.proj_n];
        let mut session = ComputeSession::new(
            pool_b.as_ref(),
            &mut scratch,
            CancellationToken::new(),
            ComputeMathProfile::Dispatched,
        );
        let res = session.linear_q8_dynamic(
            &fixture_b.input,
            &fixture_b.q8_map,
            fixture_b.m,
            WorkerGrant::new(2).expect("grant 2"),
            &mut out,
        );
        assert!(out.iter().all(|v| v.to_bits() == SENTINEL_BITS));
        assert_eq!(scratch.accounting().active_bytes, 0);
        res
    });

    // Wait deterministically until Job B is actually parked in `waiting_callers()`.
    while pool.waiting_callers() == 0 {
        std::thread::yield_now();
    }

    // Trigger shutdown on a coordinator thread while Job B is waiting AND workers are active;
    // Job B must wake immediately with ExecutorShutdown even before Job A is released!
    let pool_sd = Arc::clone(&pool);
    let shutdown_thread = std::thread::spawn(move || {
        pool_sd.shutdown();
    });

    // Job B must unblock immediately with ExecutorShutdown while Job A is still paused.
    let b_result = job_b.join().expect("job B thread must join cleanly");
    assert_eq!(b_result, Err(ComputeError::ExecutorShutdown));

    // Release Job A so in-flight workers complete cleanly and shutdown joins all 3 threads.
    {
        let (lock, cv) = &*gate;
        let mut state = lock.lock().unwrap();
        state.1 = true;
        cv.notify_all();
    }

    let a_result = job_a.join().expect("job A thread must join cleanly");
    assert!(
        a_result.is_ok(),
        "in-flight job A must complete soundly: {a_result:?}"
    );
    shutdown_thread
        .join()
        .expect("shutdown must finish joining every worker thread");

    // Verify complete accounting after shutdown.
    let wa = pool.accounting();
    assert!(wa.shutdown);
    assert_eq!(wa.max_workers, 0);
    assert_eq!(wa.spawned_workers, 3);
    assert_eq!(wa.joined_workers, 3);
    assert_eq!(wa.active_workers, 0);
    assert!(wa.rejected_after_shutdown >= 1);
    assert_eq!(pool.parked_workers(), 0);
    assert_eq!(pool.waiting_callers(), 0);

    // Also test HostMappingAdapter file mapping revocation drops the OS mapping cleanly.
    let path =
        std::env::temp_dir().join(format!("ftts-issue18-host-map-{}.bin", std::process::id()));
    let raw_bytes: Vec<u8> = (0_u8..=255).cycle().take(4096).collect();
    std::fs::write(&path, &raw_bytes).expect("write temp mapping file");
    let host_handle =
        ftts_kernels::host::HostMappingAdapter::open_file(777, &path).expect("open host map");
    assert!(host_handle.is_live());
    assert_eq!(host_handle.len(), 4096);
    assert_eq!(host_handle.revoke(), 2);
    assert!(!host_handle.is_live());
    assert!(host_handle.is_backing_dropped());
    let _ = std::fs::remove_file(&path);
}

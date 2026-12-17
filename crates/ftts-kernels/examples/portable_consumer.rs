//! Minimal portable, host-free consumer of `ftts-kernels`.
//!
//! Designed to compile and run with `--no-default-features` on both `x86_64` and `aarch64`
//! targets with:
//! - zero `libc` crate dependency
//! - zero host OS thread creation (`SerialExecutor` + `team::armed().is_none()`)
//! - zero host filesystem opens (all weight bytes injected via `MappingHandle::from_bytes`)
//! - zero undeclared foreign symbols (verified against `KernelBuildProfile::inspect()`)
//! - explicit bit-for-bit comparison between `Dispatched` and `ScalarReference` math profiles.
//!
//! Replay:
//! ```sh
//! cargo run --locked -p ftts-kernels --no-default-features --example portable_consumer
//! ```

use ftts_kernels::compute::{
    CancellationToken, ComputeMathProfile, ComputeSession, F32WeightMapping, Q8WeightMapping,
    ScratchBuffer, SerialExecutor, WorkExecutor, WorkerGrant, required_scratch_gelu,
    required_scratch_gqa_attention, required_scratch_linear_f32,
    required_scratch_linear_q8_dynamic, required_scratch_linear_w8a16, required_scratch_rms_norm,
};
use ftts_kernels::int8::QuantizedMatrix;
use ftts_kernels::profile::{KernelBuildProfile, MathImplementation, NativeProfileClaim};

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

fn fnv1a64_f32s(values: &[f32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &value in values {
        for byte in value.to_bits().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

fn run_pipeline(profile: ComputeMathProfile) -> (Vec<f32>, usize, usize) {
    // Talker + codec-shaped miniature synthesis pipeline:
    // rms_norm -> linear_q8_dynamic -> linear_w8a16 -> gqa_attention -> linear_f32 -> gelu
    const M: usize = 2;
    const HIDDEN: usize = 64;
    const PROJ_N: usize = 64;
    const Q_HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 16;
    const KEY_POS: usize = 6;
    const CODEC_OUT: usize = 64;

    let input = deterministic_f32(M * HIDDEN, 0x1001);
    let norm_w = deterministic_f32(HIDDEN, 0x1002);
    let q8_raw = deterministic_f32(PROJ_N * HIDDEN, 0x1003);
    let q8_bias = deterministic_f32(PROJ_N, 0x1004);
    let q8_mat = QuantizedMatrix::quantize(&q8_raw, PROJ_N, HIDDEN);
    let (q8_handle, q8_map) = Q8WeightMapping::from_quantized(1, &q8_mat, Some(&q8_bias));

    let w8a16_raw = deterministic_f32(PROJ_N * PROJ_N, 0x1005);
    let w8a16_mat = QuantizedMatrix::quantize(&w8a16_raw, PROJ_N, PROJ_N);
    let (w8a16_handle, w8a16_map) = Q8WeightMapping::from_quantized(2, &w8a16_mat, None);

    let keys = deterministic_f32(KEY_POS * KV_HEADS * HEAD_DIM, 0x1006);
    let values = deterministic_f32(KEY_POS * KV_HEADS * HEAD_DIM, 0x1007);
    let mut mask = vec![0.0_f32; M * KEY_POS];
    for row in 0..M {
        for key in (row + 4)..KEY_POS {
            mask[row * KEY_POS + key] = f32::NEG_INFINITY;
        }
    }

    let f32_w = deterministic_f32(CODEC_OUT * PROJ_N, 0x1008);
    let f32_bias = deterministic_f32(CODEC_OUT, 0x1009);
    let (f32_handle, f32_map) =
        F32WeightMapping::from_slices(3, &f32_w, Some(&f32_bias), CODEC_OUT, PROJ_N);

    let scratch_cap = [
        required_scratch_rms_norm(M, HIDDEN),
        required_scratch_linear_q8_dynamic(M, PROJ_N, HIDDEN, 1),
        required_scratch_linear_w8a16(M, PROJ_N, PROJ_N, 1),
        required_scratch_gqa_attention(M, KEY_POS, Q_HEADS, HEAD_DIM, 1),
        required_scratch_linear_f32(M, PROJ_N, CODEC_OUT, 1, profile),
        required_scratch_gelu(M * CODEC_OUT),
    ]
    .into_iter()
    .max()
    .unwrap_or(0);

    let executor = SerialExecutor::new();
    let mut scratch = ScratchBuffer::new(scratch_cap);
    let cancel = CancellationToken::new();
    let grant = WorkerGrant::serial();

    let mut normed = vec![0.0_f32; M * HIDDEN];
    let mut q8_out = vec![0.0_f32; M * PROJ_N];
    let mut w8a16_out = vec![0.0_f32; M * PROJ_N];
    let mut attn_out = vec![0.0_f32; M * Q_HEADS * HEAD_DIM];
    let mut f32_out = vec![0.0_f32; M * CODEC_OUT];
    let mut final_out = vec![0.0_f32; M * CODEC_OUT];

    {
        let mut session = ComputeSession::new(&executor, &mut scratch, cancel, profile);
        let r0 = session
            .rms_norm(&input, &norm_w, 1e-6, M, HIDDEN, &mut normed)
            .expect("rms_norm");
        let r1 = session
            .linear_q8_dynamic(&normed, &q8_map, M, grant, &mut q8_out)
            .expect("linear_q8_dynamic");
        let r2 = session
            .linear_w8a16(&q8_out, &w8a16_map, M, grant, &mut w8a16_out)
            .expect("linear_w8a16");
        let r3 = session
            .gqa_attention(
                &w8a16_out,
                &keys,
                &values,
                &mask,
                M,
                KEY_POS,
                Q_HEADS,
                KV_HEADS,
                HEAD_DIM,
                grant,
                &mut attn_out,
            )
            .expect("gqa_attention");
        let r4 = session
            .linear_f32(&attn_out, &f32_map, M, grant, &mut f32_out)
            .expect("linear_f32");
        let r5 = session.gelu(&f32_out, &mut final_out).expect("gelu");
        for report in [r0, r1, r2, r3, r4, r5] {
            assert_eq!(report.actual_workers, 1);
        }
    }

    let sa = scratch.accounting();
    assert_eq!(sa.active_bytes, 0);
    assert_eq!(sa.allocations_total, sa.releases_total);
    assert_eq!(sa.insufficient_rejections, 0);

    let wa = executor.accounting();
    assert_eq!(wa.spawned_workers, 0);
    assert_eq!(wa.active_workers, 0);

    for handle in [&q8_handle, &w8a16_handle, &f32_handle] {
        let ma = handle.accounting();
        assert_eq!(ma.active_leases, 0);
        assert!(ma.total_leases > 0);
        assert!(ma.active);
    }

    (final_out, sa.peak_bytes, wa.spawned_workers)
}

fn main() {
    let build = KernelBuildProfile::inspect();
    assert!(build.math_components.scalar_reference_available);
    assert_eq!(
        build.math_components.transcendentals_erf,
        MathImplementation::PureRust
    );
    assert_eq!(
        build.math_components.transcendentals_sleef,
        MathImplementation::PureRust
    );

    if cfg!(all(
        not(feature = "host-adapter"),
        not(feature = "native-mmap"),
        not(feature = "accelerate-sgemm"),
        not(feature = "neon-dotprod"),
        not(feature = "x86-int8"),
        not(feature = "x86-f32"),
    )) {
        assert!(build.is_portable_host_free());
        assert_eq!(build.claim, NativeProfileClaim::PortablePureRust);
        assert!(!build.libc_crate_linked);
        assert!(!build.external_native_math_linked);
        assert!(build.declared_foreign_symbols.is_empty());
        assert!(ftts_kernels::team::armed().is_none());
        assert_eq!(ftts_kernels::team::partitions(), 1);
    }

    let (scalar_out, scalar_peak, scalar_spawned) =
        run_pipeline(ComputeMathProfile::ScalarReference);
    let (dispatched_out, dispatched_peak, dispatched_spawned) =
        run_pipeline(ComputeMathProfile::Dispatched);

    assert_eq!(scalar_out.len(), dispatched_out.len());
    for (idx, (a, b)) in scalar_out.iter().zip(&dispatched_out).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "scalar vs dispatched mismatch at index {idx}"
        );
    }

    let digest = fnv1a64_f32s(&scalar_out);
    println!(
        "{{\"example\":\"portable_consumer\",\"output_elements\":{},\"output_fnv1a64\":\"{:016x}\",\
         \"scalar_dispatched_bit_exact\":true,\"scratch_peak_bytes\":{},\"spawned_workers\":{},\
         \"build_profile\":{}}}",
        scalar_out.len(),
        digest,
        scalar_peak.max(dispatched_peak),
        scalar_spawned.max(dispatched_spawned),
        build.to_json(),
    );
}

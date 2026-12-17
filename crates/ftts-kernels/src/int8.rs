//! Int8 W8A8 kernels: symmetric per-output-channel Q8 weights times per-row Q8 activations.
//!
//! This is the Phase-2/3A quantized projection route for the talker and microdecoder GEMMs.
//! The numeric contract is S8S8: weights quantized by the canonical symmetric recipe
//! (`scale = max|row| / 127`, ties-to-even, `[-127, 127]`, `-128` never emitted — identical to
//! `ftts-artifacts::converter::quantize_output_channel_q8`, byte-for-byte, asserted by a
//! cross-crate test in `ftts-model-qwen`), activations quantized dynamically per row with the
//! same recipe. Accumulation is exact i32; the two f32 scales are applied once, after
//! accumulation, in a fixed multiplication order shared by every tier.
//!
//! ## Tier law
//!
//! Every tier of [`dot_i32`] is *exactly equal in i32* to [`Int8Tier::Scalar`] on every input —
//! integer addition is associative, and the overflow selftest proves the all-extreme reduction
//! fits i32 at every census binding K. A tier is only dispatchable after
//! [`crate::selftest::run_selftest`] has executed its all-extreme proof rows through the real
//! kernel function on the running silicon. Do not add a tier here without extending the selftest.
//!
//! Inherited prior NE-INH-003 (re-verify per toolchain): on Apple M4, LLVM autovectorization of
//! the scalar shape beat a hand SDOT micro-tile at m=1. Both routes therefore ship; dispatch
//! preference is decided by measurement (`FTTS_INT8_TIER` forces a route for A/B), never by
//! assumption.
//!
//! `FTTS_AVX_VNNI_PREFILL=1` enables the experimental two-row tile when the batch plan
//! selects 256-bit AVX-VNNI for a prompt with at least 32 activation rows. For a same-tier
//! comparison, pin `FTTS_INT8_TIER=x86-avx-vnni` and toggle the prefill switch between runs.

use std::sync::LazyLock;

/// Largest absolute Q8 byte the canonical symmetric recipe emits.
pub const Q8_MAX_ABS: i8 = 127;

/// Weight bytes below which a linear stays on the calling thread even when a team exists.
///
/// Every talker/microdecoder projection (2-12 MB) and the codec's ConvNeXt projections clear
/// this; genuinely small ops don't repay the dispatch handshake.
const TEAM_WORK_THRESHOLD_BYTES: usize = 512 * 1024;

#[cfg(feature = "host-adapter")]
static AVX_VNNI_PREFILL: LazyLock<bool> =
    LazyLock::new(|| std::env::var("FTTS_AVX_VNNI_PREFILL").as_deref() == Ok("1"));

#[inline]
fn avx_vnni_prefill_enabled() -> bool {
    #[cfg(feature = "host-adapter")]
    {
        *AVX_VNNI_PREFILL
    }
    #[cfg(not(feature = "host-adapter"))]
    {
        false
    }
}

/// Quantizes one row (weight output channel or activation row) with the canonical symmetric
/// Q8 recipe.
///
/// The returned scale is `max(abs(row)) / 127`; all-zero rows use the explicit scale `1.0` and
/// emit zero bytes. Values are clamped to `[-127, 127]` and rounded ties-to-even; `-128` is never
/// emitted. This is the same arithmetic as the offline converter's
/// `quantize_output_channel_q8`, restated here because the artifact crate depends on this one.
///
/// # Panics
///
/// Panics if `output.len() != row.len()` or a value is non-finite. A NaN/inf activation reaching
/// the quantizer means the f32 graph upstream is already corrupt; refusing loudly here beats
/// synthesizing garbage audio quietly.
pub fn quantize_row_q8(row: &[f32], output: &mut [i8]) -> f32 {
    assert_eq!(output.len(), row.len(), "quantize output length mismatch");
    let mut maximum = 0.0_f32;
    for (index, &value) in row.iter().enumerate() {
        assert!(
            value.is_finite(),
            "non-finite value {value} at index {index} reached the Q8 quantizer"
        );
        maximum = maximum.max(value.abs());
    }
    if maximum == 0.0 {
        output.fill(0);
        return 1.0;
    }
    let scale = maximum / 127.0;
    if scale == 0.0 {
        // A subnormal maximum can flush the division to zero; value/scale would then be inf or
        // NaN. A row this close to zero rounds to the zero row it effectively is.
        output.fill(0);
        return 1.0;
    }
    for (&value, slot) in row.iter().zip(output.iter_mut()) {
        let rounded = (value / scale).clamp(-127.0, 127.0).round_ties_even();
        // The clamp bounds the conversion inside i8, and the symmetric contract additionally
        // excludes the otherwise-representable -128.
        *slot = rounded as i8;
    }
    scale
}

/// A weight matrix quantized with per-output-channel symmetric Q8 scales.
///
/// Layout is the `nn.Linear` layout the checkpoint stores: `data` is `[n, k]` row-major with one
/// f32 scale per output row. Quantized once at hydration; the borrowed f32 tensor is untouched.
#[derive(Clone, Debug)]
pub struct QuantizedMatrix {
    /// Q8 bytes, `[n, k]` row-major, each value in `[-127, 127]`.
    pub data: Vec<i8>,
    /// One symmetric scale per output row, `[n]`.
    pub scales: Vec<f32>,
    /// Output rows.
    pub n: usize,
    /// Reduction length of one output element.
    pub k: usize,
}

impl QuantizedMatrix {
    /// Stacks matrices with a shared reduction length into one taller matrix.
    ///
    /// Row bytes and scales are byte-identical to quantizing each part separately — this exists
    /// so fused projections (QKV, gate‖up) can run as ONE kernel dispatch while every output
    /// row keeps exactly the per-channel quantization it would have had alone.
    ///
    /// # Panics
    ///
    /// Panics if the parts disagree on `k` or the list is empty.
    #[must_use]
    pub fn concat_rows(parts: &[&Self]) -> Self {
        let k = parts.first().expect("at least one part").k;
        assert!(parts.iter().all(|part| part.k == k), "parts must share k");
        let n = parts.iter().map(|part| part.n).sum();
        let mut data = Vec::with_capacity(n * k);
        let mut scales = Vec::with_capacity(n);
        for part in parts {
            data.extend_from_slice(&part.data);
            scales.extend_from_slice(&part.scales);
        }
        Self { data, scales, n, k }
    }

    /// Quantizes an `[n, k]` f32 weight matrix one output channel at a time.
    ///
    /// # Panics
    ///
    /// Panics if `weight.len() != n * k` or any value is non-finite.
    #[must_use]
    pub fn quantize(weight: &[f32], n: usize, k: usize) -> Self {
        assert_eq!(weight.len(), n * k, "weight must be [n, k]");
        let mut data = vec![0_i8; n * k];
        let mut scales = vec![0.0_f32; n];
        for ((weight_row, data_row), scale) in weight
            .chunks_exact(k)
            .zip(data.chunks_exact_mut(k))
            .zip(scales.iter_mut())
        {
            *scale = quantize_row_q8(weight_row, data_row);
        }
        Self { data, scales, n, k }
    }
}

/// An executable int8 dot-product route.
///
/// Every variant is exactly equal in i32 to `Scalar` on every input. `NeonSdot` exists only on
/// aarch64 builds with the `neon-dotprod` feature and is dispatchable only where the CPU reports
/// FEAT_DotProd at runtime.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Int8Tier {
    /// Portable left-to-right checked-free scalar loop; the reference every tier must equal.
    Scalar,
    /// Portable eight-lane loop, retained ONLY as an A/B datapoint: measured ~15x SLOWER than
    /// `Scalar` at m=1 on M4 Pro (NE-001) — the manual lane structure defeats LLVM's
    /// autovectorizer, while the plain `Scalar` shape vectorizes to memory bandwidth. Never the
    /// dispatch default.
    Autovec,
    /// Hand SDOT island (aarch64 + FEAT_DotProd), four 16-byte accumulator streams.
    NeonSdot,
    /// Hand SIMD128 island (wasm32 + `simd128`), four 16-byte accumulator streams.
    ///
    /// The browser's equivalent of [`Self::NeonSdot`]. Unlike aarch64, wasm has no int8 dot for
    /// the autovectorizer to find, so without this tier a browser runs the byte-at-a-time
    /// `Scalar` loop.
    WasmSimd128,
    /// Hand AVX2 island (x86-64 + runtime AVX2): exact i8→i16 widening + `vpmaddwd`.
    ///
    /// The x86 release binaries target the baseline x86-64 ISA (SSE2), so without a runtime-
    /// dispatched island the `Scalar` loop vectorizes 16 bytes at a time with no int8 multiply
    /// at all. This is the floor every AVX2-era x86 CPU (Haswell+, Zen 1+) gets.
    X86Avx2,
    /// Hand AVX-VNNI island (x86-64 + runtime AVX-VNNI): VEX `vpdpbusd` on 256-bit registers in
    /// the U8S8 +128-fold form (plan §7.3). Alder Lake+ client parts and Zen 5.
    X86AvxVnni,
    /// Hand AVX-512 VNNI island (x86-64 + runtime AVX-512F/BW/VNNI): EVEX `vpdpbusd` on 512-bit
    /// registers in the same +128-fold form. Ice Lake+ / Sapphire Rapids servers and Zen 4+.
    X86Avx512Vnni,
}

impl Int8Tier {
    /// Stable machine-readable route name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Autovec => "autovec",
            Self::NeonSdot => "neon-sdot",
            Self::WasmSimd128 => "wasm-simd128",
            Self::X86Avx2 => "x86-avx2",
            Self::X86AvxVnni => "x86-avx-vnni",
            Self::X86Avx512Vnni => "x86-avx512-vnni",
        }
    }

    /// Parses a stable route name back into a tier this build can execute right now.
    ///
    /// `None` for an unknown name *and* for a known tier the running CPU cannot execute, so a
    /// persisted plan or an `FTTS_INT8_TIER` override can never select an undispatchable island.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::available()
            .into_iter()
            .find(|tier| tier.as_str() == name)
    }

    /// Whether this tier carries the four-column register-blocked GEMV kernel.
    ///
    /// Blocking only changes which dot runs when — every element is still one exact i32 dot —
    /// so blocked and per-column loops are bit-identical; this is a speed property only.
    const fn has_blocked_kernel(self) -> bool {
        matches!(self, Self::X86Avx2 | Self::X86AvxVnni | Self::X86Avx512Vnni)
    }

    /// Every tier this build can execute on the running silicon, scalar first.
    #[must_use]
    pub fn available() -> Vec<Self> {
        let mut tiers = vec![Self::Scalar, Self::Autovec];
        if neon_sdot_available() {
            tiers.push(Self::NeonSdot);
        }
        if wasm_simd128_available() {
            tiers.push(Self::WasmSimd128);
        }
        if x86_avx2_available() {
            tiers.push(Self::X86Avx2);
        }
        if x86_avx_vnni_available() {
            tiers.push(Self::X86AvxVnni);
        }
        if x86_avx512_vnni_available() {
            tiers.push(Self::X86Avx512Vnni);
        }
        tiers
    }

    /// The route the int8 path dispatches by default, honoring the `FTTS_INT8_TIER` override.
    ///
    /// The override exists for interleaved A/B measurement (any [`Self::as_str`] name); an
    /// unavailable or unrecognized override falls back to the capability default rather than
    /// panicking mid-synthesis. The capability default is the native island where one exists
    /// (`NeonSdot` with FEAT_DotProd; on x86-64 the widest of AVX-512 VNNI, AVX-VNNI, AVX2),
    /// else `Scalar` — the measured per-regime choice is [`autotuned_plan`]'s job, not this
    /// function's. Measured on M4 Pro (2026-08-08, shape bench, noisy shared host, indicative):
    /// plain `Scalar` autovectorizes to ~50 GB/s and ties SDOT at m=1 — NE-INH-003 reconfirmed —
    /// while the hand-shaped `Autovec` lane loop defeats the vectorizer and loses ~15x; it stays
    /// only as an A/B datapoint. That aarch64 result does not transfer to x86-64, whose baseline
    /// target has no int8 multiply for the vectorizer to reach (see [`Self::X86Avx2`]).
    #[must_use]
    pub fn dispatch() -> Self {
        // wasm32 first and without consulting the environment: there are no environment variables
        // in a browser, and unlike aarch64 the fallback here is not a vectorized scalar loop but a
        // byte-at-a-time one, so the island is the only route worth dispatching.
        if wasm_simd128_available() {
            return Self::WasmSimd128;
        }
        #[cfg(feature = "host-adapter")]
        if let Ok(name) = std::env::var("FTTS_INT8_TIER")
            && let Some(tier) = Self::from_name(&name)
        {
            return tier;
        }
        Self::capability_default()
    }

    /// The widest native island the running CPU can execute, else `Scalar`.
    fn capability_default() -> Self {
        if neon_sdot_available() {
            Self::NeonSdot
        } else if x86_avx512_vnni_available() {
            Self::X86Avx512Vnni
        } else if x86_avx_vnni_available() {
            Self::X86AvxVnni
        } else if x86_avx2_available() {
            Self::X86Avx2
        } else {
            Self::Scalar
        }
    }
}

/// Which quantized linear op class the armed route runs.
///
/// `W8A8` quantizes activations per row and uses the exact-i32 int8 dot — fastest, but the
/// activation rounding perturbs logits enough that seeded sampling can draw different tokens
/// than f32. `W8A16` keeps activations f32 and dequantizes weights in-register — the same
/// one-byte-per-weight memory traffic, no activation error, so the output tracks the f32
/// reference much more closely. Its f32 accumulation is lane-ordered (not the reference's
/// left-to-right order): this is a lossy route already, so reduction-order freedom is part of
/// the deal, and the fidelity gate is measured downstream, not asserted bitwise.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuantLinearMode {
    /// Int8 activations times int8 weights, exact i32 accumulation. Carries the full measured
    /// plan so batched calls (prefill, the seq-16 verify) route to the batch-regime winner
    /// instead of inheriting the GEMV winner; every tier is bit-identical per element, so the
    /// split is purely a speed decision.
    W8A8(KernelPlanV0),
    /// f32 activations times dequantized int8 weights, lane-ordered f32 accumulation.
    W8A16,
}

impl QuantLinearMode {
    /// Stable machine-readable mode name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::W8A8(_) => "w8a8",
            Self::W8A16 => "w8a16",
        }
    }
}

/// W8A16 linear: f32 activations `[m, k]` times a [`QuantizedMatrix`] `[n, k]` producing
/// f32 `[m, n]`.
///
/// Eight independent f32 FMA lanes per dot product, weights widened from i8 in-register; the
/// per-output-channel scale multiplies once after accumulation, mirroring the W8A8 dequant
/// order. Weight-stationary loop, like [`linear_q8`], and like it fanning large calls out
/// across the persistent team.
///
/// # Panics
///
/// Panics on any shape mismatch.
pub fn linear_w8a16(
    x: &[f32],
    weight: &QuantizedMatrix,
    bias: Option<&[f32]>,
    m: usize,
    out: &mut [f32],
) {
    let (n, k) = (weight.n, weight.k);
    assert_eq!(x.len(), m * k, "x must be [m, k]");
    assert_eq!(out.len(), m * n, "out must be [m, n]");
    if let Some(bias) = bias {
        assert_eq!(bias.len(), n, "bias must be [n]");
    }
    // Same speed-only fan-out gate as `linear_q8`: every output element is still one
    // `dot_w8a16` over the same span in the same order, so the partitioned result is
    // bit-identical per element. Before this gate existed, FTTS_INT8=w8a16 single-cored the
    // whole model while w8a8 ran on the team.
    if n * k >= TEAM_WORK_THRESHOLD_BYTES
        && !crate::team::thread_bypassed()
        && let Some(team) = crate::team::armed()
    {
        team.linear_w8a16(x, weight, bias, m, out);
        return;
    }
    for col in 0..n {
        let w_row = &weight.data[col * k..(col + 1) * k];
        let w_scale = weight.scales[col];
        let bias_term = bias.map(|b| b[col]);
        for row in 0..m {
            let x_row = &x[row * k..(row + 1) * k];
            let acc = dot_w8a16(x_row, w_row);
            let value = acc * w_scale;
            out[row * n + col] = bias_term.map_or(value, |b| value + b);
        }
    }
}

/// Eight-lane f32 dot of an f32 row against an i8 weight row, widened in-register.
///
/// `pub(crate)` so the team's column-partition worker runs the exact same reduction the
/// serial loop runs — bit-identity between the two paths rests on sharing this function.
pub(crate) fn dot_w8a16(x: &[f32], w: &[i8]) -> f32 {
    const LANES: usize = 8;
    let mut lanes = [0.0_f32; LANES];
    let chunks = x.len() / LANES;
    for chunk in 0..chunks {
        let base = chunk * LANES;
        for lane in 0..LANES {
            lanes[lane] = f32::from(w[base + lane]).mul_add(x[base + lane], lanes[lane]);
        }
    }
    let mut sum: f32 = lanes.iter().sum();
    for index in chunks * LANES..x.len() {
        sum = f32::from(w[index]).mul_add(x[index], sum);
    }
    sum
}

/// The armed quantized-linear mode for the talker/microdecoder route.
///
/// `FTTS_INT8=1` or `w8a8` selects the int8-dot route; `FTTS_INT8=w8a16` selects the
/// weight-only route. Anything else means the caller should not be arming quantization at all
/// (the kill-switch check happens before this is consulted).
#[must_use]
pub fn quant_mode_from_environment() -> QuantLinearMode {
    #[cfg(feature = "host-adapter")]
    if std::env::var("FTTS_INT8").as_deref() == Ok("w8a16") {
        return QuantLinearMode::W8A16;
    }
    QuantLinearMode::W8A8(autotuned_plan())
}

/// Runs one quantized linear in the selected mode; the drop-in used by the armed model paths.
pub fn quant_linear(
    mode: QuantLinearMode,
    x: &[f32],
    weight: &QuantizedMatrix,
    bias: Option<&[f32]>,
    m: usize,
    out: &mut [f32],
) {
    match mode {
        QuantLinearMode::W8A8(plan) => {
            // The same m threshold the codec route uses: offline/prefill batches take the
            // measured batch-regime winner, decode GEMVs the GEMV winner.
            let tier = if m > 4 {
                plan.batch_gemm
            } else {
                plan.decode_gemv
            };
            linear_q8_dynamic(x, weight, bias, m, out, tier);
        }
        QuantLinearMode::W8A16 => linear_w8a16(x, weight, bias, m, out),
    }
}

/// The measured per-regime route assignment, decided once per process.
///
/// v0 of the KernelPlan: two regimes, no persistence (`.fttspack` owns that when it lands).
/// Safe to decide by noisy measurement because every tier produces bit-identical output — a
/// wrong pick costs microseconds, never correctness.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KernelPlanV0 {
    /// Route for m=1 decode GEMVs (the talker/microdecoder step shape).
    pub decode_gemv: Int8Tier,
    /// Route for batched GEMMs (prefill, seq-16 verify, offline codec).
    pub batch_gemm: Int8Tier,
}

impl KernelPlanV0 {
    /// Both regimes pinned to one tier — the `FTTS_INT8_TIER` A/B form and the shape tests use
    /// to hold the route fixed.
    #[must_use]
    pub const fn pinned(tier: Int8Tier) -> Self {
        Self {
            decode_gemv: tier,
            batch_gemm: tier,
        }
    }
}

/// Where the active [`KernelPlanV0`] came from — `ftts robot backends` reports it as
/// `kernel_plan.persisted`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlanSource {
    /// Honored the on-disk v0 cache (the key matched this machine + build).
    PersistedCache,
    /// No valid cache: measured fresh this process and persisted the winner.
    FreshMeasurement,
    /// Pinned without measuring (`FTTS_INT8_TIER`, or the wasm32 build where measurement
    /// is impossible — see `autotuned_plan`).
    Pinned,
}

/// Measures each available tier at the two live regimes and returns the winners.
///
/// Decided once per process and cached. `FTTS_INT8_TIER` overrides both regimes — the A/B
/// override must pin the route it names, not merely suggest it. Cost: a few milliseconds of
/// synthetic dots at the model's real reduction lengths.
pub fn autotuned_plan() -> KernelPlanV0 {
    PLAN_STATE.0
}

/// The provenance of [`autotuned_plan`], decided in the same one-shot init.
#[must_use]
pub fn plan_source() -> PlanSource {
    PLAN_STATE.1
}

static PLAN_STATE: LazyLock<(KernelPlanV0, PlanSource)> = LazyLock::new(decide_plan);

fn decide_plan() -> (KernelPlanV0, PlanSource) {
    // wasm32 and host-free (`!host-adapter`) builds are pinned without probing or touching disk:
    // they do not read environment variables, open `$HOME/.cache`, query hardware thread counts,
    // or consult monotonic host clocks.
    #[cfg(any(target_arch = "wasm32", not(feature = "host-adapter")))]
    {
        (
            KernelPlanV0::pinned(Int8Tier::dispatch()),
            PlanSource::Pinned,
        )
    }
    #[cfg(all(feature = "host-adapter", not(target_arch = "wasm32")))]
    {
        if std::env::var("FTTS_INT8_TIER").is_ok() {
            return (
                KernelPlanV0::pinned(Int8Tier::dispatch()),
                PlanSource::Pinned,
            );
        }
        if let Some(cached) = load_persisted_plan() {
            return (cached, PlanSource::PersistedCache);
        }
        let plan = KernelPlanV0 {
            // Talker/microdecoder decode: one activation row against tall matrices; K = 1024
            // and 3072 are the real reduction lengths, 256 output rows keep the probe cheap
            // while streaming enough weight bytes to reach the bandwidth regime.
            decode_gemv: fastest_tier(&[(1, 1024, 256), (1, 3072, 256)]),
            // Verify/prefill/codec batches: sixteen rows, same reduction lengths.
            batch_gemm: fastest_tier(&[(16, 1024, 128), (16, 3072, 64)]),
        };
        persist_plan(plan);
        (plan, PlanSource::FreshMeasurement)
    }
}

#[cfg(all(feature = "host-adapter", not(target_arch = "wasm32")))]
/// Where the measured plan is cached between runs: the pre-`.fttspack` v0 of the per-machine
/// execution cache. Losing or corrupting this file only costs a re-measurement.
fn plan_cache_path() -> Option<std::path::PathBuf> {
    std::env::var_os("HOME")
        .map(|home| std::path::PathBuf::from(home).join(".cache/franken_tts/kernel_plan_v0.txt"))
}

#[cfg(all(feature = "host-adapter", not(target_arch = "wasm32")))]
/// The cache key: anything here changing invalidates the measurement.
fn plan_cache_key() -> String {
    let tiers: Vec<&str> = Int8Tier::available().iter().map(|t| t.as_str()).collect();
    // `tiers` is runtime ISA detection, so a CPU with different features already misses the
    // cache; arch/OS and core count additionally invalidate a plan replayed on a same-ISA but
    // different machine (an NFS or migrated `$HOME`), where the measured winner may differ by
    // microarchitecture. Cost of a false miss is one ~second re-probe.
    format!(
        "v1|crate={}|arch={}-{}|cores={}|tiers={}",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::ARCH,
        std::env::consts::OS,
        std::thread::available_parallelism().map_or(1, usize::from),
        tiers.join(",")
    )
}

#[cfg(all(feature = "host-adapter", not(target_arch = "wasm32")))]
fn load_persisted_plan() -> Option<KernelPlanV0> {
    // A valid plan file is three short lines; reading it bounded keeps a corrupt or hostile
    // multi-gigabyte file at this user-writable path from ballooning the process.
    let text = {
        use std::io::Read as _;
        let mut text = String::new();
        let file = std::fs::File::open(plan_cache_path()?).ok()?;
        file.take(512).read_to_string(&mut text).ok()?;
        text
    };
    let mut lines = text.lines();
    if lines.next()? != plan_cache_key() {
        return None;
    }
    Some(KernelPlanV0 {
        decode_gemv: Int8Tier::from_name(lines.next()?)?,
        batch_gemm: Int8Tier::from_name(lines.next()?)?,
    })
}

#[cfg(all(feature = "host-adapter", not(target_arch = "wasm32")))]
fn persist_plan(plan: KernelPlanV0) {
    let Some(path) = plan_cache_path() else {
        return;
    };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    // Best-effort: an unwritable cache directory must never fail synthesis.
    let _ = std::fs::write(
        path,
        format!(
            "{}\n{}\n{}\n",
            plan_cache_key(),
            plan.decode_gemv.as_str(),
            plan.batch_gemm.as_str()
        ),
    );
}

#[cfg(all(feature = "host-adapter", not(target_arch = "wasm32")))]
/// Times every available tier over the given `(m, k, n)` probes; median of three rounds each,
/// summed across probes, smallest total wins. Ties break toward the earlier tier in
/// [`Int8Tier::available`] order (scalar first — the simpler route).
fn fastest_tier(probes: &[(usize, usize, usize)]) -> Int8Tier {
    use std::time::Instant;
    let tiers = Int8Tier::available();
    let mut best = (tiers[0], f64::MAX);
    for &tier in &tiers {
        let mut total = 0.0_f64;
        for &(m, k, n) in probes {
            // Shifted into [-127, 127]: `as i8` alone wraps 128..=254 to -128..=-2, and -128 is
            // outside the pinned S8S8 contract this same file declares.
            let x_q: Vec<i8> = (0..m * k)
                .map(|i| (((i * 37 + 11) % 255) as i32 - 127) as i8)
                .collect();
            let x_scales = vec![1.0_f32; m];
            let weight = QuantizedMatrix {
                data: (0..n * k)
                    .map(|i| (((i * 29 + 5) % 255) as i32 - 127) as i8)
                    .collect(),
                scales: vec![1.0_f32; n],
                n,
                k,
            };
            let mut out = vec![0.0_f32; m * n];
            // Serial on purpose: the decode-GEMV probe crosses the team work threshold, so an
            // un-bypassed call would lazily spawn the team mid-measurement and time dispatch
            // overhead + contention instead of the tier. Tier choice is about the inner loop;
            // the team partitions whatever tier wins identically.
            let mut rounds: Vec<f64> = (0..3)
                .map(|_| {
                    let start = Instant::now();
                    crate::team::with_team_bypassed(|| {
                        linear_q8(&x_q, &x_scales, &weight, None, m, &mut out, tier);
                    });
                    start.elapsed().as_secs_f64()
                })
                .collect();
            rounds.sort_by(f64::total_cmp);
            total += rounds[1];
        }
        if total < best.1 {
            best = (tier, total);
        }
    }
    best.0
}

/// Whether the SDOT island is compiled in and the CPU reports FEAT_DotProd.
#[must_use]
pub fn neon_sdot_available() -> bool {
    #[cfg(all(target_arch = "aarch64", feature = "neon-dotprod"))]
    {
        neon_dotprod::available()
    }
    #[cfg(not(all(target_arch = "aarch64", feature = "neon-dotprod")))]
    {
        false
    }
}

/// Whether the SIMD128 island is compiled in.
///
/// Compile-time only, deliberately: `simd128` is a wasm target feature, so a module built with it
/// either instantiates on an engine that has it or is refused outright. There is no partial
/// support to detect at runtime the way FEAT_DotProd must be.
#[must_use]
pub fn wasm_simd128_available() -> bool {
    cfg!(all(target_arch = "wasm32", target_feature = "simd128"))
}

/// Whether the x86-64 AVX2 island is compiled in and the CPU reports AVX2.
#[must_use]
pub fn x86_avx2_available() -> bool {
    #[cfg(all(target_arch = "x86_64", feature = "x86-int8"))]
    {
        x86_int8::avx2_available()
    }
    #[cfg(not(all(target_arch = "x86_64", feature = "x86-int8")))]
    {
        false
    }
}

/// Whether the x86-64 AVX-VNNI island is compiled in and the CPU reports AVX2 + AVX-VNNI.
#[must_use]
pub fn x86_avx_vnni_available() -> bool {
    #[cfg(all(target_arch = "x86_64", feature = "x86-int8"))]
    {
        x86_int8::avx_vnni_available()
    }
    #[cfg(not(all(target_arch = "x86_64", feature = "x86-int8")))]
    {
        false
    }
}

/// Whether the x86-64 AVX-512 VNNI island is compiled in and the CPU reports AVX-512F/BW/VNNI.
#[must_use]
pub fn x86_avx512_vnni_available() -> bool {
    #[cfg(all(target_arch = "x86_64", feature = "x86-int8"))]
    {
        x86_int8::avx512_vnni_available()
    }
    #[cfg(not(all(target_arch = "x86_64", feature = "x86-int8")))]
    {
        false
    }
}

/// Exact i32 dot product of two Q8 rows over the selected route.
///
/// # Panics
///
/// Panics if the lengths differ, or if `NeonSdot` is requested where it is not executable.
#[must_use]
pub fn dot_i32(a: &[i8], b: &[i8], tier: Int8Tier) -> i32 {
    assert_eq!(a.len(), b.len(), "int8 dot inputs must match");
    match tier {
        Int8Tier::Scalar => dot_i32_scalar(a, b),
        Int8Tier::Autovec => dot_i32_autovec(a, b),
        Int8Tier::NeonSdot => dot_i32_neon_or_panic(a, b),
        Int8Tier::WasmSimd128 => dot_i32_wasm_or_panic(a, b),
        Int8Tier::X86Avx2 | Int8Tier::X86AvxVnni | Int8Tier::X86Avx512Vnni => {
            dot_i32_x86_or_panic(a, b, tier)
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "x86-int8"))]
fn dot_i32_x86_or_panic(a: &[i8], b: &[i8], tier: Int8Tier) -> i32 {
    x86_int8::dot_i32(a, b, tier)
}

#[cfg(not(all(target_arch = "x86_64", feature = "x86-int8")))]
fn dot_i32_x86_or_panic(_a: &[i8], _b: &[i8], tier: Int8Tier) -> i32 {
    panic!("{} route selected on a non-x86-64 build", tier.as_str());
}

/// Exact i32 dots of one activation row against four consecutive weight rows.
///
/// `weights` holds the four rows back to back (`4 * k` bytes). Every lane equals
/// `dot_i32(x, row_lane, Scalar)` exactly; only tiers with [`Int8Tier::has_blocked_kernel`]
/// may be passed.
fn dot4_i32(x: &[i8], weights: &[i8], tier: Int8Tier) -> [i32; 4] {
    #[cfg(all(target_arch = "x86_64", feature = "x86-int8"))]
    {
        x86_int8::dot4_i32(x, weights, tier)
    }
    #[cfg(not(all(target_arch = "x86_64", feature = "x86-int8")))]
    {
        let _ = (x, weights);
        panic!("{} has no blocked kernel on this build", tier.as_str());
    }
}

/// Rows per register-blocked batch tile for `tier`, or `None` where the four-column GEMV kernel
/// runs per row instead.
pub(crate) fn batch_tile_rows(tier: Int8Tier) -> Option<usize> {
    #[cfg(all(target_arch = "x86_64", feature = "x86-int8"))]
    {
        x86_int8::batch_tile_rows(tier)
    }
    #[cfg(not(all(target_arch = "x86_64", feature = "x86-int8")))]
    {
        let _ = tier;
        None
    }
}

/// Exact `Σ w` of each of four consecutive `k`-byte weight rows (the U8S8 fold's correction).
pub(crate) fn weight_sums4(weights: &[i8], k: usize) -> [i32; 4] {
    std::array::from_fn(|lane| {
        weights[lane * k..(lane + 1) * k]
            .iter()
            .map(|&w| i32::from(w))
            .sum()
    })
}

/// Exact i32 dots of `rows` activation rows (`x_rows`, `rows * k` bytes) against four weight rows,
/// for a tier with [`batch_tile_rows`]; entries past `rows` are zero. `sums` must be
/// [`weight_sums4`] of `weights`.
pub(crate) fn dot_tile_i32(
    x_rows: &[i8],
    weights: &[i8],
    sums: [i32; 4],
    tier: Int8Tier,
) -> [[i32; 4]; 4] {
    #[cfg(all(target_arch = "x86_64", feature = "x86-int8"))]
    {
        x86_int8::dot_tile_i32(x_rows, weights, sums, tier)
    }
    #[cfg(not(all(target_arch = "x86_64", feature = "x86-int8")))]
    {
        let _ = (x_rows, weights, sums);
        panic!("{} has no batch tile on this build", tier.as_str());
    }
}

/// Computes output columns `start..end` of a W8A8 linear, writing through `out`.
///
/// The single loop nest the serial [`linear_q8`] and the team's column partitions share, so the
/// two paths cannot drift apart: tiers with a blocked kernel take four weight rows per pass
/// (each streamed once and reused across all `m` activation rows — weight-stationary), the rest
/// one row per pass, and every output element is one exact i32 dot either way, dequantized as
/// `acc as f32 * (x_scale * w_scale)` (+ bias) in that order.
///
/// # Safety
///
/// `out` must be valid for writes of `m * n` f32 elements for the duration of the call, and no
/// other live reference may alias the `[row * n + col]` cells for `col` in `start..end`.
#[allow(clippy::too_many_arguments)]
// SAFETY: both callers discharge the contract above — `linear_q8` passes its exclusively borrowed
// `m * n` output with the full column range, the team passes one worker's disjoint stripe.
pub(crate) unsafe fn linear_q8_columns(
    x_q: &[i8],
    x_scales: &[f32],
    w_data: &[i8],
    w_scales: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    tier: Int8Tier,
    columns: std::ops::Range<usize>,
    out: *mut f32,
) {
    let write = |row: usize, col: usize, acc: i32| {
        let value = acc as f32 * (x_scales[row] * w_scales[col]);
        let value = bias.map_or(value, |b| value + b[col]);
        // SAFETY: the caller guarantees `out` spans `m * n` writable elements and that this
        // column range is exclusively ours; `row < m` and `col < n` hold at every call site.
        unsafe { *out.add(row * n + col) = value };
    };
    let mut col = columns.start;
    if tier.has_blocked_kernel() {
        // Computing the four weight sums costs more than it saves on short 256-bit batches.
        let tile_rows = match tier {
            Int8Tier::X86AvxVnni if m < 32 || !avx_vnni_prefill_enabled() => None,
            _ => batch_tile_rows(tier).filter(|&rows| m >= rows),
        };
        while col + 4 <= columns.end {
            let block = &w_data[col * k..(col + 4) * k];
            let mut row = 0;
            // Batched calls (prefill) take the register-blocked row×4 tile: each weight byte loaded
            // once per tile of rows instead of once per row, and the U8S8 fold's weight sums
            // computed once per column block instead of once per row.
            if let Some(rows) = tile_rows {
                let sums = weight_sums4(block, k);
                while row + rows <= m {
                    let tile = dot_tile_i32(&x_q[row * k..(row + rows) * k], block, sums, tier);
                    for (offset, acc) in tile.iter().take(rows).enumerate() {
                        for (lane, &value) in acc.iter().enumerate() {
                            write(row + offset, col + lane, value);
                        }
                    }
                    row += rows;
                }
            }
            for row in row..m {
                let acc = dot4_i32(&x_q[row * k..(row + 1) * k], block, tier);
                for (lane, &value) in acc.iter().enumerate() {
                    write(row, col + lane, value);
                }
            }
            col += 4;
        }
    }
    while col < columns.end {
        let w_row = &w_data[col * k..(col + 1) * k];
        for row in 0..m {
            write(row, col, dot_i32(&x_q[row * k..(row + 1) * k], w_row, tier));
        }
        col += 1;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn dot_i32_wasm_or_panic(a: &[i8], b: &[i8]) -> i32 {
    wasm_simd128::dot_i32(a, b)
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn dot_i32_wasm_or_panic(_a: &[i8], _b: &[i8]) -> i32 {
    panic!("wasm-simd128 route selected on a build without the island");
}

#[cfg(all(target_arch = "aarch64", feature = "neon-dotprod"))]
fn dot_i32_neon_or_panic(a: &[i8], b: &[i8]) -> i32 {
    assert!(
        neon_dotprod::available(),
        "neon-sdot route selected without FEAT_DotProd"
    );
    neon_dotprod::dot_i32(a, b)
}

#[cfg(not(all(target_arch = "aarch64", feature = "neon-dotprod")))]
fn dot_i32_neon_or_panic(_a: &[i8], _b: &[i8]) -> i32 {
    panic!("neon-sdot route selected on a build without the island");
}

fn dot_i32_scalar(a: &[i8], b: &[i8]) -> i32 {
    let mut sum = 0_i32;
    for index in 0..a.len() {
        sum += i32::from(a[index]) * i32::from(b[index]);
    }
    sum
}

/// Eight independent i32 lanes over fixed-width chunks; LLVM autovectorizes this shape into
/// widening multiply-accumulate sequences (and SDOT where the target baseline carries it).
/// Integer addition is associative, so the result is exactly [`dot_i32_scalar`]'s.
fn dot_i32_autovec(a: &[i8], b: &[i8]) -> i32 {
    const LANES: usize = 8;
    let mut lanes = [0_i32; LANES];
    let chunks = a.len() / LANES;
    for chunk in 0..chunks {
        let base = chunk * LANES;
        for lane in 0..LANES {
            lanes[lane] += i32::from(a[base + lane]) * i32::from(b[base + lane]);
        }
    }
    let mut sum: i32 = lanes.iter().sum();
    for index in chunks * LANES..a.len() {
        sum += i32::from(a[index]) * i32::from(b[index]);
    }
    sum
}

#[cfg(all(target_arch = "aarch64", feature = "neon-dotprod"))]
mod neon_dotprod {
    //! The audited SDOT island. Named per the crate law: feature-gated, runtime-detected,
    //! bit-identical scalar fallback in the parent module, every load bounds-checked by loop
    //! structure, every unsafe operation carrying a SAFETY note.

    use core::arch::aarch64::{vaddq_s32, vaddvq_s32, vdotq_s32, vdupq_n_s32, vld1q_s8};

    /// Whether the running CPU reports FEAT_DotProd.
    #[must_use]
    pub fn available() -> bool {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }

    /// Exact i32 dot product via SDOT, four accumulator streams over 64-byte blocks.
    ///
    /// # Panics
    ///
    /// Panics (in the caller) unless [`available`] returned true; lengths are asserted equal by
    /// [`super::dot_i32`].
    #[must_use]
    pub fn dot_i32(a: &[i8], b: &[i8]) -> i32 {
        debug_assert!(available(), "SDOT island entered without FEAT_DotProd");
        // SAFETY: `dot_i32_sdot` requires NEON + FEAT_DotProd, which `available()` has confirmed
        // on this CPU at every dispatch site (asserted in `super::dot_i32`, debug-asserted here).
        unsafe { dot_i32_sdot(a, b) }
    }

    // SAFETY: callers must have confirmed FEAT_DotProd via `available()` — the sole caller
    // `dot_i32` above does, and `super::dot_i32` asserts it at the dispatch site. All loads are
    // bounded by `a.len()`, which the caller asserts equals `b.len()`, and the tail is handled
    // scalar-side, so no read passes either slice's end.
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn dot_i32_sdot(a: &[i8], b: &[i8]) -> i32 {
        let len = a.len();
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut acc2 = vdupq_n_s32(0);
        let mut acc3 = vdupq_n_s32(0);
        let mut index = 0_usize;
        while index + 64 <= len {
            // SAFETY: `index + 64 <= len` bounds all four 16-byte loads inside both slices,
            // whose lengths are equal by the caller's assertion. `vld1q_s8` has no alignment
            // requirement beyond byte alignment.
            unsafe {
                acc0 = vdotq_s32(acc0, vld1q_s8(a_ptr.add(index)), vld1q_s8(b_ptr.add(index)));
                acc1 = vdotq_s32(
                    acc1,
                    vld1q_s8(a_ptr.add(index + 16)),
                    vld1q_s8(b_ptr.add(index + 16)),
                );
                acc2 = vdotq_s32(
                    acc2,
                    vld1q_s8(a_ptr.add(index + 32)),
                    vld1q_s8(b_ptr.add(index + 32)),
                );
                acc3 = vdotq_s32(
                    acc3,
                    vld1q_s8(a_ptr.add(index + 48)),
                    vld1q_s8(b_ptr.add(index + 48)),
                );
            }
            index += 64;
        }
        while index + 16 <= len {
            // SAFETY: `index + 16 <= len` bounds this 16-byte load inside both slices.
            unsafe {
                acc0 = vdotq_s32(acc0, vld1q_s8(a_ptr.add(index)), vld1q_s8(b_ptr.add(index)));
            }
            index += 16;
        }
        let mut sum = vaddvq_s32(vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3)));
        while index < len {
            sum += i32::from(a[index]) * i32::from(b[index]);
            index += 1;
        }
        sum
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_simd128 {
    //! The audited SIMD128 island — the browser's counterpart to the SDOT one above.
    //!
    //! Why this exists at all: on wasm32 the dispatch fell through to `Scalar`, and NE-001's
    //! finding that the scalar shape "vectorizes to memory bandwidth" is an *aarch64* result that
    //! does not transfer. wasm SIMD128 has no int8 dot instruction for LLVM to pattern-match, so
    //! the autovectorizer has nothing to reach for and the browser ran a byte-at-a-time loop.
    //!
    //! The instruction that replaces it is `i32x4.dot_i16x8_s`: eight i16 products summed
    //! pairwise into four i32 lanes, one op. Feed it from `i16x8.extend_low/high_i8x16_s` and a
    //! 16-byte block of int8 costs two widenings per operand, two dots and two adds.
    //!
    //! Exactness is free here and that is the point: every product of two `i8` fits `i16`, every
    //! pairwise sum fits `i32`, and integer addition is associative — so lane order, accumulator
    //! count and reduction order cannot change the result. This tier is *equal* to `Scalar` in
    //! i32, not merely close, which is what lets it share the parent module's tier-equality test.
    //!
    //! Overflow carries no new obligation: the bound is unchanged from the scalar path at the
    //! model's real worst-case K (3072 → |sum| ≤ 3072 × 127² ≈ 49.5M, ~43× inside i32).
    //!
    //! No runtime detection: `simd128` is a compile-time target feature, and a browser without it
    //! refuses the module outright rather than mis-executing. Every engine this ships to has had
    //! it for years (Safari 16.4 / iOS 16.4 being the last holdout).

    use core::arch::wasm32::{
        i16x8_extend_high_i8x16, i16x8_extend_low_i8x16, i32x4_add, i32x4_dot_i16x8,
        i32x4_extract_lane, i32x4_splat, v128, v128_load,
    };

    /// Exact i32 dot product via `i32x4.dot_i16x8_s`, four accumulator streams over 64-byte
    /// blocks.
    #[must_use]
    pub fn dot_i32(a: &[i8], b: &[i8]) -> i32 {
        // SAFETY: every load below is bounded by the loop conditions against `len`, and the two
        // slices are asserted equal in length by `super::dot_i32`. `v128_load` requires no
        // alignment beyond the byte alignment an `&[i8]` already guarantees.
        unsafe { dot_i32_simd128(a, b) }
    }

    /// Accumulates one 16-byte block of each operand into `acc`.
    ///
    /// # Safety
    ///
    /// `a` and `b` must each be valid for a 16-byte read.
    // SAFETY: the contract above is discharged at both call sites, where the block loop runs only
    // while `offset + 16 <= len` and `len` is the asserted-common length of the two slices.
    #[inline]
    unsafe fn accumulate_block(acc: v128, a: *const i8, b: *const i8) -> v128 {
        // SAFETY: the caller guarantees both pointers address 16 readable bytes.
        let (left, right) = unsafe { (v128_load(a.cast()), v128_load(b.cast())) };
        let low = i32x4_dot_i16x8(i16x8_extend_low_i8x16(left), i16x8_extend_low_i8x16(right));
        let high = i32x4_dot_i16x8(
            i16x8_extend_high_i8x16(left),
            i16x8_extend_high_i8x16(right),
        );
        i32x4_add(acc, i32x4_add(low, high))
    }

    /// Four output columns per pass, sharing one widening of the activation.
    ///
    /// Loop order stays weight-stationary — four weight rows are streamed once and reused across
    /// all `m` activation rows — so this keeps the property the serial form was written for while
    /// removing the redundant activation widening a per-column dot repeats `n` times.
    pub fn linear_blocked(
        x_q: &[i8],
        x_scales: &[f32],
        weight: &super::QuantizedMatrix,
        bias: Option<&[f32]>,
        m: usize,
        out: &mut [f32],
    ) {
        let (n, k) = (weight.n, weight.k);
        let mut col = 0;
        while col + 4 <= n {
            for row in 0..m {
                let x_row = &x_q[row * k..(row + 1) * k];
                // SAFETY: `col + 4 <= n` bounds all four weight rows inside `weight.data`, whose
                // length is `n * k` by the type's invariant.
                let acc = unsafe { dot4_simd128(x_row, &weight.data[col * k..], k) };
                for (lane, accumulated) in acc.iter().enumerate() {
                    let column = col + lane;
                    #[allow(clippy::cast_precision_loss)]
                    let value = *accumulated as f32 * (x_scales[row] * weight.scales[column]);
                    out[row * n + column] = bias.map_or(value, |values| value + values[column]);
                }
            }
            col += 4;
        }
        // Columns past the last full block of four fall back to the single-column kernel.
        while col < n {
            let w_row = &weight.data[col * k..(col + 1) * k];
            for row in 0..m {
                let x_row = &x_q[row * k..(row + 1) * k];
                #[allow(clippy::cast_precision_loss)]
                let value = dot_i32(x_row, w_row) as f32 * (x_scales[row] * weight.scales[col]);
                out[row * n + col] = bias.map_or(value, |values| value + values[col]);
            }
            col += 1;
        }
    }

    /// Dots one activation row against four consecutive weight rows.
    ///
    /// # Safety
    ///
    /// `weights` must be valid for `4 * k` readable bytes and `x` for `k`.
    // SAFETY: the caller enters this path only when four whole weight rows remain (`col + 4 <= n`)
    // and slices `weights` at `col * k` for `4 * k` bytes, with `x` the full k-length activation
    // row; every load below is bounded by `index < k` against those same lengths.
    unsafe fn dot4_simd128(x: &[i8], weights: &[i8], k: usize) -> [i32; 4] {
        let x_ptr = x.as_ptr();
        let w_ptr = weights.as_ptr();
        let mut acc = [i32x4_splat(0); 4];
        let mut index = 0_usize;
        while index + 16 <= k {
            // SAFETY: `index + 16 <= k` bounds the activation load, and each weight row starts at
            // `lane * k` inside a region the caller guarantees is `4 * k` long.
            let (low, high) = unsafe {
                let block = v128_load(x_ptr.add(index).cast());
                (
                    i16x8_extend_low_i8x16(block),
                    i16x8_extend_high_i8x16(block),
                )
            };
            for (lane, accumulator) in acc.iter_mut().enumerate() {
                // SAFETY: same bound, offset into this lane's weight row.
                let w = unsafe { v128_load(w_ptr.add(lane * k + index).cast()) };
                let products = i32x4_add(
                    i32x4_dot_i16x8(low, i16x8_extend_low_i8x16(w)),
                    i32x4_dot_i16x8(high, i16x8_extend_high_i8x16(w)),
                );
                *accumulator = i32x4_add(*accumulator, products);
            }
            index += 16;
        }
        let mut sums = [0_i32; 4];
        for (lane, sum) in sums.iter_mut().enumerate() {
            let total = acc[lane];
            *sum = i32x4_extract_lane::<0>(total)
                + i32x4_extract_lane::<1>(total)
                + i32x4_extract_lane::<2>(total)
                + i32x4_extract_lane::<3>(total);
            for tail in index..k {
                // SAFETY: `tail < k` indexes inside this lane's weight row.
                let w = unsafe { *w_ptr.add(lane * k + tail) };
                *sum += i32::from(x[tail]) * i32::from(w);
            }
        }
        sums
    }

    /// # Safety
    ///
    /// `a` and `b` must have equal length; the caller asserts this.
    // SAFETY: `super::dot_i32` asserts the two lengths are equal before dispatching here, and the
    // only other caller is the public `dot_i32` wrapper directly above, which forwards the same
    // pair. Every block load is guarded by `offset + 64 <= len` and the remainder runs scalar.
    unsafe fn dot_i32_simd128(a: &[i8], b: &[i8]) -> i32 {
        let len = a.len();
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let mut acc0 = i32x4_splat(0);
        let mut acc1 = i32x4_splat(0);
        let mut acc2 = i32x4_splat(0);
        let mut acc3 = i32x4_splat(0);
        let mut index = 0_usize;
        // Four independent streams so the dependent-add latency of one does not stall the next,
        // mirroring the SDOT island's blocking.
        while index + 64 <= len {
            // SAFETY: `index + 64 <= len` bounds all four 16-byte loads inside both slices.
            unsafe {
                acc0 = accumulate_block(acc0, a_ptr.add(index), b_ptr.add(index));
                acc1 = accumulate_block(acc1, a_ptr.add(index + 16), b_ptr.add(index + 16));
                acc2 = accumulate_block(acc2, a_ptr.add(index + 32), b_ptr.add(index + 32));
                acc3 = accumulate_block(acc3, a_ptr.add(index + 48), b_ptr.add(index + 48));
            }
            index += 64;
        }
        while index + 16 <= len {
            // SAFETY: `index + 16 <= len` bounds this 16-byte load inside both slices.
            unsafe {
                acc0 = accumulate_block(acc0, a_ptr.add(index), b_ptr.add(index));
            }
            index += 16;
        }
        let total = i32x4_add(i32x4_add(acc0, acc1), i32x4_add(acc2, acc3));
        let mut sum = i32x4_extract_lane::<0>(total)
            + i32x4_extract_lane::<1>(total)
            + i32x4_extract_lane::<2>(total)
            + i32x4_extract_lane::<3>(total);
        while index < len {
            sum += i32::from(a[index]) * i32::from(b[index]);
            index += 1;
        }
        sum
    }
}

#[cfg(all(target_arch = "x86_64", feature = "x86-int8"))]
mod x86_int8 {
    //! The audited x86-64 int8 islands — the x86 counterparts of the SDOT island.
    //!
    //! Why these exist: the x86-64 release binaries target the baseline ISA (SSE2), so the
    //! `Scalar` loop that NE-INH-003 found "vectorizes to memory bandwidth" on aarch64 has no
    //! int8 multiply to vectorize into on x86 — it widens and multiplies sixteen bytes at a time
    //! in SSE2. Runtime detection lets one binary keep the baseline minimum CPU and still reach
    //! each machine's native int8 instruction.
    //!
    //! Exactness, per tier — each is *equal* to `Scalar` in i32 on every input, `-128` included:
    //!
    //! - **AVX2**: `vpmovsxbw` widens both operands to i16, `vpmaddwd` multiplies and sums
    //!   adjacent pairs into i32. Every i8×i8 product fits i16×i16→i32 and every pairwise sum
    //!   fits i32, so nothing saturates or rounds.
    //! - **AVX-VNNI / AVX-512 VNNI**: `vpdpbusd` multiplies *unsigned* by signed bytes, so the
    //!   signed activation is biased into u8 (`a ^ 0x80 == a + 128`) and the bias is folded back
    //!   out: `Σ a·b = Σ (a+128)·b − 128·Σ b` (plan §7.3, "U8S8 +128 fold"). `Σ b` comes from a
    //!   second `vpdpbusd` against all-ones, so no per-matrix precomputation or artifact change is
    //!   needed. `vpdpbusd` is the non-saturating form; partial sums wrap in i32 and wrapping
    //!   addition is exact modulo 2³², so the final value is exact whenever the true dot fits
    //!   i32 — which the shipped selftest proves at every census K (the U8S8 envelope
    //!   `255 × 127 × K` is precisely this fold's operand range). The sign-transfer alternative
    //!   (`|a|` × `sign(a)·b`) was rejected: it mis-computes `(-128)·(-128)`, and a corrupt
    //!   artifact can carry that byte.
    //!
    //! Every load below is bounded by the loop structure against the slice lengths the callers
    //! assert; AVX-512 tails use masked loads, which touch only enabled lanes.

    use super::Int8Tier;
    use core::arch::x86_64::{
        __m256i, __m512i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_loadu_si128, _mm_shuffle_epi32,
        _mm256_add_epi32, _mm256_castsi256_si128, _mm256_cvtepi8_epi16, _mm256_dpbusd_avx_epi32,
        _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_set1_epi8,
        _mm256_setzero_si256, _mm256_xor_si256, _mm512_dpbusd_epi32, _mm512_loadu_si512,
        _mm512_maskz_loadu_epi8, _mm512_reduce_add_epi32, _mm512_set1_epi8, _mm512_setzero_si512,
        _mm512_xor_si512,
    };

    /// Whether the CPU reports AVX2.
    #[must_use]
    pub fn avx2_available() -> bool {
        std::arch::is_x86_feature_detected!("avx2")
    }

    /// Whether the CPU reports AVX2 and AVX-VNNI (VEX-encoded `vpdpbusd`).
    #[must_use]
    pub fn avx_vnni_available() -> bool {
        avx2_available() && std::arch::is_x86_feature_detected!("avxvnni")
    }

    /// Whether the CPU reports AVX-512F, AVX-512BW and AVX-512 VNNI.
    #[must_use]
    pub fn avx512_vnni_available() -> bool {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    }

    fn assert_executable(tier: Int8Tier) {
        let executable = match tier {
            Int8Tier::X86Avx2 => avx2_available(),
            Int8Tier::X86AvxVnni => avx_vnni_available(),
            Int8Tier::X86Avx512Vnni => avx512_vnni_available(),
            _ => false,
        };
        assert!(
            executable,
            "{} route selected without its CPU feature",
            tier.as_str()
        );
    }

    /// Exact i32 dot product over the selected x86 island.
    ///
    /// # Panics
    ///
    /// Panics if `tier` is not an x86 tier or the CPU lacks its feature; lengths are asserted
    /// equal by [`super::dot_i32`].
    #[must_use]
    pub fn dot_i32(a: &[i8], b: &[i8], tier: Int8Tier) -> i32 {
        assert_executable(tier);
        // Each arm: `assert_executable` just confirmed this CPU reports every target feature the
        // callee enables, and `super::dot_i32` asserted equal lengths, the only other precondition.
        match tier {
            // SAFETY: AVX2 confirmed above; lengths asserted equal by the caller.
            Int8Tier::X86Avx2 => unsafe { dot_avx2(a, b) },
            // SAFETY: AVX2 + AVX-VNNI confirmed above; lengths asserted equal by the caller.
            Int8Tier::X86AvxVnni => unsafe { dot_avx_vnni(a, b) },
            // SAFETY: AVX-512F/BW/VNNI confirmed above; lengths asserted equal by the caller.
            _ => unsafe { dot_avx512_vnni(a, b) },
        }
    }

    /// Exact i32 dots of `x` against four consecutive `x.len()`-byte rows of `weights`.
    ///
    /// # Panics
    ///
    /// Panics if `weights.len() != 4 * x.len()`, `tier` is not an x86 tier, or the CPU lacks
    /// its feature.
    #[must_use]
    pub fn dot4_i32(x: &[i8], weights: &[i8], tier: Int8Tier) -> [i32; 4] {
        assert_eq!(
            weights.len(),
            4 * x.len(),
            "dot4 needs four whole weight rows"
        );
        assert_executable(tier);
        // Each arm: `assert_executable` confirmed the callee's target features on this CPU, and
        // the length assertion above is the callee's only other precondition.
        match tier {
            // SAFETY: AVX2 confirmed above; `weights.len() == 4 * x.len()` asserted above.
            Int8Tier::X86Avx2 => unsafe { dot4_avx2(x, weights) },
            // SAFETY: AVX2 + AVX-VNNI confirmed above; weight length asserted above.
            Int8Tier::X86AvxVnni => unsafe { dot4_avx_vnni(x, weights) },
            // SAFETY: AVX-512F/BW/VNNI confirmed above; weight length asserted above.
            _ => unsafe { dot4_avx512_vnni(x, weights) },
        }
    }

    /// Rows per four-column batch tile, sized for the register file of each ISA.
    pub fn batch_tile_rows(tier: Int8Tier) -> Option<usize> {
        match tier {
            Int8Tier::X86AvxVnni => Some(2),
            Int8Tier::X86Avx512Vnni => Some(4),
            _ => None,
        }
    }

    /// Exact i32 dots of `R` activation rows against four weight rows, `R` from
    /// [`batch_tile_rows`]; `sums[c]` is `Σ w` of weight row `c` over all `k` bytes. Rows past `R`
    /// stay zero.
    ///
    /// # Panics
    ///
    /// Panics if the tier has no batch tile, the CPU lacks its feature, or the slice lengths
    /// disagree with `R * k` / `4 * k`.
    #[must_use]
    pub fn dot_tile_i32(
        x_rows: &[i8],
        weights: &[i8],
        sums: [i32; 4],
        tier: Int8Tier,
    ) -> [[i32; 4]; 4] {
        let rows = batch_tile_rows(tier).expect("tier has a batch tile");
        assert_eq!(weights.len() % 4, 0, "four whole weight rows");
        let k = weights.len() / 4;
        assert_eq!(x_rows.len(), rows * k, "activation tile shape");
        assert_executable(tier);
        match tier {
            // SAFETY: AVX2 + AVX-VNNI confirmed above; shapes checked for this two-row tile.
            Int8Tier::X86AvxVnni => unsafe { tile2x4_avx_vnni(x_rows, weights, k, sums) },
            // SAFETY: AVX-512F/BW/VNNI confirmed above; shapes checked for the four-row tile.
            Int8Tier::X86Avx512Vnni => unsafe { tile4x4_avx512_vnni(x_rows, weights, k, sums) },
            _ => unreachable!("tier checked by batch_tile_rows"),
        }
    }

    /// Horizontal i32 sum of eight lanes (wrapping, hence exact modulo 2³²).
    #[target_feature(enable = "avx2")]
    fn hsum_256(v: __m256i) -> i32 {
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b0100_1110>(s));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b1011_0001>(s));
        _mm_cvtsi128_si32(s)
    }

    /// Exact scalar dot over `from..len`, for the tails of the 256-bit islands.
    fn scalar_tail(a: &[i8], b: &[i8], from: usize) -> i32 {
        a[from..]
            .iter()
            .zip(&b[from..])
            .map(|(&x, &y)| i32::from(x) * i32::from(y))
            .fold(0_i32, i32::wrapping_add)
    }

    /// # Safety
    ///
    /// The CPU must support AVX2 and `a.len() == b.len()`.
    // SAFETY: the sole caller is `dot_i32` (feature asserted, lengths asserted equal by `super::dot_i32`), so both # Safety conditions hold on entry.
    #[target_feature(enable = "avx2")]
    unsafe fn dot_avx2(a: &[i8], b: &[i8]) -> i32 {
        let len = a.len();
        let (a_ptr, b_ptr) = (a.as_ptr(), b.as_ptr());
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut index = 0_usize;
        while index + 32 <= len {
            // SAFETY: `index + 32 <= len` bounds both 16-byte loads of each operand inside its
            // slice (equal lengths per the contract); unaligned loads need byte alignment only.
            let (a0, b0, a1, b1) = unsafe {
                (
                    _mm_loadu_si128(a_ptr.add(index).cast()),
                    _mm_loadu_si128(b_ptr.add(index).cast()),
                    _mm_loadu_si128(a_ptr.add(index + 16).cast()),
                    _mm_loadu_si128(b_ptr.add(index + 16).cast()),
                )
            };
            acc0 = _mm256_add_epi32(
                acc0,
                _mm256_madd_epi16(_mm256_cvtepi8_epi16(a0), _mm256_cvtepi8_epi16(b0)),
            );
            acc1 = _mm256_add_epi32(
                acc1,
                _mm256_madd_epi16(_mm256_cvtepi8_epi16(a1), _mm256_cvtepi8_epi16(b1)),
            );
            index += 32;
        }
        if index + 16 <= len {
            // SAFETY: `index + 16 <= len` bounds both 16-byte loads inside their slices.
            let (a0, b0) = unsafe {
                (
                    _mm_loadu_si128(a_ptr.add(index).cast()),
                    _mm_loadu_si128(b_ptr.add(index).cast()),
                )
            };
            acc0 = _mm256_add_epi32(
                acc0,
                _mm256_madd_epi16(_mm256_cvtepi8_epi16(a0), _mm256_cvtepi8_epi16(b0)),
            );
            index += 16;
        }
        hsum_256(_mm256_add_epi32(acc0, acc1)).wrapping_add(scalar_tail(a, b, index))
    }

    /// # Safety
    ///
    /// The CPU must support AVX2 and `weights.len() == 4 * x.len()`.
    // SAFETY: the sole caller is `dot4_i32` (feature asserted, weight length asserted), so both # Safety conditions hold on entry.
    #[target_feature(enable = "avx2")]
    unsafe fn dot4_avx2(x: &[i8], weights: &[i8]) -> [i32; 4] {
        let k = x.len();
        let (x_ptr, w_ptr) = (x.as_ptr(), weights.as_ptr());
        let mut acc = [_mm256_setzero_si256(); 4];
        let mut index = 0_usize;
        while index + 16 <= k {
            // SAFETY: `index + 16 <= k` bounds the 16-byte activation load inside `x`.
            let widened = _mm256_cvtepi8_epi16(unsafe { _mm_loadu_si128(x_ptr.add(index).cast()) });
            for (lane, accumulator) in acc.iter_mut().enumerate() {
                // SAFETY: row `lane` occupies `lane * k .. (lane + 1) * k` of the `4 * k`-byte
                // `weights`, and `index + 16 <= k` keeps this load inside that row.
                let w = unsafe { _mm_loadu_si128(w_ptr.add(lane * k + index).cast()) };
                *accumulator = _mm256_add_epi32(
                    *accumulator,
                    _mm256_madd_epi16(widened, _mm256_cvtepi8_epi16(w)),
                );
            }
            index += 16;
        }
        let mut sums = [0_i32; 4];
        for (lane, sum) in sums.iter_mut().enumerate() {
            let row = &weights[lane * k..(lane + 1) * k];
            *sum = hsum_256(acc[lane]).wrapping_add(scalar_tail(x, row, index));
        }
        sums
    }

    /// # Safety
    ///
    /// The CPU must support AVX2 + AVX-VNNI and `a.len() == b.len()`.
    // SAFETY: the sole caller is `dot_i32` (feature asserted, lengths asserted equal by `super::dot_i32`), so both # Safety conditions hold on entry.
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn dot_avx_vnni(a: &[i8], b: &[i8]) -> i32 {
        let len = a.len();
        let (a_ptr, b_ptr) = (a.as_ptr(), b.as_ptr());
        let flip = _mm256_set1_epi8(i8::MIN);
        let ones = _mm256_set1_epi8(1);
        let (mut folded0, mut folded1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let (mut sum0, mut sum1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let mut index = 0_usize;
        while index + 64 <= len {
            // SAFETY: `index + 64 <= len` bounds both 32-byte loads of each operand inside its
            // slice (equal lengths per the contract).
            let (a0, b0, a1, b1) = unsafe {
                (
                    _mm256_loadu_si256(a_ptr.add(index).cast()),
                    _mm256_loadu_si256(b_ptr.add(index).cast()),
                    _mm256_loadu_si256(a_ptr.add(index + 32).cast()),
                    _mm256_loadu_si256(b_ptr.add(index + 32).cast()),
                )
            };
            folded0 = _mm256_dpbusd_avx_epi32(folded0, _mm256_xor_si256(a0, flip), b0);
            sum0 = _mm256_dpbusd_avx_epi32(sum0, ones, b0);
            folded1 = _mm256_dpbusd_avx_epi32(folded1, _mm256_xor_si256(a1, flip), b1);
            sum1 = _mm256_dpbusd_avx_epi32(sum1, ones, b1);
            index += 64;
        }
        if index + 32 <= len {
            // SAFETY: `index + 32 <= len` bounds both 32-byte loads inside their slices.
            let (a0, b0) = unsafe {
                (
                    _mm256_loadu_si256(a_ptr.add(index).cast()),
                    _mm256_loadu_si256(b_ptr.add(index).cast()),
                )
            };
            folded0 = _mm256_dpbusd_avx_epi32(folded0, _mm256_xor_si256(a0, flip), b0);
            sum0 = _mm256_dpbusd_avx_epi32(sum0, ones, b0);
            index += 32;
        }
        let folded = hsum_256(_mm256_add_epi32(folded0, folded1));
        let weight_sum = hsum_256(_mm256_add_epi32(sum0, sum1));
        folded
            .wrapping_sub(weight_sum.wrapping_mul(128))
            .wrapping_add(scalar_tail(a, b, index))
    }

    /// # Safety
    ///
    /// The CPU must support AVX2 + AVX-VNNI and `weights.len() == 4 * x.len()`.
    // SAFETY: the sole caller is `dot4_i32` (feature asserted, weight length asserted), so both # Safety conditions hold on entry.
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn dot4_avx_vnni(x: &[i8], weights: &[i8]) -> [i32; 4] {
        let k = x.len();
        let (x_ptr, w_ptr) = (x.as_ptr(), weights.as_ptr());
        let flip = _mm256_set1_epi8(i8::MIN);
        let ones = _mm256_set1_epi8(1);
        let mut folded = [_mm256_setzero_si256(); 4];
        let mut sums = [_mm256_setzero_si256(); 4];
        let mut index = 0_usize;
        while index + 32 <= k {
            // SAFETY: `index + 32 <= k` bounds the 32-byte activation load inside `x`.
            let biased =
                _mm256_xor_si256(unsafe { _mm256_loadu_si256(x_ptr.add(index).cast()) }, flip);
            for lane in 0..4 {
                // SAFETY: row `lane` occupies `lane * k .. (lane + 1) * k` of the `4 * k`-byte
                // `weights`, and `index + 32 <= k` keeps this load inside that row.
                let w = unsafe { _mm256_loadu_si256(w_ptr.add(lane * k + index).cast()) };
                folded[lane] = _mm256_dpbusd_avx_epi32(folded[lane], biased, w);
                sums[lane] = _mm256_dpbusd_avx_epi32(sums[lane], ones, w);
            }
            index += 32;
        }
        let mut out = [0_i32; 4];
        for (lane, value) in out.iter_mut().enumerate() {
            let row = &weights[lane * k..(lane + 1) * k];
            *value = hsum_256(folded[lane])
                .wrapping_sub(hsum_256(sums[lane]).wrapping_mul(128))
                .wrapping_add(scalar_tail(x, row, index));
        }
        out
    }

    /// Two activation rows share each weight load. Accumulate the scalar suffix in the same
    /// biased domain as the vector prefix so the full-row weight correction applies once.
    ///
    /// # Safety
    ///
    /// Requires AVX2 + AVX-VNNI, two activation rows and four weight rows of length `k`.
    // SAFETY: the feature and slice lengths are checked at the dot_tile_i32 boundary.
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn tile2x4_avx_vnni(
        x_rows: &[i8],
        weights: &[i8],
        k: usize,
        sums: [i32; 4],
    ) -> [[i32; 4]; 4] {
        let flip = _mm256_set1_epi8(i8::MIN);
        let mut acc = [[_mm256_setzero_si256(); 4]; 2];
        let vector_end = k - k % 32;
        for index in (0..vector_end).step_by(32) {
            let x: [__m256i; 2] = std::array::from_fn(|row| {
                // SAFETY: index + 32 <= k, and each activation row has k bytes.
                let value =
                    unsafe { _mm256_loadu_si256(x_rows.as_ptr().add(row * k + index).cast()) };
                _mm256_xor_si256(value, flip)
            });
            let [first, second] = &mut acc;
            for (col, (a, b)) in first.iter_mut().zip(second).enumerate() {
                // SAFETY: col < 4 and index + 32 <= k inside this weight row.
                let w = unsafe { _mm256_loadu_si256(weights.as_ptr().add(col * k + index).cast()) };
                *a = _mm256_dpbusd_avx_epi32(*a, x[0], w);
                *b = _mm256_dpbusd_avx_epi32(*b, x[1], w);
            }
        }
        let mut out = [[0_i32; 4]; 4];
        for row in 0..2 {
            let x_tail = &x_rows[row * k + vector_end..(row + 1) * k];
            for col in 0..4 {
                let w_tail = &weights[col * k + vector_end..(col + 1) * k];
                let tail: i32 = x_tail
                    .iter()
                    .zip(w_tail)
                    .map(|(&x, &w)| (i32::from(x) + 128) * i32::from(w))
                    .sum();
                out[row][col] = hsum_256(acc[row][col])
                    .wrapping_add(tail)
                    .wrapping_sub(sums[col].wrapping_mul(128));
            }
        }
        out
    }

    /// The 4×4 AVX-512 VNNI batch tile: sixteen zmm accumulators of `Σ (x+128)·w`, masked tail,
    /// then `− 128·Σw` with the precomputed full-row sums (masked-off lanes load zero weights and
    /// so add nothing).
    ///
    /// # Safety
    ///
    /// The CPU must support AVX-512F/BW/VNNI, `x_rows.len() == 4 * k`, `weights.len() == 4 * k`.
    // SAFETY: the sole caller is `dot_tile_i32` (feature and shapes asserted there).
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    unsafe fn tile4x4_avx512_vnni(
        x_rows: &[i8],
        weights: &[i8],
        k: usize,
        sums: [i32; 4],
    ) -> [[i32; 4]; 4] {
        let (x_ptr, w_ptr) = (x_rows.as_ptr(), weights.as_ptr());
        let flip = _mm512_set1_epi8(i8::MIN);
        let mut acc = [[_mm512_setzero_si512(); 4]; 4];
        let mut index = 0_usize;
        while index < k {
            let remaining = k - index;
            let (w, x): ([__m512i; 4], [__m512i; 4]) = if remaining >= 64 {
                // SAFETY: `index + 64 <= k` keeps every load inside its `k`-byte row.
                unsafe {
                    (
                        std::array::from_fn(|lane| {
                            _mm512_loadu_si512(w_ptr.add(lane * k + index).cast())
                        }),
                        std::array::from_fn(|row| {
                            _mm512_loadu_si512(x_ptr.add(row * k + index).cast())
                        }),
                    )
                }
            } else {
                let mask = tail_mask(remaining);
                // SAFETY: `index < k`, and the masked loads read only the `remaining` enabled
                // bytes of each row, all in bounds.
                unsafe {
                    (
                        std::array::from_fn(|lane| {
                            _mm512_maskz_loadu_epi8(mask, w_ptr.add(lane * k + index))
                        }),
                        std::array::from_fn(|row| {
                            _mm512_maskz_loadu_epi8(mask, x_ptr.add(row * k + index))
                        }),
                    )
                }
            };
            for (row, row_acc) in acc.iter_mut().enumerate() {
                let biased = _mm512_xor_si512(x[row], flip);
                for (lane, slot) in row_acc.iter_mut().enumerate() {
                    *slot = _mm512_dpbusd_epi32(*slot, biased, w[lane]);
                }
            }
            index += remaining.min(64);
        }
        let mut out = [[0_i32; 4]; 4];
        for (row, row_out) in out.iter_mut().enumerate() {
            for (lane, value) in row_out.iter_mut().enumerate() {
                *value = _mm512_reduce_add_epi32(acc[row][lane])
                    .wrapping_sub(sums[lane].wrapping_mul(128));
            }
        }
        out
    }

    /// One 64-byte block (or a masked shorter tail) of the folded AVX-512 VNNI dot.
    ///
    /// Masked-off lanes load as zero: their biased activation is 128 but their weight is 0, so
    /// they add nothing to either accumulator.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    fn vnni512_step(folded: __m512i, sum: __m512i, a: __m512i, b: __m512i) -> (__m512i, __m512i) {
        let biased = _mm512_xor_si512(a, _mm512_set1_epi8(i8::MIN));
        (
            _mm512_dpbusd_epi32(folded, biased, b),
            _mm512_dpbusd_epi32(sum, _mm512_set1_epi8(1), b),
        )
    }

    /// Lane mask enabling the first `remaining` bytes (`remaining < 64`).
    fn tail_mask(remaining: usize) -> u64 {
        debug_assert!(remaining < 64);
        (1_u64 << remaining) - 1
    }

    /// # Safety
    ///
    /// The CPU must support AVX-512F/BW/VNNI and `a.len() == b.len()`.
    // SAFETY: the sole caller is `dot_i32` (feature asserted, lengths asserted equal by `super::dot_i32`), so both # Safety conditions hold on entry.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    unsafe fn dot_avx512_vnni(a: &[i8], b: &[i8]) -> i32 {
        let len = a.len();
        let (a_ptr, b_ptr) = (a.as_ptr(), b.as_ptr());
        let (mut folded0, mut sum0) = (_mm512_setzero_si512(), _mm512_setzero_si512());
        let (mut folded1, mut sum1) = (_mm512_setzero_si512(), _mm512_setzero_si512());
        let mut index = 0_usize;
        while index + 128 <= len {
            // SAFETY: `index + 128 <= len` bounds both 64-byte loads of each operand inside its
            // slice (equal lengths per the contract).
            let (a0, b0, a1, b1) = unsafe {
                (
                    _mm512_loadu_si512(a_ptr.add(index).cast()),
                    _mm512_loadu_si512(b_ptr.add(index).cast()),
                    _mm512_loadu_si512(a_ptr.add(index + 64).cast()),
                    _mm512_loadu_si512(b_ptr.add(index + 64).cast()),
                )
            };
            (folded0, sum0) = vnni512_step(folded0, sum0, a0, b0);
            (folded1, sum1) = vnni512_step(folded1, sum1, a1, b1);
            index += 128;
        }
        if index + 64 <= len {
            // SAFETY: `index + 64 <= len` bounds both 64-byte loads inside their slices.
            let (a0, b0) = unsafe {
                (
                    _mm512_loadu_si512(a_ptr.add(index).cast()),
                    _mm512_loadu_si512(b_ptr.add(index).cast()),
                )
            };
            (folded0, sum0) = vnni512_step(folded0, sum0, a0, b0);
            index += 64;
        }
        if index < len {
            let mask = tail_mask(len - index);
            // SAFETY: `index < len`, so both pointers stay inside their slices, and the masked
            // load reads only the `len - index` enabled bytes, all of which are in bounds.
            let (a0, b0) = unsafe {
                (
                    _mm512_maskz_loadu_epi8(mask, a_ptr.add(index)),
                    _mm512_maskz_loadu_epi8(mask, b_ptr.add(index)),
                )
            };
            (folded1, sum1) = vnni512_step(folded1, sum1, a0, b0);
        }
        let folded =
            _mm512_reduce_add_epi32(folded0).wrapping_add(_mm512_reduce_add_epi32(folded1));
        let weight_sum = _mm512_reduce_add_epi32(sum0).wrapping_add(_mm512_reduce_add_epi32(sum1));
        folded.wrapping_sub(weight_sum.wrapping_mul(128))
    }

    /// # Safety
    ///
    /// The CPU must support AVX-512F/BW/VNNI and `weights.len() == 4 * x.len()`.
    // SAFETY: the sole caller is `dot4_i32` (feature asserted, weight length asserted), so both # Safety conditions hold on entry.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    unsafe fn dot4_avx512_vnni(x: &[i8], weights: &[i8]) -> [i32; 4] {
        let k = x.len();
        let (x_ptr, w_ptr) = (x.as_ptr(), weights.as_ptr());
        let mut folded = [_mm512_setzero_si512(); 4];
        let mut sums = [_mm512_setzero_si512(); 4];
        let mut index = 0_usize;
        while index + 64 <= k {
            // SAFETY: `index + 64 <= k` bounds the 64-byte activation load inside `x`.
            let a = unsafe { _mm512_loadu_si512(x_ptr.add(index).cast()) };
            for lane in 0..4 {
                // SAFETY: row `lane` occupies `lane * k .. (lane + 1) * k` of the `4 * k`-byte
                // `weights`, and `index + 64 <= k` keeps this load inside that row.
                let w = unsafe { _mm512_loadu_si512(w_ptr.add(lane * k + index).cast()) };
                (folded[lane], sums[lane]) = vnni512_step(folded[lane], sums[lane], a, w);
            }
            index += 64;
        }
        if index < k {
            let mask = tail_mask(k - index);
            // SAFETY: `index < k` keeps the pointer inside `x`; the masked load reads only the
            // `k - index` enabled bytes, all in bounds.
            let a = unsafe { _mm512_maskz_loadu_epi8(mask, x_ptr.add(index)) };
            for lane in 0..4 {
                // SAFETY: same bound inside row `lane` of the `4 * k`-byte `weights`.
                let w = unsafe { _mm512_maskz_loadu_epi8(mask, w_ptr.add(lane * k + index)) };
                (folded[lane], sums[lane]) = vnni512_step(folded[lane], sums[lane], a, w);
            }
        }
        let mut out = [0_i32; 4];
        for (lane, value) in out.iter_mut().enumerate() {
            *value = _mm512_reduce_add_epi32(folded[lane])
                .wrapping_sub(_mm512_reduce_add_epi32(sums[lane]).wrapping_mul(128));
        }
        out
    }
}

/// W8A8 linear: quantized activations `[m, k]` times a [`QuantizedMatrix`] `[n, k]`, producing
/// f32 `[m, n]`.
///
/// `x_scales` carries one dynamic activation scale per row of `x_q`. The i32 accumulator is
/// exact on every tier; dequantization applies `acc as f32 * (x_scale * w_scale)` in exactly
/// that order on every tier, so the f32 output of any two tiers is bit-identical, not merely
/// close. Bias (only `text_projection` carries one) is added after dequantization.
///
/// # Panics
///
/// Panics on any shape mismatch.
#[allow(clippy::too_many_arguments)]
pub fn linear_q8(
    x_q: &[i8],
    x_scales: &[f32],
    weight: &QuantizedMatrix,
    bias: Option<&[f32]>,
    m: usize,
    out: &mut [f32],
    tier: Int8Tier,
) {
    let (n, k) = (weight.n, weight.k);
    assert_eq!(x_q.len(), m * k, "x_q must be [m, k]");
    assert_eq!(x_scales.len(), m, "x_scales must be [m]");
    assert_eq!(out.len(), m * n, "out must be [m, n]");
    if let Some(bias) = bias {
        assert_eq!(bias.len(), n, "bias must be [n]");
    }
    // Large operations fan out across the persistent team when one exists; the partitioned
    // result is bit-identical per element, so this is purely a speed dispatch. Small matrices
    // stay serial — the dispatch handshake would cost more than the work.
    if n * k >= TEAM_WORK_THRESHOLD_BYTES
        && !crate::team::thread_bypassed()
        && let Some(team) = crate::team::armed()
    {
        team.linear_q8(x_q, x_scales, weight, bias, m, out, tier);
        return;
    }

    // Weight-stationary loop order: each Q8 weight row is streamed exactly once and reused
    // across all m activation rows, so an m>1 call (prefill, the seq-16 verify pass) does not
    // re-read the whole matrix m times. Each output element's dot product is unchanged, so this
    // ordering is bit-identical to the m-outer form.
    // wasm has no int8 dot instruction, so a lone dot spends four of its eight ops per 16 bytes
    // just widening i8 to i16 — and half of that widening is the *activation*, which is identical
    // for every output column. Computing four columns per pass hoists it: 26 ops for 64 MACs
    // instead of 32, which is the register-blocking lever the doctrine warns is the real one
    // ("the instruction is not the lever; the blocking is"). Bit-identical by construction — the
    // same per-element i32 dot, only the loop nest changes.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if matches!(tier, Int8Tier::WasmSimd128) {
        wasm_simd128::linear_blocked(x_q, x_scales, weight, bias, m, out);
        return;
    }

    // SAFETY: `out` is a `&mut [f32]` of exactly `m * n` (asserted above) and the full column
    // range is requested, so every write lands inside it; the borrow checker rules out aliases.
    unsafe {
        linear_q8_columns(
            x_q,
            x_scales,
            &weight.data,
            &weight.scales,
            bias,
            m,
            n,
            k,
            tier,
            0..n,
            out.as_mut_ptr(),
        );
    }
}

/// Quantizes an f32 activation matrix `[m, k]` per row and runs [`linear_q8`].
///
/// This is the drop-in W8A8 counterpart of `f32ref::linear`: same `[m, k] × [n, k]ᵀ → [m, n]`
/// layout, same bias placement. The row quantization is the canonical symmetric recipe.
///
/// # Panics
///
/// Panics on any shape mismatch or a non-finite activation.
pub fn linear_q8_dynamic(
    x: &[f32],
    weight: &QuantizedMatrix,
    bias: Option<&[f32]>,
    m: usize,
    out: &mut [f32],
    tier: Int8Tier,
) {
    let k = weight.k;
    assert_eq!(x.len(), m * k, "x must be [m, k]");
    // Thread-local scratch instead of two per-call `vec!`s: this is the armed W8A8 entry the
    // talker and microdecoder hit ~300 times per frame, and the doctrine pins "no allocator
    // activity in steady-state decode" as load-bearing. Quantization runs on the caller thread
    // before any team dispatch, and nothing below re-enters this function, so the borrow is
    // never contended; the buffers only ever grow, to the largest `[m, k]` this thread has seen,
    // and are sliced to the exact live extent so stale bytes past it are unreachable.
    thread_local! {
        static QUANT_SCRATCH: std::cell::RefCell<(Vec<i8>, Vec<f32>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    QUANT_SCRATCH.with(|scratch| {
        let mut guard = scratch.borrow_mut();
        let (q_buffer, scale_buffer) = &mut *guard;
        if q_buffer.len() < m * k {
            q_buffer.resize(m * k, 0);
        }
        if scale_buffer.len() < m {
            scale_buffer.resize(m, 0.0);
        }
        let x_q = &mut q_buffer[..m * k];
        let x_scales = &mut scale_buffer[..m];
        for ((x_row, q_row), scale) in x
            .chunks_exact(k)
            .zip(x_q.chunks_exact_mut(k))
            .zip(x_scales.iter_mut())
        {
            *scale = quantize_row_q8(x_row, q_row);
        }
        linear_q8(x_q, x_scales, weight, bias, m, out, tier);
    });
}

/// Computes a contiguous `[m, stripe_n]` W8A8 output stripe in bounded chunks, calling
/// `should_abort` before each chunk (and returning `false` immediately if aborted).
///
/// Reuses `linear_q8_columns` directly on the local `&mut [f32]` stripe buffer so every element
/// is bit-identical to [`linear_q8`] without touching any global team or TLS scratch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_q8_stripe_cancellable(
    x_q: &[i8],
    x_scales: &[f32],
    w_data: &[i8],
    w_scales: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    stripe_n: usize,
    k: usize,
    tier: Int8Tier,
    out: &mut [f32],
    should_abort: &dyn Fn() -> bool,
) -> bool {
    const CHUNK_COLS: usize = 16;
    assert_eq!(x_q.len(), m * k);
    assert_eq!(x_scales.len(), m);
    assert_eq!(w_data.len(), stripe_n * k);
    assert_eq!(w_scales.len(), stripe_n);
    assert_eq!(out.len(), m * stripe_n);
    if let Some(bias) = bias {
        assert_eq!(bias.len(), stripe_n);
    }
    let mut col_start = 0;
    while col_start < stripe_n {
        if should_abort() {
            return false;
        }
        let col_end = (col_start + CHUNK_COLS).min(stripe_n);
        // SAFETY: `out` is an exclusive `&mut [f32]` of length `m * stripe_n`, and
        // `col_start..col_end` lies within `0..stripe_n`.
        unsafe {
            linear_q8_columns(
                x_q,
                x_scales,
                w_data,
                w_scales,
                bias,
                m,
                stripe_n,
                k,
                tier,
                col_start..col_end,
                out.as_mut_ptr(),
            );
        }
        col_start = col_end;
    }
    !should_abort()
}

/// Computes a contiguous `[m, stripe_n]` W8A16 output stripe in bounded chunks, calling
/// `should_abort` before each chunk (and returning `false` immediately if aborted).
///
/// Shares [`dot_w8a16`] with [`linear_w8a16`] so every element is bit-identical.
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_w8a16_stripe_cancellable(
    x: &[f32],
    w_data: &[i8],
    w_scales: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    stripe_n: usize,
    k: usize,
    out: &mut [f32],
    should_abort: &dyn Fn() -> bool,
) -> bool {
    const CHUNK_COLS: usize = 16;
    assert_eq!(x.len(), m * k);
    assert_eq!(w_data.len(), stripe_n * k);
    assert_eq!(w_scales.len(), stripe_n);
    assert_eq!(out.len(), m * stripe_n);
    if let Some(bias) = bias {
        assert_eq!(bias.len(), stripe_n);
    }
    let mut col_start = 0;
    while col_start < stripe_n {
        if should_abort() {
            return false;
        }
        let col_end = (col_start + CHUNK_COLS).min(stripe_n);
        for col in col_start..col_end {
            let w_row = &w_data[col * k..(col + 1) * k];
            let w_scale = w_scales[col];
            let bias_term = bias.map(|b| b[col]);
            for row in 0..m {
                let x_row = &x[row * k..(row + 1) * k];
                let value = dot_w8a16(x_row, w_row) * w_scale;
                out[row * stripe_n + col] = bias_term.map_or(value, |b| value + b);
            }
        }
        col_start = col_end;
    }
    !should_abort()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random Q8 bytes (SplitMix64), full `[-127, 127]` range.
    fn pseudo_random_q8(len: usize, seed: u64) -> Vec<i8> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^= z >> 31;
                // Map to [-127, 127]; never -128, matching the converter contract.
                ((z % 255) as i32 - 127) as i8
            })
            .collect()
    }

    /// The model's real decode GEMV shapes: (n, k) per §7 of the plan.
    const MODEL_SHAPES: &[(usize, usize)] = &[
        (2048, 1024), // q_proj / per-depth heads
        (1024, 1024), // k_proj / v_proj
        (1024, 2048), // o_proj
        (3072, 1024), // gate/up_proj, primary head
        (1024, 3072), // down_proj (binding talker K)
    ];

    #[test]
    fn every_tier_is_exactly_equal_in_i32_at_every_model_shape() {
        for &(n, k) in MODEL_SHAPES {
            let a = pseudo_random_q8(k, 0x5eed_0001 ^ (n as u64) << 20 ^ k as u64);
            let w = pseudo_random_q8(n * k, 0x5eed_0002 ^ (n as u64) << 20 ^ k as u64);
            for row in [0, n / 2, n - 1] {
                let w_row = &w[row * k..(row + 1) * k];
                let reference = dot_i32(&a, w_row, Int8Tier::Scalar);
                for tier in Int8Tier::available() {
                    assert_eq!(
                        dot_i32(&a, w_row, tier),
                        reference,
                        "tier {} diverged at shape {n}x{k} row {row}",
                        tier.as_str()
                    );
                }
            }
        }
    }

    #[test]
    fn every_tier_survives_the_all_extreme_reduction_at_the_binding_census_k() {
        // 127 * 127 * 8192 = 132,120,576 — the S8S8 all-extreme envelope at the largest census K.
        for k in [2048_usize, 3072, 4608, 7168, 8192] {
            let a = vec![127_i8; k];
            let b = vec![127_i8; k];
            let negative = vec![-127_i8; k];
            let expected = 127_i64 * 127 * k as i64;
            for tier in Int8Tier::available() {
                assert_eq!(
                    i64::from(dot_i32(&a, &b, tier)),
                    expected,
                    "positive all-extreme diverged on {} at K={k}",
                    tier.as_str()
                );
                assert_eq!(
                    i64::from(dot_i32(&a, &negative, tier)),
                    -expected,
                    "negative all-extreme diverged on {} at K={k}",
                    tier.as_str()
                );
            }
        }
    }

    #[test]
    fn tail_lengths_that_defeat_block_boundaries_stay_exact() {
        // Exercise every SDOT path: <16 (pure tail), 16..64 (single-block loop), 64+tail.
        for len in [1_usize, 7, 15, 16, 17, 63, 64, 65, 100, 129] {
            let a = pseudo_random_q8(len, tail_seed(len));
            let b = pseudo_random_q8(len, tail_seed(len) ^ 1);
            let reference = dot_i32(&a, &b, Int8Tier::Scalar);
            for tier in Int8Tier::available() {
                assert_eq!(
                    dot_i32(&a, &b, tier),
                    reference,
                    "len={len} {}",
                    tier.as_str()
                );
            }
        }
    }

    #[test]
    fn every_tier_stays_exact_on_minus_128_bytes_the_canonical_recipe_never_emits() {
        // The tier law is "equal to Scalar on EVERY input", not just canonical ones: a corrupt
        // or foreign artifact can carry -128, and the x86 +128 fold must not mis-compute
        // (-128)·(-128) the way a sign-transfer form would.
        for len in [64_usize, 100, 1024, 3072] {
            let minus = vec![i8::MIN; len];
            let mixed: Vec<i8> = (0..len)
                .map(|i| {
                    if i % 3 == 0 {
                        i8::MIN
                    } else {
                        (127 - (i % 255) as i32) as i8
                    }
                })
                .collect();
            for (a, b) in [(&minus, &minus), (&minus, &mixed), (&mixed, &minus)] {
                let reference = dot_i32(a, b, Int8Tier::Scalar);
                for tier in Int8Tier::available() {
                    assert_eq!(
                        dot_i32(a, b, tier),
                        reference,
                        "len={len} {}",
                        tier.as_str()
                    );
                }
            }
        }
    }

    #[test]
    fn vnni_tiles_match_i64_for_every_tail_with_full_range_signed_bytes() {
        if x86_avx_vnni_available() {
            assert_eq!(batch_tile_rows(Int8Tier::X86AvxVnni), Some(2));
        }
        for tier in Int8Tier::available() {
            let Some(rows) = batch_tile_rows(tier) else {
                continue;
            };
            for k in 0..128 {
                let make_bytes = |n: usize, salt: usize| -> Vec<i8> {
                    (0..n)
                        .map(|i| match (i + salt) % 5 {
                            0 | 1 => i8::MIN,
                            2 => i8::MAX,
                            _ => i.wrapping_mul(59).wrapping_add(salt) as i8,
                        })
                        .collect()
                };
                let x = make_bytes(rows * k, 7);
                let w = make_bytes(4 * k, 17);
                let tile = dot_tile_i32(&x, &w, weight_sums4(&w, k), tier);
                for (r, dots) in tile.iter().take(rows).enumerate() {
                    for (c, &dot) in dots.iter().enumerate() {
                        let expected: i64 = x[r * k..(r + 1) * k]
                            .iter()
                            .zip(&w[c * k..(c + 1) * k])
                            .map(|(&a, &b)| i64::from(a) * i64::from(b))
                            .sum();
                        assert_eq!(i64::from(dot), expected, "{tier:?} k={k} r={r} c={c}");
                    }
                }
            }
        }
    }

    #[test]
    fn blocked_tiers_equal_the_scalar_linear_at_ragged_shapes() {
        // Four-column blocking leaves column remainders (n % 4) and, at odd k, intra-row tails
        // for every vector width; serial and team paths share this loop nest.
        for &(m, n, k) in &[
            (1_usize, 7_usize, 1024_usize),
            (3, 10, 100),
            (2, 4, 17),
            (16, 9, 3072),
            (1, 1, 63),
            // Batch tiles with row remainders (m % 4, m % 2) and k tails past the last vector.
            (7, 8, 200),
            (33, 7, 31),
            (34, 5, 33),
            (9, 12, 77),
            (290, 8, 1024),
        ] {
            let x_q = pseudo_random_q8(m * k, 0xb10c ^ k as u64);
            let x_scales: Vec<f32> = (0..m).map(|r| 0.01 + r as f32 * 0.003).collect();
            let weight = QuantizedMatrix {
                data: pseudo_random_q8(n * k, 0xb10d ^ n as u64),
                scales: (0..n).map(|c| 0.02 + c as f32 * 0.001).collect(),
                n,
                k,
            };
            let bias: Vec<f32> = (0..n).map(|c| c as f32 * 0.5 - 1.0).collect();
            let mut reference = vec![0.0_f32; m * n];
            crate::team::with_team_bypassed(|| {
                linear_q8(
                    &x_q,
                    &x_scales,
                    &weight,
                    Some(&bias),
                    m,
                    &mut reference,
                    Int8Tier::Scalar,
                );
            });
            for tier in Int8Tier::available() {
                let mut out = vec![0.0_f32; m * n];
                crate::team::with_team_bypassed(|| {
                    linear_q8(&x_q, &x_scales, &weight, Some(&bias), m, &mut out, tier);
                });
                for (index, (a, b)) in reference.iter().zip(&out).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{} m={m} n={n} k={k} element {index}",
                        tier.as_str()
                    );
                }
            }
        }
    }

    #[test]
    fn route_names_round_trip_for_every_executable_tier() {
        for tier in Int8Tier::available() {
            assert_eq!(Int8Tier::from_name(tier.as_str()), Some(tier));
        }
        assert_eq!(Int8Tier::from_name("not-a-tier"), None);
    }

    #[test]
    fn quantizer_matches_the_canonical_converter_semantics() {
        // Ties-to-even, clamp, zero-row scale, and the -128 exclusion. The cross-crate
        // byte-identity test against `ftts-artifacts` lives in `ftts-model-qwen`.
        let row = [
            -127.0_f32, -126.5, -125.5, -1.5, -0.5, 0.5, 1.5, 125.5, 126.5, 127.0,
        ];
        let mut q = [0_i8; 10];
        let scale = quantize_row_q8(&row, &mut q);
        assert_eq!(scale.to_bits(), 1.0_f32.to_bits());
        assert_eq!(q, [-127, -126, -126, -2, 0, 0, 2, 126, 126, 127]);

        let zeros = [0.0_f32; 4];
        let mut qz = [1_i8; 4];
        assert_eq!(
            quantize_row_q8(&zeros, &mut qz).to_bits(),
            1.0_f32.to_bits()
        );
        assert_eq!(qz, [0, 0, 0, 0]);

        let matrix = QuantizedMatrix::quantize(&[2.0, -1.0, 0.0, 3.0], 2, 2);
        assert_eq!(matrix.scales[0].to_bits(), (2.0_f32 / 127.0).to_bits());
        assert_eq!(matrix.scales[1].to_bits(), (3.0_f32 / 127.0).to_bits());
        assert!(matrix.data.iter().all(|&b| b != -128));
    }

    #[test]
    fn dynamic_w8a8_linear_tracks_the_f32_reference_within_quant_error() {
        // Not a parity claim — a sanity bound that the dequant plumbing is wired correctly.
        let (n, k) = (64_usize, 128_usize);
        let mut weight = vec![0.0_f32; n * k];
        let mut x = vec![0.0_f32; k];
        let mut state = 0x1234_5678_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            ((state >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        };
        for value in weight.iter_mut() {
            *value = next();
        }
        for value in x.iter_mut() {
            *value = next();
        }
        let quantized = QuantizedMatrix::quantize(&weight, n, k);
        let mut out_q8 = vec![0.0_f32; n];
        linear_q8_dynamic(&x, &quantized, None, 1, &mut out_q8, Int8Tier::Autovec);

        let mut out_f32 = vec![0.0_f32; n];
        crate::f32ref::linear(&x, &weight, None, 1, k, n, &mut out_f32);

        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let cosine = dot(&out_q8, &out_f32)
            / (dot(&out_q8, &out_q8).sqrt() * dot(&out_f32, &out_f32).sqrt());
        assert!(
            cosine > 0.999,
            "W8A8 dequant plumbing is broken: cosine {cosine}"
        );
    }

    #[test]
    fn tiers_produce_bit_identical_f32_output_not_merely_close() {
        let (n, k) = (256_usize, 1024_usize);
        let weight: Vec<f32> = pseudo_random_q8(n * k, 77)
            .iter()
            .map(|&b| f32::from(b) / 64.0)
            .collect();
        let x: Vec<f32> = pseudo_random_q8(k, 78)
            .iter()
            .map(|&b| f32::from(b) / 64.0)
            .collect();
        let quantized = QuantizedMatrix::quantize(&weight, n, k);
        let mut reference = vec![0.0_f32; n];
        linear_q8_dynamic(&x, &quantized, None, 1, &mut reference, Int8Tier::Scalar);
        for tier in Int8Tier::available() {
            let mut out = vec![0.0_f32; n];
            linear_q8_dynamic(&x, &quantized, None, 1, &mut out, tier);
            for (index, (a, b)) in reference.iter().zip(&out).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "tier {} f32 output differs at {index}",
                    tier.as_str()
                );
            }
        }
    }

    fn tail_seed(len: usize) -> u64 {
        0x7a11_0000 ^ len as u64
    }

    #[test]
    fn quant_scratch_left_oversized_by_a_big_call_never_bleeds_into_a_small_one() {
        // The dynamic entry reuses thread-local quant buffers that only grow. Run the largest
        // batched shape first so the scratch holds 16×3072 stale bytes, then the m=1 decode
        // shape, and demand bit-equality with the same computation through freshly allocated
        // buffers via `linear_q8` directly.
        let (big_m, big_k, big_n) = (16_usize, 3072_usize, 8_usize);
        let big_weight: Vec<f32> = pseudo_random_q8(big_n * big_k, 91)
            .iter()
            .map(|&b| f32::from(b) / 64.0)
            .collect();
        let big_x: Vec<f32> = pseudo_random_q8(big_m * big_k, 92)
            .iter()
            .map(|&b| f32::from(b) / 64.0)
            .collect();
        let big_quantized = QuantizedMatrix::quantize(&big_weight, big_n, big_k);
        let mut big_out = vec![0.0_f32; big_m * big_n];
        linear_q8_dynamic(
            &big_x,
            &big_quantized,
            None,
            big_m,
            &mut big_out,
            Int8Tier::Scalar,
        );

        let (m, k, n) = (1_usize, 1024_usize, 32_usize);
        let weight: Vec<f32> = pseudo_random_q8(n * k, 93)
            .iter()
            .map(|&b| f32::from(b) / 64.0)
            .collect();
        let x: Vec<f32> = pseudo_random_q8(m * k, 94)
            .iter()
            .map(|&b| f32::from(b) / 64.0)
            .collect();
        let quantized = QuantizedMatrix::quantize(&weight, n, k);
        let mut via_scratch = vec![0.0_f32; m * n];
        linear_q8_dynamic(&x, &quantized, None, m, &mut via_scratch, Int8Tier::Scalar);

        let mut fresh_q = vec![0_i8; m * k];
        let fresh_scale = quantize_row_q8(&x, &mut fresh_q);
        let mut via_fresh = vec![0.0_f32; m * n];
        linear_q8(
            &fresh_q,
            &[fresh_scale],
            &quantized,
            None,
            m,
            &mut via_fresh,
            Int8Tier::Scalar,
        );
        for (index, (a, b)) in via_scratch.iter().zip(&via_fresh).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "scratch-path output differs from fresh-buffer output at {index}"
            );
        }
    }
}

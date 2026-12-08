//! The Qwen3-TTS talker decoder layer: QK-Norm GQA attention + SwiGLU MLP, in safe f32.
//!
//! This is the first code in the project that computes the model rather than describing it. It is
//! deliberately the reference shape: one layer, f32, no packing, no threads. Correctness against
//! the CPU-fp32 oracle fixtures comes first and the fast tiers are judged against it (G1 > G2).
//!
//! Geometry, all from the pinned config rather than the plan text: 28 layers, hidden 1024,
//! intermediate 3072, 16 query heads and 8 KV heads of head_dim 128 — so attention is 2048 wide,
//! wider than the hidden state, and GQA repeats each KV head across two query heads.
//!
//! Two details that a port gets wrong silently, both settled by the OQ-3/OQ-4 addendum:
//!
//! * **QK-Norm is present.** An RMSNorm over `head_dim` only, applied AFTER the q/k projection and
//!   reshape and BEFORE rotary, eps 1e-6, weight-only. Omitting it still produces plausible audio.
//! * **Everything is bias-free** except `text_projection`. `attention_bias` is false in the config,
//!   so there are no QKV or O biases to load, and a port that allocates them will not notice.

use ftts_kernels::f32ref::{
    self, AttentionMask, F32LinearAccumulation, F32RmsNormArithmetic, F32SiluArithmetic,
    F32SoftmaxArithmetic,
};
use ftts_kernels::int8::{QuantLinearMode, QuantizedMatrix, quant_linear};

/// Talker geometry. Field values come from `talker_config` in the pinned `config.json`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TalkerConfig {
    /// Model width.
    pub hidden_size: usize,
    /// SwiGLU inner width.
    pub intermediate_size: usize,
    /// Query head count.
    pub num_attention_heads: usize,
    /// Key/value head count; GQA when smaller than the query head count.
    pub num_key_value_heads: usize,
    /// Per-head width.
    pub head_dim: usize,
    /// RMSNorm epsilon for the layer norms.
    pub rms_norm_eps: f32,
    /// RMSNorm epsilon for QK-Norm.
    pub qk_norm_eps: f32,
}

impl Default for TalkerConfig {
    fn default() -> Self {
        Self {
            hidden_size: 1024,
            intermediate_size: 3072,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            qk_norm_eps: 1e-6,
        }
    }
}

impl TalkerConfig {
    /// Total width of the query projection: `num_attention_heads * head_dim`.
    #[must_use]
    pub const fn query_width(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    /// Total width of each key/value projection.
    #[must_use]
    pub const fn kv_width(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    /// How many query heads share one KV head.
    #[must_use]
    pub const fn kv_group(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }
}

/// One layer's weights, borrowed. Every matrix is `[out, in]` as `nn.Linear` stores it.
#[derive(Clone, Copy, Debug)]
pub struct TalkerLayerWeights<'a> {
    /// Pre-attention RMSNorm weight, `[hidden]`.
    pub input_layernorm: &'a [f32],
    /// Query projection, `[query_width, hidden]`.
    pub q_proj: &'a [f32],
    /// Key projection, `[kv_width, hidden]`.
    pub k_proj: &'a [f32],
    /// Value projection, `[kv_width, hidden]`.
    pub v_proj: &'a [f32],
    /// QK-Norm weight for queries, `[head_dim]`.
    pub q_norm: &'a [f32],
    /// QK-Norm weight for keys, `[head_dim]`.
    pub k_norm: &'a [f32],
    /// Output projection, `[hidden, query_width]`.
    pub o_proj: &'a [f32],
    /// Post-attention RMSNorm weight, `[hidden]`.
    pub post_attention_layernorm: &'a [f32],
    /// SwiGLU gate projection, `[intermediate, hidden]`.
    pub gate_proj: &'a [f32],
    /// SwiGLU up projection, `[intermediate, hidden]`.
    pub up_proj: &'a [f32],
    /// SwiGLU down projection, `[hidden, intermediate]`.
    pub down_proj: &'a [f32],
}

/// Per-layer key/value cache, grown one decode step at a time.
///
/// Stored as `[position][kv_width]` so a decode step appends contiguously; this is the reference
/// layout, chosen for obviousness rather than for locality.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KvCache {
    keys: Vec<f32>,
    values: Vec<f32>,
    positions: usize,
}

impl KvCache {
    /// An empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of cached positions.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.positions
    }

    /// Whether nothing is cached yet.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.positions == 0
    }

    /// Drop every cached position, keeping the allocation.
    pub fn clear(&mut self) {
        self.keys.clear();
        self.values.clear();
        self.positions = 0;
    }

    fn append(&mut self, key: &[f32], value: &[f32]) {
        self.keys.extend_from_slice(key);
        self.values.extend_from_slice(value);
        self.positions += 1;
    }
}

/// Rotary tables for the positions being computed, already collapsed to one axis.
///
/// The oracle emits `position_embeddings` as `[3, batch, seq, head_dim]`; collapse the three axes
/// with [`f32ref::mrope_interleave`] before calling, or use [`collapse_mrope`].
#[derive(Clone, Copy, Debug)]
pub struct RotaryRows<'a> {
    /// `[seq, head_dim]`.
    pub cos: &'a [f32],
    /// `[seq, head_dim]`.
    pub sin: &'a [f32],
}

/// Collapse an oracle `[3, seq, head_dim]` rotary tensor into `[seq, head_dim]`.
///
/// The reference takes the first half of each axis, interleaves the three axes per
/// `rope_scaling.interleaved`, then concatenates the result with itself to refill `head_dim`.
///
/// # Panics
///
/// Panics if `axes` rows are not `seq * head_dim`, or `head_dim` is odd.
#[must_use]
pub fn collapse_mrope(
    axes: [&[f32]; 3],
    seq: usize,
    head_dim: usize,
    sections: [usize; 3],
) -> Vec<f32> {
    assert!(head_dim.is_multiple_of(2), "head_dim must be even");
    for axis in axes {
        assert_eq!(axis.len(), seq * head_dim, "axis must be [seq, head_dim]");
    }
    let half = head_dim / 2;
    let mut out = vec![0.0f32; seq * head_dim];
    let mut collapsed = vec![0.0f32; half];
    for position in 0..seq {
        let rows = [
            &axes[0][position * head_dim..position * head_dim + half],
            &axes[1][position * head_dim..position * head_dim + half],
            &axes[2][position * head_dim..position * head_dim + half],
        ];
        f32ref::mrope_interleave(rows, sections, &mut collapsed);
        let base = position * head_dim;
        out[base..base + half].copy_from_slice(&collapsed);
        out[base + half..base + head_dim].copy_from_slice(&collapsed);
    }
    out
}

/// Run one decoder layer over `seq` positions, appending to `cache`.
///
/// `hidden` is `[seq, hidden_size]` and is updated in place. `mask` is the additive attention mask
/// as the reference builds it, `[seq, cache_len + seq]` — already containing `-inf` where a query
/// may not attend, so causality and left-padding are expressed entirely by the caller.
///
/// # Panics
///
/// Panics if any slice length disagrees with `config` and `seq`.
pub fn forward_layer(
    config: &TalkerConfig,
    weights: &TalkerLayerWeights<'_>,
    rotary: RotaryRows<'_>,
    mask: &[f32],
    hidden: &mut [f32],
    seq: usize,
    cache: &mut KvCache,
) {
    forward_layer_with_linear_accumulation(
        config,
        weights,
        rotary,
        mask,
        hidden,
        seq,
        cache,
        F32LinearAccumulation::Scalar,
    );
}

/// Run one decoder layer with an explicitly selected f32 projection reduction order.
///
/// [`forward_layer`] is the normal scalar reference path. This entry point makes the reduction
/// order observable to the CPU-fp32 layer fixture without changing that path.
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_with_linear_accumulation(
    config: &TalkerConfig,
    weights: &TalkerLayerWeights<'_>,
    rotary: RotaryRows<'_>,
    mask: &[f32],
    hidden: &mut [f32],
    seq: usize,
    cache: &mut KvCache,
    accumulation: F32LinearAccumulation,
) {
    forward_layer_with_arithmetic(
        config,
        weights,
        rotary,
        mask,
        hidden,
        seq,
        cache,
        accumulation,
        F32RmsNormArithmetic::ScalarReciprocalSqrt,
        F32SiluArithmetic::Divide,
        F32SoftmaxArithmetic::ReciprocalMultiply,
        F32LinearAccumulation::Scalar,
    );
}

/// Run one decoder layer with explicitly selected f32 projection and RMSNorm arithmetic.
///
/// [`forward_layer`] is the normal scalar reference path. This entry point is used only to
/// identify a CPU-fp32 arithmetic-order mismatch at a fixture seam.
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_with_arithmetic(
    config: &TalkerConfig,
    weights: &TalkerLayerWeights<'_>,
    rotary: RotaryRows<'_>,
    mask: &[f32],
    hidden: &mut [f32],
    seq: usize,
    cache: &mut KvCache,
    accumulation: F32LinearAccumulation,
    rms_arithmetic: F32RmsNormArithmetic,
    silu_arithmetic: F32SiluArithmetic,
    softmax_arithmetic: F32SoftmaxArithmetic,
    attention_accumulation: F32LinearAccumulation,
) {
    forward_layer_masked_with_arithmetic(
        config,
        weights,
        rotary,
        AttentionMask::Dense(mask),
        hidden,
        seq,
        cache,
        accumulation,
        rms_arithmetic,
        silu_arithmetic,
        softmax_arithmetic,
        attention_accumulation,
    );
}

#[allow(clippy::too_many_arguments)]
fn forward_layer_masked_with_arithmetic(
    config: &TalkerConfig,
    weights: &TalkerLayerWeights<'_>,
    rotary: RotaryRows<'_>,
    mask: AttentionMask<'_>,
    hidden: &mut [f32],
    seq: usize,
    cache: &mut KvCache,
    accumulation: F32LinearAccumulation,
    rms_arithmetic: F32RmsNormArithmetic,
    silu_arithmetic: F32SiluArithmetic,
    softmax_arithmetic: F32SoftmaxArithmetic,
    attention_accumulation: F32LinearAccumulation,
) {
    let hidden_size = config.hidden_size;
    let head_dim = config.head_dim;
    let query_width = config.query_width();
    let kv_width = config.kv_width();
    assert_eq!(
        hidden.len(),
        seq * hidden_size,
        "hidden must be [seq, hidden]"
    );
    assert_eq!(
        rotary.cos.len(),
        seq * head_dim,
        "cos must be [seq, head_dim]"
    );
    assert_eq!(
        rotary.sin.len(),
        seq * head_dim,
        "sin must be [seq, head_dim]"
    );

    let past = cache.len();
    let total = past + seq;
    mask.validate(seq, total);

    // ── Attention block ────────────────────────────────────────────────────────────────────────
    let mut normed = vec![0.0f32; seq * hidden_size];
    f32ref::rms_norm_with_arithmetic(
        hidden,
        weights.input_layernorm,
        config.rms_norm_eps,
        seq,
        hidden_size,
        rms_arithmetic,
        &mut normed,
    );

    let mut queries = vec![0.0f32; seq * query_width];
    let mut keys = vec![0.0f32; seq * kv_width];
    let mut values = vec![0.0f32; seq * kv_width];
    f32ref::linear_with_accumulation(
        &normed,
        weights.q_proj,
        None,
        seq,
        hidden_size,
        query_width,
        accumulation,
        &mut queries,
    );
    f32ref::linear_with_accumulation(
        &normed,
        weights.k_proj,
        None,
        seq,
        hidden_size,
        kv_width,
        accumulation,
        &mut keys,
    );
    f32ref::linear_with_accumulation(
        &normed,
        weights.v_proj,
        None,
        seq,
        hidden_size,
        kv_width,
        accumulation,
        &mut values,
    );

    // QK-Norm over head_dim, then rotary — in that order. Values are neither normed nor rotated.
    let mut scratch = vec![0.0f32; head_dim];
    for position in 0..seq {
        let cos = &rotary.cos[position * head_dim..position * head_dim + head_dim];
        let sin = &rotary.sin[position * head_dim..position * head_dim + head_dim];
        for head in 0..config.num_attention_heads {
            let offset = position * query_width + head * head_dim;
            let row = &mut queries[offset..offset + head_dim];
            f32ref::rms_norm_with_arithmetic(
                row,
                weights.q_norm,
                config.qk_norm_eps,
                1,
                head_dim,
                rms_arithmetic,
                &mut scratch,
            );
            row.copy_from_slice(&scratch);
            f32ref::apply_rope_in_place(row, cos, sin);
        }
        for head in 0..config.num_key_value_heads {
            let offset = position * kv_width + head * head_dim;
            let row = &mut keys[offset..offset + head_dim];
            f32ref::rms_norm_with_arithmetic(
                row,
                weights.k_norm,
                config.qk_norm_eps,
                1,
                head_dim,
                rms_arithmetic,
                &mut scratch,
            );
            row.copy_from_slice(&scratch);
            f32ref::apply_rope_in_place(row, cos, sin);
        }
    }

    for position in 0..seq {
        cache.append(
            &keys[position * kv_width..position * kv_width + kv_width],
            &values[position * kv_width..position * kv_width + kv_width],
        );
    }

    let mut context = vec![0.0f32; seq * query_width];
    f32ref::gqa_attention_masked_with_arithmetic(
        &queries,
        &cache.keys,
        &cache.values,
        mask,
        seq,
        total,
        config.num_attention_heads,
        config.num_key_value_heads,
        head_dim,
        softmax_arithmetic,
        attention_accumulation,
        &mut context,
    );

    let mut attention = vec![0.0f32; seq * hidden_size];
    f32ref::linear_with_accumulation(
        &context,
        weights.o_proj,
        None,
        seq,
        query_width,
        hidden_size,
        accumulation,
        &mut attention,
    );
    for (state, delta) in hidden.iter_mut().zip(&attention) {
        *state += *delta;
    }

    // ── MLP block ──────────────────────────────────────────────────────────────────────────────
    f32ref::rms_norm_with_arithmetic(
        hidden,
        weights.post_attention_layernorm,
        config.rms_norm_eps,
        seq,
        hidden_size,
        rms_arithmetic,
        &mut normed,
    );

    let intermediate = config.intermediate_size;
    let mut gate = vec![0.0f32; seq * intermediate];
    let mut up = vec![0.0f32; seq * intermediate];
    f32ref::linear_with_accumulation(
        &normed,
        weights.gate_proj,
        None,
        seq,
        hidden_size,
        intermediate,
        accumulation,
        &mut gate,
    );
    f32ref::linear_with_accumulation(
        &normed,
        weights.up_proj,
        None,
        seq,
        hidden_size,
        intermediate,
        accumulation,
        &mut up,
    );
    f32ref::silu_mul_in_place_with_arithmetic(&mut gate, &up, silu_arithmetic);

    let mut down = vec![0.0f32; seq * hidden_size];
    f32ref::linear_with_accumulation(
        &gate,
        weights.down_proj,
        None,
        seq,
        intermediate,
        hidden_size,
        accumulation,
        &mut down,
    );
    for (state, delta) in hidden.iter_mut().zip(&down) {
        *state += *delta;
    }
}

/// Number of identical decoder layers in the pinned 0.6B Base talker.
pub const TALKER_LAYER_COUNT: usize = 28;

/// Primary-code vocabulary width. The residual-code heads are 2,048 wide; this one is not.
pub const PRIMARY_CODE_VOCAB_SIZE: usize = 3_072;

/// Number of acoustic-code embeddings summed into every next-frame talker input.
pub const CODE_GROUP_COUNT: usize = 16;

/// All weights required after input embeddings have been assembled.
///
/// The safe f32 reference deliberately borrows every slice: checkpoint hydration owns the BF16
/// bytes and widens only the tiles an operation consumes. Holding 28 borrowed layer records here
/// avoids an accidental model-wide f32 expansion while still making the full graph executable.
#[derive(Clone, Debug)]
pub struct TalkerWeights<'a> {
    /// The 28 decoder layers in checkpoint order.
    pub layers: Vec<TalkerLayerWeights<'a>>,
    /// Final RMSNorm weight, `[hidden]`.
    pub final_norm: &'a [f32],
    /// Primary-code head, `[3072, hidden]`, bias-free.
    pub codec_head: &'a [f32],
}

/// The 28 independent growing KV caches for a single talker sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct TalkerKvCache {
    layers: Vec<KvCache>,
}

impl TalkerKvCache {
    /// Creates one empty cache for every talker layer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            layers: vec![KvCache::new(); TALKER_LAYER_COUNT],
        }
    }

    /// Clears all layers while retaining their allocations for the next utterance.
    pub fn clear(&mut self) {
        for cache in &mut self.layers {
            cache.clear();
        }
    }

    /// The cached sequence length, after checking that every layer agrees.
    ///
    /// A disagreement is a caller bug: cache state cannot be repaired by dropping a layer's
    /// history without silently changing the autoregressive model.
    #[must_use]
    pub fn len(&self) -> usize {
        let Some((first, rest)) = self.layers.split_first() else {
            return 0;
        };
        assert!(
            rest.iter().all(|cache| cache.len() == first.len()),
            "talker KV layers disagree on their cached sequence length"
        );
        first.len()
    }

    /// Whether no layer contains an autoregressive prefix.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for TalkerKvCache {
    fn default() -> Self {
        Self::new()
    }
}

/// The final RMS-norm and codec head, full-sequence or last-row-only by logits shape.
///
/// A `[seq, 3072]` logits buffer requests the teacher-forced behavior: every position is
/// normalized in place and projected — the conformance ladder's full-head contract. A `[3072]`
/// buffer requests only the newest position: prefill's caller consumes exactly the last row of
/// `hidden` and `logits`, so normalizing and projecting the other `seq - 1` rows is pure waste
/// (the head is `[3072, 1024]` per row — the classic last-row-only lm_head lever). The consumed
/// row's bytes are identical in both shapes; earlier `hidden` rows simply stay pre-norm in the
/// last-row-only form, and nothing reads them.
fn talker_norm_and_head(
    config: &TalkerConfig,
    weights: &TalkerWeights<'_>,
    hidden: &mut [f32],
    seq: usize,
    logits: &mut [f32],
    normalized: &mut Vec<f32>,
) {
    let hidden_size = config.hidden_size;
    let (hidden, rows) = if logits.len() == PRIMARY_CODE_VOCAB_SIZE {
        (&mut hidden[(seq - 1) * hidden_size..], 1)
    } else {
        (hidden, seq)
    };
    normalized.resize(hidden.len(), 0.0);
    f32ref::rms_norm(
        hidden,
        weights.final_norm,
        config.rms_norm_eps,
        rows,
        hidden_size,
        normalized,
    );
    hidden.copy_from_slice(normalized);
    f32ref::linear(
        hidden,
        weights.codec_head,
        None,
        rows,
        hidden_size,
        PRIMARY_CODE_VOCAB_SIZE,
        logits,
    );
}

/// Runs the complete 28-layer talker and its final primary-code head.
///
/// `hidden` is the already assembled `[seq, 1024]` input. `mask` is the additive causal and
/// left-padding mask for this call, with shape `[seq, cache_len + seq]`. The `logits` shape
/// selects the head form (see [`talker_norm_and_head`]): `[seq, 3072]` normalizes every hidden
/// position in place and projects them all — the teacher-forced contract; `[3072]` normalizes
/// and projects only the newest position (earlier `hidden` rows stay pre-norm), which is what
/// prefill consumes.
///
/// This is intentionally the f32 correctness baseline. It has no quantization, packing, or
/// scheduler assumptions, so a future kernel route can be compared against this complete graph.
#[allow(clippy::too_many_arguments)]
pub fn forward_talker(
    config: &TalkerConfig,
    weights: &TalkerWeights<'_>,
    rotary: RotaryRows<'_>,
    mask: &[f32],
    hidden: &mut [f32],
    seq: usize,
    cache: &mut TalkerKvCache,
    logits: &mut [f32],
) {
    forward_talker_masked(
        config,
        weights,
        rotary,
        AttentionMask::Dense(mask),
        hidden,
        seq,
        cache,
        logits,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_talker_masked(
    config: &TalkerConfig,
    weights: &TalkerWeights<'_>,
    rotary: RotaryRows<'_>,
    mask: AttentionMask<'_>,
    hidden: &mut [f32],
    seq: usize,
    cache: &mut TalkerKvCache,
    logits: &mut [f32],
) {
    forward_talker_masked_with_checkpoint(
        config,
        weights,
        rotary,
        mask,
        hidden,
        seq,
        cache,
        Some(logits),
        &|| Ok::<(), std::convert::Infallible>(()),
    )
    .unwrap_or_else(|never| match never {})
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_talker_masked_with_checkpoint<E>(
    config: &TalkerConfig,
    weights: &TalkerWeights<'_>,
    rotary: RotaryRows<'_>,
    mask: AttentionMask<'_>,
    hidden: &mut [f32],
    seq: usize,
    cache: &mut TalkerKvCache,
    logits: Option<&mut [f32]>,
    checkpoint: &dyn Fn() -> Result<(), E>,
) -> Result<(), E> {
    checkpoint()?;
    assert_eq!(
        weights.layers.len(),
        TALKER_LAYER_COUNT,
        "the Base talker has exactly 28 layers"
    );
    assert_eq!(
        cache.layers.len(),
        TALKER_LAYER_COUNT,
        "the cache must contain one entry per talker layer"
    );
    assert_eq!(hidden.len(), seq * config.hidden_size, "hidden shape");
    assert_eq!(
        weights.final_norm.len(),
        config.hidden_size,
        "final norm shape"
    );
    assert_eq!(
        weights.codec_head.len(),
        PRIMARY_CODE_VOCAB_SIZE * config.hidden_size,
        "codec head shape"
    );
    assert!(
        logits
            .as_ref()
            .is_none_or(|out| out.len() == seq * PRIMARY_CODE_VOCAB_SIZE
                || out.len() == PRIMARY_CODE_VOCAB_SIZE),
        "logits are [seq, 3072] for the teacher-forced full head or [3072] for last-row-only"
    );

    for (layer, layer_cache) in weights.layers.iter().zip(&mut cache.layers) {
        checkpoint()?;
        forward_layer_masked_with_arithmetic(
            config,
            layer,
            rotary,
            mask,
            hidden,
            seq,
            layer_cache,
            F32LinearAccumulation::Scalar,
            F32RmsNormArithmetic::ScalarReciprocalSqrt,
            F32SiluArithmetic::Divide,
            F32SoftmaxArithmetic::ReciprocalMultiply,
            F32LinearAccumulation::Scalar,
        );
    }

    checkpoint()?;
    if let Some(logits) = logits {
        talker_norm_and_head(config, weights, hidden, seq, logits, &mut Vec::new());
    }
    checkpoint()
}

/// One talker layer's seven projection matrices, quantized W8 per-output-channel symmetric.
///
/// This is the Phase-2 staged lever 2a (`FTTS_INT8=1`): only the GEMMs quantize. Norm weights,
/// QK-Norm, rotary, attention arithmetic, residual adds, the final norm, and the primary head
/// all stay f32, per the fixed doctrine recipe. Built once at generator construction from the
/// same borrowed f32 tensors the reference path reads; the f32 path itself is untouched.
#[derive(Clone, Debug)]
pub struct TalkerLayerQuant {
    /// Fused Q‖K‖V projection, `[query_width + 2 * kv_width, hidden]` — one kernel dispatch
    /// instead of three; each output row keeps its own per-channel scale, so the fusion is
    /// byte-identical to the split form.
    pub qkv: QuantizedMatrix,
    /// Output projection, `[hidden, query_width]`.
    pub o_proj: QuantizedMatrix,
    /// Fused SwiGLU gate‖up projection, `[2 * intermediate, hidden]`.
    pub gate_up: QuantizedMatrix,
    /// SwiGLU down projection, `[hidden, intermediate]`.
    pub down_proj: QuantizedMatrix,
}

/// Layer activations only. Independent KV history stays with the stream and model
/// weights stay shared. A generator keeps a single-row workspace across frames and
/// uses a separate, temporary workspace for the much larger prompt blocks.
#[derive(Debug, Default)]
pub(crate) struct TalkerQ8Scratch {
    normed: Vec<f32>,
    qkv: Vec<f32>,
    queries: Vec<f32>,
    head_norm: Vec<f32>,
    context: Vec<f32>,
    projected: Vec<f32>,
    gate_up: Vec<f32>,
}

impl TalkerQ8Scratch {
    fn resize(&mut self, config: &TalkerConfig, seq: usize) {
        let query_width = config.query_width();
        self.normed.resize(seq * config.hidden_size, 0.0);
        self.qkv
            .resize(seq * (query_width + 2 * config.kv_width()), 0.0);
        if seq > 1 {
            self.queries.resize(seq * query_width, 0.0);
        }
        self.head_norm.resize(config.head_dim, 0.0);
        self.context.resize(seq * query_width, 0.0);
        self.projected.resize(seq * config.hidden_size, 0.0);
        self.gate_up.resize(seq * 2 * config.intermediate_size, 0.0);
    }
}

impl TalkerLayerQuant {
    /// Quantizes one layer's projections with the canonical symmetric Q8 recipe.
    #[must_use]
    pub fn quantize(config: &TalkerConfig, weights: &TalkerLayerWeights<'_>) -> Self {
        let hidden = config.hidden_size;
        let query_width = config.query_width();
        let kv_width = config.kv_width();
        let intermediate = config.intermediate_size;
        let q = QuantizedMatrix::quantize(weights.q_proj, query_width, hidden);
        let k = QuantizedMatrix::quantize(weights.k_proj, kv_width, hidden);
        let v = QuantizedMatrix::quantize(weights.v_proj, kv_width, hidden);
        let gate = QuantizedMatrix::quantize(weights.gate_proj, intermediate, hidden);
        let up = QuantizedMatrix::quantize(weights.up_proj, intermediate, hidden);
        Self {
            qkv: QuantizedMatrix::concat_rows(&[&q, &k, &v]),
            o_proj: QuantizedMatrix::quantize(weights.o_proj, hidden, query_width),
            gate_up: QuantizedMatrix::concat_rows(&[&gate, &up]),
            down_proj: QuantizedMatrix::quantize(weights.down_proj, hidden, intermediate),
        }
    }
}

/// [`forward_layer`] with the seven projections running W8A8 int8 and everything else f32.
///
/// The reference f32 path is structurally unchanged when this function is not called; the
/// kill-switch branch lives at the `forward_talker_q8` call site, not inside the layer.
///
/// # Panics
///
/// Panics on any shape mismatch, exactly as [`forward_layer`] does.
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_q8(
    layer: usize,
    config: &TalkerConfig,
    weights: &TalkerLayerWeights<'_>,
    quant: &TalkerLayerQuant,
    rotary: RotaryRows<'_>,
    mask: &[f32],
    hidden: &mut [f32],
    seq: usize,
    cache: &mut KvCache,
    mode: QuantLinearMode,
) {
    let mut scratch = TalkerQ8Scratch::default();
    scratch.resize(config, seq);
    forward_layer_q8_masked(
        layer,
        config,
        weights,
        quant,
        rotary,
        AttentionMask::Dense(mask),
        hidden,
        seq,
        cache,
        mode,
        &mut scratch,
    );
}

#[allow(clippy::too_many_arguments)]
fn forward_layer_q8_masked(
    layer: usize,
    config: &TalkerConfig,
    weights: &TalkerLayerWeights<'_>,
    quant: &TalkerLayerQuant,
    rotary: RotaryRows<'_>,
    mask: AttentionMask<'_>,
    hidden: &mut [f32],
    seq: usize,
    cache: &mut KvCache,
    mode: QuantLinearMode,
    scratch: &mut TalkerQ8Scratch,
) {
    // DISC-006 stage taps (frankentts-p16p): one FNV hash per operator boundary, emitted once
    // at layer end so a native/wasm diff names the first divergent (layer, stage) pair
    // directly. Captures are pure math and only run when taps are enabled.
    let tap = crate::taps::taps_active();
    let mut t = [0u64; 8];
    let hidden_size = config.hidden_size;
    let head_dim = config.head_dim;
    let query_width = config.query_width();
    let kv_width = config.kv_width();
    assert_eq!(
        hidden.len(),
        seq * hidden_size,
        "hidden must be [seq, hidden]"
    );
    assert_eq!(
        rotary.cos.len(),
        seq * head_dim,
        "cos must be [seq, head_dim]"
    );
    assert_eq!(
        rotary.sin.len(),
        seq * head_dim,
        "sin must be [seq, head_dim]"
    );
    let past = cache.len();
    let total = past + seq;
    mask.validate(seq, total);

    // ── Attention block ─────────────────────────────────────────────────────────────────────
    f32ref::rms_norm(
        hidden,
        weights.input_layernorm,
        config.rms_norm_eps,
        seq,
        hidden_size,
        &mut scratch.normed,
    );
    if tap {
        t[0] = crate::taps::tap_hash_f32(&scratch.normed);
    }
    // Row r of the fused projection holds [queries | keys | values] contiguously.
    let fused_width = query_width + 2 * kv_width;
    quant_linear(
        mode,
        &scratch.normed,
        &quant.qkv,
        None,
        seq,
        &mut scratch.qkv,
    );
    if tap {
        t[1] = crate::taps::tap_hash_f32(&scratch.qkv);
    }
    // QK-Norm and rotate directly in the fused projection. Append each K/V row
    // immediately; only a multi-position attention call needs to gather its Q rows.
    for (position, fused) in scratch.qkv.chunks_exact_mut(fused_width).enumerate() {
        let (query, kv) = fused.split_at_mut(query_width);
        let (key, value) = kv.split_at_mut(kv_width);
        let cos = &rotary.cos[position * head_dim..position * head_dim + head_dim];
        let sin = &rotary.sin[position * head_dim..position * head_dim + head_dim];
        for row in query.chunks_exact_mut(head_dim) {
            f32ref::rms_norm(
                row,
                weights.q_norm,
                config.qk_norm_eps,
                1,
                head_dim,
                &mut scratch.head_norm,
            );
            row.copy_from_slice(&scratch.head_norm);
            f32ref::apply_rope_in_place(row, cos, sin);
        }
        for row in key.chunks_exact_mut(head_dim) {
            f32ref::rms_norm(
                row,
                weights.k_norm,
                config.qk_norm_eps,
                1,
                head_dim,
                &mut scratch.head_norm,
            );
            row.copy_from_slice(&scratch.head_norm);
            f32ref::apply_rope_in_place(row, cos, sin);
        }
        cache.append(key, value);
        if seq > 1 {
            scratch.queries[position * query_width..(position + 1) * query_width]
                .copy_from_slice(query);
        }
    }

    let queries = if seq == 1 {
        &scratch.qkv[..query_width]
    } else {
        &scratch.queries[..seq * query_width]
    };
    if tap {
        t[2] = crate::taps::tap_hash_f32(queries);
        t[3] = crate::taps::tap_hash_f32(&cache.keys[past * kv_width..]);
    }

    f32ref::gqa_attention_masked(
        queries,
        &cache.keys,
        &cache.values,
        mask,
        seq,
        total,
        config.num_attention_heads,
        config.num_key_value_heads,
        head_dim,
        &mut scratch.context,
    );
    if tap {
        t[4] = crate::taps::tap_hash_f32(&scratch.context);
    }

    quant_linear(
        mode,
        &scratch.context,
        &quant.o_proj,
        None,
        seq,
        &mut scratch.projected,
    );
    for (state, delta) in hidden.iter_mut().zip(&scratch.projected) {
        *state += *delta;
    }
    if tap {
        t[5] = crate::taps::tap_hash_f32(hidden);
    }
    // ── MLP block ───────────────────────────────────────────────────────────────────────────
    f32ref::rms_norm(
        hidden,
        weights.post_attention_layernorm,
        config.rms_norm_eps,
        seq,
        hidden_size,
        &mut scratch.normed,
    );
    if tap {
        t[6] = crate::taps::tap_hash_f32(&scratch.normed);
    }

    let intermediate = config.intermediate_size;
    quant_linear(
        mode,
        &scratch.normed,
        &quant.gate_up,
        None,
        seq,
        &mut scratch.gate_up,
    );
    if tap {
        t[7] = crate::taps::tap_hash_f32(&scratch.gate_up);
    }
    let arithmetic = if f32ref::canonical_norm_requested() {
        F32SiluArithmetic::Canonical
    } else {
        F32SiluArithmetic::Divide
    };
    for fused in scratch.gate_up.chunks_exact_mut(2 * intermediate) {
        let (gate, up) = fused.split_at_mut(intermediate);
        f32ref::silu_mul_in_place_with_arithmetic(gate, up, arithmetic);
    }
    // Compact left to right: each destination ends before the next unread row.
    // For single-position decode the live gate is already contiguous.
    for row in 1..seq {
        let src = row * 2 * intermediate;
        scratch
            .gate_up
            .copy_within(src..src + intermediate, row * intermediate);
    }
    let gate = &scratch.gate_up[..seq * intermediate];
    quant_linear(
        mode,
        gate,
        &quant.down_proj,
        None,
        seq,
        &mut scratch.projected,
    );
    for (state, delta) in hidden.iter_mut().zip(&scratch.projected) {
        *state += *delta;
    }
    if tap {
        crate::taps::tap_emit(&format!(
            "ftts-tapL l={layer} a={:016x} b={:016x} q={:016x} k={:016x} d={:016x} \
             e={:016x} f={:016x} g={:016x} h={:016x}",
            t[0],
            t[1],
            t[2],
            t[3],
            t[4],
            t[5],
            t[6],
            t[7],
            crate::taps::tap_hash_f32(hidden),
        ));
    }
}

/// [`forward_talker`] with every layer's projections running W8A8 int8.
///
/// The final norm and the primary-code head stay f32: sampling-logit boundaries are in the
/// protected high-precision set. Callers arm this path explicitly (the `FTTS_INT8=1`
/// kill-switch in `QwenGenerator`); the f32 route remains the default and is untouched.
///
/// # Panics
///
/// Panics on any geometry mismatch, exactly as [`forward_talker`] does.
#[allow(clippy::too_many_arguments)]
pub fn forward_talker_q8(
    config: &TalkerConfig,
    weights: &TalkerWeights<'_>,
    quant: &[TalkerLayerQuant],
    rotary: RotaryRows<'_>,
    mask: &[f32],
    hidden: &mut [f32],
    seq: usize,
    cache: &mut TalkerKvCache,
    logits: &mut [f32],
    mode: QuantLinearMode,
) {
    forward_talker_q8_masked(
        config,
        weights,
        quant,
        rotary,
        AttentionMask::Dense(mask),
        hidden,
        seq,
        cache,
        logits,
        mode,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_talker_q8_masked(
    config: &TalkerConfig,
    weights: &TalkerWeights<'_>,
    quant: &[TalkerLayerQuant],
    rotary: RotaryRows<'_>,
    mask: AttentionMask<'_>,
    hidden: &mut [f32],
    seq: usize,
    cache: &mut TalkerKvCache,
    logits: &mut [f32],
    mode: QuantLinearMode,
) {
    forward_talker_q8_masked_with_checkpoint(
        config,
        weights,
        quant,
        rotary,
        mask,
        hidden,
        seq,
        cache,
        Some(logits),
        mode,
        &mut TalkerQ8Scratch::default(),
        &|| Ok::<(), std::convert::Infallible>(()),
    )
    .unwrap_or_else(|never| match never {})
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_talker_q8_masked_with_checkpoint<E>(
    config: &TalkerConfig,
    weights: &TalkerWeights<'_>,
    quant: &[TalkerLayerQuant],
    rotary: RotaryRows<'_>,
    mask: AttentionMask<'_>,
    hidden: &mut [f32],
    seq: usize,
    cache: &mut TalkerKvCache,
    logits: Option<&mut [f32]>,
    mode: QuantLinearMode,
    scratch: &mut TalkerQ8Scratch,
    checkpoint: &dyn Fn() -> Result<(), E>,
) -> Result<(), E> {
    checkpoint()?;
    assert_eq!(
        weights.layers.len(),
        TALKER_LAYER_COUNT,
        "the Base talker has exactly 28 layers"
    );
    assert_eq!(
        quant.len(),
        TALKER_LAYER_COUNT,
        "the quantized route needs all 28 layers quantized"
    );
    assert_eq!(
        cache.layers.len(),
        TALKER_LAYER_COUNT,
        "the cache must contain one entry per talker layer"
    );
    assert_eq!(hidden.len(), seq * config.hidden_size, "hidden shape");
    assert_eq!(
        weights.final_norm.len(),
        config.hidden_size,
        "final norm shape"
    );
    assert_eq!(
        weights.codec_head.len(),
        PRIMARY_CODE_VOCAB_SIZE * config.hidden_size,
        "codec head shape"
    );
    assert!(
        logits
            .as_ref()
            .is_none_or(|out| out.len() == seq * PRIMARY_CODE_VOCAB_SIZE
                || out.len() == PRIMARY_CODE_VOCAB_SIZE),
        "logits are [seq, 3072] for the teacher-forced full head or [3072] for last-row-only",
    );
    scratch.resize(config, seq);
    for (index, ((layer, layer_quant), layer_cache)) in weights
        .layers
        .iter()
        .zip(quant)
        .zip(&mut cache.layers)
        .enumerate()
    {
        checkpoint()?;
        forward_layer_q8_masked(
            index,
            config,
            layer,
            layer_quant,
            rotary,
            mask,
            hidden,
            seq,
            layer_cache,
            mode,
            scratch,
        );
    }

    checkpoint()?;
    if let Some(logits) = logits {
        talker_norm_and_head(config, weights, hidden, seq, logits, &mut scratch.normed);
    }
    checkpoint()
}

/// One independent decode position for the shared Q8 talker execution.
///
/// Each row owns its hidden/logit destinations and its complete per-stream KV history.
/// Rotary rows contain exactly one position; their positions need not agree across streams.
#[derive(Debug)]
pub struct TalkerBatchRow<'a> {
    /// Cosine and sine rows for this stream's new position.
    pub rotary: RotaryRows<'a>,
    /// Input hidden row, replaced by the final-normalized output.
    pub hidden: &'a mut [f32],
    /// This stream's 28 independent layer caches.
    pub cache: &'a mut TalkerKvCache,
    /// Destination for this stream's primary-code logits.
    pub logits: &'a mut [f32],
}

/// Reusable projection buffers for independent single-position talker rows.
///
/// Scratch grows with the cohort width, not with padded copies of its ragged KV histories.
/// Attention visits each stream's existing cache directly and reuses one dense mask buffer.
#[derive(Debug, Default)]
pub struct TalkerBatchScratch {
    hidden: Vec<f32>,
    normed: Vec<f32>,
    qkv: Vec<f32>,
    query: Vec<f32>,
    key: Vec<f32>,
    head_norm: Vec<f32>,
    context: Vec<f32>,
    projected: Vec<f32>,
    gate_up: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    mask: Vec<f32>,
}

impl TalkerBatchScratch {
    fn resize_rows(&mut self, config: &TalkerConfig, count: usize) {
        let hidden = config.hidden_size;
        let query = config.query_width();
        let kv = config.kv_width();
        let intermediate = config.intermediate_size;
        self.hidden.resize(count * hidden, 0.0);
        self.normed.resize(count * hidden, 0.0);
        self.qkv.resize(count * (query + 2 * kv), 0.0);
        self.query.resize(query, 0.0);
        self.key.resize(kv, 0.0);
        self.head_norm.resize(config.head_dim, 0.0);
        self.context.resize(count * query, 0.0);
        self.projected.resize(count * hidden, 0.0);
        self.gate_up.resize(count * 2 * intermediate, 0.0);
        self.gate.resize(count * intermediate, 0.0);
        self.up.resize(count * intermediate, 0.0);
    }

    fn step_layer(
        &mut self,
        layer_index: usize,
        config: &TalkerConfig,
        weights: &TalkerLayerWeights<'_>,
        quant: &TalkerLayerQuant,
        rows: &mut [TalkerBatchRow<'_>],
        mode: QuantLinearMode,
    ) {
        let count = rows.len();
        let hidden_size = config.hidden_size;
        let head_dim = config.head_dim;
        let query_width = config.query_width();
        let kv_width = config.kv_width();
        let fused_width = query_width + 2 * kv_width;
        let intermediate = config.intermediate_size;

        // Keep each row's norm call identical to singleton decode; only the weight-bearing
        // projections combine requests. In particular, no reduction crosses a row boundary.
        for (hidden, normed) in self
            .hidden
            .chunks_exact(hidden_size)
            .zip(self.normed.chunks_exact_mut(hidden_size))
        {
            f32ref::rms_norm(
                hidden,
                weights.input_layernorm,
                config.rms_norm_eps,
                1,
                hidden_size,
                normed,
            );
        }
        quant_linear(mode, &self.normed, &quant.qkv, None, count, &mut self.qkv);

        for (index, row) in rows.iter_mut().enumerate() {
            let fused = &self.qkv[index * fused_width..(index + 1) * fused_width];
            self.query.copy_from_slice(&fused[..query_width]);
            self.key
                .copy_from_slice(&fused[query_width..query_width + kv_width]);
            for query in self.query.chunks_exact_mut(head_dim) {
                f32ref::rms_norm(
                    query,
                    weights.q_norm,
                    config.qk_norm_eps,
                    1,
                    head_dim,
                    &mut self.head_norm,
                );
                query.copy_from_slice(&self.head_norm);
                f32ref::apply_rope_in_place(query, row.rotary.cos, row.rotary.sin);
            }
            for key in self.key.chunks_exact_mut(head_dim) {
                f32ref::rms_norm(
                    key,
                    weights.k_norm,
                    config.qk_norm_eps,
                    1,
                    head_dim,
                    &mut self.head_norm,
                );
                key.copy_from_slice(&self.head_norm);
                f32ref::apply_rope_in_place(key, row.rotary.cos, row.rotary.sin);
            }

            // The shared projection row is NOT a time position in another stream's cache.
            // Append and attend only within this row's own layer and actual history length.
            let cache = &mut row.cache.layers[layer_index];
            cache.append(&self.key, &fused[query_width + kv_width..]);
            self.mask.resize(cache.len(), 0.0);
            f32ref::gqa_attention_masked(
                &self.query,
                &cache.keys,
                &cache.values,
                AttentionMask::Dense(&self.mask),
                1,
                cache.len(),
                config.num_attention_heads,
                config.num_key_value_heads,
                head_dim,
                &mut self.context[index * query_width..(index + 1) * query_width],
            );
        }

        quant_linear(
            mode,
            &self.context,
            &quant.o_proj,
            None,
            count,
            &mut self.projected,
        );
        for (hidden, delta) in self.hidden.iter_mut().zip(&self.projected) {
            *hidden += *delta;
        }
        for (hidden, normed) in self
            .hidden
            .chunks_exact(hidden_size)
            .zip(self.normed.chunks_exact_mut(hidden_size))
        {
            f32ref::rms_norm(
                hidden,
                weights.post_attention_layernorm,
                config.rms_norm_eps,
                1,
                hidden_size,
                normed,
            );
        }
        quant_linear(
            mode,
            &self.normed,
            &quant.gate_up,
            None,
            count,
            &mut self.gate_up,
        );
        let silu_arithmetic = if f32ref::canonical_norm_requested() {
            F32SiluArithmetic::Canonical
        } else {
            F32SiluArithmetic::Divide
        };
        for ((fused, gate), up) in self
            .gate_up
            .chunks_exact(2 * intermediate)
            .zip(self.gate.chunks_exact_mut(intermediate))
            .zip(self.up.chunks_exact_mut(intermediate))
        {
            gate.copy_from_slice(&fused[..intermediate]);
            up.copy_from_slice(&fused[intermediate..]);
            f32ref::silu_mul_in_place_with_arithmetic(gate, up, silu_arithmetic);
        }
        quant_linear(
            mode,
            &self.gate,
            &quant.down_proj,
            None,
            count,
            &mut self.projected,
        );
        for (hidden, delta) in self.hidden.iter_mut().zip(&self.projected) {
            *hidden += *delta;
        }
    }
}

/// Advances one decode position for each independent stream using shared Q8 projections.
///
/// Every layer dispatches QKV, output, gate/up, and down once over the whole cohort. Norms,
/// rotary, attention and KV updates retain the singleton row arithmetic and each stream's
/// own history. Final normalization and primary-code scoring also keep their singleton path.
/// This is cross-stream decode, not a multi-position prefill: all existing keys in each
/// stream's cache are visible, exactly as in the generator's normal next-frame step.
///
/// Empty cohorts are a no-op. The caller supplies rows from one compatible model/route and
/// retains its ordinary per-stream sampling and cancellation ownership.
///
/// # Panics
///
/// Panics on inconsistent model, row, rotary, output, or cache geometry.
pub fn forward_talker_batch_q8(
    config: &TalkerConfig,
    weights: &TalkerWeights<'_>,
    quant: &[TalkerLayerQuant],
    rows: &mut [TalkerBatchRow<'_>],
    mode: QuantLinearMode,
    scratch: &mut TalkerBatchScratch,
) {
    forward_talker_batch_q8_with_checkpoints(config, weights, quant, rows, mode, scratch, |_| {
        Ok::<(), std::convert::Infallible>(())
    });
}

/// Shared talker decode with independent checkpoints between layers and around
/// final norm/heads. Interrupted rows leave the next shared projection and
/// discard their partial KV. Outcomes keep the original row order.
pub fn forward_talker_batch_q8_with_checkpoints<E>(
    config: &TalkerConfig,
    weights: &TalkerWeights<'_>,
    quant: &[TalkerLayerQuant],
    rows: &mut [TalkerBatchRow<'_>],
    mode: QuantLinearMode,
    scratch: &mut TalkerBatchScratch,
    mut checkpoint: impl FnMut(usize) -> Result<(), E>,
) -> Vec<Result<(), E>> {
    if rows.is_empty() {
        return Vec::new();
    }
    let hidden_size = config.hidden_size;
    let head_dim = config.head_dim;
    let query_width = config.query_width();
    let kv_width = config.kv_width();
    let intermediate = config.intermediate_size;
    assert!(hidden_size > 0 && head_dim > 0 && intermediate > 0);
    assert_eq!(
        weights.layers.len(),
        TALKER_LAYER_COUNT,
        "talker layer count"
    );
    assert_eq!(
        quant.len(),
        TALKER_LAYER_COUNT,
        "quantized talker layer count"
    );
    assert_eq!(weights.final_norm.len(), hidden_size, "final norm shape");
    assert_eq!(
        weights.codec_head.len(),
        PRIMARY_CODE_VOCAB_SIZE * hidden_size,
        "codec head shape",
    );
    for (layer, layer_quant) in weights.layers.iter().zip(quant) {
        assert_eq!(layer.input_layernorm.len(), hidden_size, "input norm shape");
        assert_eq!(
            layer.post_attention_layernorm.len(),
            hidden_size,
            "post-attention norm shape"
        );
        assert_eq!(layer.q_norm.len(), head_dim, "query norm shape");
        assert_eq!(layer.k_norm.len(), head_dim, "key norm shape");
        assert_eq!(
            (layer_quant.qkv.n, layer_quant.qkv.k),
            (query_width + 2 * kv_width, hidden_size),
            "QKV projection shape",
        );
        assert_eq!(
            (layer_quant.o_proj.n, layer_quant.o_proj.k),
            (hidden_size, query_width),
            "output projection shape",
        );
        assert_eq!(
            (layer_quant.gate_up.n, layer_quant.gate_up.k),
            (2 * intermediate, hidden_size),
            "gate/up projection shape",
        );
        assert_eq!(
            (layer_quant.down_proj.n, layer_quant.down_proj.k),
            (hidden_size, intermediate),
            "down projection shape",
        );
    }
    // Validate every request before appending any KV, including a malformed later row.
    for row in rows.iter() {
        assert_eq!(row.hidden.len(), hidden_size, "batch hidden row shape");
        assert_eq!(
            row.logits.len(),
            PRIMARY_CODE_VOCAB_SIZE,
            "batch logits row shape"
        );
        assert_eq!(row.rotary.cos.len(), head_dim, "batch cosine row shape");
        assert_eq!(row.rotary.sin.len(), head_dim, "batch sine row shape");
        assert_eq!(
            row.cache.layers.len(),
            TALKER_LAYER_COUNT,
            "batch cache layer count"
        );
        let positions = row.cache.len();
        for cache in &row.cache.layers {
            assert_eq!(
                cache.keys.len(),
                positions * kv_width,
                "batch cached key shape"
            );
            assert_eq!(
                cache.values.len(),
                positions * kv_width,
                "batch cached value shape"
            );
        }
    }

    let mut outcomes = (0..rows.len()).map(|_| Ok(())).collect::<Vec<_>>();
    let mut indices: Vec<_> = (0..rows.len()).collect();
    let mut active: Vec<_> = rows
        .iter_mut()
        .map(|row| TalkerBatchRow {
            rotary: row.rotary,
            hidden: &mut *row.hidden,
            cache: &mut *row.cache,
            logits: &mut *row.logits,
        })
        .collect();
    scratch.resize_rows(config, active.len());
    for (hidden, row) in scratch
        .hidden
        .chunks_exact_mut(hidden_size)
        .zip(active.iter())
    {
        hidden.copy_from_slice(row.hidden);
    }
    for (index, (layer, layer_quant)) in weights.layers.iter().zip(quant).enumerate() {
        let mut position = 0;
        while position < active.len() {
            match checkpoint(indices[position]) {
                Ok(()) => position += 1,
                Err(error) => {
                    outcomes[indices.remove(position)] = Err(error);
                    active.remove(position).cache.clear();
                    scratch
                        .hidden
                        .copy_within((position + 1) * hidden_size.., position * hidden_size);
                    scratch.resize_rows(config, active.len());
                }
            }
        }
        if active.is_empty() {
            return outcomes;
        }
        scratch.step_layer(index, config, layer, layer_quant, &mut active, mode);
    }
    for ((hidden, row), index) in scratch
        .hidden
        .chunks_exact(hidden_size)
        .zip(active.iter_mut())
        .zip(indices)
    {
        if let Err(error) = checkpoint(index) {
            outcomes[index] = Err(error);
            row.cache.clear();
            continue;
        }
        row.hidden.copy_from_slice(hidden);
        talker_norm_and_head(
            config,
            weights,
            row.hidden,
            1,
            row.logits,
            &mut scratch.normed,
        );
        if let Err(error) = checkpoint(index) {
            outcomes[index] = Err(error);
            row.cache.clear();
        }
    }
    outcomes
}

/// The resolved OQ-4 left-padding position rule for one prompt.
///
/// Real elements receive `cumsum(mask) - 1`; pads receive `1`. All three mRoPE axes carry each
/// resulting scalar position, so this function deliberately produces one stream rather than three.
#[must_use]
pub fn left_padded_positions(attention_mask: &[bool]) -> Vec<i64> {
    let mut seen = 0i64;
    attention_mask
        .iter()
        .map(|real| {
            if *real {
                seen += 1;
                seen - 1
            } else {
                1
            }
        })
        .collect()
}

/// `rope_deltas` for a normal left-padded prompt.
#[must_use]
pub fn rope_delta_for_left_padding(attention_mask: &[bool]) -> i64 {
    -(attention_mask.iter().filter(|real| !**real).count() as i64)
}

/// Builds full-width half-split RoPE rows for scalar causal positions.
///
/// `apply_multimodal_rotary_pos_emb` selects mRoPE sections and then uses `rotate_half`; because
/// every axis has the same position for this model, section selection leaves the values unchanged.
/// The returned rows therefore match the source's doubled-half `cos`/`sin` representation exactly.
#[must_use]
pub fn mrope_rows(positions: &[i64], head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let mut cos = vec![0.0f32; positions.len() * head_dim];
    let mut sin = vec![0.0f32; positions.len() * head_dim];
    mrope_rows_into(positions, head_dim, theta, &mut cos, &mut sin);
    (cos, sin)
}

pub(crate) fn mrope_rows_into(
    positions: &[i64],
    head_dim: usize,
    theta: f32,
    cos: &mut [f32],
    sin: &mut [f32],
) {
    assert!(head_dim.is_multiple_of(2), "head_dim must be even");
    assert_eq!(cos.len(), positions.len() * head_dim);
    assert_eq!(sin.len(), cos.len());
    let half = head_dim / 2;
    for (row, position) in positions.iter().enumerate() {
        for pair in 0..half {
            let angle = if f32ref::canonical_norm_requested() {
                let inv_freq = f32ref::canonical_rope_inv_freq(theta, pair, head_dim);
                *position as f32 * inv_freq
            } else {
                let exponent = (2 * pair) as f32 / head_dim as f32;
                *position as f32 * theta.powf(-exponent)
            };
            let offset = row * head_dim + pair;
            let (s, c) = if f32ref::canonical_norm_requested() {
                f32ref::canonical_sin_cos_f32(angle)
            } else {
                (angle.sin(), angle.cos())
            };
            cos[offset] = c;
            cos[offset + half] = c;
            sin[offset] = s;
            sin[offset + half] = s;
        }
    }
}

/// Applies the learned biased `2048 -> 2048 -> 1024` SiLU text projection.
///
/// Widths are explicit because this f32 reference is also exercised at tiny dimensions in unit
/// tests. The production caller supplies `(input_width, intermediate_width, output_width) =
/// (2048, 2048, 1024)` and validates all four checkpoint tensor shapes before calling it.
/// `input` and `output` are row-major `[rows, width]` buffers.
#[allow(clippy::too_many_arguments)]
pub fn project_text_rows(
    input: &[f32],
    rows: usize,
    input_width: usize,
    intermediate_width: usize,
    output_width: usize,
    fc1_weight: &[f32],
    fc1_bias: &[f32],
    fc2_weight: &[f32],
    fc2_bias: &[f32],
    output: &mut [f32],
) {
    let mut taps = TextProjectionTaps::enabled();
    project_text_rows_with_checkpoint(
        input,
        rows,
        input_width,
        intermediate_width,
        output_width,
        fc1_weight,
        fc1_bias,
        fc2_weight,
        fc2_bias,
        output,
        taps.as_mut(),
        &|| Ok::<(), std::convert::Infallible>(()),
    )
    .unwrap_or_else(|never| match never {});
    if let Some(taps) = taps {
        taps.emit();
    }
}

// 64 * 1024 retains team dispatch for the production second projection.
pub(crate) const TEXT_PROJECTION_BLOCK_ROWS: usize = 64;

pub(crate) struct TextProjectionTaps {
    fc1: u64,
    silu: u64,
    pub(crate) fc2: u64,
}

impl TextProjectionTaps {
    pub(crate) fn enabled() -> Option<Self> {
        crate::taps::taps_active().then(|| {
            let start = crate::taps::tap_hash_f32(&[]);
            Self {
                fc1: start,
                silu: start,
                fc2: start,
            }
        })
    }

    pub(crate) fn emit(&self) {
        crate::taps::tap_emit(&format!("ftts-tapX fc1={:016x}", self.fc1));
        crate::taps::tap_emit(&format!("ftts-tapX silu={:016x}", self.silu));
        crate::taps::tap_emit(&format!("ftts-tapX fc2={:016x}", self.fc2));
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn project_text_rows_with_checkpoint<E>(
    input: &[f32],
    rows: usize,
    input_width: usize,
    intermediate_width: usize,
    output_width: usize,
    fc1_weight: &[f32],
    fc1_bias: &[f32],
    fc2_weight: &[f32],
    fc2_bias: &[f32],
    output: &mut [f32],
    mut taps: Option<&mut TextProjectionTaps>,
    checkpoint: &dyn Fn() -> Result<(), E>,
) -> Result<(), E> {
    checkpoint()?;
    assert_eq!(
        input.len(),
        rows * input_width,
        "text projection input shape"
    );
    assert_eq!(
        fc1_weight.len(),
        intermediate_width * input_width,
        "fc1 weight shape"
    );
    assert_eq!(fc1_bias.len(), intermediate_width, "fc1 bias shape");
    assert_eq!(
        fc2_weight.len(),
        output_width * intermediate_width,
        "fc2 weight shape"
    );
    assert_eq!(fc2_bias.len(), output_width, "fc2 bias shape");
    assert_eq!(
        output.len(),
        rows * output_width,
        "text projection output shape"
    );

    let mut scratch = vec![0.0f32; rows.min(TEXT_PROJECTION_BLOCK_ROWS) * intermediate_width];
    for start in (0..rows).step_by(TEXT_PROJECTION_BLOCK_ROWS) {
        checkpoint()?;
        let end = (start + TEXT_PROJECTION_BLOCK_ROWS).min(rows);
        let activated = &mut scratch[..(end - start) * intermediate_width];
        f32ref::linear(
            &input[start * input_width..end * input_width],
            fc1_weight,
            Some(fc1_bias),
            end - start,
            input_width,
            intermediate_width,
            activated,
        );
        if let Some(taps) = taps.as_deref_mut() {
            taps.fc1 = crate::taps::extend_f32_hash(taps.fc1, activated);
        }
        checkpoint()?;
        f32ref::silu_in_place(activated);
        if let Some(taps) = taps.as_deref_mut() {
            taps.silu = crate::taps::extend_f32_hash(taps.silu, activated);
        }
        checkpoint()?;
        let out = &mut output[start * output_width..end * output_width];
        f32ref::linear(
            activated,
            fc2_weight,
            Some(fc2_bias),
            end - start,
            intermediate_width,
            output_width,
            out,
        );
        if let Some(taps) = taps.as_deref_mut() {
            taps.fc2 = crate::taps::extend_f32_hash(taps.fc2, out);
        }
    }
    checkpoint()
}

/// Forms the next-frame talker input from the prior frame's 16 code embeddings and text stream.
///
/// The text state is consumed one projected hidden per generated frame. When the stream is
/// exhausted, callers pass `None`, which selects `tts_pad_embed`; this is not merely prefill
/// setup, but the normal steady-state path after trailing text ends.
pub fn form_frame_input(
    code_embeddings: &[&[f32]],
    trailing_text_hidden: Option<&[f32]>,
    tts_pad_embed: &[f32],
    output: &mut [f32],
) {
    assert_eq!(
        code_embeddings.len(),
        CODE_GROUP_COUNT,
        "each generated frame has exactly 16 code groups"
    );
    assert_eq!(output.len(), tts_pad_embed.len(), "frame-input width");
    output.copy_from_slice(trailing_text_hidden.unwrap_or(tts_pad_embed));
    for embedding in code_embeddings {
        add_frame_embedding(output, embedding);
    }
}

/// Add one gathered frame row in the same order for widened and Q8 inputs.
pub(crate) fn add_frame_embedding(output: &mut [f32], embedding: &[f32]) {
    assert_eq!(embedding.len(), output.len(), "code embedding width");
    for (result, value) in output.iter_mut().zip(embedding) {
        *result += *value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpointed_text_projection_matches_unchunked_reference_across_blocks() {
        let (input_width, intermediate_width, output_width) = (5, 7, 9);
        let values = |len: usize, offset: usize| -> Vec<f32> {
            (0..len)
                .map(|index| ((index * 7 + offset) % 31) as f32 / 17.0 - 0.75)
                .collect()
        };
        let fc1 = values(input_width * intermediate_width, 1);
        let bias1 = values(intermediate_width, 2);
        let fc2 = values(intermediate_width * output_width, 3);
        let bias2 = values(output_width, 4);
        for rows in [1, 64, 65, 129] {
            let input = values(rows * input_width, 5);
            // Deliberately retain the former unchunked execution, independently of
            // both public wrappers, so a block-boundary arithmetic change is visible.
            let mut activated = vec![0.0; rows * intermediate_width];
            f32ref::linear(
                &input,
                &fc1,
                Some(&bias1),
                rows,
                input_width,
                intermediate_width,
                &mut activated,
            );
            let fc1_hash = crate::taps::tap_hash_f32(&activated);
            f32ref::silu_in_place(&mut activated);
            let mut expected = vec![0.0; rows * output_width];
            f32ref::linear(
                &activated,
                &fc2,
                Some(&bias2),
                rows,
                intermediate_width,
                output_width,
                &mut expected,
            );
            let mut actual = vec![0.0; expected.len()];
            let start = crate::taps::tap_hash_f32(&[]);
            let mut taps = TextProjectionTaps {
                fc1: start,
                silu: start,
                fc2: start,
            };
            project_text_rows_with_checkpoint(
                &input,
                rows,
                input_width,
                intermediate_width,
                output_width,
                &fc1,
                &bias1,
                &fc2,
                &bias2,
                &mut actual,
                Some(&mut taps),
                &|| Ok::<(), ()>(()),
            )
            .unwrap();
            assert_eq!(taps.fc1, fc1_hash);
            assert_eq!(taps.silu, crate::taps::tap_hash_f32(&activated));
            assert_eq!(taps.fc2, crate::taps::tap_hash_f32(&expected));
            assert_eq!(
                actual
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "projection changed for {rows} rows"
            );
        }
    }

    #[test]
    fn checkpointed_text_projection_stops_between_row_blocks() {
        let rows = 129;
        let input = vec![0.25; rows * 5];
        let mut output = vec![-999.0; rows * 9];
        let calls = std::cell::Cell::new(0);
        let result = project_text_rows_with_checkpoint(
            &input,
            rows,
            5,
            7,
            9,
            &[0.5; 35],
            &[0.1; 7],
            &[0.25; 63],
            &[0.2; 9],
            &mut output,
            None,
            &|| {
                let next = calls.get() + 1;
                calls.set(next);
                if next == 7 {
                    Err("interrupted")
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(result, Err("interrupted"));
        assert_eq!(calls.get(), 7);
        assert!(output[..64 * 9].iter().all(|value| *value != -999.0));
        assert!(output[64 * 9..].iter().all(|value| *value == -999.0));
    }

    /// Norm, query, key/value, output, and MLP buffers for one probe layer.
    type ProbeWeights = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

    /// Weights that make the layer an identity-ish probe: zeroed projections leave the residual.
    fn zero_weights(config: &TalkerConfig) -> ProbeWeights {
        (
            vec![1.0; config.hidden_size],
            vec![0.0; config.query_width() * config.hidden_size],
            vec![0.0; config.kv_width() * config.hidden_size],
            vec![1.0; config.head_dim],
            vec![0.0; config.intermediate_size * config.hidden_size],
        )
    }

    #[test]
    fn zeroed_projections_leave_the_residual_untouched() {
        // Every projection zero => attention and MLP contribute nothing, so the residual stream is
        // returned unchanged. This pins the residual wiring independently of the math.
        let config = TalkerConfig::default();
        let (norm, q, kv, head_norm, mlp) = zero_weights(&config);
        let o = vec![0.0f32; config.hidden_size * config.query_width()];
        let down = vec![0.0f32; config.hidden_size * config.intermediate_size];
        let weights = TalkerLayerWeights {
            input_layernorm: &norm,
            q_proj: &q,
            k_proj: &kv,
            v_proj: &kv,
            q_norm: &head_norm,
            k_norm: &head_norm,
            o_proj: &o,
            post_attention_layernorm: &norm,
            gate_proj: &mlp,
            up_proj: &mlp,
            down_proj: &down,
        };

        let seq = 3;
        let mut hidden: Vec<f32> = (0..seq * config.hidden_size)
            .map(|i| (i % 7) as f32)
            .collect();
        let original = hidden.clone();
        let cos = vec![1.0f32; seq * config.head_dim];
        let sin = vec![0.0f32; seq * config.head_dim];
        let mut mask = vec![0.0f32; seq * seq];
        for query in 0..seq {
            for key in query + 1..seq {
                mask[query * seq + key] = f32::NEG_INFINITY;
            }
        }
        let mut cache = KvCache::new();
        forward_layer(
            &config,
            &weights,
            RotaryRows {
                cos: &cos,
                sin: &sin,
            },
            &mask,
            &mut hidden,
            seq,
            &mut cache,
        );

        assert_eq!(hidden, original);
        assert_eq!(cache.len(), seq);
    }

    /// Deterministic small weights for the q8 layer tests.
    fn probe_values(len: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / f32::from(u16::MAX) / 256.0 - 0.5
            })
            .collect()
    }

    /// Owned random weights for one full-geometry probe layer.
    struct QuantProbe {
        norm: Vec<f32>,
        head_norm: Vec<f32>,
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        o: Vec<f32>,
        gate: Vec<f32>,
        up: Vec<f32>,
        down: Vec<f32>,
    }

    impl QuantProbe {
        fn new(config: &TalkerConfig) -> Self {
            Self {
                norm: vec![1.0; config.hidden_size],
                head_norm: vec![1.0; config.head_dim],
                q: probe_values(config.query_width() * config.hidden_size, 11),
                k: probe_values(config.kv_width() * config.hidden_size, 12),
                v: probe_values(config.kv_width() * config.hidden_size, 13),
                o: probe_values(config.hidden_size * config.query_width(), 14),
                gate: probe_values(config.intermediate_size * config.hidden_size, 15),
                up: probe_values(config.intermediate_size * config.hidden_size, 16),
                down: probe_values(config.hidden_size * config.intermediate_size, 17),
            }
        }

        fn borrow(&self) -> TalkerLayerWeights<'_> {
            TalkerLayerWeights {
                input_layernorm: &self.norm,
                q_proj: &self.q,
                k_proj: &self.k,
                v_proj: &self.v,
                q_norm: &self.head_norm,
                k_norm: &self.head_norm,
                o_proj: &self.o,
                post_attention_layernorm: &self.norm,
                gate_proj: &self.gate,
                up_proj: &self.up,
                down_proj: &self.down,
            }
        }
    }

    fn assert_cohort_bits(actual: &[f32], expected: &[f32], context: &str) {
        assert_eq!(
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            "{context}",
        );
    }

    #[test]
    fn warm_q8_talker_stack_and_head_need_no_layer_allocations() {
        use ftts_kernels::int8::{Int8Tier, KernelPlanV0};
        use ftts_kernels::test_alloc::CountingAlloc;

        let config = TalkerConfig {
            hidden_size: 17,
            intermediate_size: 23,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 6,
            rms_norm_eps: 1e-6,
            qk_norm_eps: 1e-6,
        };
        let probe = QuantProbe::new(&config);
        let head = probe_values(PRIMARY_CODE_VOCAB_SIZE * config.hidden_size, 181);
        let weights = TalkerWeights {
            layers: vec![probe.borrow(); TALKER_LAYER_COUNT],
            final_norm: &probe.norm,
            codec_head: &head,
        };
        let quant = vec![TalkerLayerQuant::quantize(&config, &probe.borrow()); TALKER_LAYER_COUNT];
        for mode in [
            QuantLinearMode::W8A8(KernelPlanV0::pinned(Int8Tier::Scalar)),
            QuantLinearMode::W8A16,
        ] {
            let mut scratch = TalkerQ8Scratch::default();
            let mut cache = TalkerKvCache::new();
            // The first pass warms activation, KV and per-thread kernel storage.
            // The next three calls reuse it for a singleton, a partial prefill
            // after that singleton, and a decode against the combined history.
            for (round, seq) in [5, 1, 3, 1].into_iter().enumerate() {
                let past = cache.len();
                let positions: Vec<_> = (past..past + seq).map(|p| p as i64).collect();
                let (cos, sin) = mrope_rows(&positions, config.head_dim, 1.0e6);
                let mask = AttentionMask::causal_storage(past, seq);
                let mut hidden = probe_values(seq * config.hidden_size, 17 + round as u32);
                let mut logits = vec![0.0; PRIMARY_CODE_VOCAB_SIZE * seq];
                let (_, allocations) = CountingAlloc::with_counting(|| {
                    forward_talker_q8_masked_with_checkpoint(
                        &config,
                        &weights,
                        &quant,
                        RotaryRows {
                            cos: &cos,
                            sin: &sin,
                        },
                        AttentionMask::Causal(&mask),
                        &mut hidden,
                        seq,
                        &mut cache,
                        Some(&mut logits),
                        mode,
                        &mut scratch,
                        &|| Ok::<(), std::convert::Infallible>(()),
                    )
                    .unwrap();
                });
                assert_eq!(cache.len(), past + seq);
                if round == 0 {
                    cache.clear();
                } else if !crate::taps::taps_active() {
                    // Diagnostic tap formatting intentionally allocates.
                    assert_eq!(allocations, 0, "mode={mode:?}, past={past}, rows={seq}");
                }
            }
        }
    }

    #[test]
    fn q8_decode_cohort_matches_singletons_with_ragged_histories_and_positions() {
        use ftts_kernels::int8::{Int8Tier, KernelPlanV0};

        // Nonzero attention and MLPs, GQA, and ragged SIMD tails make a swapped cache,
        // shared rotary row, or mispacked projection observable throughout all 28 layers.
        let config = TalkerConfig {
            hidden_size: 17,
            intermediate_size: 23,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 6,
            rms_norm_eps: 1e-6,
            qk_norm_eps: 1e-6,
        };
        let probes: Vec<_> = (0..TALKER_LAYER_COUNT)
            .map(|layer| {
                let mut probe = QuantProbe::new(&config);
                for value in &mut probe.q {
                    *value *= 0.6 + layer as f32 / 50.0;
                }
                for (index, value) in probe.norm.iter_mut().enumerate() {
                    *value = 0.75 + ((index + layer) % 5) as f32 * 0.075;
                }
                for (index, value) in probe.head_norm.iter_mut().enumerate() {
                    *value = 0.8 + ((index + layer) % 3) as f32 * 0.1;
                }
                probe
            })
            .collect();
        let final_norm = vec![1.0; config.hidden_size];
        let head = probe_values(PRIMARY_CODE_VOCAB_SIZE * config.hidden_size, 271);
        let weights = TalkerWeights {
            layers: probes.iter().map(QuantProbe::borrow).collect(),
            final_norm: &final_norm,
            codec_head: &head,
        };
        let quant: Vec<_> = weights
            .layers
            .iter()
            .map(|layer| TalkerLayerQuant::quantize(&config, layer))
            .collect();
        let available = Int8Tier::available();
        let dispatched = available.last().copied().unwrap_or(Int8Tier::Scalar);
        let modes = [
            QuantLinearMode::W8A8(KernelPlanV0::pinned(Int8Tier::Scalar)),
            QuantLinearMode::W8A8(KernelPlanV0::pinned(dispatched)),
            QuantLinearMode::W8A16,
        ];
        let histories = [0, 3, 1, 4, 2, 5, 1];
        for mode in modes {
            let mut scratch = TalkerBatchScratch::default();
            // Reusing scratch after shrinking 7 -> 2 catches stale row/tail state.
            for count in [0, 1, 2, 4, 5, 7, 2] {
                let mut solo_caches = vec![TalkerKvCache::new(); count];
                for (row, cache) in solo_caches.iter_mut().enumerate() {
                    for position in 0..histories[row] {
                        let mut hidden =
                            probe_values(config.hidden_size, (row * 31 + position + 1) as u32);
                        let mut logits = vec![0.0; PRIMARY_CODE_VOCAB_SIZE];
                        let (cos, sin) =
                            mrope_rows(&[(row * 19 + position) as i64], config.head_dim, 1.0e6);
                        let mask = vec![0.0; cache.len() + 1];
                        forward_talker_q8(
                            &config,
                            &weights,
                            &quant,
                            RotaryRows {
                                cos: &cos,
                                sin: &sin,
                            },
                            &mask,
                            &mut hidden,
                            1,
                            cache,
                            &mut logits,
                            mode,
                        );
                    }
                }
                let mut cohort_caches = solo_caches.clone();
                for round in 0..2 {
                    let mut solo_hidden: Vec<_> = (0..count)
                        .map(|row| {
                            probe_values(config.hidden_size, (500 + row * 17 + round) as u32)
                        })
                        .collect();
                    let mut cohort_hidden = solo_hidden.clone();
                    let mut solo_logits = vec![vec![0.0; PRIMARY_CODE_VOCAB_SIZE]; count];
                    let mut cohort_logits = solo_logits.clone();
                    let rotary: Vec<_> = solo_caches
                        .iter()
                        .enumerate()
                        .map(|(row, cache)| {
                            mrope_rows(&[(row * 19 + cache.len()) as i64], config.head_dim, 1.0e6)
                        })
                        .collect();
                    for (row, cache) in solo_caches.iter_mut().enumerate() {
                        let (cos, sin) = &rotary[row];
                        let mask = vec![0.0; cache.len() + 1];
                        forward_talker_q8(
                            &config,
                            &weights,
                            &quant,
                            RotaryRows { cos, sin },
                            &mask,
                            &mut solo_hidden[row],
                            1,
                            cache,
                            &mut solo_logits[row],
                            mode,
                        );
                    }
                    let mut rows: Vec<_> = cohort_hidden
                        .iter_mut()
                        .zip(&mut cohort_logits)
                        .zip(&mut cohort_caches)
                        .zip(&rotary)
                        .map(|(((hidden, logits), cache), (cos, sin))| TalkerBatchRow {
                            rotary: RotaryRows { cos, sin },
                            hidden,
                            cache,
                            logits,
                        })
                        .collect();
                    if round == 1 {
                        rows.reverse();
                    }
                    forward_talker_batch_q8(
                        &config,
                        &weights,
                        &quant,
                        &mut rows,
                        mode,
                        &mut scratch,
                    );
                    drop(rows);
                    for (row, (cohort, solo)) in cohort_caches.iter().zip(&solo_caches).enumerate()
                    {
                        let case = format!(
                            "{} cohort={count} round={round} stream={row}",
                            mode.as_str(),
                        );
                        assert_cohort_bits(
                            &cohort_hidden[row],
                            &solo_hidden[row],
                            &format!("{case} hidden"),
                        );
                        assert_cohort_bits(
                            &cohort_logits[row],
                            &solo_logits[row],
                            &format!("{case} logits"),
                        );
                        assert_eq!(cohort.len(), histories[row] + round + 1, "{case} length");
                        for (layer, (actual, expected)) in
                            cohort.layers.iter().zip(&solo.layers).enumerate()
                        {
                            assert_cohort_bits(
                                &actual.keys,
                                &expected.keys,
                                &format!("{case} layer={layer} keys"),
                            );
                            assert_cohort_bits(
                                &actual.values,
                                &expected.values,
                                &format!("{case} layer={layer} values"),
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn q8_layer_is_bit_identical_across_every_available_tier() {
        // The tier law at the talker seam: identical i32 accumulators + a fixed dequant order
        // make the f32 hidden state bit-identical across scalar/autovec/neon-sdot.
        let config = TalkerConfig::default();
        let probe = QuantProbe::new(&config);
        let weights = probe.borrow();
        let quant = TalkerLayerQuant::quantize(&config, &weights);

        let seq = 2;
        let base: Vec<f32> = probe_values(seq * config.hidden_size, 99);
        let cos = vec![1.0f32; seq * config.head_dim];
        let sin = vec![0.0f32; seq * config.head_dim];
        let mut mask = vec![0.0f32; seq * seq];
        mask[1] = f32::NEG_INFINITY;

        let mut reference: Option<Vec<f32>> = None;
        for tier in ftts_kernels::int8::Int8Tier::available() {
            let mut hidden = base.clone();
            let mut cache = KvCache::new();
            forward_layer_q8(
                0,
                &config,
                &weights,
                &quant,
                RotaryRows {
                    cos: &cos,
                    sin: &sin,
                },
                &mask,
                &mut hidden,
                seq,
                &mut cache,
                ftts_kernels::int8::QuantLinearMode::W8A8(
                    ftts_kernels::int8::KernelPlanV0::pinned(tier),
                ),
            );
            match &reference {
                None => reference = Some(hidden),
                Some(expected) => {
                    for (index, (a, b)) in expected.iter().zip(&hidden).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "tier {} differs at element {index}",
                            tier.as_str()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn q8_layer_tracks_the_f32_reference_at_full_geometry() {
        // Not a parity claim — W8A8 is lossy; its production gate is Contract B. This bounds
        // gross wiring failures (transposed quant layout, wrong scale pairing) at the real
        // talker geometry.
        let config = TalkerConfig::default();
        let probe = QuantProbe::new(&config);
        let weights = probe.borrow();
        let quant = TalkerLayerQuant::quantize(&config, &weights);

        let seq = 2;
        let base: Vec<f32> = probe_values(seq * config.hidden_size, 99);
        let cos = vec![1.0f32; seq * config.head_dim];
        let sin = vec![0.0f32; seq * config.head_dim];
        let mut mask = vec![0.0f32; seq * seq];
        mask[1] = f32::NEG_INFINITY;

        let mut expected = base.clone();
        let mut f32_cache = KvCache::new();
        forward_layer(
            &config,
            &weights,
            RotaryRows {
                cos: &cos,
                sin: &sin,
            },
            &mask,
            &mut expected,
            seq,
            &mut f32_cache,
        );

        let mut actual = base.clone();
        let mut q8_cache = KvCache::new();
        forward_layer_q8(
            0,
            &config,
            &weights,
            &quant,
            RotaryRows {
                cos: &cos,
                sin: &sin,
            },
            &mask,
            &mut actual,
            seq,
            &mut q8_cache,
            ftts_kernels::int8::QuantLinearMode::W8A8(ftts_kernels::int8::KernelPlanV0::pinned(
                ftts_kernels::int8::Int8Tier::Scalar,
            )),
        );

        assert_eq!(q8_cache.len(), f32_cache.len());
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let cosine = dot(&expected, &actual)
            / (dot(&expected, &expected).sqrt() * dot(&actual, &actual).sqrt());
        assert!(
            cosine > 0.99,
            "W8A8 talker layer diverged from the f32 reference: cosine {cosine}"
        );
    }

    #[test]
    fn prefill_then_decode_grows_the_cache_and_attends_over_it() {
        // A decode step must see every prefilled position: run 4 prefill positions, then one step,
        // and assert the mask width the layer demands is the full cache.
        let config = TalkerConfig::default();
        let (norm, q, kv, head_norm, mlp) = zero_weights(&config);
        let o = vec![0.0f32; config.hidden_size * config.query_width()];
        let down = vec![0.0f32; config.hidden_size * config.intermediate_size];
        let weights = TalkerLayerWeights {
            input_layernorm: &norm,
            q_proj: &q,
            k_proj: &kv,
            v_proj: &kv,
            q_norm: &head_norm,
            k_norm: &head_norm,
            o_proj: &o,
            post_attention_layernorm: &norm,
            gate_proj: &mlp,
            up_proj: &mlp,
            down_proj: &down,
        };

        let mut cache = KvCache::new();
        let prefill = 4;
        let mut hidden = vec![0.5f32; prefill * config.hidden_size];
        let cos = vec![1.0f32; prefill * config.head_dim];
        let sin = vec![0.0f32; prefill * config.head_dim];
        let mut mask = vec![0.0f32; prefill * prefill];
        for query in 0..prefill {
            for key in query + 1..prefill {
                mask[query * prefill + key] = f32::NEG_INFINITY;
            }
        }
        forward_layer(
            &config,
            &weights,
            RotaryRows {
                cos: &cos,
                sin: &sin,
            },
            &mask,
            &mut hidden,
            prefill,
            &mut cache,
        );
        assert_eq!(cache.len(), prefill);

        let mut step = vec![0.25f32; config.hidden_size];
        let step_cos = vec![1.0f32; config.head_dim];
        let step_sin = vec![0.0f32; config.head_dim];
        let step_mask = vec![0.0f32; prefill + 1];
        forward_layer(
            &config,
            &weights,
            RotaryRows {
                cos: &step_cos,
                sin: &step_sin,
            },
            &step_mask,
            &mut step,
            1,
            &mut cache,
        );
        assert_eq!(cache.len(), prefill + 1);

        cache.clear();
        assert!(cache.is_empty());
    }

    #[test]
    fn compact_prefill_preserves_hidden_logits_and_every_cached_layer() {
        use ftts_kernels::int8::{Int8Tier, KernelPlanV0};
        let config = TalkerConfig {
            hidden_size: 8,
            intermediate_size: 12,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 4,
            ..TalkerConfig::default()
        };
        let probe = QuantProbe::new(&config);
        let layer = probe.borrow();
        let head = probe_values(PRIMARY_CODE_VOCAB_SIZE * config.hidden_size, 82);
        let quant = vec![TalkerLayerQuant::quantize(&config, &layer); TALKER_LAYER_COUNT];
        let weights = TalkerWeights {
            layers: vec![layer; TALKER_LAYER_COUNT],
            final_norm: &probe.norm,
            codec_head: &head,
        };
        let bits = |row: &[f32]| row.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for route in [
            None,
            Some(QuantLinearMode::W8A16),
            Some(QuantLinearMode::W8A8(KernelPlanV0::pinned(
                Int8Tier::Scalar,
            ))),
        ] {
            let mut dense_cache = TalkerKvCache::new();
            let mut compact_cache = TalkerKvCache::new();
            // Fresh prefill, suffix over already populated caches, then one decode row.
            for seq in [3, 5, 1] {
                let past = dense_cache.len();
                let positions: Vec<_> = (past..past + seq).map(|n| n as i64).collect();
                let (cos, sin) = mrope_rows(&positions, config.head_dim, 1e6);
                let rotary = RotaryRows {
                    cos: &cos,
                    sin: &sin,
                };
                let dense: Vec<_> = (0..seq)
                    .flat_map(|q| {
                        (0..past + seq).map(move |k| {
                            if k <= past + q {
                                0.0
                            } else {
                                f32::NEG_INFINITY
                            }
                        })
                    })
                    .collect();
                let compact = AttentionMask::causal_storage(past, seq);
                let run = |mask, cache: &mut TalkerKvCache| {
                    let mut hidden = probe_values(seq * config.hidden_size, past as u32 + 31);
                    let mut logits = vec![0.0; PRIMARY_CODE_VOCAB_SIZE];
                    match route {
                        None => forward_talker_masked(
                            &config,
                            &weights,
                            rotary,
                            mask,
                            &mut hidden,
                            seq,
                            cache,
                            &mut logits,
                        ),
                        Some(mode) => forward_talker_q8_masked(
                            &config,
                            &weights,
                            &quant,
                            rotary,
                            mask,
                            &mut hidden,
                            seq,
                            cache,
                            &mut logits,
                            mode,
                        ),
                    }
                    (bits(&hidden), bits(&logits))
                };
                assert_eq!(
                    run(AttentionMask::Dense(&dense), &mut dense_cache),
                    run(AttentionMask::Causal(&compact), &mut compact_cache)
                );
                assert_eq!(dense_cache.len(), compact_cache.len());
                for (dense, compact) in dense_cache.layers.iter().zip(&compact_cache.layers) {
                    assert_eq!(bits(&dense.keys), bits(&compact.keys));
                    assert_eq!(bits(&dense.values), bits(&compact.values));
                }
            }
        }
    }

    #[test]
    fn cached_prefill_is_bit_exact_to_position_by_position_replay() {
        // The usual cache-length checks cannot detect a cache whose values were appended in a
        // different order, or a prefill path that computes a subtly different causal row from
        // decode. Use non-zero attention projections and distinct inputs so the last row really
        // depends on its prefix, then compare every final row, logit, and per-layer KV buffer.
        let config = TalkerConfig {
            hidden_size: 4,
            intermediate_size: 3,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 2,
            rms_norm_eps: 1e-6,
            qk_norm_eps: 1e-6,
        };
        let patterned = |len: usize, scale: f32| {
            (0..len)
                .map(|index| (index as f32 % 5.0 - 2.0) * scale)
                .collect::<Vec<_>>()
        };
        let norm = vec![1.0f32; config.hidden_size];
        let q = patterned(config.query_width() * config.hidden_size, 0.07);
        let k = patterned(config.kv_width() * config.hidden_size, 0.05);
        let v = patterned(config.kv_width() * config.hidden_size, 0.09);
        let head_norm = vec![1.0f32; config.head_dim];
        let o = patterned(config.hidden_size * config.query_width(), 0.06);
        // Keep the MLP inert: this isolates a context-sensitive attention path while still
        // exercising the complete 28-layer cache schedule and primary-code head.
        let mlp = vec![0.0f32; config.intermediate_size * config.hidden_size];
        let down = vec![0.0f32; config.hidden_size * config.intermediate_size];
        let layer = TalkerLayerWeights {
            input_layernorm: &norm,
            q_proj: &q,
            k_proj: &k,
            v_proj: &v,
            q_norm: &head_norm,
            k_norm: &head_norm,
            o_proj: &o,
            post_attention_layernorm: &norm,
            gate_proj: &mlp,
            up_proj: &mlp,
            down_proj: &down,
        };
        let head = patterned(PRIMARY_CODE_VOCAB_SIZE * config.hidden_size, 0.02);
        let weights = TalkerWeights {
            layers: vec![layer; TALKER_LAYER_COUNT],
            final_norm: &norm,
            codec_head: &head,
        };
        let seq = 4;
        let input = vec![
            0.5_f32, -1.0, 2.0, 0.25, 1.5, 0.75, -0.5, 2.5, -0.25, 1.0, 0.5, -2.0, 3.0, -1.5, 0.75,
            0.5,
        ];

        let (batch_cos, batch_sin) = mrope_rows(&[0, 1, 2, 3], config.head_dim, 1.0e6);
        let mut batch_mask = vec![0.0f32; seq * seq];
        for query in 0..seq {
            for key in query + 1..seq {
                batch_mask[query * seq + key] = f32::NEG_INFINITY;
            }
        }
        let mut batch_hidden = input.clone();
        let mut batch_logits = vec![0.0f32; seq * PRIMARY_CODE_VOCAB_SIZE];
        let mut batch_cache = TalkerKvCache::new();
        forward_talker(
            &config,
            &weights,
            RotaryRows {
                cos: &batch_cos,
                sin: &batch_sin,
            },
            &batch_mask,
            &mut batch_hidden,
            seq,
            &mut batch_cache,
            &mut batch_logits,
        );

        let mut replay_hidden = Vec::with_capacity(input.len());
        let mut replay_logits = Vec::with_capacity(batch_logits.len());
        let mut replay_cache = TalkerKvCache::new();
        for position in 0..seq {
            let mut row =
                input[position * config.hidden_size..(position + 1) * config.hidden_size].to_vec();
            let (cos, sin) = mrope_rows(&[position as i64], config.head_dim, 1.0e6);
            let mut logits = vec![0.0f32; PRIMARY_CODE_VOCAB_SIZE];
            let mask = vec![0.0f32; replay_cache.len() + 1];
            forward_talker(
                &config,
                &weights,
                RotaryRows {
                    cos: &cos,
                    sin: &sin,
                },
                &mask,
                &mut row,
                1,
                &mut replay_cache,
                &mut logits,
            );
            replay_hidden.extend_from_slice(&row);
            replay_logits.extend_from_slice(&logits);
        }

        assert_eq!(
            batch_hidden, replay_hidden,
            "prefill and replay hidden states"
        );
        assert_eq!(batch_logits, replay_logits, "prefill and replay logits");
        assert_eq!(batch_cache.len(), seq);
        assert_eq!(batch_cache.len(), replay_cache.len());
        for (layer, (batch, replay)) in batch_cache
            .layers
            .iter()
            .zip(&replay_cache.layers)
            .enumerate()
        {
            assert_eq!(batch.positions, replay.positions, "layer {layer} KV length");
            assert_eq!(batch.keys, replay.keys, "layer {layer} cached keys");
            assert_eq!(batch.values, replay.values, "layer {layer} cached values");
        }

        let mut isolated_last = input[(seq - 1) * config.hidden_size..].to_vec();
        let (cos, sin) = mrope_rows(&[(seq - 1) as i64], config.head_dim, 1.0e6);
        let mut isolated_logits = vec![0.0f32; PRIMARY_CODE_VOCAB_SIZE];
        let mut isolated_cache = TalkerKvCache::new();
        forward_talker(
            &config,
            &weights,
            RotaryRows {
                cos: &cos,
                sin: &sin,
            },
            &[0.0],
            &mut isolated_last,
            1,
            &mut isolated_cache,
            &mut isolated_logits,
        );
        assert_ne!(
            &batch_hidden[(seq - 1) * config.hidden_size..],
            isolated_last,
            "the test must remain context-sensitive rather than passing on an identity cache"
        );
    }

    #[test]
    fn left_padded_prompt_reproduces_the_unpadded_rows_bit_exactly() {
        // The resolved OQ-4 addendum's mandated padded-prompt test: an unpadded-only port passes
        // every fixture and then fails batched/padded production. Left pads receive position 1 and
        // an additive -inf mask column; with `exp(-inf) = 0` contributing exactly nothing to the
        // attention sums, the real rows of a left-padded prompt must be BIT-IDENTICAL to the same
        // prompt run unpadded — any drift here means the mask or the position schedule leaks pad
        // state into real positions.
        let config = TalkerConfig {
            hidden_size: 4,
            intermediate_size: 3,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 2,
            rms_norm_eps: 1e-6,
            qk_norm_eps: 1e-6,
        };
        let patterned = |len: usize, scale: f32| {
            (0..len)
                .map(|index| (index as f32 % 5.0 - 2.0) * scale)
                .collect::<Vec<_>>()
        };
        let norm = vec![1.0f32; config.hidden_size];
        let q = patterned(config.query_width() * config.hidden_size, 0.07);
        let k = patterned(config.kv_width() * config.hidden_size, 0.05);
        let v = patterned(config.kv_width() * config.hidden_size, 0.09);
        let head_norm = vec![1.0f32; config.head_dim];
        let o = patterned(config.hidden_size * config.query_width(), 0.06);
        let mlp = patterned(config.intermediate_size * config.hidden_size, 0.04);
        let down = patterned(config.hidden_size * config.intermediate_size, 0.03);
        let layer = TalkerLayerWeights {
            input_layernorm: &norm,
            q_proj: &q,
            k_proj: &k,
            v_proj: &v,
            q_norm: &head_norm,
            k_norm: &head_norm,
            o_proj: &o,
            post_attention_layernorm: &norm,
            gate_proj: &mlp,
            up_proj: &mlp,
            down_proj: &down,
        };
        let head = patterned(PRIMARY_CODE_VOCAB_SIZE * config.hidden_size, 0.02);
        let weights = TalkerWeights {
            layers: vec![layer; TALKER_LAYER_COUNT],
            final_norm: &norm,
            codec_head: &head,
        };

        let real = 3usize;
        let pads = 2usize;
        let padded_seq = pads + real;
        let real_input = vec![
            0.5_f32, -1.0, 2.0, 0.25, 1.5, 0.75, -0.5, 2.5, -0.25, 1.0, 0.5, -2.0,
        ];

        // Unpadded run: positions 0..real, plain causal mask.
        let attention_flags: Vec<bool> = vec![true; real];
        let unpadded_positions = left_padded_positions(&attention_flags);
        assert_eq!(unpadded_positions, vec![0, 1, 2]);
        let (cos, sin) = mrope_rows(&unpadded_positions, config.head_dim, 1.0e6);
        let mut unpadded_mask = vec![0.0f32; real * real];
        for query in 0..real {
            for key in query + 1..real {
                unpadded_mask[query * real + key] = f32::NEG_INFINITY;
            }
        }
        let mut unpadded_hidden = real_input.clone();
        let mut unpadded_logits = vec![0.0f32; real * PRIMARY_CODE_VOCAB_SIZE];
        let mut unpadded_cache = TalkerKvCache::new();
        forward_talker(
            &config,
            &weights,
            RotaryRows {
                cos: &cos,
                sin: &sin,
            },
            &unpadded_mask,
            &mut unpadded_hidden,
            real,
            &mut unpadded_cache,
            &mut unpadded_logits,
        );

        // Left-padded run: pad rows first, the resolved position rule, and -inf pad columns.
        let padded_flags: Vec<bool> = [vec![false; pads], vec![true; real]].concat();
        let padded_positions = left_padded_positions(&padded_flags);
        assert_eq!(
            padded_positions,
            vec![1, 1, 0, 1, 2],
            "pads take position 1; real elements restart the causal stream at 0"
        );
        assert_eq!(rope_delta_for_left_padding(&padded_flags), -(pads as i64));
        let (padded_cos, padded_sin) = mrope_rows(&padded_positions, config.head_dim, 1.0e6);
        let mut padded_mask = vec![0.0f32; padded_seq * padded_seq];
        for query in 0..padded_seq {
            for key in 0..padded_seq {
                let causal_future = key > query;
                let pad_column = key < pads;
                // Pads may see themselves (softmax needs one finite row entry); real queries
                // must never see a pad.
                if (causal_future || pad_column) && !(query < pads && key == query) {
                    padded_mask[query * padded_seq + key] = f32::NEG_INFINITY;
                }
            }
        }
        let mut padded_hidden = [patterned(pads * config.hidden_size, 0.11), real_input].concat();
        let mut padded_logits = vec![0.0f32; padded_seq * PRIMARY_CODE_VOCAB_SIZE];
        let mut padded_cache = TalkerKvCache::new();
        forward_talker(
            &config,
            &weights,
            RotaryRows {
                cos: &padded_cos,
                sin: &padded_sin,
            },
            &padded_mask,
            &mut padded_hidden,
            padded_seq,
            &mut padded_cache,
            &mut padded_logits,
        );

        assert_eq!(
            &padded_hidden[pads * config.hidden_size..],
            &unpadded_hidden[..],
            "real hidden rows must be bit-identical between padded and unpadded prompts"
        );
        assert_eq!(
            &padded_logits[pads * PRIMARY_CODE_VOCAB_SIZE..],
            &unpadded_logits[..],
            "real logit rows must be bit-identical between padded and unpadded prompts"
        );
    }

    #[test]
    fn collapse_mrope_doubles_the_half_row() {
        // head_dim 8 => half 4; the collapsed half must be repeated to refill head_dim.
        let seq = 2;
        let head_dim = 8;
        let axis: Vec<f32> = (0..seq * head_dim).map(|v| v as f32).collect();
        let out = collapse_mrope([&axis, &axis, &axis], seq, head_dim, [24, 20, 20]);
        assert_eq!(out.len(), seq * head_dim);
        for position in 0..seq {
            let base = position * head_dim;
            assert_eq!(out[base..base + 4], out[base + 4..base + 8]);
            // And the half itself is the axis's own first half at that position.
            assert_eq!(out[base..base + 4], axis[base..base + 4]);
        }
    }

    #[test]
    fn left_padding_positions_and_rope_delta_are_exact() {
        let mask = [false, false, true, true, true];
        assert_eq!(left_padded_positions(&mask), vec![1, 1, 0, 1, 2]);
        assert_eq!(rope_delta_for_left_padding(&mask), -2);

        let (cos, sin) = mrope_rows(&[0, 1], 4, 1_000_000.0);
        assert_eq!(cos.len(), 8);
        assert_eq!(sin.len(), 8);
        // Position zero has identity rotary rows, and every full row repeats its half because
        // the upstream transform applies rotate_half after the doubled-half construction.
        assert_eq!(cos[..4], [1.0; 4]);
        assert_eq!(sin[..4], [0.0; 4]);
        assert_eq!(cos[4], cos[6]);
        assert_eq!(cos[5], cos[7]);
        assert_eq!(sin[4], sin[6]);
        assert_eq!(sin[5], sin[7]);
    }

    #[test]
    fn text_projection_and_per_frame_text_fallback_follow_the_model_order() {
        let input = [1.0f32, -1.0];
        let fc1 = [1.0f32, 0.0, 0.0, 1.0];
        let fc2 = [1.0f32, 1.0];
        let mut projected = [0.0f32; 1];
        project_text_rows(
            &input,
            1,
            2,
            2,
            1,
            &fc1,
            &[0.0, 0.0],
            &fc2,
            &[0.0],
            &mut projected,
        );
        let expected = 1.0 / (1.0 + (-1.0f32).exp()) - 1.0 / (1.0 + 1.0f32.exp());
        assert_eq!(projected, [expected]);

        let code_embedding = [0.25f32, -0.5];
        let code_embeddings = vec![&code_embedding[..]; CODE_GROUP_COUNT];
        let mut frame = [0.0f32; 2];
        form_frame_input(&code_embeddings, None, &[1.0, 2.0], &mut frame);
        assert_eq!(frame, [5.0, -6.0]);
        form_frame_input(&code_embeddings, Some(&[3.0, 4.0]), &[1.0, 2.0], &mut frame);
        assert_eq!(frame, [7.0, -4.0]);
    }

    #[test]
    fn complete_talker_executes_all_28_layers_and_primary_head() {
        // Small geometry keeps this structural test fast while exercising the real 28-layer
        // schedule, per-layer KV ownership, final norm, and 3,072-way primary-code head.
        let config = TalkerConfig {
            hidden_size: 4,
            intermediate_size: 3,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 2,
            rms_norm_eps: 1e-6,
            qk_norm_eps: 1e-6,
        };
        let norm = vec![1.0f32; config.hidden_size];
        let q = vec![0.0f32; config.query_width() * config.hidden_size];
        let kv = vec![0.0f32; config.kv_width() * config.hidden_size];
        let head_norm = vec![1.0f32; config.head_dim];
        let o = vec![0.0f32; config.hidden_size * config.query_width()];
        let mlp = vec![0.0f32; config.intermediate_size * config.hidden_size];
        let down = vec![0.0f32; config.hidden_size * config.intermediate_size];
        let layer = TalkerLayerWeights {
            input_layernorm: &norm,
            q_proj: &q,
            k_proj: &kv,
            v_proj: &kv,
            q_norm: &head_norm,
            k_norm: &head_norm,
            o_proj: &o,
            post_attention_layernorm: &norm,
            gate_proj: &mlp,
            up_proj: &mlp,
            down_proj: &down,
        };
        let head = vec![0.0f32; PRIMARY_CODE_VOCAB_SIZE * config.hidden_size];
        let weights = TalkerWeights {
            layers: vec![layer; TALKER_LAYER_COUNT],
            final_norm: &norm,
            codec_head: &head,
        };
        let mut hidden = vec![1.0f32, 2.0, 3.0, 4.0];
        let (cos, sin) = mrope_rows(&[0], config.head_dim, 1_000_000.0);
        let mut cache = TalkerKvCache::new();
        let mut logits = vec![0.0f32; PRIMARY_CODE_VOCAB_SIZE];

        forward_talker(
            &config,
            &weights,
            RotaryRows {
                cos: &cos,
                sin: &sin,
            },
            &[0.0],
            &mut hidden,
            1,
            &mut cache,
            &mut logits,
        );

        let mean = (1.0f32 + 4.0 + 9.0 + 16.0) / 4.0;
        let scale = (mean + config.rms_norm_eps).sqrt().recip();
        assert_eq!(hidden, vec![scale, 2.0 * scale, 3.0 * scale, 4.0 * scale]);
        assert!(logits.iter().all(|value| *value == 0.0));
        assert_eq!(cache.len(), 1);
    }
}

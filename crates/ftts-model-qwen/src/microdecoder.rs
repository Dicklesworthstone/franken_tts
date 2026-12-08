//! The Residual-Code Microdecoder: the 15-step sequential loop that produces codes 1..15.
//!
//! This is the authoritative baseline. Every later lever — the hot-packed engine, FrankenMTP's
//! speculative block verify, Q4 depths — must reproduce *this* bit-for-bit under greedy decode.
//! It is written for obviousness, not speed (G1 > G2).
//!
//! # The index map (OQ-5), which is the whole correctness surface
//!
//! One frame is **16 positions**, and getting the head placement off by one still produces
//! plausible audio, so it is pinned here and in the tests:
//!
//! | position | embedding source | scored by | produces |
//! |---|---|---|---|
//! | 0 | the talker's hidden state (conditioning) | **nothing** | — |
//! | 1 | the **talker's** codec embedding (vocab 3072) of `c0` | `lm_head[0]` | `c1` |
//! | 2..=15 | `code_predictor.codec_embedding[p - 2]` (vocab 2048) of `c_{p-1}` | `lm_head[p-1]` | `c_p` |
//!
//! **Two traps.** Position 1 *is* scored — the plan's "one conditioning position plus 15 residual
//! positions" reads as though `c0`'s slot were unscored, and it is not. And position 1's embedding
//! comes from the **talker's** table (vocab 3072), not from a `code_predictor` table (vocab 2048);
//! they are different tables of different widths.
//!
//! # Everything else that is pinned
//!
//! * Mask: plain 16×16 lower-triangular causal. All five layers are `full_attention` with
//!   `sliding_window: null` — there is no sliding window anywhere in this stack.
//! * Rotary: **plain** RoPE, theta 1e6, a 16-position table. This is a *third* rotary table,
//!   distinct from the talker's mRoPE and from the codec's theta-10000 RoPE. The three are never
//!   shared; [`RopeTable`] here is deliberately its own type so they cannot be crossed by accident.
//! * KV state resets at every frame boundary. Frame *N* must not see frame *N-1*'s microdecoder KV.
//! * Each sampled residual conditions the next depth, so the depths are **autoregressively
//!   dependent**. Any "the depths are independent" shortcut is invalid.
//!
//! # What parity may claim
//!
//! Per OQ-5 §6, the training-mode causal forward is equivalent to this loop *in exact arithmetic*
//! only: a seq-16 batched matmul and 15 `m=1` GEMVs can differ in the last ULPs by reduction order.
//! Strict-mode acceptance therefore compares **argmax / token ids**, never logit bits, unless a
//! verify kernel reproduces this loop's reduction order exactly.

use ftts_kernels::int8::{QuantLinearMode, QuantizedMatrix, quant_linear};

pub use crate::af3::{
    FrankenMtpEProcessConfig, FrankenMtpEProcessMonitor, MonitorDecision, set_af3_monitor_override,
};

/// Number of code groups per frame: one primary code plus 15 residuals.
pub const CODES_PER_FRAME: usize = 16;

/// Positions in one microdecoder frame: conditioning + 15 residual slots.
pub const FRAME_POSITIONS: usize = 16;

/// Residual depths actually predicted by this loop.
pub const RESIDUAL_DEPTHS: usize = 15;

/// Vocabulary of the talker's codec embedding, used at position 1 only.
pub const TALKER_CODEC_VOCAB: usize = 3072;

/// Vocabulary of each per-depth `code_predictor` embedding and head.
pub const RESIDUAL_VOCAB: usize = 2048;

/// Microdecoder geometry, from `code_predictor_config` in the pinned `config.json`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MicrodecoderConfig {
    /// Model width.
    pub hidden_size: usize,
    /// Depth of the tiny transformer.
    pub num_layers: usize,
    /// Query heads.
    pub num_q_heads: usize,
    /// Key/value heads.
    pub num_kv_heads: usize,
    /// Per-head width.
    pub head_dim: usize,
    /// SwiGLU inner width.
    pub intermediate_size: usize,
    /// Rotary base. Plain RoPE, no scaling.
    pub rope_theta: f32,
    /// RMSNorm epsilon, inside the square root.
    pub rms_eps: f32,
}

impl Default for MicrodecoderConfig {
    fn default() -> Self {
        Self {
            hidden_size: 1024,
            num_layers: 5,
            num_q_heads: 16,
            num_kv_heads: 8,
            head_dim: 128,
            intermediate_size: 3072,
            rope_theta: 1.0e6,
            rms_eps: 1e-6,
        }
    }
}

impl MicrodecoderConfig {
    /// Query projection width.
    #[must_use]
    pub const fn q_width(&self) -> usize {
        self.num_q_heads * self.head_dim
    }

    /// Key/value projection width.
    #[must_use]
    pub const fn kv_width(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    /// Query heads sharing one KV head.
    #[must_use]
    pub const fn q_per_kv(&self) -> usize {
        self.num_q_heads / self.num_kv_heads
    }
}

/// Which table a position's embedding comes from, and which head scores it.
///
/// Returned by [`position_role`] so the index map is a value the tests can assert on rather than
/// control flow buried in a loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PositionRole {
    /// Position 0: the talker's hidden state conditions the frame and is never scored.
    Conditioning,
    /// Position 1: embed `c0` with the **talker's** table, score with `lm_head[0]`.
    PrimaryCodeEmbedding {
        /// Head index that scores this position.
        head: usize,
    },
    /// Positions 2..=15: embed `c_{p-1}` with `codec_embedding[p - 2]`, score with `lm_head[p - 1]`.
    ResidualEmbedding {
        /// Per-depth embedding table index.
        table: usize,
        /// Head index that scores this position.
        head: usize,
    },
}

/// The role of one position in the 16-position frame.
///
/// # Panics
///
/// Panics when `position` is outside the frame.
#[must_use]
pub fn position_role(position: usize) -> PositionRole {
    assert!(
        position < FRAME_POSITIONS,
        "position {position} is outside the {FRAME_POSITIONS}-position frame"
    );
    match position {
        0 => PositionRole::Conditioning,
        // Position 1 IS scored, by head 0, and its embedding is the TALKER's table.
        1 => PositionRole::PrimaryCodeEmbedding { head: 0 },
        p => PositionRole::ResidualEmbedding {
            table: p - 2,
            head: p - 1,
        },
    }
}

/// Root-mean-square normalization, weight-only, epsilon inside the square root.
///
/// # Panics
///
/// Panics when `x` and `weight` differ in length.
#[must_use]
fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), weight.len(), "rms_norm weight width mismatch");
    // Delegate to the single-source kernel so the canonical gate applies
    // identically to the talker path (frankentts-uuac).
    let mut out = vec![0.0_f32; x.len()];
    ftts_kernels::f32ref::rms_norm(x, weight, eps, 1, x.len(), &mut out);
    out
}

/// SiLU: `x * sigmoid(x)`.
fn silu(x: f32) -> f32 {
    // Single-source canonical-aware SiLU (frankentts-uuac).
    let mut slot = [x];
    ftts_kernels::f32ref::silu_in_place(&mut slot);
    slot[0]
}

/// Row-major `[out, in]` matrix-vector product, matching `nn.Linear.weight`.
///
/// # Panics
///
/// Panics when `weight` is not `out.len() * x.len()` elements.
fn matvec(weight: &[f32], x: &[f32], out: &mut [f32]) {
    assert_eq!(
        weight.len(),
        out.len() * x.len(),
        "matvec shape mismatch: {} for [{}, {}]",
        weight.len(),
        out.len(),
        x.len()
    );
    for (o, slot) in out.iter_mut().enumerate() {
        let row = &weight[o * x.len()..(o + 1) * x.len()];
        *slot = row.iter().zip(x.iter()).map(|(w, v)| w * v).sum();
    }
}

/// Plain RoPE over 16 positions — the microdecoder's own table.
///
/// Deliberately a distinct type from the talker's mRoPE table and the codec's theta-10000 table.
/// Three rotary schemes coexist in this model and crossing them is a silent correctness failure.
#[derive(Clone, Debug)]
pub struct RopeTable {
    head_dim: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RopeTable {
    /// Builds the 16-position table.
    ///
    /// # Panics
    ///
    /// Panics when `head_dim` is odd.
    #[must_use]
    pub fn new(config: &MicrodecoderConfig) -> Self {
        assert!(
            config.head_dim.is_multiple_of(2),
            "head_dim must be even for RoPE"
        );
        let half = config.head_dim / 2;
        let mut cos = vec![0.0_f32; FRAME_POSITIONS * config.head_dim];
        let mut sin = vec![0.0_f32; FRAME_POSITIONS * config.head_dim];
        for position in 0..FRAME_POSITIONS {
            for i in 0..half {
                let angle = if ftts_kernels::f32ref::canonical_norm_requested() {
                    let inv_freq = ftts_kernels::f32ref::canonical_rope_inv_freq(
                        config.rope_theta,
                        i,
                        config.head_dim,
                    );
                    position as f32 * inv_freq
                } else {
                    let freq = 1.0
                        / config
                            .rope_theta
                            .powf(2.0 * i as f32 / config.head_dim as f32);
                    position as f32 * freq
                };
                let base = position * config.head_dim;
                // `cat(freqs, freqs)`: the second half repeats the first.
                let (s_v, c_v) = if ftts_kernels::f32ref::canonical_norm_requested() {
                    ftts_kernels::f32ref::canonical_sin_cos_f32(angle)
                } else {
                    (angle.sin(), angle.cos())
                };
                cos[base + i] = c_v;
                cos[base + i + half] = c_v;
                sin[base + i] = s_v;
                sin[base + i + half] = s_v;
            }
        }
        Self {
            head_dim: config.head_dim,
            cos,
            sin,
        }
    }

    /// The `cos`/`sin` row for one position, each `head_dim` wide.
    ///
    /// Exposed so a parity test can feed the ORACLE's own `position_embeddings` through the same
    /// layer code, which separates "is our rotary table right" from "is our layer math right".
    ///
    /// # Panics
    ///
    /// Panics when `position` is outside the frame.
    #[must_use]
    pub fn row(&self, position: usize) -> (&[f32], &[f32]) {
        assert!(position < FRAME_POSITIONS, "position outside the frame");
        let span = position * self.head_dim..(position + 1) * self.head_dim;
        (&self.cos[span.clone()], &self.sin[span])
    }

    /// Applies `x = x * cos + rotate_half(x) * sin` for one head at one position.
    ///
    /// # Panics
    ///
    /// Panics when `x` is not one head wide or `position` is outside the frame.
    pub fn apply(&self, x: &mut [f32], position: usize) {
        let (cos, sin) = self.row(position);
        apply_rope_row(x, cos, sin);
    }
}

/// Applies `x = x * cos + rotate_half(x) * sin` for one head, with explicit rotary rows.
///
/// `rotate_half` is the half-split convention (`[-x2, x1]`), not pairwise interleaving.
///
/// # Panics
///
/// Panics when `x`, `cos`, and `sin` do not all have the same even length.
pub fn apply_rope_row(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    assert_eq!(x.len(), cos.len(), "rope cos width mismatch");
    assert_eq!(x.len(), sin.len(), "rope sin width mismatch");
    assert!(x.len().is_multiple_of(2), "head width must be even");
    let half = x.len() / 2;
    for i in 0..half {
        let x0 = x[i];
        let x1 = x[i + half];
        x[i] = x0 * cos[i] - x1 * sin[i];
        x[i + half] = x1 * cos[i + half] + x0 * sin[i + half];
    }
}

/// One microdecoder layer's weights, all bias-free.
#[derive(Clone, Copy, Debug)]
pub struct LayerWeights<'a> {
    /// Pre-attention RMSNorm weight, `[hidden]`.
    pub input_norm: &'a [f32],
    /// Query projection, `[q_width, hidden]`.
    pub q_proj: &'a [f32],
    /// Key projection, `[kv_width, hidden]`.
    pub k_proj: &'a [f32],
    /// Value projection, `[kv_width, hidden]`.
    pub v_proj: &'a [f32],
    /// QK-Norm weight for queries, `[head_dim]`.
    pub q_norm: &'a [f32],
    /// QK-Norm weight for keys, `[head_dim]`.
    pub k_norm: &'a [f32],
    /// Output projection, `[hidden, q_width]`.
    pub o_proj: &'a [f32],
    /// Pre-MLP RMSNorm weight, `[hidden]`.
    pub post_attention_norm: &'a [f32],
    /// SwiGLU gate projection, `[intermediate, hidden]`.
    pub gate_proj: &'a [f32],
    /// SwiGLU up projection, `[intermediate, hidden]`.
    pub up_proj: &'a [f32],
    /// SwiGLU down projection, `[hidden, intermediate]`.
    pub down_proj: &'a [f32],
}

/// Per-frame key/value state, head-major, reset at every frame boundary.
#[derive(Clone, Debug)]
pub struct FrameKvState {
    num_kv_heads: usize,
    head_dim: usize,
    len: usize,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl FrameKvState {
    /// Allocates state sized for one frame.
    #[must_use]
    pub fn new(config: &MicrodecoderConfig) -> Self {
        let capacity = FRAME_POSITIONS * config.head_dim;
        Self {
            num_kv_heads: config.num_kv_heads,
            head_dim: config.head_dim,
            len: 0,
            keys: (0..config.num_kv_heads)
                .map(|_| Vec::with_capacity(capacity))
                .collect(),
            values: (0..config.num_kv_heads)
                .map(|_| Vec::with_capacity(capacity))
                .collect(),
        }
    }

    /// Cached positions in the current frame.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the frame has no cached positions.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Drops every cached position, keeping allocations.
    ///
    /// **Called at every frame boundary.** Frame *N* seeing frame *N-1*'s keys is a silent
    /// correctness failure that degrades slowly rather than crashing.
    pub fn reset(&mut self) {
        self.truncate(0);
    }

    fn truncate(&mut self, positions: usize) {
        assert!(positions <= self.len);
        for head in 0..self.num_kv_heads {
            self.keys[head].truncate(positions * self.head_dim);
            self.values[head].truncate(positions * self.head_dim);
        }
        self.len = positions;
    }

    fn push(&mut self, key: &[f32], value: &[f32]) {
        let width = self.num_kv_heads * self.head_dim;
        assert_eq!(key.len(), width, "kv key width mismatch");
        assert_eq!(value.len(), width, "kv value width mismatch");
        for head in 0..self.num_kv_heads {
            let span = head * self.head_dim..(head + 1) * self.head_dim;
            self.keys[head].extend_from_slice(&key[span.clone()]);
            self.values[head].extend_from_slice(&value[span]);
        }
        self.len += 1;
    }
}

/// Per-layer KV state for one frame.
///
/// **Each layer keeps its own keys and values.** Sharing one buffer across the five layers is a
/// bug that does not crash: every layer would attend over its predecessors' keys, the cache would
/// grow by `layers * positions`, and the audio would merely be wrong.
/// `the_loop_leaves_exactly_one_frame_cached_per_layer` pins this.
#[derive(Clone, Debug)]
pub struct FrameState {
    layers: Vec<FrameKvState>,
}

impl FrameState {
    /// Allocates one cache per layer.
    #[must_use]
    pub fn new(config: &MicrodecoderConfig) -> Self {
        Self {
            layers: (0..config.num_layers)
                .map(|_| FrameKvState::new(config))
                .collect(),
        }
    }

    /// Clears every layer's cache. Called at each frame boundary.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.reset();
        }
    }

    /// Cached positions in one layer.
    #[must_use]
    pub fn len(&self, layer: usize) -> usize {
        self.layers[layer].len()
    }

    /// Whether a layer has nothing cached.
    #[must_use]
    pub fn is_empty(&self, layer: usize) -> bool {
        self.layers[layer].is_empty()
    }

    /// Number of layers this state covers.
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }
}

/// Runs one layer over a single position, appending to the frame's KV state.
///
/// The 16×16 causal mask is expressed structurally: a position attends to the cache as it stands
/// after its own key/value are appended, which is exactly the lower-triangular row.
///
/// # Panics
///
/// Panics on any shape mismatch against `config`.
pub fn layer_step(
    config: &MicrodecoderConfig,
    rope: &RopeTable,
    weights: &LayerWeights<'_>,
    hidden: &[f32],
    position: usize,
    state: &mut FrameKvState,
) -> Vec<f32> {
    let (cos, sin) = rope.row(position);
    layer_step_with_rotary(config, weights, cos, sin, hidden, state)
}

/// [`layer_step`] with the rotary rows supplied explicitly rather than from a [`RopeTable`].
///
/// The position is implied by the state: this element attends to the cache as it stands after its
/// own key/value are appended, which is exactly the causal row.
///
/// # Panics
///
/// Panics on any shape mismatch against `config`.
pub fn layer_step_with_rotary(
    config: &MicrodecoderConfig,
    weights: &LayerWeights<'_>,
    cos: &[f32],
    sin: &[f32],
    hidden: &[f32],
    state: &mut FrameKvState,
) -> Vec<f32> {
    let normed = rms_norm(hidden, weights.input_norm, config.rms_eps);

    let mut q = vec![0.0_f32; config.q_width()];
    let mut k = vec![0.0_f32; config.kv_width()];
    let mut v = vec![0.0_f32; config.kv_width()];
    matvec(weights.q_proj, &normed, &mut q);
    matvec(weights.k_proj, &normed, &mut k);
    matvec(weights.v_proj, &normed, &mut v);

    // QK-Norm per head over head_dim, then plain RoPE. Values are never normalized or rotated.
    for head in 0..config.num_q_heads {
        let span = head * config.head_dim..(head + 1) * config.head_dim;
        let normed_head = rms_norm(&q[span.clone()], weights.q_norm, config.rms_eps);
        q[span.clone()].copy_from_slice(&normed_head);
        apply_rope_row(&mut q[span], cos, sin);
    }
    for head in 0..config.num_kv_heads {
        let span = head * config.head_dim..(head + 1) * config.head_dim;
        let normed_head = rms_norm(&k[span.clone()], weights.k_norm, config.rms_eps);
        k[span.clone()].copy_from_slice(&normed_head);
        apply_rope_row(&mut k[span], cos, sin);
    }

    state.push(&k, &v);

    // One definition of the attention reduction, shared with the q8 and blocked schedules —
    // a drifting private copy here would silently desynchronize the f32 authority from the
    // routes whose bit-identity proofs cite it.
    let mut context = vec![0.0_f32; config.q_width()];
    let mut scores_buf = Vec::new();
    attend_one_position(config, &q, state, &mut context, &mut scores_buf);

    let mut attn_out = vec![0.0_f32; config.hidden_size];
    matvec(weights.o_proj, &context, &mut attn_out);
    let residual: Vec<f32> = hidden
        .iter()
        .zip(attn_out.iter())
        .map(|(h, a)| h + a)
        .collect();

    let normed = rms_norm(&residual, weights.post_attention_norm, config.rms_eps);
    let mut gate = vec![0.0_f32; config.intermediate_size];
    let mut up = vec![0.0_f32; config.intermediate_size];
    matvec(weights.gate_proj, &normed, &mut gate);
    matvec(weights.up_proj, &normed, &mut up);
    for (g, u) in gate.iter_mut().zip(up.iter()) {
        *g = silu(*g) * u;
    }
    let mut mlp_out = vec![0.0_f32; config.hidden_size];
    matvec(weights.down_proj, &gate, &mut mlp_out);

    residual
        .iter()
        .zip(mlp_out.iter())
        .map(|(r, m)| r + m)
        .collect()
}

/// One microdecoder layer's seven projections, quantized W8 per-output-channel symmetric.
///
/// Phase-2 staged lever 2b: the body GEMMs only. Per-depth embeddings, per-depth heads, all
/// norms, rotary, and attention stay f32 — the heads are a separately gated lever, and the
/// embeddings are gathers, not GEMMs.
#[derive(Clone, Debug)]
pub struct MicroLayerQuant {
    /// Fused Q‖K‖V projection, `[q_width + 2 * kv_width, hidden]` — one dispatch, per-row
    /// scales unchanged, byte-identical to the split form.
    pub qkv: QuantizedMatrix,
    /// Output projection, `[hidden, q_width]`.
    pub o_proj: QuantizedMatrix,
    /// Fused SwiGLU gate‖up projection, `[2 * intermediate, hidden]`.
    pub gate_up: QuantizedMatrix,
    /// SwiGLU down projection, `[hidden, intermediate]`.
    pub down_proj: QuantizedMatrix,
}

impl MicroLayerQuant {
    /// Quantizes one layer's projections with the canonical symmetric Q8 recipe.
    #[must_use]
    pub fn quantize(config: &MicrodecoderConfig, weights: &LayerWeights<'_>) -> Self {
        let hidden = config.hidden_size;
        let q = QuantizedMatrix::quantize(weights.q_proj, config.q_width(), hidden);
        let k = QuantizedMatrix::quantize(weights.k_proj, config.kv_width(), hidden);
        let v = QuantizedMatrix::quantize(weights.v_proj, config.kv_width(), hidden);
        let gate = QuantizedMatrix::quantize(weights.gate_proj, config.intermediate_size, hidden);
        let up = QuantizedMatrix::quantize(weights.up_proj, config.intermediate_size, hidden);
        Self {
            qkv: QuantizedMatrix::concat_rows(&[&q, &k, &v]),
            o_proj: QuantizedMatrix::quantize(weights.o_proj, hidden, config.q_width()),
            gate_up: QuantizedMatrix::concat_rows(&[&gate, &up]),
            down_proj: QuantizedMatrix::quantize(
                weights.down_proj,
                hidden,
                config.intermediate_size,
            ),
        }
    }
}

/// Reusable buffers for [`layer_step_q8`], one set per thread.
///
/// The q8 layer step runs 75 times per frame; without reuse each call makes ~8 short-lived
/// allocations. Buffer reuse changes no arithmetic — every buffer is fully overwritten (or
/// explicitly cleared) before it is read.
struct MicroStepScratch {
    normed: Vec<f32>,
    qkv: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    context: Vec<f32>,
    attn_out: Vec<f32>,
    residual: Vec<f32>,
    gate_up: Vec<f32>,
    mlp_out: Vec<f32>,
    scores: Vec<f32>,
    attn_scores: Vec<f32>,
}

impl MicroStepScratch {
    const fn new() -> Self {
        Self {
            normed: Vec::new(),
            qkv: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            context: Vec::new(),
            attn_out: Vec::new(),
            residual: Vec::new(),
            gate_up: Vec::new(),
            mlp_out: Vec::new(),
            scores: Vec::new(),
            attn_scores: Vec::new(),
        }
    }
}

thread_local! {
    static MICRO_STEP_SCRATCH: std::cell::RefCell<MicroStepScratch> =
        const { std::cell::RefCell::new(MicroStepScratch::new()) };
}

fn resize_filled(buffer: &mut Vec<f32>, len: usize) {
    buffer.clear();
    buffer.resize(len, 0.0);
}

/// [`layer_step_with_rotary`] with the seven projections running W8A8 int8.
///
/// Norms, QK-Norm, rotary, attention, and residual adds are byte-for-byte the f32 reference's
/// arithmetic; only the projection matmuls differ.
///
/// # Panics
///
/// Panics on any shape mismatch against `config`.
#[allow(clippy::too_many_arguments)]
pub fn layer_step_q8(
    config: &MicrodecoderConfig,
    weights: &LayerWeights<'_>,
    quant: &MicroLayerQuant,
    cos: &[f32],
    sin: &[f32],
    hidden: &[f32],
    state: &mut FrameKvState,
    mode: QuantLinearMode,
) -> Vec<f32> {
    let mut owned = vec![0.0_f32; config.hidden_size];
    layer_step_q8_into(
        config, weights, quant, cos, sin, hidden, state, mode, &mut owned,
    );
    owned
}

/// The [`layer_step_q8`] body writing the layer output into a caller buffer —
/// the zero-allocation form the ResidualCodeDecoder engine consumes. Same ops,
/// same order: bit-identical to the allocating form.
///
/// # Panics
///
/// Panics on the same shape mismatches as [`layer_step_q8`].
#[allow(clippy::too_many_arguments)]
pub fn layer_step_q8_into(
    config: &MicrodecoderConfig,
    weights: &LayerWeights<'_>,
    quant: &MicroLayerQuant,
    cos: &[f32],
    sin: &[f32],
    hidden: &[f32],
    state: &mut FrameKvState,
    mode: QuantLinearMode,
    out: &mut [f32],
) {
    MICRO_STEP_SCRATCH.with(|scratch| {
        let scratch = &mut *scratch.borrow_mut();
        let (q_width, kv_width) = (config.q_width(), config.kv_width());

        resize_filled(&mut scratch.normed, hidden.len());
        rms_norm_into(
            hidden,
            weights.input_norm,
            config.rms_eps,
            &mut scratch.normed,
        );

        // Single position: the fused Q‖K‖V output row splits into the role buffers without a
        // second pass over memory beyond these copies.
        resize_filled(&mut scratch.qkv, q_width + 2 * kv_width);
        quant_linear(mode, &scratch.normed, &quant.qkv, None, 1, &mut scratch.qkv);
        scratch.q.clear();
        scratch.q.extend_from_slice(&scratch.qkv[..q_width]);
        scratch.k.clear();
        scratch
            .k
            .extend_from_slice(&scratch.qkv[q_width..q_width + kv_width]);
        // `v` reuses the tail of `qkv` in place: nothing below mutates it before the push.
        let v = &scratch.qkv[q_width + kv_width..];

        for head in 0..config.num_q_heads {
            let span = head * config.head_dim..(head + 1) * config.head_dim;
            resize_filled(&mut scratch.scores, config.head_dim);
            rms_norm_into(
                &scratch.q[span.clone()],
                weights.q_norm,
                config.rms_eps,
                &mut scratch.scores,
            );
            scratch.q[span.clone()].copy_from_slice(&scratch.scores);
            apply_rope_row(&mut scratch.q[span], cos, sin);
        }
        for head in 0..config.num_kv_heads {
            let span = head * config.head_dim..(head + 1) * config.head_dim;
            resize_filled(&mut scratch.scores, config.head_dim);
            rms_norm_into(
                &scratch.k[span.clone()],
                weights.k_norm,
                config.rms_eps,
                &mut scratch.scores,
            );
            scratch.k[span.clone()].copy_from_slice(&scratch.scores);
            apply_rope_row(&mut scratch.k[span], cos, sin);
        }

        state.push(&scratch.k, v);

        resize_filled(&mut scratch.context, q_width);
        attend_one_position(
            config,
            &scratch.q,
            state,
            &mut scratch.context,
            &mut scratch.attn_scores,
        );

        resize_filled(&mut scratch.attn_out, config.hidden_size);
        quant_linear(
            mode,
            &scratch.context,
            &quant.o_proj,
            None,
            1,
            &mut scratch.attn_out,
        );
        scratch.residual.clear();
        scratch.residual.extend(
            hidden
                .iter()
                .zip(scratch.attn_out.iter())
                .map(|(h, a)| h + a),
        );

        resize_filled(&mut scratch.normed, scratch.residual.len());
        rms_norm_into(
            &scratch.residual,
            weights.post_attention_norm,
            config.rms_eps,
            &mut scratch.normed,
        );
        resize_filled(&mut scratch.gate_up, 2 * config.intermediate_size);
        quant_linear(
            mode,
            &scratch.normed,
            &quant.gate_up,
            None,
            1,
            &mut scratch.gate_up,
        );
        let (gate, up) = scratch.gate_up.split_at_mut(config.intermediate_size);
        for (g, u) in gate.iter_mut().zip(up.iter()) {
            *g = silu(*g) * u;
        }
        resize_filled(&mut scratch.mlp_out, config.hidden_size);
        let gate = &scratch.gate_up[..config.intermediate_size];
        quant_linear(mode, gate, &quant.down_proj, None, 1, &mut scratch.mlp_out);

        for ((slot, &r), &m) in out
            .iter_mut()
            .zip(scratch.residual.iter())
            .zip(scratch.mlp_out.iter())
        {
            *slot = r + m;
        }
    })
}

/// Normalize one row under the same arithmetic policy as the verifier. Keeping
/// private f32 reductions here made strict sequential decoding and speculative
/// verification disagree before the first quantized projection.
fn rms_norm_into(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    ftts_kernels::f32ref::rms_norm(x, weight, eps, 1, x.len(), out);
}

/// [`layer_step_q8`] over all [`FRAME_POSITIONS`] positions with the four projections hoisted
/// into single `m = FRAME_POSITIONS` dispatches.
///
/// This is the packed seq-16 kernel the FrankenMTP verifier was written against: the sequential
/// decoder reads each layer's 15.7 MB of int8 body weights once per residual depth, fifteen times
/// per frame; this reads them once. Only the *schedule* changes — every projection is the same
/// `quant_linear` over the same `QuantizedMatrix`, and the norms, QK-Norm, rotary, and causal
/// attention still run per position in position order against the same [`FrameKvState`].
///
/// **Bit-identity is by construction, not by measurement.** `linear_q8_dynamic` quantizes each
/// row of `x` independently (its own `quantize_row_q8` scale) and accumulates each output element
/// in i32, so one `m = 16` dispatch is byte-for-byte sixteen `m = 1` dispatches. Batching cannot
/// perturb the arithmetic, which is why this is a pure schedule change rather than a numerics
/// lever. `microdecoder_block_matches_sequential_q8` is the standing proof.
///
/// `hidden` is `[FRAME_POSITIONS, hidden_size]` row-major; the return has the same shape.
///
/// # Panics
///
/// Panics when `hidden` is not exactly `FRAME_POSITIONS * config.hidden_size` long.
#[must_use]
pub fn layer_block_q8(
    config: &MicrodecoderConfig,
    weights: &LayerWeights<'_>,
    quant: &MicroLayerQuant,
    rope: &RopeTable,
    hidden: &[f32],
    mode: QuantLinearMode,
) -> Vec<f32> {
    layer_block_q8_cached(
        config,
        weights,
        quant,
        rope,
        hidden,
        mode,
        &mut FrameKvState::new(config),
    )
}

fn layer_block_q8_cached(
    config: &MicrodecoderConfig,
    weights: &LayerWeights<'_>,
    quant: &MicroLayerQuant,
    rope: &RopeTable,
    hidden: &[f32],
    mode: QuantLinearMode,
    state: &mut FrameKvState,
) -> Vec<f32> {
    debug_assert!(state.is_empty());
    let width = config.hidden_size;
    assert_eq!(
        hidden.len(),
        FRAME_POSITIONS * width,
        "block input must be [{FRAME_POSITIONS}, {width}]"
    );
    let (q_width, kv_width) = (config.q_width(), config.kv_width());
    let qkv_width = q_width + 2 * kv_width;

    // Hoisted dispatch 1 of 4: Q‖K‖V for every position in one pass over the fused matrix.
    let mut normed = vec![0.0_f32; hidden.len()];
    ftts_kernels::f32ref::rms_norm(
        hidden,
        weights.input_norm,
        config.rms_eps,
        FRAME_POSITIONS,
        width,
        &mut normed,
    );
    let mut qkv = vec![0.0_f32; FRAME_POSITIONS * qkv_width];
    quant_linear(mode, &normed, &quant.qkv, None, FRAME_POSITIONS, &mut qkv);

    // Per-position work: QK-Norm, rotary, and causal attention stay in position order against a
    // single frame cache, so the reduction order the reference defines is preserved exactly.
    let mut context = vec![0.0_f32; FRAME_POSITIONS * q_width];
    let mut normed_head = vec![0.0_f32; config.head_dim];
    let mut scores = Vec::with_capacity(FRAME_POSITIONS);
    for (position, row) in qkv.chunks_exact_mut(qkv_width).enumerate() {
        let (q, kv) = row.split_at_mut(q_width);
        let (k, v) = kv.split_at_mut(kv_width);
        let (cos, sin) = rope.row(position);
        for (heads, weight) in [(&mut *q, weights.q_norm), (&mut *k, weights.k_norm)] {
            for head in heads.chunks_exact_mut(config.head_dim) {
                rms_norm_into(head, weight, config.rms_eps, &mut normed_head);
                head.copy_from_slice(&normed_head);
                apply_rope_row(head, cos, sin);
            }
        }
        state.push(k, v);

        let out = &mut context[position * q_width..(position + 1) * q_width];
        attend_one_position(config, q, state, out, &mut scores);
    }

    // Hoisted dispatches 2, 3 and 4: output projection, fused SwiGLU gate‖up, and down.
    let mut attn_out = vec![0.0_f32; FRAME_POSITIONS * width];
    quant_linear(
        mode,
        &context,
        &quant.o_proj,
        None,
        FRAME_POSITIONS,
        &mut attn_out,
    );
    let residual: Vec<f32> = hidden
        .iter()
        .zip(attn_out.iter())
        .map(|(h, a)| h + a)
        .collect();

    ftts_kernels::f32ref::rms_norm(
        &residual,
        weights.post_attention_norm,
        config.rms_eps,
        FRAME_POSITIONS,
        width,
        &mut normed,
    );
    let mut gate_up = vec![0.0_f32; FRAME_POSITIONS * 2 * config.intermediate_size];
    quant_linear(
        mode,
        &normed,
        &quant.gate_up,
        None,
        FRAME_POSITIONS,
        &mut gate_up,
    );

    let mut activated = vec![0.0_f32; FRAME_POSITIONS * config.intermediate_size];
    for position in 0..FRAME_POSITIONS {
        let row = &gate_up[position * 2 * config.intermediate_size
            ..(position + 1) * 2 * config.intermediate_size];
        let (gate, up) = row.split_at(config.intermediate_size);
        let out = &mut activated
            [position * config.intermediate_size..(position + 1) * config.intermediate_size];
        for ((slot, g), u) in out.iter_mut().zip(gate.iter()).zip(up.iter()) {
            *slot = silu(*g) * u;
        }
    }

    let mut mlp_out = vec![0.0_f32; FRAME_POSITIONS * width];
    quant_linear(
        mode,
        &activated,
        &quant.down_proj,
        None,
        FRAME_POSITIONS,
        &mut mlp_out,
    );

    residual
        .iter()
        .zip(mlp_out.iter())
        .map(|(r, m)| r + m)
        .collect()
}

/// Grouped-query softmax attention for one query row against the frame cache.
///
/// Lifted verbatim out of [`layer_step_q8`] so the sequential and blocked schedules share one
/// definition — the reduction order here is load-bearing for their bit-identity.
fn attend_one_position(
    config: &MicrodecoderConfig,
    q: &[f32],
    state: &FrameKvState,
    context: &mut [f32],
    scores_buf: &mut Vec<f32>,
) {
    let scale = 1.0 / (config.head_dim as f32).sqrt();
    let positions = state.len();
    context.fill(0.0);
    for head in 0..config.num_q_heads {
        let kv_head = head / config.q_per_kv();
        let query = &q[head * config.head_dim..(head + 1) * config.head_dim];
        let keys = &state.keys[kv_head];
        let values = &state.values[kv_head];

        let canonical = ftts_kernels::f32ref::canonical_norm_requested();
        resize_filled(scores_buf, positions);
        for (p, score) in scores_buf.iter_mut().enumerate() {
            let key = &keys[p * config.head_dim..(p + 1) * config.head_dim];
            *score = query
                .iter()
                .zip(key.iter())
                .map(|(a, b)| a * b)
                .sum::<f32>()
                * scale;
        }
        let max = scores_buf.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0_f32;
        for score in scores_buf.iter_mut() {
            let shifted = *score - max;
            *score = if canonical {
                ftts_kernels::f32ref::canonical_exp_f32(shifted)
            } else {
                shifted.exp()
            };
            total += *score;
        }
        let out = &mut context[head * config.head_dim..(head + 1) * config.head_dim];
        for (p, weight) in scores_buf.iter().enumerate() {
            let normalized = weight / total;
            let value = &values[p * config.head_dim..(p + 1) * config.head_dim];
            for (slot, v) in out.iter_mut().zip(value.iter()) {
                *slot += normalized * v;
            }
        }
    }
}

/// The armed microdecoder quantization route: body layers, optional heads, and the op mode.
#[derive(Clone, Copy, Debug)]
pub struct MicroQuantRoute<'a> {
    /// One quantized body per layer.
    pub layers: &'a [MicroLayerQuant],
    /// Quantized per-depth heads for the int8+refine scoring path; `None` keeps heads f32.
    pub heads: Option<&'a [QuantizedMatrix]>,
    /// Which quantized linear op class the route runs.
    pub mode: QuantLinearMode,
}

/// How many candidates the refined scoring window keeps, per scored position.
///
/// The production sampler draws from its own top [`crate::sampler::TOP_K`] of the FULL
/// logit row; anything outside this window is `-inf` and unpickable. The compile-time
/// assertion below welds the two together: raising the sampler's k past this window is a
/// build error, not silent vocabulary starvation (bead frankentts-0ged).
pub const HEAD_REFINE_CANDIDATES: usize = 96;

const _: () = assert!(
    crate::sampler::TOP_K <= HEAD_REFINE_CANDIDATES,
    "the sampler's top-k must fit inside the head-refine window, or refined positions \
     become unpickable",
);

/// Scores one residual head via the int8 kernel, then rebuilds an exact-f32 logit row for
/// the top candidates.
///
/// The skill's "int8 head + top-K refine" structural lever: the 2,048-way head matvec is the
/// microdecoder's second-largest per-step cost after the body, and the sampler only ever looks
/// at the top of the row. Scoring runs W8A8 (through the worker team); the highest
/// [`HEAD_REFINE_CANDIDATES`] logits are then recomputed with the reference's own per-row
/// scalar dot, so every value the sampler can select is bit-identical to the full-f32 row.
/// Unrefined positions are `-inf` and unpickable.
///
/// `head_f32` is the widened refine source. `None` means artifact-native Q8 hydration left
/// no widened head resident: the refine source is then the stored Q8 row itself,
/// dequantized on demand — exactly the f32 matvec of the *stored* weights, so the refined
/// row stays self-consistent with the coarse pass, which scores those same bytes. It is
/// NOT bit-identical to a bf16-verbatim artifact's rows; that difference belongs to the
/// artifact recipe, not to this function.
fn score_head_refined(
    head_q8: &QuantizedMatrix,
    head_f32: Option<&[f32]>,
    normed: &[f32],
    mode: QuantLinearMode,
    logits: &mut [f32],
) {
    let mut scratch = HeadScoreScratch::default();
    score_head_refined_with_scratch(head_q8, head_f32, normed, mode, logits, &mut scratch);
}

/// Reusable storage for refined residual-head scoring. Artifact-native Q8
/// hydration deliberately elides the widened heads, so the old shipping path
/// allocated 96 temporary dequantized rows at each of 15 residual depths.
#[derive(Default, Debug)]
struct HeadScoreScratch {
    candidates: Vec<usize>,
    kept: Vec<bool>,
    dequantized: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn score_head_refined_with_scratch(
    head_q8: &QuantizedMatrix,
    head_f32: Option<&[f32]>,
    normed: &[f32],
    mode: QuantLinearMode,
    logits: &mut [f32],
    scratch: &mut HeadScoreScratch,
) {
    quant_linear(mode, normed, head_q8, None, 1, logits);
    refine_head_logits(head_q8, head_f32, normed, logits, scratch);
}

/// Replace this stream's coarse logits in place with the refined candidate row.
/// Singleton and cross-stream projections use the same candidate and dot order.
fn refine_head_logits(
    head_q8: &QuantizedMatrix,
    head_f32: Option<&[f32]>,
    normed: &[f32],
    logits: &mut [f32],
    scratch: &mut HeadScoreScratch,
) {
    let hidden = normed.len();
    let vocab = head_q8.n;
    // The f32 route's matvec asserts its geometry; this route must too, or a truncated or
    // mis-shaped head silently scores a partial vocabulary (tokens past `n` become unreachable
    // with no panic — audio degrades with nothing to point at).
    assert_eq!(
        logits.len(),
        vocab,
        "refined head must cover the full vocabulary"
    );
    if let Some(head) = head_f32 {
        assert_eq!(
            head.len(),
            vocab * hidden,
            "refined f32 head must be [vocab, hidden]"
        );
    }
    assert_eq!(
        head_q8.k, hidden,
        "refined q8 head reduction width mismatch"
    );
    select_refine_candidates(
        logits,
        HEAD_REFINE_CANDIDATES.min(vocab),
        &mut scratch.candidates,
        &mut scratch.kept,
    );

    logits.fill(f32::NEG_INFINITY);
    for &token in &scratch.candidates {
        // The reference matvec's per-row arithmetic: one left-to-right scalar dot. Against a
        // widened head the refined value is exactly that head's row value; against a
        // Q8-native head it is exactly the dequantized stored row's value — self-consistent
        // with the coarse pass either way.
        let row: &[f32] = match head_f32 {
            Some(head) => &head[token * hidden..(token + 1) * hidden],
            None => {
                resize_filled(&mut scratch.dequantized, hidden);
                let start = token * hidden;
                let scale = head_q8.scales[token];
                for (slot, &value) in scratch
                    .dequantized
                    .iter_mut()
                    .zip(&head_q8.data[start..start + hidden])
                {
                    *slot = value as f32 * scale;
                }
                &scratch.dequantized
            }
        };
        let mut sum = 0.0_f32;
        for index in 0..hidden {
            sum += row[index] * normed[index];
        }
        logits[token] = sum;
    }
}

/// The `wanted` highest coarse logits' indices — the refine candidate SET (its order is unused:
/// each candidate's logit is recomputed independently).
///
/// The set is exactly what a repeated "take the highest remaining, lowest index on a tie" scan
/// picks, i.e. the first `wanted` indices under the total order (logit descending, index
/// ascending). A partial selection under that comparator finds the same set in O(vocab) instead
/// of the scan's O(vocab × wanted) — 96 full passes over 2,048 logits at each of 15 depths per
/// frame, on the generator thread while the team idles. NaN has no place in that order, so a row
/// carrying one keeps the scan itself (its exact first-non-kept-wins behavior), never a guess.
fn select_refine_candidates(
    coarse: &[f32],
    wanted: usize,
    candidates: &mut Vec<usize>,
    kept: &mut Vec<bool>,
) {
    candidates.clear();
    if wanted == 0 {
        return;
    }
    if coarse.iter().any(|value| value.is_nan()) {
        select_refine_candidates_by_scan(coarse, wanted, candidates, kept);
        return;
    }
    candidates.extend(0..coarse.len());
    candidates.select_nth_unstable_by(wanted - 1, |&a, &b| {
        coarse[b]
            .partial_cmp(&coarse[a])
            .expect("NaN rows take the scan")
            .then(a.cmp(&b))
    });
    candidates.truncate(wanted);
}

/// The repeated-scan selection: highest remaining coarse logit, lowest index on a tie.
fn select_refine_candidates_by_scan(
    coarse: &[f32],
    wanted: usize,
    candidates: &mut Vec<usize>,
    kept: &mut Vec<bool>,
) {
    candidates.clear();
    candidates.reserve(wanted);
    kept.clear();
    kept.resize(coarse.len(), false);
    for _ in 0..wanted {
        let mut best: Option<usize> = None;
        for token in 0..coarse.len() {
            if !kept[token] && best.is_none_or(|current| coarse[token] > coarse[current]) {
                best = Some(token);
            }
        }
        let token = best.expect("vocab is non-empty");
        kept[token] = true;
        candidates.push(token);
    }
}

/// Greedy selection: the lowest index wins a tie, matching `argmax` in the reference.
///
/// # Panics
///
/// Panics on an empty slice — an empty logit row is a wiring bug, not a decode outcome.
#[must_use]
pub fn argmax(logits: &[f32]) -> usize {
    assert!(!logits.is_empty(), "argmax over an empty logit row");
    let mut best = 0_usize;
    for (index, value) in logits.iter().enumerate().skip(1) {
        if *value > logits[best] {
            best = index;
        }
    }
    best
}
/// The microdecoder's per-depth residual embedding tables (positions 2..=15).
///
/// The widened arm is the reference form: plain f32 rows. The quantized arm stores each
/// `[RESIDUAL_VOCAB, hidden]` table as per-row symmetric Q8 with one f32 scale per row —
/// the exact [`QuantizedMatrix`] layout the converter's `Q8PerOutputChannel` policy
/// writes — and dequantizes a row only when a step gathers it: fifteen 1,024-wide row
/// reads per frame against ~31 MB of widened tables held for a whole run (bead
/// frankentts-x7bt; kill-switch `FTTS_ARTIFACT_Q8=0` restores widening at hydration).
#[derive(Clone, Debug)]
pub enum ResidualEmbeddings<'a> {
    /// Widened f32 rows, one table per depth.
    Widened(Vec<&'a [f32]>),
    /// Per-row Q8 tables, one per depth, dequantized on gather.
    Quantized(&'a [QuantizedMatrix]),
}

impl ResidualEmbeddings<'_> {
    /// The number of per-depth tables.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Widened(tables) => tables.len(),
            Self::Quantized(tables) => tables.len(),
        }
    }

    /// Whether there are no tables at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Gathers one embedding row: a copy for widened tables, a scale-multiply dequantize
    /// for quantized ones. The dequantized value is exactly what the converter's canonical
    /// recipe would widen the stored byte to.
    ///
    /// # Panics
    ///
    /// Panics when `token` is outside the table or the row width disagrees with `hidden`.
    #[must_use]
    pub fn row(&self, table: usize, token: usize, hidden: usize) -> Vec<f32> {
        match self {
            Self::Widened(tables) => embedding_row(tables[table], token, hidden),
            Self::Quantized(tables) => residual_embedding_row(&tables[table], token, hidden),
        }
    }

    /// The [`Self::row`] gather writing into a caller buffer — the zero-allocation
    /// form the ResidualCodeDecoder engine consumes.
    ///
    /// # Panics
    ///
    /// Same contract as [`Self::row`].
    pub fn row_into(&self, table: usize, token: usize, hidden: usize, out: &mut [f32]) {
        match self {
            Self::Widened(tables) => {
                embedding_row_into(tables[table], token, hidden, out);
            }
            Self::Quantized(tables) => {
                residual_embedding_row_into(&tables[table], token, hidden, out);
            }
        }
    }
}

/// Dequantizes one `[hidden]` embedding row from an artifact-native per-row Q8 table.
///
/// The arithmetic is exactly the hydration widening — `i8 as f32 * row scale` — which is
/// what makes eliding the widened tables a memory decision rather than a numerics one
/// (bead frankentts-x7bt). The feedback sum and the microdecoder gather share this one
/// implementation so the two surfaces cannot drift.
///
/// # Panics
///
/// Panics when `token` is outside the table or the row width disagrees with `hidden`.
/// The [`residual_embedding_row`] dequantize writing into a caller buffer
/// (the zero-allocation form the ResidualCodeDecoder consumes).
///
/// # Panics
///
/// Same contract as [`residual_embedding_row`].
pub fn residual_embedding_row_into(
    matrix: &QuantizedMatrix,
    token: usize,
    hidden: usize,
    out: &mut [f32],
) {
    assert_eq!(matrix.k, hidden, "embedding row width mismatch");
    let start = token * hidden;
    assert!(
        start + hidden <= matrix.data.len(),
        "token {token} is outside a [{}, {hidden}] embedding table",
        matrix.n
    );
    let scale = matrix.scales[token];
    for (slot, &value) in out
        .iter_mut()
        .zip(matrix.data[start..start + hidden].iter())
    {
        *slot = value as f32 * scale;
    }
}

pub fn residual_embedding_row(matrix: &QuantizedMatrix, token: usize, hidden: usize) -> Vec<f32> {
    assert_eq!(matrix.k, hidden, "embedding row width mismatch");
    let start = token * hidden;
    assert!(
        start + hidden <= matrix.data.len(),
        "token {token} is outside a [{}, {hidden}] embedding table",
        matrix.n
    );
    let scale = matrix.scales[token];
    matrix.data[start..start + hidden]
        .iter()
        .map(|&value| value as f32 * scale)
        .collect()
}

/// Everything the 15-step loop needs, borrowed for one frame.
#[derive(Clone, Debug)]
pub struct MicrodecoderWeights<'a> {
    /// The five layers, in order.
    pub layers: &'a [LayerWeights<'a>],
    /// The **talker's** codec embedding, `[TALKER_CODEC_VOCAB, hidden]`. Position 1 only.
    pub talker_codec_embedding: &'a [f32],
    /// Per-depth embeddings, 14 tables of `[RESIDUAL_VOCAB, hidden]`, for positions 2..=15.
    pub residual_embeddings: ResidualEmbeddings<'a>,
    /// Per-depth heads, 15 tables of `[RESIDUAL_VOCAB, hidden]`.
    pub heads: &'a [&'a [f32]],
    /// Final RMSNorm weight applied before each head, `[hidden]`.
    pub final_norm: &'a [f32],
}

/// Logits from one teacher-forced FrankenMTP block verification pass.
///
/// Rows are ordered by residual depth: row `j` is `lm_head[j]` evaluated at sequence position
/// `j + 1`, and predicts `c{j + 1}`. The supplied `c15` draft id has no input position in a
/// 16-position frame; it is retained so [`accepted_greedy_prefix_len`] can compare all 15 draft
/// ids against their verifier rows.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftVerification {
    logits: Vec<Vec<f32>>,
}

impl DraftVerification {
    /// One 2,048-way logit row per residual depth, ordered `c1..=c15`.
    #[must_use]
    pub fn logits(&self) -> &[Vec<f32>] {
        &self.logits
    }

    /// The strict/greedy verifier ids, one per residual depth.
    ///
    /// # Errors
    ///
    /// Invalid or fully masked rows fail instead of manufacturing a valid codec id.
    pub fn greedy_codes(&self) -> Result<Vec<usize>, crate::sampler::SamplerError> {
        self.logits
            .iter()
            .map(|row| crate::sampler::greedy_microdecoder(row))
            .collect()
    }

    /// Number of leading draft ids accepted by strict greedy verification.
    ///
    /// Strict FrankenMTP accepts a draft id only when it equals the verifier's argmax at that
    /// depth. A mismatch invalidates the entire remaining suffix because its causal context has
    /// changed.
    ///
    /// # Errors
    ///
    /// Refuses invalid or fully masked logits in the accepted prefix or first rejected
    /// position. Later rows belong to the discarded draft context and are not inspected.
    ///
    /// # Panics
    ///
    /// Panics unless `drafted_codes` contains all 15 residual ids.
    pub fn accepted_greedy_prefix_len(
        &self,
        drafted_codes: &[usize],
    ) -> Result<usize, crate::sampler::SamplerError> {
        assert_eq!(
            drafted_codes.len(),
            RESIDUAL_DEPTHS,
            "expected {RESIDUAL_DEPTHS} drafted residual codes"
        );
        for (depth, (logits, drafted)) in self.logits.iter().zip(drafted_codes).enumerate() {
            if crate::sampler::greedy_microdecoder(logits)? != *drafted {
                // A rejected prefix changes the suffix's causal context. Its later
                // rows cannot either accept a token or fail the authoritative repair.
                return Ok(depth);
            }
        }
        Ok(self.logits.len())
    }
}

const TRANSITION_BUCKETS: usize = 64;
const EMPTY_TRANSITION_CODE: u16 = u16::MAX;

/// One bounded counter for the previous-frame residual drafter.
///
/// The draft engine intentionally uses a fixed direct-mapped sketch rather than an unbounded
/// token-pair table. Collisions only make its proposals worse; they cannot alter strict output,
/// because every proposal is checked by [`verify_frame_draft`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TransitionBucket {
    source: u16,
    target: u16,
    count: u32,
}

impl TransitionBucket {
    const EMPTY: Self = Self {
        source: EMPTY_TRANSITION_CODE,
        target: EMPTY_TRANSITION_CODE,
        count: 0,
    };
}

/// Fixed-memory drafter #1 for greedy FrankenMTP decoding.
///
/// It first proposes the prior frame's residuals. A 64-entry, direct-mapped transition sketch per
/// residual depth learns recurring `previous_frame_code -> next_frame_code` transitions as exact
/// sequential outputs arrive. The sketch is strictly a proposal source: a collision, cold start,
/// or bad guess can only cause verifier rejection and repair.
///
/// **Shipping status: unshipped, by measurement (2026-08-09).** Under the production sampler
/// (T 0.9 / top-k 50) this drafter's proposals carry ~0.01 mean per-depth acceptance
/// probability — expected accepted prefix 0.04 of 15 depths, speculative cost ≈16.6 body-read
/// units against 15.0 sequential, strictly worse — so wiring it into the sampled path is a
/// rejected lever (`docs/NEGATIVE_EVIDENCE.md`, `local-frankenmtp-sampled-drafter-v1`; do not
/// retry without a drafter measured at ≳0.6 mean per-depth acceptance). The strict-greedy
/// tier's argmax-match acceptance is a different, unmeasured number — and greedy residual
/// decode currently has no shipped caller to speculate for: production samples both levels to
/// avoid the measured silence attractor, and the greedy conformance reference must stay the
/// plain sequential loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrankenMtpDrafter {
    previous_frame: Option<[usize; RESIDUAL_DEPTHS]>,
    transitions: [[TransitionBucket; TRANSITION_BUCKETS]; RESIDUAL_DEPTHS],
    fault_injected: bool,
}

impl FrankenMtpDrafter {
    /// Starts cold; the first draft is all-zero and is expected to be verified or repaired.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            previous_frame: None,
            transitions: [[TransitionBucket::EMPTY; TRANSITION_BUCKETS]; RESIDUAL_DEPTHS],
            fault_injected: false,
        }
    }

    /// Injects a deliberately broken drafter for AF-3 reliability monitor testing.
    pub fn set_fault_injected(&mut self, fault: bool) {
        self.fault_injected = fault;
    }

    /// Proposes one residual code at each of the fifteen depths without allocating.
    #[must_use]
    pub fn draft(&self) -> [usize; RESIDUAL_DEPTHS] {
        if self.fault_injected {
            return [RESIDUAL_VOCAB - 1; RESIDUAL_DEPTHS];
        }
        let Some(previous) = self.previous_frame else {
            return [0; RESIDUAL_DEPTHS];
        };
        std::array::from_fn(|depth| {
            let source = previous[depth];
            let bucket = &self.transitions[depth][source % TRANSITION_BUCKETS];
            if usize::from(bucket.source) == source && bucket.count > 0 {
                usize::from(bucket.target)
            } else {
                source
            }
        })
    }

    /// Learns from a repaired or fully verified strict output before the next frame is drafted.
    ///
    /// # Panics
    ///
    /// Panics unless every supplied residual id is in the pinned 2,048-token vocabulary.
    pub fn observe(&mut self, codes: &[usize; RESIDUAL_DEPTHS]) {
        for (depth, &code) in codes.iter().enumerate() {
            assert!(
                code < RESIDUAL_VOCAB,
                "observed c{}={code} is outside residual vocab {RESIDUAL_VOCAB}",
                depth + 1
            );
        }
        if let Some(previous) = self.previous_frame {
            for depth in 0..RESIDUAL_DEPTHS {
                let source = previous[depth];
                let target = codes[depth];
                let bucket = &mut self.transitions[depth][source % TRANSITION_BUCKETS];
                if usize::from(bucket.source) == source && usize::from(bucket.target) == target {
                    bucket.count = bucket.count.saturating_add(1);
                } else if bucket.count == 0 {
                    *bucket = TransitionBucket {
                        source: u16::try_from(source).expect("residual source fits u16"),
                        target: u16::try_from(target).expect("residual target fits u16"),
                        count: 1,
                    };
                } else {
                    bucket.count -= 1;
                }
            }
        }
        self.previous_frame = Some(*codes);
    }

    /// Exports this drafter state to a versioned `.fttsdraft` container.
    pub fn to_draft_artifact(&self, base_model_hash: &str) -> ftts_artifacts::fttsdraft::FttsDraft {
        use ftts_artifacts::fttsdraft::{DraftHeader, DraftTensor, DrafterType, FttsDraft};
        use std::collections::BTreeMap;

        let mut metadata = BTreeMap::new();
        metadata.insert(
            "drafter_family".into(),
            "frankenmtp_v1_transition_sketch".into(),
        );
        if let Some(prev) = self.previous_frame {
            let prev_str = prev
                .iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(",");
            metadata.insert("previous_frame".into(), prev_str);
        }

        let header = DraftHeader {
            base_model_hash: base_model_hash.to_string(),
            engine_abi_version: ftts_artifacts::fttsdraft::CURRENT_ENGINE_ABI_VERSION,
            drafter_type: DrafterType::DistilledMtp,
            drafter_name: "frankenmtp-v1-drafter".to_string(),
            is_kill_switched: false,
            target_layers: (1..=RESIDUAL_DEPTHS as u32).collect(),
            metadata,
        };

        let mut data = Vec::with_capacity(RESIDUAL_DEPTHS * TRANSITION_BUCKETS * 8);
        for depth_transitions in &self.transitions {
            for bucket in depth_transitions {
                data.extend_from_slice(&bucket.source.to_le_bytes());
                data.extend_from_slice(&bucket.target.to_le_bytes());
                data.extend_from_slice(&bucket.count.to_le_bytes());
            }
        }

        let mut tensors = BTreeMap::new();
        tensors.insert(
            "transition_buckets".to_string(),
            DraftTensor {
                name: "transition_buckets".to_string(),
                rows: RESIDUAL_DEPTHS,
                cols: TRANSITION_BUCKETS * 8,
                scales: vec![1.0; RESIDUAL_DEPTHS],
                data: data.into_iter().map(|b| b as i8).collect(),
            },
        );

        FttsDraft::new(header, tensors)
    }

    /// Reconstructs this transition drafter for the caller's exact base model.
    ///
    /// Container integrity does not establish executable state: the record ids,
    /// hash-bucket positions and previous-frame metadata are validated here too.
    /// The same checks protect directly constructed public `FttsDraft` values.
    ///
    /// # Errors
    ///
    /// Rejects disabled or incompatible artifacts, other drafter families, malformed
    /// transition tensors and any residual id outside the pinned vocabulary.
    pub fn from_draft_artifact(
        artifact: &ftts_artifacts::fttsdraft::FttsDraft,
        base_model_hash: &str,
    ) -> Result<Self, ftts_artifacts::fttsdraft::DraftError> {
        use ftts_artifacts::fttsdraft::{CURRENT_ENGINE_ABI_VERSION, DraftError, DrafterType};

        artifact.verify_compatibility(base_model_hash, CURRENT_ENGINE_ABI_VERSION)?;
        if artifact.header.drafter_type != DrafterType::DistilledMtp
            || artifact
                .header
                .metadata
                .get("drafter_family")
                .map(String::as_str)
                != Some("frankenmtp_v1_transition_sketch")
            || !(1..=RESIDUAL_DEPTHS as u32).eq(artifact.header.target_layers.iter().copied())
        {
            return Err(DraftError::CorruptHeader(
                "expected the FrankenMTP v1 transition sketch over residual depths 1..=15".into(),
            ));
        }
        if artifact.tensors.len() != 1 {
            return Err(DraftError::CorruptHeader(
                "transition sketch requires exactly one transition_buckets tensor".into(),
            ));
        }

        let tensor = artifact
            .tensors
            .get("transition_buckets")
            .ok_or_else(|| DraftError::CorruptHeader("missing transition_buckets tensor".into()))?;

        if tensor.name != "transition_buckets"
            || tensor.rows != RESIDUAL_DEPTHS
            || tensor.cols != TRANSITION_BUCKETS * 8
            || tensor.data.len() != RESIDUAL_DEPTHS * TRANSITION_BUCKETS * 8
            || tensor.scales.len() != RESIDUAL_DEPTHS
            || tensor.scales.iter().any(|scale| *scale != 1.0)
        {
            return Err(DraftError::CorruptHeader(
                "invalid transition_buckets name, shape, byte count or unit scales".into(),
            ));
        }

        let mut transitions = [[TransitionBucket::EMPTY; TRANSITION_BUCKETS]; RESIDUAL_DEPTHS];

        for (depth, depth_transitions) in transitions.iter_mut().enumerate() {
            let row_offset = depth * TRANSITION_BUCKETS * 8;
            for (bucket_idx, bucket) in depth_transitions.iter_mut().enumerate() {
                let offset = row_offset + bucket_idx * 8;
                // The exact payload size above proves every eight-byte record is
                // present. These i8 values carry opaque bytes, not quantized weights.
                let bytes: [u8; 8] = std::array::from_fn(|i| tensor.data[offset + i] as u8);
                let decoded = TransitionBucket {
                    source: u16::from_le_bytes([bytes[0], bytes[1]]),
                    target: u16::from_le_bytes([bytes[2], bytes[3]]),
                    count: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
                };
                // A learned bucket may retain valid ids after its count decays to
                // zero. Only a never-used bucket carries the paired sentinel ids.
                if decoded != TransitionBucket::EMPTY
                    && (usize::from(decoded.source) >= RESIDUAL_VOCAB
                        || usize::from(decoded.target) >= RESIDUAL_VOCAB
                        || usize::from(decoded.source) % TRANSITION_BUCKETS != bucket_idx)
                {
                    return Err(DraftError::CorruptHeader(format!(
                        "invalid transition at residual depth {} bucket {bucket_idx}: source {}, target {}, count {}",
                        depth + 1,
                        decoded.source,
                        decoded.target,
                        decoded.count
                    )));
                }
                *bucket = decoded;
            }
        }

        let previous_frame = if let Some(text) = artifact.header.metadata.get("previous_frame") {
            let mut fields = text.split(',');
            let mut frame = [0; RESIDUAL_DEPTHS];
            for (depth, code) in frame.iter_mut().enumerate() {
                *code = fields
                    .next()
                    .and_then(|field| field.parse::<usize>().ok())
                    .filter(|value| *value < RESIDUAL_VOCAB)
                    .ok_or_else(|| DraftError::CorruptHeader(format!(
                        "previous_frame needs exactly 15 residual ids in 0..{RESIDUAL_VOCAB}; invalid depth {}",
                        depth + 1
                    )))?;
            }
            if fields.next().is_some() {
                return Err(DraftError::CorruptHeader(
                    "previous_frame contains more than 15 residual ids".into(),
                ));
            }
            Some(frame)
        } else {
            None
        };

        Ok(Self {
            previous_frame,
            transitions,
            fault_injected: false,
        })
    }
}

impl Default for FrankenMtpDrafter {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of one strict greedy FrankenMTP proposal, verification, and possible repair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GreedySpeculativeFrame {
    /// The drafter proposal, ordered `c1..=c15`.
    pub drafted_codes: [usize; RESIDUAL_DEPTHS],
    /// The verified strict output, ordered `c1..=c15`.
    pub codes: [usize; RESIDUAL_DEPTHS],
    /// Number of leading proposal ids accepted by the verifier.
    pub accepted_prefix_len: usize,
    /// Whether a rejection required the authoritative sequential repair path.
    pub repaired: bool,
}

/// Runs drafter #1 with strict greedy verification and an exact sequential fallback.
///
/// At the first mismatch the verifier supplies the corrected token. Each layer retains KV
/// through the position that predicted it; subsequent positions resume sequentially from the
/// corrected embedding. Invalid verification and diagnostic replay use the full sequential walk.
///
/// `route` selects the numerics for **both** verification and repair. `Some` runs the packed
/// seq-16 kernel ([`verify_frame_draft_q8`]), which is where the speculation actually pays: the
/// verifier reads each layer's int8 body once for the whole frame instead of once per residual
/// depth. `None` keeps the f32 reference schedule.
///
/// Speculation is a *scheduling* device, never a quality one: whatever the drafter proposes, the
/// emitted codes equal what the same route's sequential greedy decode would have emitted, which
/// `speculation_never_changes_the_emitted_codes` pins for both routes.
///
/// This is greedy-only by construction — acceptance compares against the verifier's argmax. The
/// production sampler (T 0.9, top-k 50) needs the sampled-mode acceptance rule
/// (`frankentts-k-oq19-sampled-rule-w4q`) before speculation can reach the shipping path — and a
/// viable drafter: the in-tree [`FrankenMtpDrafter`] measured ~0.01 mean per-depth acceptance
/// under production sampling (`local-frankenmtp-sampled-drafter-v1`,
/// `docs/NEGATIVE_EVIDENCE.md`). The native generator exposes this through the opt-in
/// `FTTS_SPEC_MTP` greedy route; this does not establish a production-sampling speedup.
///
/// # Errors
///
/// Invalid verifier logits trigger authoritative sequential repair. Invalid or fully
/// masked repair logits return an error with empty frame KV and an unchanged drafter;
/// no partial or stale codec codes are returned.
#[allow(clippy::too_many_arguments)]
pub fn decode_frame_greedy_speculative(
    config: &MicrodecoderConfig,
    rope: &RopeTable,
    weights: &MicrodecoderWeights<'_>,
    route: Option<&MicroQuantRoute<'_>>,
    state: &mut FrameState,
    drafter: &mut FrankenMtpDrafter,
    talker_hidden: &[f32],
    primary_code: usize,
) -> Result<GreedySpeculativeFrame, crate::sampler::SamplerError> {
    decode_frame_greedy_speculative_checked(
        config,
        rope,
        weights,
        route,
        state,
        drafter,
        talker_hidden,
        primary_code,
        &|| Ok::<(), std::convert::Infallible>(()),
    )
    .unwrap_or_else(|never| match never {})
}

#[allow(clippy::too_many_arguments)]
fn decode_frame_greedy_speculative_checked<E>(
    config: &MicrodecoderConfig,
    rope: &RopeTable,
    weights: &MicrodecoderWeights<'_>,
    route: Option<&MicroQuantRoute<'_>>,
    state: &mut FrameState,
    drafter: &mut FrankenMtpDrafter,
    talker_hidden: &[f32],
    primary_code: usize,
    checkpoint: &dyn Fn() -> Result<(), E>,
) -> Result<Result<GreedySpeculativeFrame, crate::sampler::SamplerError>, E> {
    let result = (|| {
        checkpoint()?;
        let drafted_codes = drafter.draft();
        let hidden = verifier_hidden_with_checkpoint(
            config,
            rope,
            weights,
            route,
            talker_hidden,
            primary_code,
            &drafted_codes,
            state,
            checkpoint,
        )?;
        let heads = route.and_then(|route| route.heads.map(|heads| (heads, route.mode)));
        // A head at position p reads inputs only through p. Its corrected code is
        // therefore authoritative; its *embedding* first changes KV at position p+1.
        // Stop reading the draft's head weights once their causal context is stale.
        let mut prefix = Vec::with_capacity(RESIDUAL_DEPTHS);
        let mut accepted_prefix_len = 0;
        for (logits, &drafted) in
            score_frame_heads(config, weights, heads, &hidden).zip(&drafted_codes)
        {
            checkpoint()?;
            let Ok(code) = crate::sampler::greedy_microdecoder(&logits) else {
                // Invalid verification still requires a complete checked replay.
                prefix.clear();
                accepted_prefix_len = 0;
                break;
            };
            prefix.push(code);
            if code != drafted {
                break;
            }
            accepted_prefix_len += 1;
        }
        let repaired = accepted_prefix_len != RESIDUAL_DEPTHS;
        if repaired && (crate::taps::taps_active() || spec_probe_enabled()) {
            // The diagnostic streams describe a complete sequential repair.
            prefix.clear();
        }
        let mut failure = None;
        if prefix.len() < RESIDUAL_DEPTHS {
            prefix = decode_frame_with_selector_inner_with_checkpoint(
                config,
                rope,
                weights,
                route,
                state,
                talker_hidden,
                primary_code,
                prefix,
                |logits| match crate::sampler::greedy_microdecoder(logits) {
                    Ok(code) => code,
                    Err(error) => {
                        failure.get_or_insert(error);
                        0
                    }
                },
                checkpoint,
            )?;
        }
        state.reset();
        if let Some(error) = failure {
            return Ok(Err(error));
        }
        let codes = prefix
            .try_into()
            .expect("checked repair emits fifteen residual codes");
        checkpoint()?;
        drafter.observe(&codes);
        if spec_probe_enabled() {
            eprintln!(
                "{{\"probe\":\"frankenmtp_greedy\",\"accepted_prefix\":{accepted_prefix_len},\"full_accept\":{},\"repaired\":{repaired}}}",
                accepted_prefix_len == RESIDUAL_DEPTHS
            );
        }
        Ok(Ok(GreedySpeculativeFrame {
            drafted_codes,
            codes,
            accepted_prefix_len,
            repaired,
        }))
    })();
    state.reset();
    result
}

/// Reads one row of a row-major `[vocab, hidden]` embedding table.
///
/// # Panics
///
/// Panics when `token` is outside the table.
fn embedding_row_into(table: &[f32], token: usize, hidden: usize, out: &mut [f32]) {
    let start = token * hidden;
    out.copy_from_slice(&table[start..start + hidden]);
}

fn embedding_row(table: &[f32], token: usize, hidden: usize) -> Vec<f32> {
    let start = token * hidden;
    assert!(
        start + hidden <= table.len(),
        "token {token} is outside a [{}, {hidden}] embedding table",
        table.len() / hidden
    );
    table[start..start + hidden].to_vec()
}

fn assert_frame_shapes(
    config: &MicrodecoderConfig,
    weights: &MicrodecoderWeights<'_>,
    talker_hidden: &[f32],
) {
    assert_eq!(
        weights.layers.len(),
        config.num_layers,
        "expected {} microdecoder layers",
        config.num_layers
    );
    assert_eq!(
        weights.heads.len(),
        RESIDUAL_DEPTHS,
        "expected {RESIDUAL_DEPTHS} per-depth heads"
    );
    assert_eq!(
        weights.residual_embeddings.len(),
        RESIDUAL_DEPTHS - 1,
        "expected {} per-depth embedding tables (positions 2..=15)",
        RESIDUAL_DEPTHS - 1
    );
    assert_eq!(
        talker_hidden.len(),
        config.hidden_size,
        "talker hidden width mismatch"
    );
}

/// Verifies one drafted residual block through the 16-position causal microdecoder forward.
///
/// This is the scalar reference schedule for the seq-16 FrankenMTP verifier: inputs are prepared
/// for all positions, then each of the five shared body layers consumes positions 0 through 15
/// under a fresh lower-triangular KV cache. It deliberately calls the same scalar layer primitive
/// as [`decode_frame_greedy`], preserving its reduction order while a later packed kernel replaces
/// this implementation. It is therefore a correctness seam, not a performance claim.
///
/// `drafted_codes` is the drafter's proposed `c1..=c15`. Position 0 is the frozen talker hidden
/// state; position 1 embeds `c0` using the talker's table; positions 2 through 15 embed drafted
/// `c1..=c14` through their own residual tables. Every position 1 through 15 is scored by its own
/// residual head. `c15` is not embedded because no position follows it, but its verifier row is
/// still returned and participates in acceptance.
///
/// # Panics
///
/// Panics when the draft is not exactly 15 codes, when weight-table counts differ from the pinned
/// geometry, or on any tensor shape or token-range mismatch.
#[must_use]
pub fn verify_frame_draft(
    config: &MicrodecoderConfig,
    rope: &RopeTable,
    weights: &MicrodecoderWeights<'_>,
    talker_hidden: &[f32],
    primary_code: usize,
    drafted_codes: &[usize],
) -> DraftVerification {
    let hidden = verifier_hidden(
        config,
        rope,
        weights,
        None,
        talker_hidden,
        primary_code,
        drafted_codes,
        &mut FrameState::new(config),
    );
    DraftVerification {
        logits: score_frame_heads(config, weights, None, &hidden).collect(),
    }
}

/// [`verify_frame_draft`] on the quantized route, with each layer running the packed seq-16
/// kernel instead of a per-position loop.
///
/// This is where FrankenMTP's speedup actually lives. The scalar verifier is a correctness seam:
/// it walks 16 positions through `layer_step`, so it re-reads each layer's weights once per
/// position and costs *more* than the sequential decode it replaces. Routing the five layers
/// through [`layer_block_q8`] collapses that to one pass over the body per frame — the 1.18 GB
/// of per-frame int8 weight traffic the microdecoder spends re-reading its 78.7 MB body fifteen
/// times becomes 78.7 MB read once.
///
/// Head scoring mirrors [`decode_frame_with_selector_q8`] exactly: quantized heads take the
/// int8+top-K-refine path, `None` keeps the reference f32 matvec, so a draft verified here is
/// scored the same way the sequential decoder would score it.
///
/// # Panics
///
/// Panics when the route does not carry every layer, when the draft is not exactly
/// [`RESIDUAL_DEPTHS`] codes, or on any shape or token-range mismatch.
#[must_use]
pub fn verify_frame_draft_q8(
    config: &MicrodecoderConfig,
    rope: &RopeTable,
    weights: &MicrodecoderWeights<'_>,
    route: &MicroQuantRoute<'_>,
    talker_hidden: &[f32],
    primary_code: usize,
    drafted_codes: &[usize],
) -> DraftVerification {
    let hidden = verifier_hidden(
        config,
        rope,
        weights,
        Some(route),
        talker_hidden,
        primary_code,
        drafted_codes,
        &mut FrameState::new(config),
    );
    DraftVerification {
        logits: score_frame_heads(
            config,
            weights,
            route.heads.map(|heads| (heads, route.mode)),
            &hidden,
        )
        .collect(),
    }
}

/// Computes the block and retains its per-layer causal KV for optional prefix repair.
#[allow(clippy::too_many_arguments)]
fn verifier_hidden(
    config: &MicrodecoderConfig,
    rope: &RopeTable,
    weights: &MicrodecoderWeights<'_>,
    route: Option<&MicroQuantRoute<'_>>,
    talker_hidden: &[f32],
    primary_code: usize,
    drafted_codes: &[usize],
    state: &mut FrameState,
) -> Vec<f32> {
    verifier_hidden_with_checkpoint(
        config,
        rope,
        weights,
        route,
        talker_hidden,
        primary_code,
        drafted_codes,
        state,
        &|| Ok::<(), std::convert::Infallible>(()),
    )
    .unwrap_or_else(|never| match never {})
}

#[allow(clippy::too_many_arguments)]
fn verifier_hidden_with_checkpoint<E>(
    config: &MicrodecoderConfig,
    rope: &RopeTable,
    weights: &MicrodecoderWeights<'_>,
    route: Option<&MicroQuantRoute<'_>>,
    talker_hidden: &[f32],
    primary_code: usize,
    drafted_codes: &[usize],
    state: &mut FrameState,
    checkpoint: &dyn Fn() -> Result<(), E>,
) -> Result<Vec<f32>, E> {
    checkpoint()?;
    assert_frame_shapes(config, weights, talker_hidden);
    assert_eq!(
        drafted_codes.len(),
        RESIDUAL_DEPTHS,
        "expected {RESIDUAL_DEPTHS} drafted residual codes"
    );
    assert_eq!(state.layer_count(), config.num_layers);
    for (depth, &code) in drafted_codes.iter().enumerate() {
        assert!(
            code < RESIDUAL_VOCAB,
            "drafted c{}={code} is outside residual vocab {RESIDUAL_VOCAB}",
            depth + 1
        );
    }
    if let Some(route) = route {
        assert_eq!(
            route.layers.len(),
            config.num_layers,
            "the quantized route needs every microdecoder layer quantized"
        );
        if let Some(heads) = route.heads {
            assert_eq!(
                heads.len(),
                RESIDUAL_DEPTHS,
                "the quantized head route needs every per-depth head quantized"
            );
        }
    }
    state.reset();
    let mut hidden = frame_input_block(config, weights, talker_hidden, primary_code, drafted_codes);
    for (index, (layer, kv)) in weights.layers.iter().zip(&mut state.layers).enumerate() {
        checkpoint()?;
        hidden = if let Some(route) = route {
            layer_block_q8_cached(
                config,
                layer,
                &route.layers[index],
                rope,
                &hidden,
                route.mode,
                kv,
            )
        } else {
            let mut next = Vec::with_capacity(hidden.len());
            for (position, row) in hidden.chunks_exact(config.hidden_size).enumerate() {
                checkpoint()?;
                next.extend(layer_step(config, rope, layer, row, position, kv));
            }
            next
        };
    }
    checkpoint()?;
    Ok(hidden)
}

/// Builds the `[FRAME_POSITIONS, hidden]` verifier input: talker state, `c0`, then the draft.
///
/// Shared by both verifier schedules so the position/table index map has exactly one definition.
fn frame_input_block(
    config: &MicrodecoderConfig,
    weights: &MicrodecoderWeights<'_>,
    talker_hidden: &[f32],
    primary_code: usize,
    drafted_codes: &[usize],
) -> Vec<f32> {
    let mut hidden = Vec::with_capacity(FRAME_POSITIONS * config.hidden_size);
    hidden.extend_from_slice(talker_hidden);
    hidden.extend_from_slice(&embedding_row(
        weights.talker_codec_embedding,
        primary_code,
        config.hidden_size,
    ));
    for position in 2..FRAME_POSITIONS {
        let table = match position_role(position) {
            PositionRole::ResidualEmbedding { table, .. } => table,
            role => panic!("position {position} must use a residual embedding, got {role:?}"),
        };
        hidden.extend_from_slice(&weights.residual_embeddings.row(
            table,
            drafted_codes[position - 2],
            config.hidden_size,
        ));
    }
    hidden
}

/// Scores positions 1..=15 of a finished verifier block through their per-depth heads.
fn score_frame_heads(
    config: &MicrodecoderConfig,
    weights: &MicrodecoderWeights<'_>,
    quant_heads: Option<(&[QuantizedMatrix], QuantLinearMode)>,
    hidden: &[f32],
) -> impl Iterator<Item = Vec<f32>> {
    (1..FRAME_POSITIONS).map(move |position| {
        let head = match position_role(position) {
            PositionRole::PrimaryCodeEmbedding { head }
            | PositionRole::ResidualEmbedding { head, .. } => head,
            PositionRole::Conditioning => unreachable!("position 0 is not scored"),
        };
        let start = position * config.hidden_size;
        let normed = rms_norm(
            &hidden[start..start + config.hidden_size],
            weights.final_norm,
            config.rms_eps,
        );
        let mut row = vec![0.0_f32; RESIDUAL_VOCAB];
        match quant_heads {
            Some((heads, mode)) => {
                score_head_refined(
                    &heads[head],
                    // Under head elision (frankentts-x7bt) the widened rows are empty and
                    // the refine source is the stored Q8 row itself, dequantized on demand.
                    weights
                        .heads
                        .get(head)
                        .copied()
                        .filter(|row| !row.is_empty()),
                    &normed,
                    mode,
                    &mut row,
                );
            }
            None => matvec(weights.heads[head], &normed, &mut row),
        }
        row
    })
}

/// Runs the full 15-step sequential loop for one frame under greedy decode.
///
/// `talker_hidden` is the talker's output for this frame and occupies position 0. `primary_code` is
/// `c0`, already sampled by the talker. Returns the 15 residual codes `c1..=c15`.
///
/// The loop is autoregressive by construction: each sampled residual is embedded as the next
/// position's input, so no depth can be computed without its predecessor.
///
/// # Panics
///
/// Panics when the weight tables do not have the expected counts, or on any shape mismatch.
#[must_use]
pub fn decode_frame_greedy(
    config: &MicrodecoderConfig,
    rope: &RopeTable,
    weights: &MicrodecoderWeights<'_>,
    state: &mut FrameState,
    talker_hidden: &[f32],
    primary_code: usize,
) -> Vec<usize> {
    decode_frame_with_selector(
        config,
        rope,
        weights,
        state,
        talker_hidden,
        primary_code,
        argmax,
    )
}

/// The sequential loop with the per-depth code selection supplied by the caller.
///
/// This is how production subtalker SAMPLING runs the same authoritative loop: upstream ships
/// `subtalker_dosample=true` (T 0.9, top-k 50), and forcing greedy residuals under a sampled
/// talker is measurably pathological — the pinned reference in exactly that configuration emits
/// seven silent leading frames before a lucky talker draw escapes the silence attractor
/// (measured 2026-08-08, x-vector mode, seed 0), which is the silence `frankentts-p7r` observed
/// end-to-end. Greedy conformance decode keeps its zero-RNG selector via
/// [`decode_frame_greedy`]; everything else — reset semantics, per-depth tables, autoregressive
/// feedback — is identical by construction.
///
/// # Panics
///
/// Panics when the weight tables do not have the expected counts, or on any shape mismatch.
pub fn decode_frame_with_selector(
    config: &MicrodecoderConfig,
    rope: &RopeTable,
    weights: &MicrodecoderWeights<'_>,
    state: &mut FrameState,
    talker_hidden: &[f32],
    primary_code: usize,
    select: impl FnMut(&[f32]) -> usize,
) -> Vec<usize> {
    decode_frame_with_selector_inner(
        config,
        rope,
        weights,
        None,
        state,
        talker_hidden,
        primary_code,
        Vec::with_capacity(RESIDUAL_DEPTHS),
        select,
    )
}

/// [`decode_frame_with_selector`] with the five body layers running W8A8 int8.
///
/// The per-depth heads and embeddings stay f32. Reset semantics, the index map, and the
/// autoregressive feedback are shared with the reference loop by construction — both routes run
/// the same function body, differing only in the layer-step projection kernel.
///
/// # Panics
///
/// Panics when `quant` does not cover every layer, or as [`decode_frame_with_selector`] does.
#[allow(clippy::too_many_arguments)]
/// The ResidualCodeDecoder engine (frankentts-k-rcd-engine-6e3 increment 1):
/// the fixed 16-position/5-layer microdecoder walk with its outer hidden,
/// norm, logits, codes, and KV buffers pre-allocated at construction. Same ops,
/// same order as
/// [`decode_frame_with_selector_q8`]: bit-identical codes (pinned by the
/// in-crate parity tests).
pub struct ResidualCodeDecoder<'a> {
    config: MicrodecoderConfig,
    rope: &'a RopeTable,
    weights: &'a MicrodecoderWeights<'a>,
    quant: Option<MicroQuantRoute<'a>>,
    scratch: ResidualCodeScratch,
}

/// Reusable storage for the authoritative 16-position residual-code walk.
///
/// Unlike [`ResidualCodeDecoder`], this type borrows no model weights. That lets
/// an owner such as `QwenGenerator` keep the scratch beside its borrowed model
/// views without constructing a self-referential struct. Supplying the route on
/// each call is only a handful of copied slice references; the large buffers and
/// per-layer KV state stay resident across every emitted semantic frame.
#[derive(Debug)]
pub struct ResidualCodeScratch {
    state: FrameState,
    /// The current position's embedding / running layer output.
    hidden_buf: Vec<f32>,
    /// The layer output target, swapped with `hidden_buf` per layer.
    next_buf: Vec<f32>,
    /// The final-norm output, per scored position.
    normed_buf: Vec<f32>,
    /// The per-depth head logits, per scored position.
    logits_buf: Vec<f32>,
    /// Top-candidate bookkeeping and one widened Q8 row.
    head_score: HeadScoreScratch,
}

/// One independent stream participating in a residual-code frame batch.
///
/// The caller keeps sampling state outside this view: the batch selector receives
/// the row index and must draw only from that stream's sampler.
pub struct ResidualBatchRow<'a> {
    /// Retained per-stream KV and head-scoring storage.
    pub scratch: &'a mut ResidualCodeScratch,
    /// This stream's newest normalized talker hidden state.
    pub talker_hidden: &'a [f32],
    /// The primary code selected by this stream's talker.
    pub primary_code: usize,
    /// Receives this stream's fifteen residual codes; cleared at frame start.
    pub codes_out: &'a mut Vec<usize>,
}

fn retain_live_residual_rows<E>(
    rows: &mut Vec<ResidualBatchRow<'_>>,
    indices: &mut Vec<usize>,
    outcomes: &mut [Result<(), E>],
    checkpoint: &mut impl FnMut(usize) -> Result<(), E>,
) {
    let mut position = 0;
    while position < rows.len() {
        match checkpoint(indices[position]) {
            Ok(()) => position += 1,
            Err(error) => {
                outcomes[indices.remove(position)] = Err(error);
                let row = rows.remove(position);
                row.scratch.reset_frame();
                row.codes_out.clear();
            }
        }
    }
}

/// Reusable matrix storage for depth-synchronized residual-code decoding.
///
/// Each projection consumes one activation row per stream in a single shared
/// matrix operation. Rotary, attention, KV, and token selection remain private
/// to each stream. Buffers retain their largest cohort capacity across frames.
pub struct ResidualBatchScratch {
    layer: MicroStepScratch,
}

impl Default for ResidualBatchScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl ResidualBatchScratch {
    /// Creates an empty workspace; its first cohort establishes buffer capacity.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            layer: MicroStepScratch::new(),
        }
    }

    /// Decodes one residual frame for every independent row using shared Q8 body
    /// projections at each layer and shared Q8 head scoring at each depth.
    ///
    /// This is the same authoritative sixteen-position walk as
    /// [ResidualCodeScratch::decode_frame_into]. Each row's frame KV resets at
    /// entry, and its previous sampled code alone supplies the next embedding.
    /// The selector is called once per scored depth for each row, in row order.
    /// Its first argument is the row index, never a position in a shared causal
    /// sequence. Heads retain their existing f32 or Q8-plus-refinement route.
    ///
    /// An empty cohort performs no work. Speculative decoding and its diagnostic
    /// drafter stay on the singleton path.
    ///
    /// # Panics
    ///
    /// Panics on model/scratch shape mismatches, an out-of-range primary code,
    /// non-finite activations, or a selector returning an invalid residual code.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_frames_q8_into(
        &mut self,
        config: &MicrodecoderConfig,
        rope: &RopeTable,
        weights: &MicrodecoderWeights<'_>,
        quant: &MicroQuantRoute<'_>,
        rows: &mut [ResidualBatchRow<'_>],
        select: impl FnMut(usize, &[f32]) -> usize,
    ) {
        self.decode_frames_q8_into_with_checkpoints(
            config,
            rope,
            weights,
            quant,
            rows,
            select,
            |_| Ok::<(), std::convert::Infallible>(()),
        );
    }

    /// Shared projections with independent checkpoints between every residual
    /// layer, head and depth. Failed rows leave the cohort and discard partial
    /// codes and KV. Selector indices and outcomes retain the original order.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_frames_q8_into_with_checkpoints<E>(
        &mut self,
        config: &MicrodecoderConfig,
        rope: &RopeTable,
        weights: &MicrodecoderWeights<'_>,
        quant: &MicroQuantRoute<'_>,
        rows: &mut [ResidualBatchRow<'_>],
        mut select: impl FnMut(usize, &[f32]) -> usize,
        mut checkpoint: impl FnMut(usize) -> Result<(), E>,
    ) -> Vec<Result<(), E>> {
        if rows.is_empty() {
            return Vec::new();
        }
        assert_eq!(
            quant.layers.len(),
            config.num_layers,
            "the quantized route needs every microdecoder layer quantized"
        );
        if let Some(heads) = quant.heads {
            assert_eq!(
                heads.len(),
                RESIDUAL_DEPTHS,
                "the quantized head route needs every per-depth head quantized"
            );
        }
        // Validate the entire cohort before clearing any stream's retained frame.
        for row in rows.iter() {
            assert_frame_shapes(config, weights, row.talker_hidden);
            assert!(
                row.primary_code < TALKER_CODEC_VOCAB,
                "primary code is outside the talker codec vocabulary"
            );
            assert_eq!(
                row.scratch.hidden_buf.len(),
                config.hidden_size,
                "batch scratch hidden width mismatch"
            );
            assert_eq!(
                row.scratch.next_buf.len(),
                config.hidden_size,
                "batch scratch output width mismatch"
            );
            assert_eq!(
                row.scratch.state.layers.len(),
                config.num_layers,
                "batch scratch layer count mismatch"
            );
            assert!(
                row.scratch.state.layers.iter().all(|state| {
                    state.num_kv_heads == config.num_kv_heads && state.head_dim == config.head_dim
                }),
                "batch scratch KV geometry mismatch"
            );
        }
        let mut outcomes = (0..rows.len()).map(|_| Ok(())).collect::<Vec<_>>();
        let mut indices: Vec<_> = (0..rows.len()).collect();
        let mut active: Vec<_> = rows
            .iter_mut()
            .map(|row| ResidualBatchRow {
                scratch: &mut *row.scratch,
                talker_hidden: row.talker_hidden,
                primary_code: row.primary_code,
                codes_out: &mut *row.codes_out,
            })
            .collect();
        let rows = &mut active;
        retain_live_residual_rows(rows, &mut indices, &mut outcomes, &mut checkpoint);
        for row in rows.iter_mut() {
            row.scratch.state.reset();
            row.codes_out.clear();
        }

        for position in 0..FRAME_POSITIONS {
            retain_live_residual_rows(rows, &mut indices, &mut outcomes, &mut checkpoint);
            if rows.is_empty() {
                return outcomes;
            }
            let role = position_role(position);
            for row in rows.iter_mut() {
                match role {
                    PositionRole::Conditioning => {
                        row.scratch.hidden_buf.copy_from_slice(row.talker_hidden);
                    }
                    PositionRole::PrimaryCodeEmbedding { .. } => {
                        embedding_row_into(
                            weights.talker_codec_embedding,
                            row.primary_code,
                            config.hidden_size,
                            &mut row.scratch.hidden_buf,
                        );
                    }
                    PositionRole::ResidualEmbedding { table, .. } => {
                        let previous = row.codes_out[position - 2];
                        weights.residual_embeddings.row_into(
                            table,
                            previous,
                            config.hidden_size,
                            &mut row.scratch.hidden_buf,
                        );
                    }
                }
            }
            for (index, layer) in weights.layers.iter().enumerate() {
                retain_live_residual_rows(rows, &mut indices, &mut outcomes, &mut checkpoint);
                if rows.is_empty() {
                    return outcomes;
                }
                self.step_layer_q8(
                    config,
                    layer,
                    &quant.layers[index],
                    rope.row(position),
                    index,
                    rows,
                    quant.mode,
                );
            }
            retain_live_residual_rows(rows, &mut indices, &mut outcomes, &mut checkpoint);
            if rows.is_empty() {
                return outcomes;
            }
            let head = match role {
                PositionRole::Conditioning => continue,
                PositionRole::PrimaryCodeEmbedding { head }
                | PositionRole::ResidualEmbedding { head, .. } => head,
            };
            for row in rows.iter_mut() {
                let scratch = &mut *row.scratch;
                ftts_kernels::f32ref::rms_norm(
                    &scratch.hidden_buf,
                    weights.final_norm,
                    config.rms_eps,
                    1,
                    config.hidden_size,
                    &mut scratch.normed_buf,
                );
            }
            let head_f32 = weights.heads[head];
            if let Some(heads) = quant.heads {
                self.score_shared_head_q8(
                    &heads[head],
                    (!head_f32.is_empty()).then_some(head_f32),
                    rows,
                    quant.mode,
                );
            } else {
                for row in rows.iter_mut() {
                    matvec(
                        head_f32,
                        &row.scratch.normed_buf,
                        &mut row.scratch.logits_buf,
                    );
                }
            }
            retain_live_residual_rows(rows, &mut indices, &mut outcomes, &mut checkpoint);
            for (index, row) in rows.iter_mut().enumerate() {
                let code = select(indices[index], &row.scratch.logits_buf);
                assert!(
                    code < RESIDUAL_VOCAB,
                    "selector returned {code}, outside the residual vocab"
                );
                row.codes_out.push(code);
            }
        }
        retain_live_residual_rows(rows, &mut indices, &mut outcomes, &mut checkpoint);
        outcomes
    }

    /// A depth has one [2048, hidden] head shared by all streams. Project the
    /// cohort in one kernel call, then select and refine each row independently.
    fn score_shared_head_q8(
        &mut self,
        head: &QuantizedMatrix,
        head_f32: Option<&[f32]>,
        rows: &mut [ResidualBatchRow<'_>],
        mode: QuantLinearMode,
    ) {
        // The final layer has finished with these two matrices until the next
        // depth. Reuse their storage for the normalized inputs and coarse scores.
        let inputs = &mut self.layer.normed;
        inputs.clear();
        for row in rows.iter() {
            inputs.extend_from_slice(&row.scratch.normed_buf);
        }
        let coarse = &mut self.layer.qkv;
        coarse.resize(rows.len() * RESIDUAL_VOCAB, 0.0);
        quant_linear(mode, inputs, head, None, rows.len(), coarse);
        for (row, scores) in rows
            .iter_mut()
            .zip(coarse.as_chunks::<RESIDUAL_VOCAB>().0.iter())
        {
            let scratch = &mut row.scratch;
            scratch.logits_buf.copy_from_slice(scores);
            refine_head_logits(
                head,
                head_f32,
                &scratch.normed_buf,
                &mut scratch.logits_buf,
                &mut scratch.head_score,
            );
        }
    }

    /// One layer across independent request rows, sharing only its projection
    /// matrices. Every reduction inside a row uses the singleton Q8 helper.
    #[allow(clippy::too_many_arguments)]
    fn step_layer_q8(
        &mut self,
        config: &MicrodecoderConfig,
        weights: &LayerWeights<'_>,
        quant: &MicroLayerQuant,
        rotary: (&[f32], &[f32]),
        layer: usize,
        rows: &mut [ResidualBatchRow<'_>],
        mode: QuantLinearMode,
    ) {
        let count = rows.len();
        let hidden = config.hidden_size;
        let q_width = config.q_width();
        let kv_width = config.kv_width();
        let fused_width = q_width + 2 * kv_width;
        let intermediate = config.intermediate_size;
        let (cos, sin) = rotary;
        let scratch = &mut self.layer;

        resize_filled(&mut scratch.normed, count * hidden);
        for (row, normed) in rows.iter().zip(scratch.normed.chunks_exact_mut(hidden)) {
            // Share the row reduction with singleton and verifier execution.
            rms_norm_into(
                &row.scratch.hidden_buf,
                weights.input_norm,
                config.rms_eps,
                normed,
            );
        }
        resize_filled(&mut scratch.qkv, count * fused_width);
        quant_linear(
            mode,
            &scratch.normed,
            &quant.qkv,
            None,
            count,
            &mut scratch.qkv,
        );

        resize_filled(&mut scratch.context, count * q_width);
        resize_filled(&mut scratch.q, q_width);
        resize_filled(&mut scratch.k, kv_width);
        resize_filled(&mut scratch.scores, config.head_dim);
        for (index, row) in rows.iter_mut().enumerate() {
            let fused = &scratch.qkv[index * fused_width..(index + 1) * fused_width];
            scratch.q.copy_from_slice(&fused[..q_width]);
            scratch
                .k
                .copy_from_slice(&fused[q_width..q_width + kv_width]);
            for head in 0..config.num_q_heads {
                let span = head * config.head_dim..(head + 1) * config.head_dim;
                rms_norm_into(
                    &scratch.q[span.clone()],
                    weights.q_norm,
                    config.rms_eps,
                    &mut scratch.scores,
                );
                scratch.q[span.clone()].copy_from_slice(&scratch.scores);
                apply_rope_row(&mut scratch.q[span], cos, sin);
            }
            for head in 0..config.num_kv_heads {
                let span = head * config.head_dim..(head + 1) * config.head_dim;
                rms_norm_into(
                    &scratch.k[span.clone()],
                    weights.k_norm,
                    config.rms_eps,
                    &mut scratch.scores,
                );
                scratch.k[span.clone()].copy_from_slice(&scratch.scores);
                apply_rope_row(&mut scratch.k[span], cos, sin);
            }
            let state = &mut row.scratch.state.layers[layer];
            state.push(&scratch.k, &fused[q_width + kv_width..]);
            attend_one_position(
                config,
                &scratch.q,
                state,
                &mut scratch.context[index * q_width..(index + 1) * q_width],
                &mut scratch.attn_scores,
            );
        }

        resize_filled(&mut scratch.attn_out, count * hidden);
        quant_linear(
            mode,
            &scratch.context,
            &quant.o_proj,
            None,
            count,
            &mut scratch.attn_out,
        );
        resize_filled(&mut scratch.residual, count * hidden);
        for ((row, attention), residual) in rows
            .iter()
            .zip(scratch.attn_out.chunks_exact(hidden))
            .zip(scratch.residual.chunks_exact_mut(hidden))
        {
            for ((out, &value), &delta) in residual
                .iter_mut()
                .zip(&row.scratch.hidden_buf)
                .zip(attention)
            {
                *out = value + delta;
            }
        }
        for (residual, normed) in scratch
            .residual
            .chunks_exact(hidden)
            .zip(scratch.normed.chunks_exact_mut(hidden))
        {
            rms_norm_into(
                residual,
                weights.post_attention_norm,
                config.rms_eps,
                normed,
            );
        }
        resize_filled(&mut scratch.gate_up, count * 2 * intermediate);
        quant_linear(
            mode,
            &scratch.normed,
            &quant.gate_up,
            None,
            count,
            &mut scratch.gate_up,
        );
        // QKV is dead after attention; reuse its storage for the compact
        // [stream, intermediate] activation matrix consumed by down_proj.
        resize_filled(&mut scratch.qkv, count * intermediate);
        for (gate_up, output) in scratch
            .gate_up
            .chunks_exact(2 * intermediate)
            .zip(scratch.qkv.chunks_exact_mut(intermediate))
        {
            let (gate, up) = gate_up.split_at(intermediate);
            for ((out, &g), &u) in output.iter_mut().zip(gate).zip(up) {
                *out = silu(g) * u;
            }
        }
        resize_filled(&mut scratch.mlp_out, count * hidden);
        quant_linear(
            mode,
            &scratch.qkv,
            &quant.down_proj,
            None,
            count,
            &mut scratch.mlp_out,
        );
        for ((row, residual), mlp) in rows
            .iter_mut()
            .zip(scratch.residual.chunks_exact(hidden))
            .zip(scratch.mlp_out.chunks_exact(hidden))
        {
            for ((out, &r), &m) in row.scratch.next_buf.iter_mut().zip(residual).zip(mlp) {
                *out = r + m;
            }
            core::mem::swap(&mut row.scratch.hidden_buf, &mut row.scratch.next_buf);
        }
    }
}

impl ResidualCodeScratch {
    /// Allocates the fixed outer-loop buffers once. Layer-internal scratch has
    /// a separate allocation gate, so this deliberately makes no whole-call
    /// zero-allocation claim.
    #[must_use]
    pub fn new(config: &MicrodecoderConfig) -> Self {
        let hidden = config.hidden_size;
        Self {
            state: FrameState::new(config),
            hidden_buf: vec![0.0_f32; hidden],
            next_buf: vec![0.0_f32; hidden],
            normed_buf: vec![0.0_f32; hidden],
            logits_buf: vec![0.0_f32; RESIDUAL_VOCAB],
            head_score: HeadScoreScratch::default(),
        }
    }

    /// Clears the per-frame KV caches.
    pub fn reset_frame(&mut self) {
        self.state.reset();
    }

    /// Decodes one frame's fifteen residual codes into `codes_out` (cleared
    /// first), reusing all buffers and the per-layer KV allocation.
    ///
    /// `quant` selects the same body and head route as
    /// [`decode_frame_with_selector_inner`]. Passing it explicitly keeps this
    /// scratch independent of model lifetimes while preserving identical
    /// arithmetic and selector behavior.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_frame_into(
        &mut self,
        config: &MicrodecoderConfig,
        rope: &RopeTable,
        weights: &MicrodecoderWeights<'_>,
        quant: Option<&MicroQuantRoute<'_>>,
        talker_hidden: &[f32],
        primary_code: usize,
        select: impl FnMut(&[f32]) -> usize,
        codes_out: &mut Vec<usize>,
    ) {
        self.decode_frame_into_with_checkpoint(
            config,
            rope,
            weights,
            quant,
            talker_hidden,
            primary_code,
            select,
            codes_out,
            &|| Ok::<(), std::convert::Infallible>(()),
        )
        .unwrap_or_else(|never| match never {})
    }

    /// Runs the frame with checkpoints between positions, body layers and head selection.
    /// Interruption clears partial output and KV. Selector side effects, including
    /// completed RNG draws, are retained. The caller invalidates the interrupted
    /// utterance before beginning another one.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_frame_into_with_checkpoint<E>(
        &mut self,
        config: &MicrodecoderConfig,
        rope: &RopeTable,
        weights: &MicrodecoderWeights<'_>,
        quant: Option<&MicroQuantRoute<'_>>,
        talker_hidden: &[f32],
        primary_code: usize,
        mut select: impl FnMut(&[f32]) -> usize,
        codes_out: &mut Vec<usize>,
        checkpoint: &dyn Fn() -> Result<(), E>,
    ) -> Result<(), E> {
        codes_out.clear();
        let result = (|| {
            checkpoint()?;
            assert_frame_shapes(config, weights, talker_hidden);
            assert_eq!(
                talker_hidden.len(),
                config.hidden_size,
                "talker conditioning width"
            );
            if let Some(route) = quant {
                assert_eq!(
                    route.layers.len(),
                    config.num_layers,
                    "the quantized route needs every microdecoder layer quantized"
                );
                if let Some(heads) = route.heads {
                    assert_eq!(
                        heads.len(),
                        RESIDUAL_DEPTHS,
                        "the quantized head route needs every per-depth head quantized"
                    );
                }
            }
            self.state.reset();
            codes_out.clear();
            let probe_draft = spec_probe_enabled()
                .then(|| PROBE_DRAFTER.with(|drafter| drafter.borrow().draft()));
            if crate::taps::taps_active() {
                crate::taps::tap_emit(&format!(
                    "ftts-tapM0 h={:016x} pc={primary_code}",
                    crate::taps::tap_hash_f32(talker_hidden),
                ));
            }
            let mut previous_code = primary_code;
            for position in 0..FRAME_POSITIONS {
                checkpoint()?;
                let role = position_role(position);
                match role {
                    PositionRole::Conditioning => {
                        self.hidden_buf.copy_from_slice(talker_hidden);
                    }
                    PositionRole::PrimaryCodeEmbedding { .. } => {
                        let start = previous_code * config.hidden_size;
                        let row =
                            &weights.talker_codec_embedding[start..start + config.hidden_size];
                        self.hidden_buf.copy_from_slice(row);
                    }
                    PositionRole::ResidualEmbedding { table, .. } => {
                        weights.residual_embeddings.row_into(
                            table,
                            previous_code,
                            config.hidden_size,
                            &mut self.hidden_buf,
                        );
                    }
                }
                for (index, layer) in weights.layers.iter().enumerate() {
                    checkpoint()?;
                    let (cos, sin) = rope.row(position);
                    match quant {
                        Some(route) => layer_step_q8_into(
                            config,
                            layer,
                            &route.layers[index],
                            cos,
                            sin,
                            &self.hidden_buf,
                            &mut self.state.layers[index],
                            route.mode,
                            &mut self.next_buf,
                        ),
                        None => {
                            let stepped = layer_step(
                                config,
                                rope,
                                layer,
                                &self.hidden_buf,
                                position,
                                &mut self.state.layers[index],
                            );
                            self.next_buf.copy_from_slice(&stepped);
                        }
                    }
                    core::mem::swap(&mut self.hidden_buf, &mut self.next_buf);
                }
                checkpoint()?;
                let head = match role {
                    PositionRole::Conditioning => continue,
                    PositionRole::PrimaryCodeEmbedding { head }
                    | PositionRole::ResidualEmbedding { head, .. } => head,
                };
                // Match the allocating decoder's final-head normalization,
                // including the opt-in canonical cross-target arithmetic.
                ftts_kernels::f32ref::rms_norm(
                    &self.hidden_buf,
                    weights.final_norm,
                    config.rms_eps,
                    1,
                    self.hidden_buf.len(),
                    &mut self.normed_buf,
                );
                match quant.and_then(|route| route.heads.map(|heads| (heads, route.mode))) {
                    Some((heads, mode)) => score_head_refined_with_scratch(
                        &heads[head],
                        weights
                            .heads
                            .get(head)
                            .copied()
                            .filter(|row| !row.is_empty()),
                        &self.normed_buf,
                        mode,
                        &mut self.logits_buf,
                        &mut self.head_score,
                    ),
                    None => matvec(weights.heads[head], &self.normed_buf, &mut self.logits_buf),
                }
                if let Some(draft) = &probe_draft {
                    let depth = position - 1;
                    let acceptance =
                        crate::sampler::production_probability(&self.logits_buf, draft[depth]);
                    eprintln!(
                        "{{\"probe\":\"spec\",\"depth\":{depth},\"p_draft\":{acceptance:.6}}}"
                    );
                }
                if crate::taps::taps_active() {
                    crate::taps::tap_emit(&format!(
                        "ftts-tapM d={} lg={:016x}",
                        codes_out.len(),
                        crate::taps::tap_hash_f32(&self.logits_buf),
                    ));
                }
                checkpoint()?;
                let code = select(&self.logits_buf);
                if crate::taps::taps_active() {
                    crate::taps::tap_emit(&format!("ftts-tapM d={} c={code}", codes_out.len(),));
                }
                assert!(
                    code < RESIDUAL_VOCAB,
                    "selector returned {code}, outside the residual vocab"
                );
                codes_out.push(code);
                previous_code = code;
            }
            checkpoint()?;
            if probe_draft.is_some()
                && let Ok(frame_codes) = <[usize; RESIDUAL_DEPTHS]>::try_from(codes_out.as_slice())
            {
                PROBE_DRAFTER.with(|drafter| drafter.borrow_mut().observe(&frame_codes));
            }
            Ok(())
        })();
        if result.is_err() {
            self.state.reset();
            codes_out.clear();
        }
        result
    }

    /// Decodes one frame using strict-greedy FrankenMTP speculation into `codes_out`,
    /// reusing the scratch state and buffers.
    /// On invalid residual logits the output is cleared, frame KV is reset, and the
    /// drafter retains only its previously completed frames.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_frame_greedy_speculative(
        &mut self,
        config: &MicrodecoderConfig,
        rope: &RopeTable,
        weights: &MicrodecoderWeights<'_>,
        quant: Option<&MicroQuantRoute<'_>>,
        drafter: &mut FrankenMtpDrafter,
        talker_hidden: &[f32],
        primary_code: usize,
        codes_out: &mut Vec<usize>,
    ) -> Result<GreedySpeculativeFrame, crate::sampler::SamplerError> {
        codes_out.clear();
        let result = decode_frame_greedy_speculative(
            config,
            rope,
            weights,
            quant,
            &mut self.state,
            drafter,
            talker_hidden,
            primary_code,
        )?;
        codes_out.extend_from_slice(&result.codes);
        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_frame_greedy_speculative_with_checkpoint(
        &mut self,
        config: &MicrodecoderConfig,
        rope: &RopeTable,
        weights: &MicrodecoderWeights<'_>,
        quant: Option<&MicroQuantRoute<'_>>,
        drafter: &mut FrankenMtpDrafter,
        talker_hidden: &[f32],
        primary_code: usize,
        codes_out: &mut Vec<usize>,
        checkpoint: &dyn Fn() -> Result<(), ftts_core::EngineError>,
    ) -> Result<GreedySpeculativeFrame, ftts_core::EngineError> {
        codes_out.clear();
        let result = decode_frame_greedy_speculative_checked(
            config,
            rope,
            weights,
            quant,
            &mut self.state,
            drafter,
            talker_hidden,
            primary_code,
            checkpoint,
        )?
        .map_err(|error| {
            ftts_core::EngineError::Generation(ftts_core::GenerationError::new(error.to_string()))
        })?;
        codes_out.extend_from_slice(&result.codes);
        Ok(result)
    }
}

impl<'a> ResidualCodeDecoder<'a> {
    /// Allocates the engine's fixed outer-loop buffers once.
    #[must_use]
    pub fn new(
        config: &MicrodecoderConfig,
        rope: &'a RopeTable,
        weights: &'a MicrodecoderWeights<'a>,
        quant: Option<MicroQuantRoute<'a>>,
    ) -> Self {
        Self {
            rope,
            weights,
            quant,
            config: *config,
            scratch: ResidualCodeScratch::new(config),
        }
    }

    /// Clears the per-frame KV caches.
    pub fn reset_frame(&mut self) {
        self.scratch.reset_frame();
    }

    /// Decodes one frame's fifteen residual codes into `codes_out` (cleared
    /// first). `talker_hidden` is the talker's frame conditioning; the walk,
    /// KV state, and selector contract match
    /// [`decode_frame_with_selector_q8`] exactly.
    ///
    /// # Panics
    ///
    /// Panics on the same shape mismatches as the sequential baseline.
    pub fn decode_frame_into(
        &mut self,
        talker_hidden: &[f32],
        primary_code: usize,
        select: impl FnMut(&[f32]) -> usize,
        codes_out: &mut Vec<usize>,
    ) {
        self.scratch.decode_frame_into(
            &self.config,
            self.rope,
            self.weights,
            self.quant.as_ref(),
            talker_hidden,
            primary_code,
            select,
            codes_out,
        );
    }
}

/// The authoritative sequential baseline: [`layer_step_q8`] per layer over the
/// 16-position role walk. The ResidualCodeDecoder engine must match this
/// bit-for-bit (frankentts-k-rcd-engine-6e3).
#[allow(clippy::too_many_arguments)]
pub fn decode_frame_with_selector_q8(
    config: &MicrodecoderConfig,
    rope: &RopeTable,
    weights: &MicrodecoderWeights<'_>,
    route: &MicroQuantRoute<'_>,
    state: &mut FrameState,
    talker_hidden: &[f32],
    primary_code: usize,
    select: impl FnMut(&[f32]) -> usize,
) -> Vec<usize> {
    assert_eq!(
        route.layers.len(),
        config.num_layers,
        "the quantized route needs every microdecoder layer quantized"
    );
    if let Some(heads) = route.heads {
        assert_eq!(
            heads.len(),
            RESIDUAL_DEPTHS,
            "the quantized head route needs every per-depth head quantized"
        );
    }
    decode_frame_with_selector_inner(
        config,
        rope,
        weights,
        Some(route),
        state,
        talker_hidden,
        primary_code,
        Vec::with_capacity(RESIDUAL_DEPTHS),
        select,
    )
}

thread_local! {
    static SPEC_MTP_OVERRIDE: std::cell::Cell<i8> = const { std::cell::Cell::new(-1) };
}

/// Overrides `spec_mtp_enabled` for tests on the current thread.
/// Pass `Some(true)` or `Some(false)` to force an outcome; `None` to restore env resolution.
pub fn set_spec_mtp_override(override_value: Option<bool>) {
    let val = match override_value {
        Some(true) => 1,
        Some(false) => 0,
        None => -1,
    };
    SPEC_MTP_OVERRIDE.set(val);
}

/// `FTTS_SPEC_MTP=1` arms greedy FrankenMTP speculative decode on the Base microdecoder.
/// When unset or `0`, the microdecoder runs its authoritative sequential loop.
#[must_use]
pub fn spec_mtp_enabled() -> bool {
    match SPEC_MTP_OVERRIDE.get() {
        1 => true,
        0 => false,
        _ => std::env::var("FTTS_SPEC_MTP").as_deref() == Ok("1"),
    }
}

/// `FTTS_SPEC_PROBE=1` measures the speculative-sampling precondition without changing any
/// output: a shadow drafter proposes each frame, and the loop logs the production-sampling
/// probability each draft would have been accepted with (NDJSON on stderr, one line per
/// depth). Bead w4q's go/no-go is decided by this number, per §7.5's warning that a partial
/// accept can cost more than the sequential loop it replaces.
pub(crate) fn spec_probe_enabled() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("FTTS_SPEC_PROBE").as_deref() == Ok("1"))
}

thread_local! {
    static PROBE_DRAFTER: std::cell::RefCell<FrankenMtpDrafter> =
        const { std::cell::RefCell::new(FrankenMtpDrafter::new()) };
}

// Matches `layer_step_q8`: the microdecoder's shared entry points carry the model's full context
// (config, rope table, weights, route, cache, conditioning) and bundling them into a struct would
// buy nothing but an extra indirection on the hot path.
#[allow(clippy::too_many_arguments)]
fn decode_frame_with_selector_inner(
    config: &MicrodecoderConfig,
    rope: &RopeTable,
    weights: &MicrodecoderWeights<'_>,
    quant: Option<&MicroQuantRoute<'_>>,
    state: &mut FrameState,
    talker_hidden: &[f32],
    primary_code: usize,
    codes: Vec<usize>,
    select: impl FnMut(&[f32]) -> usize,
) -> Vec<usize> {
    decode_frame_with_selector_inner_with_checkpoint(
        config,
        rope,
        weights,
        quant,
        state,
        talker_hidden,
        primary_code,
        codes,
        select,
        &|| Ok::<(), std::convert::Infallible>(()),
    )
    .unwrap_or_else(|never| match never {})
}

#[allow(clippy::too_many_arguments)]
fn decode_frame_with_selector_inner_with_checkpoint<E>(
    config: &MicrodecoderConfig,
    rope: &RopeTable,
    weights: &MicrodecoderWeights<'_>,
    quant: Option<&MicroQuantRoute<'_>>,
    state: &mut FrameState,
    talker_hidden: &[f32],
    primary_code: usize,
    mut codes: Vec<usize>,
    mut select: impl FnMut(&[f32]) -> usize,
    checkpoint: &dyn Fn() -> Result<(), E>,
) -> Result<Vec<usize>, E> {
    checkpoint()?;
    assert_frame_shapes(config, weights, talker_hidden);

    // A nonempty prefix includes the corrected token. Its producing positions
    // are 0 (conditioning) through codes.len(); only these KV rows survive.
    let start_position = if codes.is_empty() { 0 } else { codes.len() + 1 };
    for layer in &mut state.layers {
        layer.truncate(start_position);
    }

    let probe_draft =
        spec_probe_enabled().then(|| PROBE_DRAFTER.with(|drafter| drafter.borrow().draft()));
    let mut previous_code = codes.last().copied().unwrap_or(primary_code);
    if crate::taps::taps_active() {
        crate::taps::tap_emit(&format!(
            "ftts-tapM0 h={:016x} pc={primary_code}",
            crate::taps::tap_hash_f32(talker_hidden),
        ));
    }

    for position in start_position..FRAME_POSITIONS {
        checkpoint()?;
        let role = position_role(position);
        let mut hidden = match role {
            PositionRole::Conditioning => talker_hidden.to_vec(),
            PositionRole::PrimaryCodeEmbedding { .. } => {
                // The TALKER's table (vocab 3072), not a code_predictor table.
                embedding_row(
                    weights.talker_codec_embedding,
                    previous_code,
                    config.hidden_size,
                )
            }
            PositionRole::ResidualEmbedding { table, .. } => {
                weights
                    .residual_embeddings
                    .row(table, previous_code, config.hidden_size)
            }
        };

        for (index, layer) in weights.layers.iter().enumerate() {
            checkpoint()?;
            hidden = match quant {
                Some(route) => {
                    let (quant_layers, mode) = (route.layers, route.mode);
                    let (cos, sin) = rope.row(position);
                    layer_step_q8(
                        config,
                        layer,
                        &quant_layers[index],
                        cos,
                        sin,
                        &hidden,
                        &mut state.layers[index],
                        mode,
                    )
                }
                None => layer_step(
                    config,
                    rope,
                    layer,
                    &hidden,
                    position,
                    &mut state.layers[index],
                ),
            };
        }

        checkpoint()?;
        let head = match role {
            // Position 0 conditions the frame and is never scored.
            PositionRole::Conditioning => continue,
            PositionRole::PrimaryCodeEmbedding { head }
            | PositionRole::ResidualEmbedding { head, .. } => head,
        };

        let normed = rms_norm(&hidden, weights.final_norm, config.rms_eps);
        let mut logits = vec![0.0_f32; RESIDUAL_VOCAB];
        match quant.and_then(|route| route.heads.map(|heads| (heads, route.mode))) {
            Some((heads, mode)) => score_head_refined(
                &heads[head],
                weights
                    .heads
                    .get(head)
                    .copied()
                    .filter(|row| !row.is_empty()),
                &normed,
                mode,
                &mut logits,
            ),
            None => matvec(weights.heads[head], &normed, &mut logits),
        }
        if let Some(draft) = &probe_draft {
            let depth = position - 1;
            let acceptance = crate::sampler::production_probability(&logits, draft[depth]);
            eprintln!("{{\"probe\":\"spec\",\"depth\":{depth},\"p_draft\":{acceptance:.6}}}");
        }
        if crate::taps::taps_active() {
            crate::taps::tap_emit(&format!(
                "ftts-tapM d={} lg={:016x}",
                codes.len(),
                crate::taps::tap_hash_f32(&logits),
            ));
        }
        checkpoint()?;
        let code = select(&logits);
        if crate::taps::taps_active() {
            crate::taps::tap_emit(&format!("ftts-tapM d={} c={code}", codes.len(),));
        }
        assert!(
            code < RESIDUAL_VOCAB,
            "selector returned {code}, outside the residual vocab"
        );
        codes.push(code);
        previous_code = code;
    }

    checkpoint()?;
    if probe_draft.is_some()
        && let Ok(frame_codes) = <[usize; RESIDUAL_DEPTHS]>::try_from(codes.as_slice())
    {
        PROBE_DRAFTER.with(|drafter| drafter.borrow_mut().observe(&frame_codes));
    }
    Ok(codes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_selection_picks_exactly_the_scan_s_candidate_set() {
        // Heavy ties (coarse logits are dequantized i32 sums, so duplicates are real), signed
        // zeros, infinities, a NaN row (which must take the scan), and widths around the
        // 96-candidate boundary.
        let mut state = 0xC0A5_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u32
        };
        for case in 0..60 {
            let vocab = [2048_usize, 3072, 96, 97, 5, 1][case % 6];
            let levels = [3_u32, 40, 1000][case % 3];
            let mut coarse: Vec<f32> = (0..vocab)
                .map(|_| (next() % levels) as f32 * 0.25 - 4.0)
                .collect();
            if case % 7 == 0 && vocab > 3 {
                coarse[1] = -0.0;
                coarse[2] = 0.0;
                coarse[0] = f32::INFINITY;
                coarse[vocab - 1] = f32::NEG_INFINITY;
            }
            if case % 11 == 0 {
                coarse[vocab / 2] = f32::NAN;
            }
            let wanted = HEAD_REFINE_CANDIDATES.min(vocab);
            let (mut fast, mut fast_kept) = (Vec::new(), Vec::new());
            select_refine_candidates(&coarse, wanted, &mut fast, &mut fast_kept);
            let (mut scan, mut scan_kept) = (Vec::new(), Vec::new());
            select_refine_candidates_by_scan(&coarse, wanted, &mut scan, &mut scan_kept);
            fast.sort_unstable();
            scan.sort_unstable();
            assert_eq!(fast, scan, "case {case}: vocab {vocab}, levels {levels}");
        }
    }
    use ftts_kernels::int8::KernelPlanV0;

    fn weights_of(len: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / f32::from(u16::MAX) / 256.0 - 0.5
            })
            .collect()
    }

    fn tiny() -> MicrodecoderConfig {
        MicrodecoderConfig {
            hidden_size: 8,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 4,
            intermediate_size: 16,
            rope_theta: 1.0e6,
            rms_eps: 1e-6,
        }
    }

    /// Teacher-forced sequential reference: position-major, with each layer retaining its own
    /// causal cache. The block verifier must produce precisely these rows for the same draft.
    fn sequential_draft_logits(
        config: &MicrodecoderConfig,
        rope: &RopeTable,
        weights: &MicrodecoderWeights<'_>,
        talker_hidden: &[f32],
        primary_code: usize,
        drafted_codes: &[usize],
    ) -> Vec<Vec<f32>> {
        assert_eq!(drafted_codes.len(), RESIDUAL_DEPTHS);
        let mut state = FrameState::new(config);
        state.reset();
        let mut logits = Vec::with_capacity(RESIDUAL_DEPTHS);

        for position in 0..FRAME_POSITIONS {
            let role = position_role(position);
            let mut hidden =
                match role {
                    PositionRole::Conditioning => talker_hidden.to_vec(),
                    PositionRole::PrimaryCodeEmbedding { .. } => embedding_row(
                        weights.talker_codec_embedding,
                        primary_code,
                        config.hidden_size,
                    ),
                    PositionRole::ResidualEmbedding { table, .. } => weights
                        .residual_embeddings
                        .row(table, drafted_codes[position - 2], config.hidden_size),
                };

            for (index, layer) in weights.layers.iter().enumerate() {
                hidden = layer_step(
                    config,
                    rope,
                    layer,
                    &hidden,
                    position,
                    &mut state.layers[index],
                );
            }

            let head = match role {
                PositionRole::Conditioning => continue,
                PositionRole::PrimaryCodeEmbedding { head }
                | PositionRole::ResidualEmbedding { head, .. } => head,
            };
            let normed = rms_norm(&hidden, weights.final_norm, config.rms_eps);
            let mut row = vec![0.0_f32; RESIDUAL_VOCAB];
            matvec(weights.heads[head], &normed, &mut row);
            logits.push(row);
        }

        logits
    }

    #[test]
    fn pinned_geometry_matches_the_code_predictor_config() {
        let config = MicrodecoderConfig::default();
        assert_eq!(config.num_layers, 5, "the microdecoder is 5 layers");
        assert_eq!(config.q_width(), 2048);
        assert_eq!(config.kv_width(), 1024);
        assert_eq!(CODES_PER_FRAME, 16);
        assert_eq!(RESIDUAL_DEPTHS, 15);
        assert_eq!(
            FRAME_POSITIONS,
            1 + RESIDUAL_DEPTHS,
            "one conditioning position plus 15 residual slots"
        );
    }

    /// TRAP 1: position 1 is scored. An off-by-one in head placement still produces audio.
    #[test]
    fn position_one_is_scored_by_head_zero() {
        assert_eq!(position_role(0), PositionRole::Conditioning);
        assert_eq!(
            position_role(1),
            PositionRole::PrimaryCodeEmbedding { head: 0 },
            "position 1 must be SCORED, by head 0 — it is not a second conditioning slot"
        );
    }

    /// TRAP 2: position 1 embeds through the talker's table, which is a different width.
    #[test]
    fn position_one_uses_the_talker_table_and_the_rest_use_per_depth_tables() {
        assert!(
            matches!(position_role(1), PositionRole::PrimaryCodeEmbedding { .. }),
            "position 1 must not read a code_predictor table"
        );
        assert_ne!(
            TALKER_CODEC_VOCAB, RESIDUAL_VOCAB,
            "the two tables have different vocabularies; conflating them is silent"
        );
        assert_eq!(
            position_role(2),
            PositionRole::ResidualEmbedding { table: 0, head: 1 }
        );
        assert_eq!(
            position_role(15),
            PositionRole::ResidualEmbedding {
                table: 13,
                head: 14
            }
        );
    }

    #[test]
    fn every_residual_depth_is_scored_exactly_once_by_a_distinct_head() {
        let mut heads: Vec<usize> = (0..FRAME_POSITIONS)
            .filter_map(|p| match position_role(p) {
                PositionRole::Conditioning => None,
                PositionRole::PrimaryCodeEmbedding { head }
                | PositionRole::ResidualEmbedding { head, .. } => Some(head),
            })
            .collect();
        assert_eq!(heads.len(), RESIDUAL_DEPTHS, "15 scored positions");
        heads.sort_unstable();
        heads.dedup();
        assert_eq!(
            heads,
            (0..RESIDUAL_DEPTHS).collect::<Vec<_>>(),
            "heads 0..14 each score exactly one position"
        );
    }

    #[test]
    fn embedding_tables_cover_positions_two_through_fifteen_without_gaps() {
        let mut tables: Vec<usize> = (2..FRAME_POSITIONS)
            .map(|p| match position_role(p) {
                PositionRole::ResidualEmbedding { table, .. } => table,
                other => panic!("position {p} should embed per-depth, got {other:?}"),
            })
            .collect();
        tables.sort_unstable();
        assert_eq!(tables, (0..RESIDUAL_DEPTHS - 1).collect::<Vec<_>>());
    }

    #[test]
    fn argmax_takes_the_lowest_index_on_a_tie() {
        assert_eq!(
            argmax(&[0.0, 1.0, 1.0]),
            1,
            "ties resolve to the lower index"
        );
        assert_eq!(argmax(&[3.0, 1.0, 2.0]), 0);
        assert_eq!(argmax(&[-5.0, -1.0]), 1);
    }

    #[test]
    fn rope_is_the_microdecoders_own_sixteen_position_table() {
        let config = MicrodecoderConfig::default();
        let rope = RopeTable::new(&config);
        // Position 0 is the identity.
        let original = weights_of(config.head_dim, 5);
        let mut x = original.clone();
        rope.apply(&mut x, 0);
        for (a, b) in original.iter().zip(x.iter()) {
            assert!((a - b).abs() < 1e-6, "position 0 must not rotate");
        }
        // A later position does rotate, and preserves the norm.
        let mut y = original.clone();
        rope.apply(&mut y, 7);
        let before = original.iter().map(|v| v * v).sum::<f32>();
        let after = y.iter().map(|v| v * v).sum::<f32>();
        assert!((before - after).abs() < 1e-4, "rotation must preserve norm");
        assert!(
            original
                .iter()
                .zip(y.iter())
                .any(|(a, b)| (a - b).abs() > 1e-6),
            "position 7 must actually rotate"
        );
    }

    #[test]
    fn kv_state_resets_at_the_frame_boundary() {
        let config = tiny();
        let mut state = FrameKvState::new(&config);
        state.push(
            &weights_of(config.kv_width(), 1),
            &weights_of(config.kv_width(), 2),
        );
        state.push(
            &weights_of(config.kv_width(), 3),
            &weights_of(config.kv_width(), 4),
        );
        assert_eq!(state.len(), 2);
        state.reset();
        assert!(
            state.is_empty(),
            "frame N must not see frame N-1's microdecoder KV"
        );
    }

    #[test]
    fn a_layer_step_preserves_width_and_grows_the_cache_by_one() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        let owned = TestLayer::new(&config);
        let layer = owned.borrow();
        let mut state = FrameKvState::new(&config);
        let hidden = weights_of(config.hidden_size, 9);
        let out = layer_step(&config, &rope, &layer, &hidden, 0, &mut state);
        assert_eq!(out.len(), config.hidden_size);
        assert_eq!(state.len(), 1);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn the_loop_leaves_exactly_one_frame_cached_per_layer() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        let bundle = TestBundle::new(&config);
        let (layers, embeddings, heads) = bundle.views();
        let weights = bundle.weights(&layers, &embeddings, &heads);
        let mut state = FrameState::new(&config);
        // Pre-dirty layer 0 to prove decode_frame_greedy resets the state itself.
        state.layers[0].push(
            &weights_of(config.kv_width(), 77),
            &weights_of(config.kv_width(), 78),
        );

        let hidden = weights_of(config.hidden_size, 30);
        let codes = decode_frame_greedy(&config, &rope, &weights, &mut state, &hidden, 5);

        assert_eq!(codes.len(), RESIDUAL_DEPTHS, "15 residual codes per frame");
        assert!(codes.iter().all(|c| *c < RESIDUAL_VOCAB));
        assert_eq!(state.layer_count(), config.num_layers);
        for layer in 0..config.num_layers {
            assert_eq!(
                state.len(layer),
                FRAME_POSITIONS,
                "layer {layer} must cache exactly this frame's 16 positions — sharing one \
                 buffer across layers silently multiplies the cache and corrupts attention"
            );
        }
    }

    /// The depths are autoregressively dependent: changing `c0` must be able to change later codes.
    ///
    /// A "depths are independent" shortcut would leave the tail identical.
    #[test]
    fn a_different_primary_code_can_change_later_residuals() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        let bundle = TestBundle::new(&config);
        let (layers, embeddings, heads) = bundle.views();
        let weights = bundle.weights(&layers, &embeddings, &heads);
        let hidden = weights_of(config.hidden_size, 31);

        let mut state_a = FrameState::new(&config);
        let a = decode_frame_greedy(&config, &rope, &weights, &mut state_a, &hidden, 0);
        let mut state_b = FrameState::new(&config);
        let b = decode_frame_greedy(&config, &rope, &weights, &mut state_b, &hidden, 11);

        // The conditioning differs, so the frames must not be forced to agree.
        assert_eq!(a.len(), b.len());
        assert!(
            a != b || bundle.degenerate,
            "c0 must be able to influence the residual stream: {a:?} vs {b:?}"
        );
    }

    #[test]
    fn greedy_decode_is_deterministic() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        let bundle = TestBundle::new(&config);
        let (layers, embeddings, heads) = bundle.views();
        let weights = bundle.weights(&layers, &embeddings, &heads);
        let hidden = weights_of(config.hidden_size, 32);

        let mut first_state = FrameState::new(&config);
        let first = decode_frame_greedy(&config, &rope, &weights, &mut first_state, &hidden, 3);
        let mut second_state = FrameState::new(&config);
        let second = decode_frame_greedy(&config, &rope, &weights, &mut second_state, &hidden, 3);
        assert_eq!(first, second, "greedy decode must be reproducible");
    }

    #[test]
    fn block_verifier_logits_match_teacher_forced_sequential_rows() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        let bundle = TestBundle::new(&config);
        let (layers, embeddings, heads) = bundle.views();
        let weights = bundle.weights(&layers, &embeddings, &heads);
        let talker_hidden = weights_of(config.hidden_size, 33);
        let drafted_codes: Vec<usize> = (0..RESIDUAL_DEPTHS)
            .map(|depth| (depth * 137 + 11) % RESIDUAL_VOCAB)
            .collect();

        let expected =
            sequential_draft_logits(&config, &rope, &weights, &talker_hidden, 17, &drafted_codes);
        let verified =
            verify_frame_draft(&config, &rope, &weights, &talker_hidden, 17, &drafted_codes);

        assert_eq!(
            verified.logits(),
            expected.as_slice(),
            "every verifier row must equal the sequential engine for the same causal prefix"
        );
    }

    #[test]
    fn block_verifier_accepts_the_complete_sequential_greedy_draft() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        let bundle = TestBundle::new(&config);
        let (layers, embeddings, heads) = bundle.views();
        let weights = bundle.weights(&layers, &embeddings, &heads);
        let talker_hidden = weights_of(config.hidden_size, 34);
        let mut state = FrameState::new(&config);
        let sequential =
            decode_frame_greedy(&config, &rope, &weights, &mut state, &talker_hidden, 19);
        let verified =
            verify_frame_draft(&config, &rope, &weights, &talker_hidden, 19, &sequential);

        assert_eq!(verified.greedy_codes().unwrap(), sequential);
        assert_eq!(
            verified.accepted_greedy_prefix_len(&sequential).unwrap(),
            RESIDUAL_DEPTHS,
            "the exact sequential greedy trajectory must be fully accepted"
        );
    }

    #[test]
    fn block_verifier_rejects_the_suffix_after_its_first_mismatched_draft_id() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        let bundle = TestBundle::new(&config);
        let (layers, embeddings, heads) = bundle.views();
        let weights = bundle.weights(&layers, &embeddings, &heads);
        let talker_hidden = weights_of(config.hidden_size, 35);
        let mut state = FrameState::new(&config);
        let sequential =
            decode_frame_greedy(&config, &rope, &weights, &mut state, &talker_hidden, 23);
        let verified =
            verify_frame_draft(&config, &rope, &weights, &talker_hidden, 23, &sequential);
        let mut mismatched = sequential;
        const FIRST_MISMATCH: usize = 6;
        mismatched[FIRST_MISMATCH] = (mismatched[FIRST_MISMATCH] + 1) % RESIDUAL_VOCAB;

        assert_eq!(
            verified.accepted_greedy_prefix_len(&mismatched).unwrap(),
            FIRST_MISMATCH,
            "a rejected id must invalidate its causal suffix rather than being accepted out of order"
        );
    }

    #[test]
    fn verifier_checks_only_the_authoritative_prefix_and_refuses_invalid_rows() {
        let mut verified = DraftVerification {
            logits: vec![vec![0.0; RESIDUAL_VOCAB]; RESIDUAL_DEPTHS],
        };
        let mut draft = [0; RESIDUAL_DEPTHS];
        draft[3] = 1;
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            verified.logits[6].fill(bad);
            assert_eq!(
                verified.accepted_greedy_prefix_len(&draft),
                Ok(3),
                "the invalid stale suffix cannot replace authoritative sequential repair"
            );
            assert!(verified.greedy_codes().is_err());
            assert!(
                verified
                    .accepted_greedy_prefix_len(&[0; RESIDUAL_DEPTHS])
                    .is_err()
            );
        }
    }

    #[test]
    fn frame_checkpoints_discard_partial_kv_output_and_drafter_state() {
        use ftts_core::{EngineError, EngineStage};
        let config = tiny();
        let rope = RopeTable::new(&config);
        let bundle = TestBundle::new(&config);
        let (layers, embeddings, heads) = bundle.views();
        let weights = bundle.weights(&layers, &embeddings, &heads);
        let quant: Vec<_> = layers
            .iter()
            .map(|layer| MicroLayerQuant::quantize(&config, layer))
            .collect();
        let q8 = MicroQuantRoute {
            layers: &quant,
            heads: None,
            mode: QuantLinearMode::W8A8(KernelPlanV0::pinned(ftts_kernels::int8::Int8Tier::Scalar)),
        };
        let hidden = weights_of(config.hidden_size, 39);
        for route in [None, Some(&q8)] {
            let mut scratch = ResidualCodeScratch::new(&config);
            let mut expected = Vec::new();
            scratch.decode_frame_into(
                &config,
                &rope,
                &weights,
                route,
                &hidden,
                17,
                argmax,
                &mut expected,
            );
            for (speculative, reject) in [(false, false), (true, false), (true, true)] {
                let mut initial = FrankenMtpDrafter::new();
                let mut draft: [usize; RESIDUAL_DEPTHS] = expected.as_slice().try_into().unwrap();
                if reject {
                    draft[6] = (draft[6] + 1) % RESIDUAL_VOCAB;
                }
                initial.previous_frame = Some(draft);
                let decode =
                    |scratch: &mut ResidualCodeScratch,
                     drafter: &mut FrankenMtpDrafter,
                     output: &mut Vec<usize>,
                     check: &dyn Fn() -> Result<(), EngineError>| {
                        if speculative {
                            scratch
                                .decode_frame_greedy_speculative_with_checkpoint(
                                    &config, &rope, &weights, route, drafter, &hidden, 17, output,
                                    check,
                                )
                                .map(|_| ())
                        } else {
                            scratch.decode_frame_into_with_checkpoint(
                                &config, &rope, &weights, route, &hidden, 17, argmax, output, check,
                            )
                        }
                    };
                let calls = std::cell::Cell::new(0);
                let mut output = Vec::new();
                decode(&mut scratch, &mut initial.clone(), &mut output, &|| {
                    calls.set(calls.get() + 1);
                    Ok(())
                })
                .unwrap();
                assert_eq!(output, expected);
                let total = calls.get();
                assert!(total > config.num_layers + RESIDUAL_DEPTHS);
                for stop_at in [1, 3, total / 2, total - 1, total] {
                    for error in [
                        EngineError::Cancelled,
                        EngineError::BudgetExceeded(EngineStage::Synthesis),
                    ] {
                        let calls = std::cell::Cell::new(0);
                        let mut drafter = initial.clone();
                        let result = decode(&mut scratch, &mut drafter, &mut output, &|| {
                            calls.set(calls.get() + 1);
                            if calls.get() == stop_at {
                                Err(error.clone())
                            } else {
                                Ok(())
                            }
                        });
                        assert_eq!(result, Err(error));
                        assert_eq!(calls.get(), stop_at, "work continued after interruption");
                        assert!(output.is_empty());
                        assert!((0..config.num_layers).all(|layer| scratch.state.is_empty(layer)));
                        assert_eq!(
                            drafter, initial,
                            "interrupted frames must not train the drafter"
                        );
                        decode(&mut scratch, &mut drafter, &mut output, &|| Ok(())).unwrap();
                        assert_eq!(output, expected, "a new frame must ignore discarded KV");
                    }
                }
            }
        }
    }

    #[test]
    fn speculative_failure_clears_output_and_kv_without_observing_partial_codes() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        let bundle = TestBundle::new(&config);
        let (layers, embeddings, heads) = bundle.views();
        let weights = bundle.weights(&layers, &embeddings, &heads);
        let mut broken_heads = heads.clone();
        let mut broken_head = heads[7].to_vec();
        broken_head[0] = f32::NAN;
        broken_heads[7] = &broken_head;
        let malformed = bundle.weights(&layers, &embeddings, &broken_heads);
        let hidden = weights_of(config.hidden_size, 39);
        let mut scratch = ResidualCodeScratch::new(&config);
        let mut output = Vec::new();
        scratch.decode_frame_into(
            &config,
            &rope,
            &weights,
            None,
            &hidden,
            17,
            argmax,
            &mut output,
        );
        let expected: [usize; RESIDUAL_DEPTHS] = output.as_slice().try_into().unwrap();
        let mut drafter = FrankenMtpDrafter::new();
        drafter.observe(&expected);
        let before = drafter.clone();
        assert!(
            scratch
                .decode_frame_greedy_speculative(
                    &config,
                    &rope,
                    &malformed,
                    None,
                    &mut drafter,
                    &hidden,
                    17,
                    &mut output,
                )
                .is_err()
        );
        assert!(
            output.is_empty(),
            "neither previous nor partial frame codes may escape"
        );
        assert_eq!(
            drafter, before,
            "a failed frame must not train the transition model"
        );
        for layer in 0..config.num_layers {
            assert!(
                scratch.state.is_empty(layer),
                "layer {layer} kept failed frame KV"
            );
        }
        let recovered = scratch
            .decode_frame_greedy_speculative(
                &config,
                &rope,
                &weights,
                None,
                &mut drafter,
                &hidden,
                17,
                &mut output,
            )
            .unwrap();
        assert_eq!(recovered.codes, expected);
        assert_eq!(output, expected);
        assert!(!recovered.repaired);
    }

    #[test]
    fn drafter_uses_previous_frame_then_learns_bounded_transitions() {
        let mut drafter = FrankenMtpDrafter::new();
        assert_eq!(drafter.draft(), [0; RESIDUAL_DEPTHS], "cold draft");

        let first = [10; RESIDUAL_DEPTHS];
        let second = [20; RESIDUAL_DEPTHS];
        drafter.observe(&first);
        assert_eq!(drafter.draft(), first, "previous-frame proposal");
        drafter.observe(&second);
        drafter.observe(&first);

        assert_eq!(
            drafter.draft(),
            second,
            "the bounded sketch must prefer its observed 10-to-20 transition over a raw copy"
        );
    }

    #[test]
    fn speculative_greedy_full_accept_matches_the_authoritative_frame() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        let bundle = TestBundle::new(&config);
        let (layers, embeddings, heads) = bundle.views();
        let weights = bundle.weights(&layers, &embeddings, &heads);
        let talker_hidden = weights_of(config.hidden_size, 37);
        let mut sequential_state = FrameState::new(&config);
        let sequential: [usize; RESIDUAL_DEPTHS] = decode_frame_greedy(
            &config,
            &rope,
            &weights,
            &mut sequential_state,
            &talker_hidden,
            31,
        )
        .try_into()
        .expect("sequential decode has fifteen residuals");

        let mut drafter = FrankenMtpDrafter::new();
        drafter.observe(&sequential);
        let mut speculative_state = FrameState::new(&config);
        let result = decode_frame_greedy_speculative(
            &config,
            &rope,
            &weights,
            None,
            &mut speculative_state,
            &mut drafter,
            &talker_hidden,
            31,
        )
        .unwrap();

        assert_eq!(result.drafted_codes, sequential);
        assert_eq!(result.accepted_prefix_len, RESIDUAL_DEPTHS);
        assert!(!result.repaired, "a fully accepted draft needs no repair");
        assert_eq!(result.codes, sequential, "strict output must be exact");
    }

    #[test]
    fn speculative_greedy_repair_discards_a_stale_rejected_suffix() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        let bundle = TestBundle::new(&config);
        let (layers, embeddings, heads) = bundle.views();
        let weights = bundle.weights(&layers, &embeddings, &heads);
        let talker_hidden = weights_of(config.hidden_size, 38);
        let mut sequential_state = FrameState::new(&config);
        let sequential: [usize; RESIDUAL_DEPTHS] = decode_frame_greedy(
            &config,
            &rope,
            &weights,
            &mut sequential_state,
            &talker_hidden,
            41,
        )
        .try_into()
        .expect("sequential decode has fifteen residuals");

        let mut speculative_state = FrameState::new(&config);
        for rejected in 0..RESIDUAL_DEPTHS {
            let mut draft = sequential;
            for code in &mut draft[rejected..] {
                *code = (*code + 1) % RESIDUAL_VOCAB;
            }
            let mut drafter = FrankenMtpDrafter::new();
            drafter.previous_frame = Some(draft);
            let result = decode_frame_greedy_speculative(
                &config,
                &rope,
                &weights,
                None,
                &mut speculative_state,
                &mut drafter,
                &talker_hidden,
                41,
            )
            .unwrap();

            assert_eq!(result.drafted_codes, draft);
            assert_eq!(result.accepted_prefix_len, rejected);
            assert!(result.repaired);
            assert_eq!(result.codes, sequential);
            assert!((0..config.num_layers).all(|layer| speculative_state.is_empty(layer)));
        }
    }

    // Q8 verification must leave a prefix that the position-major walk can
    // actually consume. Check every resumed logit, and make any replay of an
    // accepted or corrected head fail immediately rather than just waste work.
    #[test]
    fn q8_suffix_resumes_verified_kv_without_rescoring_the_prefix() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        let bundle = TestBundle::new(&config);
        let (layers, embeddings, heads) = bundle.views();
        let weights = bundle.weights(&layers, &embeddings, &heads);
        let quant = layers
            .iter()
            .map(|l| MicroLayerQuant::quantize(&config, l))
            .collect::<Vec<_>>();
        let route = MicroQuantRoute {
            layers: &quant,
            heads: None,
            mode: QuantLinearMode::W8A8(KernelPlanV0::pinned(ftts_kernels::int8::Int8Tier::Scalar)),
        };
        let hidden = weights_of(config.hidden_size, 61);
        let mut state = FrameState::new(&config);
        let mut reference = Vec::new();
        let exact = decode_frame_with_selector_q8(
            &config,
            &rope,
            &weights,
            &route,
            &mut state,
            &hidden,
            43,
            |row| {
                reference.push(row.to_vec());
                argmax(row)
            },
        );
        for rejected in [0, 6, 13] {
            let mut draft = exact.clone();
            draft[rejected..]
                .iter_mut()
                .for_each(|c| *c = (*c + 1) % RESIDUAL_VOCAB);
            let _ = verifier_hidden(
                &config,
                &rope,
                &weights,
                Some(&route),
                &hidden,
                43,
                &draft,
                &mut state,
            );
            let mut suffix_heads = heads.clone();
            suffix_heads[..=rejected].fill(&[]);
            let suffix_weights = bundle.weights(&layers, &embeddings, &suffix_heads);
            let mut depth = rejected + 1;
            let repaired = decode_frame_with_selector_inner(
                &config,
                &rope,
                &suffix_weights,
                Some(&route),
                &mut state,
                &hidden,
                43,
                exact[..depth].to_vec(),
                |row| {
                    assert_eq!(
                        row, reference[depth],
                        "resumed logit mismatch at depth {depth}"
                    );
                    depth += 1;
                    argmax(row)
                },
            );
            assert_eq!(repaired, exact);
            assert_eq!(depth, RESIDUAL_DEPTHS);
        }
    }

    #[test]
    #[should_panic(expected = "drafted c15=2048 is outside residual vocab 2048")]
    fn block_verifier_rejects_an_out_of_range_last_draft_id() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        let bundle = TestBundle::new(&config);
        let (layers, embeddings, heads) = bundle.views();
        let weights = bundle.weights(&layers, &embeddings, &heads);
        let talker_hidden = weights_of(config.hidden_size, 36);
        let mut drafted_codes = vec![0; RESIDUAL_DEPTHS];
        drafted_codes[RESIDUAL_DEPTHS - 1] = RESIDUAL_VOCAB;

        let _ = verify_frame_draft(&config, &rope, &weights, &talker_hidden, 29, &drafted_codes);
    }

    struct TestLayer {
        input_norm: Vec<f32>,
        q_proj: Vec<f32>,
        k_proj: Vec<f32>,
        v_proj: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        o_proj: Vec<f32>,
        post_attention_norm: Vec<f32>,
        gate_proj: Vec<f32>,
        up_proj: Vec<f32>,
        down_proj: Vec<f32>,
    }

    impl TestLayer {
        fn new(config: &MicrodecoderConfig) -> Self {
            Self {
                input_norm: vec![1.0; config.hidden_size],
                q_proj: weights_of(config.q_width() * config.hidden_size, 1),
                k_proj: weights_of(config.kv_width() * config.hidden_size, 2),
                v_proj: weights_of(config.kv_width() * config.hidden_size, 3),
                q_norm: vec![1.0; config.head_dim],
                k_norm: vec![1.0; config.head_dim],
                o_proj: weights_of(config.hidden_size * config.q_width(), 4),
                post_attention_norm: vec![1.0; config.hidden_size],
                gate_proj: weights_of(config.intermediate_size * config.hidden_size, 5),
                up_proj: weights_of(config.intermediate_size * config.hidden_size, 6),
                down_proj: weights_of(config.hidden_size * config.intermediate_size, 7),
            }
        }

        fn borrow(&self) -> LayerWeights<'_> {
            LayerWeights {
                input_norm: &self.input_norm,
                q_proj: &self.q_proj,
                k_proj: &self.k_proj,
                v_proj: &self.v_proj,
                q_norm: &self.q_norm,
                k_norm: &self.k_norm,
                o_proj: &self.o_proj,
                post_attention_norm: &self.post_attention_norm,
                gate_proj: &self.gate_proj,
                up_proj: &self.up_proj,
                down_proj: &self.down_proj,
            }
        }
    }

    /// The blocked seq-16 schedule must be **byte-identical** to the sequential one, not merely
    /// close. Both run `layer_step_q8`'s arithmetic; the only difference is that
    /// [`layer_block_q8`] hoists the four projections into `m = FRAME_POSITIONS` dispatches,
    /// which reads each layer's int8 body once per frame instead of once per residual depth.
    ///
    /// This holds by construction — `linear_q8_dynamic` derives a separate activation scale per
    /// row and accumulates every output element in i32 — so any failure here is a wiring bug in
    /// the block's row indexing or cache ordering, never a tolerance question.
    #[test]
    fn microdecoder_block_matches_sequential_q8_bit_for_bit() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        let layer = TestLayer::new(&config);
        let borrowed = layer.borrow();
        let quant = MicroLayerQuant::quantize(&config, &borrowed);

        // Every dispatchable tier, not just scalar. NeonSdot is what actually runs on Apple
        // Silicon, so proving only `Int8Tier::Scalar` would leave the shipped route unproven —
        // the same reason `q8_layer_is_bit_identical_across_every_available_tier` sweeps the
        // talker seam.
        for tier in ftts_kernels::int8::Int8Tier::available() {
            let mode = QuantLinearMode::W8A8(KernelPlanV0::pinned(tier));
            for seed in 0..6_u32 {
                let hidden = weights_of(FRAME_POSITIONS * config.hidden_size, 4_000 + seed);

                // Sequential: one position at a time through a single retained frame cache.
                let mut state = FrameKvState::new(&config);
                let mut sequential = Vec::with_capacity(FRAME_POSITIONS * config.hidden_size);
                for position in 0..FRAME_POSITIONS {
                    let (cos, sin) = rope.row(position);
                    let row =
                        &hidden[position * config.hidden_size..(position + 1) * config.hidden_size];
                    sequential.extend_from_slice(&layer_step_q8(
                        &config, &borrowed, &quant, cos, sin, row, &mut state, mode,
                    ));
                }

                let blocked = layer_block_q8(&config, &borrowed, &quant, &rope, &hidden, mode);

                assert_eq!(
                    blocked.len(),
                    sequential.len(),
                    "{tier:?}/seed {seed}: block output shape must match the sequential schedule"
                );
                for (index, (block, step)) in blocked.iter().zip(sequential.iter()).enumerate() {
                    assert!(
                        block.to_bits() == step.to_bits(),
                        "{tier:?}/seed {seed}: element {index} diverged — block {block:?} vs \
                         sequential {step:?}; batching must never perturb the arithmetic"
                    );
                }
            }
        }
    }

    /// Canonical arithmetic is process-wide. Exercise the actual public switch in a
    /// separate test process, comparing the full blocked output with every singleton position.
    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn strict_q8_verifier_matches_sequential_layers() {
        if std::env::var_os("FTTS_TEST_STRICT_Q8_VERIFIER_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "microdecoder::tests::strict_q8_verifier_matches_sequential_layers",
                ])
                .env("FTTS_TEST_STRICT_Q8_VERIFIER_CHILD", "1")
                .env("FTTS_CANONICAL_NORM", "1")
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr)
            );
            assert!(String::from_utf8_lossy(&result.stdout).contains("1 passed"));
            return;
        }
        assert!(ftts_kernels::f32ref::canonical_norm_requested());
        // A left-to-right f32 sum loses each of the 255 unit squares after
        // 4096². The canonical accumulator retains them, so the row catches
        // a bypass even on hosts where an int8 projection hides the difference.
        let mut row = [1.0; 256];
        row[0] = 4096.0;
        let weight = [1.0; 256];
        let mut normalized = [0.0; 256];
        rms_norm_into(&row, &weight, 1e-6, &mut normalized);
        let expected =
            (1.0 / (((4096_f64.powi(2) + 255.0) / 256.0) + f64::from(1e-6_f32)).sqrt()) as f32;
        assert_eq!(normalized[1].to_bits(), expected.to_bits());
        microdecoder_block_matches_sequential_q8_bit_for_bit();
    }

    /// Wall-clock rows comparing the blocked seq-16 schedule against fifteen per-position layer
    /// steps over the REAL pinned geometry ([`MicrodecoderConfig::default`]), across every
    /// dispatchable tier. Correctness is separately pinned by
    /// [`microdecoder_block_matches_sequential_q8_bit_for_bit`]; this produces the profiling row
    /// frankentts-k-rcd-engine-6e3 asks for. Ignored because it is a measurement, not a gate:
    /// cargo test -p ftts-model-qwen --lib microdecoder_block_vs_sequential_step_q8_bench_rows -- --ignored --nocapture
    ///
    /// Input regeneration per frame defeats any caching short-circuit; medians absorb shared-host
    /// jitter. Rows from loaded hosts stay PROVISIONAL under the fleet honesty law until a
    /// calm-window repeat.
    #[test]
    #[ignore = "wall-clock profiling row for frankentts-k-rcd-engine-6e3, not a gate"]
    fn microdecoder_block_vs_sequential_step_q8_bench_rows() {
        let config = MicrodecoderConfig::default();
        let rope = RopeTable::new(&config);
        let layer = TestLayer::new(&config);
        let borrowed = layer.borrow();
        let quant = MicroLayerQuant::quantize(&config, &borrowed);

        const WARMUP_FRAMES: u32 = 3;
        const TIMED_FRAMES: u32 = 20;
        for tier in ftts_kernels::int8::Int8Tier::available() {
            let mode = QuantLinearMode::W8A8(KernelPlanV0::pinned(tier));

            let frame_input =
                |frame: u32| weights_of(FRAME_POSITIONS * config.hidden_size, 9_000 + frame % 7);
            let run_sequential = |frame: u32| -> std::time::Duration {
                let seeded = frame_input(frame);
                let start = std::time::Instant::now();
                let mut state = FrameKvState::new(&config);
                for position in 0..FRAME_POSITIONS {
                    let (cos, sin) = rope.row(position);
                    let row =
                        &seeded[position * config.hidden_size..(position + 1) * config.hidden_size];
                    let _ =
                        layer_step_q8(&config, &borrowed, &quant, cos, sin, row, &mut state, mode);
                }
                start.elapsed()
            };
            let run_blocked = |frame: u32| -> std::time::Duration {
                let seeded = frame_input(frame);
                let start = std::time::Instant::now();
                let _ = layer_block_q8(&config, &borrowed, &quant, &rope, &seeded, mode);
                start.elapsed()
            };

            for frame in 0..WARMUP_FRAMES {
                let _ = run_sequential(frame);
                let _ = run_blocked(frame);
            }
            let mut seq_ns: Vec<u128> = Vec::with_capacity(TIMED_FRAMES as usize);
            let mut blk_ns: Vec<u128> = Vec::with_capacity(TIMED_FRAMES as usize);
            for frame in 0..TIMED_FRAMES {
                seq_ns.push(run_sequential(frame).as_nanos());
                blk_ns.push(run_blocked(frame).as_nanos());
            }
            seq_ns.sort_unstable();
            blk_ns.sort_unstable();
            let median = |rows: &[u128]| rows[rows.len() / 2];
            let (seq_median, blk_median) = (median(&seq_ns), median(&blk_ns));
            println!(
                "ftts-bench-block tier={tier:?} timed_frames={TIMED_FRAMES} \
                 median_seq_frame_ns={seq_median} median_block_frame_ns={blk_median} \
                 ratio_seq_over_block={:.3}",
                // Direct u128 widening: nanosecond medians on a starved CI host can exceed
                // u32::MAX, and a clamped operand prints a silently wrong ratio.
                seq_median as f64 / blk_median as f64,
            );
        }
    }

    /// Depth-axis profiling: median body-step cost for each of the sixteen positions across
    /// `[MicrodecoderConfig::default]` frames, team BYPASSED deliberately so the rows isolate
    /// per-position scalar-core cost from worker-fanout effects. Under the OQ-5 map,
    /// position p ≥ 1 corresponds to residual depth p − 1's conditioning input, so these rows are
    /// the per-depth profile table frankentts-k-rcd-engine-6e3 asks for. The tier is the LAST of
    /// [`Int8Tier::available`] — the most advanced route this machine reports, i.e. the
    /// production pick on dotprod silicon.
    ///
    /// cargo test -p ftts-model-qwen --lib microdecoder_sequential_per_position_profile_rows -- --ignored --nocapture
    #[test]
    #[ignore = "per-depth profiling rows for frankentts-k-rcd-engine-6e3, not a gate"]
    fn microdecoder_sequential_per_position_profile_rows() {
        let config = MicrodecoderConfig::default();
        let rope = RopeTable::new(&config);
        let layer = TestLayer::new(&config);
        let borrowed = layer.borrow();
        let quant = MicroLayerQuant::quantize(&config, &borrowed);
        let mode = QuantLinearMode::W8A8(KernelPlanV0::pinned(
            ftts_kernels::int8::Int8Tier::available()
                .into_iter()
                .last()
                .expect("at least the scalar tier is always available"),
        ));

        const WARMUP_FRAMES: u32 = 3;
        const TIMED_FRAMES: u32 = 30;
        let mut per_position_ns = vec![Vec::new(); FRAME_POSITIONS];
        let frame_input =
            |frame: u32| weights_of(FRAME_POSITIONS * config.hidden_size, 9_500 + frame % 11);

        ftts_kernels::team::with_team_bypassed(|| {
            for frame in 0..WARMUP_FRAMES {
                let seeded = frame_input(frame);
                let mut state = FrameKvState::new(&config);
                for position in 0..FRAME_POSITIONS {
                    let (cos, sin) = rope.row(position);
                    let _ = layer_step_q8(
                        &config,
                        &borrowed,
                        &quant,
                        cos,
                        sin,
                        &seeded[position * config.hidden_size..(position + 1) * config.hidden_size],
                        &mut state,
                        mode,
                    );
                }
            }
            for frame in 0..TIMED_FRAMES {
                let seeded = frame_input(frame);
                let mut state = FrameKvState::new(&config);
                for position in 0..FRAME_POSITIONS {
                    let (cos, sin) = rope.row(position);
                    let start = std::time::Instant::now();
                    let _ = layer_step_q8(
                        &config,
                        &borrowed,
                        &quant,
                        cos,
                        sin,
                        &seeded[position * config.hidden_size..(position + 1) * config.hidden_size],
                        &mut state,
                        mode,
                    );
                    per_position_ns[position].push(start.elapsed().as_nanos());
                }
            }
        });

        for (position, samples) in per_position_ns.iter().enumerate() {
            let mut sorted = samples.clone();
            sorted.sort_unstable();
            println!(
                "ftts-bench-depth position={position} role={:?} median_step_ns={}",
                position_role(position),
                sorted[sorted.len() / 2],
            );
        }
    }

    /// Speculation is a scheduling device, not a quality one. Whatever the drafter proposes —
    /// a perfect guess, one stale code, or pure garbage — the codes that come out must equal
    /// what the same route's sequential greedy decode emits.
    ///
    /// Run on **both** routes, because the failure this guards against is asymmetric: verifying
    /// under one set of numerics and repairing under another would make the audio depend on how
    /// lucky the drafter got, and only the quantized route can express that mistake.
    #[test]
    fn speculation_never_changes_the_emitted_codes() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        let bundle = TestBundle::new(&config);
        let (layers, embeddings, heads) = bundle.views();
        let weights = bundle.weights(&layers, &embeddings, &heads);
        let quant: Vec<MicroLayerQuant> = layers
            .iter()
            .map(|layer| MicroLayerQuant::quantize(&config, layer))
            .collect();
        for tier in ftts_kernels::int8::Int8Tier::available() {
            let q8 = MicroQuantRoute {
                layers: &quant,
                heads: None,
                mode: QuantLinearMode::W8A8(KernelPlanV0::pinned(tier)),
            };

            for (label, route) in [("f32", None), ("q8", Some(&q8))] {
                for seed in 0..3_u32 {
                    let talker_hidden = weights_of(config.hidden_size, 880 + seed);
                    let primary_code = (seed as usize * 29) % TALKER_CODEC_VOCAB;

                    // The authoritative answer for this route.
                    let mut reference_state = FrameState::new(&config);
                    let expected: Vec<usize> = match route {
                        Some(route) => decode_frame_with_selector_q8(
                            &config,
                            &rope,
                            &weights,
                            route,
                            &mut reference_state,
                            &talker_hidden,
                            primary_code,
                            argmax,
                        ),
                        None => decode_frame_greedy(
                            &config,
                            &rope,
                            &weights,
                            &mut reference_state,
                            &talker_hidden,
                            primary_code,
                        ),
                    };

                    // Three drafter states: cold (no history), exactly right, and deliberately
                    // wrong — the accept, the full-accept, and the repair paths respectively.
                    let exact: [usize; RESIDUAL_DEPTHS] = expected
                        .clone()
                        .try_into()
                        .expect("greedy decode emits fifteen residuals");
                    let mut wrong = exact;
                    wrong[RESIDUAL_DEPTHS / 2] = (wrong[RESIDUAL_DEPTHS / 2] + 7) % RESIDUAL_VOCAB;

                    let mut cold = FrankenMtpDrafter::new();
                    let mut right = FrankenMtpDrafter::new();
                    right.observe(&exact);
                    let mut stale = FrankenMtpDrafter::new();
                    stale.previous_frame = Some(wrong);

                    for (draft_label, drafter) in [
                        ("cold", &mut cold),
                        ("exact", &mut right),
                        ("stale", &mut stale),
                    ] {
                        let mut state = FrameState::new(&config);
                        let result = decode_frame_greedy_speculative(
                            &config,
                            &rope,
                            &weights,
                            route,
                            &mut state,
                            drafter,
                            &talker_hidden,
                            primary_code,
                        )
                        .unwrap();
                        assert_eq!(
                            result.codes.to_vec(),
                            expected,
                            "{tier:?}/{label}/{draft_label}/seed {seed}: speculation changed the \
                             emitted codes"
                        );
                        assert_eq!(
                            result.repaired,
                            result.accepted_prefix_len != RESIDUAL_DEPTHS,
                            "{tier:?}/{label}/{draft_label}/seed {seed}: repair flag must track \
                             whether the whole draft was accepted"
                        );
                        // Beyond the invariant above, each drafter state must reach the branch it
                        // was built to exercise — otherwise this test could pass while never
                        // running the accept path or never running the repair path at all.
                        match draft_label {
                            "exact" => assert!(
                                !result.repaired && result.accepted_prefix_len == RESIDUAL_DEPTHS,
                                "{tier:?}/{label}: a draft equal to the sequential output must be \
                                 accepted whole, got prefix {} repaired={}",
                                result.accepted_prefix_len,
                                result.repaired
                            ),
                            "stale" => assert!(
                                result.repaired,
                                "{tier:?}/{label}: a draft that differs at depth {} must fall back \
                                 to the authoritative sequential path",
                                RESIDUAL_DEPTHS / 2
                            ),
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    /// The packed verifier must reproduce the scalar verifier's rows exactly when both run the
    /// same quantized body — the schedule is the only difference, and
    /// [`layer_block_q8`]'s bit-identity makes that a construction, not a tolerance.
    ///
    /// Guards the composition the speedup depends on: if this ever drifts, a drafted block would
    /// be accepted or repaired on different evidence than the sequential decoder would produce,
    /// which is a correctness bug and not a speed/quality trade.
    #[test]
    fn packed_verifier_matches_the_scalar_verifier_on_the_same_quantized_body() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        // Distinct weights per layer. Identical layers would let a route that reused layer 0's
        // quantized body for every layer — or paired the two lists in the wrong order — pass a
        // test whose entire job is catching exactly that wiring bug.
        let layers: Vec<TestLayer> = (0..config.num_layers)
            .map(|layer| TestLayer::new_seeded(&config, 500 + layer as u32 * 8))
            .collect();
        let borrowed: Vec<LayerWeights<'_>> = layers.iter().map(TestLayer::borrow).collect();
        let quant: Vec<MicroLayerQuant> = borrowed
            .iter()
            .map(|layer| MicroLayerQuant::quantize(&config, layer))
            .collect();

        let talker_codec = weights_of(TALKER_CODEC_VOCAB * config.hidden_size, 11);
        let residual_tables: Vec<Vec<f32>> = (0..RESIDUAL_DEPTHS - 1)
            .map(|depth| weights_of(RESIDUAL_VOCAB * config.hidden_size, 20 + depth as u32))
            .collect();
        let head_tables: Vec<Vec<f32>> = (0..RESIDUAL_DEPTHS)
            .map(|depth| weights_of(RESIDUAL_VOCAB * config.hidden_size, 40 + depth as u32))
            .collect();
        let residual_refs: Vec<&[f32]> = residual_tables.iter().map(Vec::as_slice).collect();
        let head_refs: Vec<&[f32]> = head_tables.iter().map(Vec::as_slice).collect();
        let final_norm = vec![1.0_f32; config.hidden_size];

        let weights = MicrodecoderWeights {
            layers: &borrowed,
            talker_codec_embedding: &talker_codec,
            residual_embeddings: ResidualEmbeddings::Widened(residual_refs.clone()),
            heads: &head_refs,
            final_norm: &final_norm,
        };
        // Sweep tier × seed. Pinning this to scalar would prove the schedule only on a route the
        // product never dispatches.
        let cases = ftts_kernels::int8::Int8Tier::available()
            .into_iter()
            .flat_map(|tier| (0..4_u32).map(move |seed| (tier, seed)));

        for (tier, seed) in cases {
            let mode = QuantLinearMode::W8A8(KernelPlanV0::pinned(tier));
            let route = MicroQuantRoute {
                layers: &quant,
                heads: None,
                mode,
            };
            let talker_hidden = weights_of(config.hidden_size, 700 + seed);
            let drafted: Vec<usize> = (0..RESIDUAL_DEPTHS)
                .map(|depth| (depth * 137 + seed as usize * 31) % RESIDUAL_VOCAB)
                .collect();
            let primary_code = (seed as usize * 17) % TALKER_CODEC_VOCAB;

            // Scalar schedule over the same quantized body, position by position.
            let mut hidden =
                frame_input_block(&config, &weights, &talker_hidden, primary_code, &drafted);
            for (layer, layer_quant) in borrowed.iter().zip(quant.iter()) {
                let mut state = FrameKvState::new(&config);
                let mut next = Vec::with_capacity(FRAME_POSITIONS * config.hidden_size);
                for position in 0..FRAME_POSITIONS {
                    let (cos, sin) = rope.row(position);
                    let row =
                        &hidden[position * config.hidden_size..(position + 1) * config.hidden_size];
                    next.extend_from_slice(&layer_step_q8(
                        &config,
                        layer,
                        layer_quant,
                        cos,
                        sin,
                        row,
                        &mut state,
                        mode,
                    ));
                }
                hidden = next;
            }
            let expected: Vec<_> = score_frame_heads(&config, &weights, None, &hidden).collect();

            let packed = verify_frame_draft_q8(
                &config,
                &rope,
                &weights,
                &route,
                &talker_hidden,
                primary_code,
                &drafted,
            );

            assert_eq!(
                packed.logits().len(),
                expected.len(),
                "{tier:?}/seed {seed}: row count"
            );
            for (depth, (fast, slow)) in packed.logits().iter().zip(expected.iter()).enumerate() {
                for (token, (a, b)) in fast.iter().zip(slow.iter()).enumerate() {
                    assert!(
                        a.to_bits() == b.to_bits(),
                        "{tier:?}/seed {seed}: depth {depth} token {token} diverged — packed \
                         {a:?} vs sequential {b:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn q8_block_verifier_accepts_the_sequential_q8_draft_with_refined_heads() {
        // Independent index-map coverage for the QUANTIZED route with head refine armed: the
        // sequential engine builds its inputs one position at a time, so agreement with the
        // packed verifier here cannot come from a shared block-construction helper. The
        // packed-vs-scalar sweep above runs `heads: None`; this is the only test where the
        // q8 head-refine path crosses the block verifier.
        let config = tiny();
        let rope = RopeTable::new(&config);
        let layers: Vec<TestLayer> = (0..config.num_layers)
            .map(|layer| TestLayer::new_seeded(&config, 800 + layer as u32 * 8))
            .collect();
        let borrowed: Vec<LayerWeights<'_>> = layers.iter().map(TestLayer::borrow).collect();
        let quant: Vec<MicroLayerQuant> = borrowed
            .iter()
            .map(|layer| MicroLayerQuant::quantize(&config, layer))
            .collect();
        let talker_codec = weights_of(TALKER_CODEC_VOCAB * config.hidden_size, 61);
        let residual_tables: Vec<Vec<f32>> = (0..RESIDUAL_DEPTHS - 1)
            .map(|depth| weights_of(RESIDUAL_VOCAB * config.hidden_size, 70 + depth as u32))
            .collect();
        let head_tables: Vec<Vec<f32>> = (0..RESIDUAL_DEPTHS)
            .map(|depth| weights_of(RESIDUAL_VOCAB * config.hidden_size, 90 + depth as u32))
            .collect();
        let residual_refs: Vec<&[f32]> = residual_tables.iter().map(Vec::as_slice).collect();
        let head_refs: Vec<&[f32]> = head_tables.iter().map(Vec::as_slice).collect();
        let final_norm = vec![1.0_f32; config.hidden_size];
        let weights = MicrodecoderWeights {
            layers: &borrowed,
            talker_codec_embedding: &talker_codec,
            residual_embeddings: ResidualEmbeddings::Widened(residual_refs.clone()),
            heads: &head_refs,
            final_norm: &final_norm,
        };
        let heads_q8: Vec<ftts_kernels::int8::QuantizedMatrix> = head_tables
            .iter()
            .map(|head| {
                ftts_kernels::int8::QuantizedMatrix::quantize(
                    head,
                    RESIDUAL_VOCAB,
                    config.hidden_size,
                )
            })
            .collect();

        for tier in ftts_kernels::int8::Int8Tier::available() {
            let route = MicroQuantRoute {
                layers: &quant,
                heads: Some(&heads_q8),
                mode: QuantLinearMode::W8A8(KernelPlanV0::pinned(tier)),
            };
            for seed in 0..3_u32 {
                let talker_hidden = weights_of(config.hidden_size, 950 + seed);
                let primary = (seed as usize * 29) % TALKER_CODEC_VOCAB;
                let mut state = FrameState::new(&config);
                let sequential = decode_frame_with_selector_q8(
                    &config,
                    &rope,
                    &weights,
                    &route,
                    &mut state,
                    &talker_hidden,
                    primary,
                    argmax,
                );
                let verified = verify_frame_draft_q8(
                    &config,
                    &rope,
                    &weights,
                    &route,
                    &talker_hidden,
                    primary,
                    &sequential,
                );
                assert_eq!(
                    verified.greedy_codes().unwrap(),
                    sequential,
                    "tier {} seed {seed}: verifier rows must reproduce the sequential q8 \
                     trajectory",
                    tier.as_str()
                );
                assert_eq!(
                    verified.accepted_greedy_prefix_len(&sequential).unwrap(),
                    RESIDUAL_DEPTHS,
                    "tier {} seed {seed}: the exact sequential q8 greedy draft must be fully \
                     accepted",
                    tier.as_str()
                );
            }
        }
    }

    #[test]
    fn refined_head_scoring_reproduces_the_full_f32_top_50_exactly() {
        // The lever's correctness claim: every logit the sampler can pick (top 50 of 2,048)
        // is present in the refined row with its exact full-f32 value. Checked across seeds
        // at the real vocab width.
        let hidden_size = 64_usize;
        let vocab = RESIDUAL_VOCAB;
        for seed in 0..12_u32 {
            let head = weights_of(vocab * hidden_size, 300 + seed);
            let normed = weights_of(hidden_size, 900 + seed);
            let head_q8 = ftts_kernels::int8::QuantizedMatrix::quantize(&head, vocab, hidden_size);

            let mut full = vec![0.0_f32; vocab];
            matvec(&head, &normed, &mut full);

            let mut refined = vec![0.0_f32; vocab];
            score_head_refined(
                &head_q8,
                Some(&head),
                &normed,
                ftts_kernels::int8::QuantLinearMode::W8A8(
                    ftts_kernels::int8::KernelPlanV0::pinned(ftts_kernels::int8::Int8Tier::Scalar),
                ),
                &mut refined,
            );

            // Full-precision top 50 by the same deterministic rule the selector family uses.
            let mut order: Vec<usize> = (0..vocab).collect();
            order.sort_by(|&a, &b| full[b].partial_cmp(&full[a]).unwrap().then(a.cmp(&b)));
            for &token in &order[..50] {
                assert_eq!(
                    refined[token].to_bits(),
                    full[token].to_bits(),
                    "seed {seed}: top-50 token {token} missing or inexact in the refined row"
                );
            }
            assert_eq!(
                argmax(&refined),
                argmax(&full),
                "seed {seed}: argmax drifted"
            );
        }
    }

    #[test]
    fn q8_layer_step_is_bit_identical_across_every_available_tier() {
        // The tier law at the model seam: the same quantized layer step must produce
        // bit-identical f32 hiddens on scalar, autovec, and (where present) neon-sdot, because
        // the i32 accumulators are exactly equal and the dequant order is fixed.
        let config = tiny();
        let layer = TestLayer::new(&config);
        let weights = layer.borrow();
        let quant = MicroLayerQuant::quantize(&config, &weights);
        let rope = RopeTable::new(&config);
        let hidden = weights_of(config.hidden_size, 42);

        let mut reference = None;
        for tier in ftts_kernels::int8::Int8Tier::available() {
            let mut state = FrameKvState::new(&config);
            let (cos, sin) = rope.row(0);
            let out = layer_step_q8(
                &config,
                &weights,
                &quant,
                cos,
                sin,
                &hidden,
                &mut state,
                ftts_kernels::int8::QuantLinearMode::W8A8(
                    ftts_kernels::int8::KernelPlanV0::pinned(tier),
                ),
            );
            match &reference {
                None => reference = Some(out),
                Some(expected) => {
                    assert_eq!(expected.len(), out.len());
                    for (index, (a, b)) in expected.iter().zip(&out).enumerate() {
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
    fn q8_layer_step_tracks_the_f32_reference_on_tiny_geometry() {
        // Not a parity claim — W8A8 is lossy by design and its production gate is Contract B.
        // This bounds gross wiring failures (wrong scale order, transposed quant layout).
        let config = tiny();
        let layer = TestLayer::new(&config);
        let weights = layer.borrow();
        let quant = MicroLayerQuant::quantize(&config, &weights);
        let rope = RopeTable::new(&config);
        let hidden = weights_of(config.hidden_size, 42);

        let mut f32_state = FrameKvState::new(&config);
        let expected = layer_step(&config, &rope, &weights, &hidden, 0, &mut f32_state);

        let mut q8_state = FrameKvState::new(&config);
        let (cos, sin) = rope.row(0);
        let actual = layer_step_q8(
            &config,
            &weights,
            &quant,
            cos,
            sin,
            &hidden,
            &mut q8_state,
            ftts_kernels::int8::QuantLinearMode::W8A8(ftts_kernels::int8::KernelPlanV0::pinned(
                ftts_kernels::int8::Int8Tier::Autovec,
            )),
        );

        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let cosine = dot(&expected, &actual)
            / (dot(&expected, &expected).sqrt() * dot(&actual, &actual).sqrt());
        assert!(
            cosine > 0.99,
            "W8A8 layer step diverged from the f32 reference: cosine {cosine}"
        );
    }

    #[test]
    fn q8_embedding_gather_dequantizes_exactly_the_stored_rows() {
        // The Quantized arm's gather must reproduce the stored bytes' own dequantize
        // bit-for-bit — that is the whole contract the artifact-native path relies on —
        // and stay within the canonical quantizer's half-step bound of the source row.
        let hidden = 64_usize;
        let table = weights_of(RESIDUAL_VOCAB * hidden, 77);
        let q8 = ftts_kernels::int8::QuantizedMatrix::quantize(&table, RESIDUAL_VOCAB, hidden);
        let embeddings = ResidualEmbeddings::Quantized(std::slice::from_ref(&q8));

        for token in [0_usize, 1, 17, RESIDUAL_VOCAB / 2, RESIDUAL_VOCAB - 1] {
            let gathered = embeddings.row(0, token, hidden);
            let start = token * hidden;
            let scale = q8.scales[token];
            for (index, &value) in q8.data[start..start + hidden].iter().enumerate() {
                assert_eq!(
                    gathered[index].to_bits(),
                    (value as f32 * scale).to_bits(),
                    "gathered row {token} element {index} is not the stored byte's dequantize"
                );
            }
            for (index, gathered_value) in gathered.iter().enumerate() {
                let error = (gathered_value - table[start + index]).abs();
                assert!(
                    error <= scale * 0.5 + f32::EPSILON * scale.abs(),
                    "row {token} element {index} drifted {error:e} beyond half a step ({scale:e})"
                );
            }
        }
    }

    #[test]
    fn refined_head_without_widened_source_is_the_stored_rows_own_matvec() {
        // With no widened head resident (artifact-native Q8 hydration), the refine pass
        // must produce exactly the dequantized stored rows' scalar-dot values — self-
        // consistent with the coarse pass, which scores those same bytes.
        let vocab = 128_usize;
        let hidden = 32_usize;
        let head = weights_of(vocab * hidden, 505);
        let normed = weights_of(hidden, 909);
        let head_q8 = ftts_kernels::int8::QuantizedMatrix::quantize(&head, vocab, hidden);

        let mut logits = vec![0.0_f32; vocab];
        score_head_refined(
            &head_q8,
            None,
            &normed,
            ftts_kernels::int8::QuantLinearMode::W8A8(ftts_kernels::int8::KernelPlanV0::pinned(
                ftts_kernels::int8::Int8Tier::Scalar,
            )),
            &mut logits,
        );

        let mut checked = 0;
        for (token, logit) in logits.iter().enumerate() {
            let expected: f32 = head_q8.data[token * hidden..(token + 1) * hidden]
                .iter()
                .zip(&normed)
                .map(|(&byte, &weight)| f32::from(byte) * head_q8.scales[token] * weight)
                .sum();
            if *logit == f32::NEG_INFINITY {
                continue; // not a refine candidate this pass
            }
            assert_eq!(
                logit.to_bits(),
                expected.to_bits(),
                "refined logit {token} is not the dequantized row's own dot product"
            );
            checked += 1;
        }
        assert!(
            checked >= 2,
            "refine produced {checked} candidates; the fixture should admit more than one"
        );
    }

    /// Owns a whole microdecoder's worth of small test weights.
    struct TestBundle {
        layers_owned: Vec<TestLayer>,
        talker_codec_embedding: Vec<f32>,
        residual_embeddings: Vec<Vec<f32>>,
        heads: Vec<Vec<f32>>,
        final_norm: Vec<f32>,
        /// True when the random heads happen to make every depth pick the same code regardless of
        /// conditioning, which would make the autoregression test vacuous rather than failing.
        degenerate: bool,
    }

    impl TestBundle {
        fn new(config: &MicrodecoderConfig) -> Self {
            let layers_owned = (0..config.num_layers)
                .map(|i| TestLayer::new_seeded(config, 100 + i as u32))
                .collect();
            Self {
                layers_owned,
                talker_codec_embedding: weights_of(TALKER_CODEC_VOCAB * config.hidden_size, 200),
                residual_embeddings: (0..RESIDUAL_DEPTHS - 1)
                    .map(|i| weights_of(RESIDUAL_VOCAB * config.hidden_size, 300 + i as u32))
                    .collect(),
                heads: (0..RESIDUAL_DEPTHS)
                    .map(|i| weights_of(RESIDUAL_VOCAB * config.hidden_size, 400 + i as u32))
                    .collect(),
                final_norm: vec![1.0; config.hidden_size],
                degenerate: false,
            }
        }

        /// Borrowed views the caller must keep alive; assembled into [`MicrodecoderWeights`]
        /// by [`TestBundle::weights`].
        fn views(&self) -> (Vec<LayerWeights<'_>>, Vec<&[f32]>, Vec<&[f32]>) {
            (
                self.layers_owned.iter().map(TestLayer::borrow).collect(),
                self.residual_embeddings.iter().map(Vec::as_slice).collect(),
                self.heads.iter().map(Vec::as_slice).collect(),
            )
        }

        fn weights<'a>(
            &'a self,
            layers: &'a [LayerWeights<'a>],
            embeddings: &'a [&'a [f32]],
            heads: &'a [&'a [f32]],
        ) -> MicrodecoderWeights<'a> {
            MicrodecoderWeights {
                layers,
                talker_codec_embedding: &self.talker_codec_embedding,
                residual_embeddings: ResidualEmbeddings::Widened(embeddings.to_vec()),
                heads,
                final_norm: &self.final_norm,
            }
        }
    }

    impl TestLayer {
        fn new_seeded(config: &MicrodecoderConfig, seed: u32) -> Self {
            Self {
                input_norm: vec![1.0; config.hidden_size],
                q_proj: weights_of(config.q_width() * config.hidden_size, seed),
                k_proj: weights_of(config.kv_width() * config.hidden_size, seed + 1),
                v_proj: weights_of(config.kv_width() * config.hidden_size, seed + 2),
                q_norm: vec![1.0; config.head_dim],
                k_norm: vec![1.0; config.head_dim],
                o_proj: weights_of(config.hidden_size * config.q_width(), seed + 3),
                post_attention_norm: vec![1.0; config.hidden_size],
                gate_proj: weights_of(config.intermediate_size * config.hidden_size, seed + 4),
                up_proj: weights_of(config.intermediate_size * config.hidden_size, seed + 5),
                down_proj: weights_of(config.hidden_size * config.intermediate_size, seed + 6),
            }
        }
    }

    /// The ResidualCodeDecoder engine must produce bit-identical codes to the
    /// sequential baseline across every dispatchable tier and both selection
    /// modes (frankentts-k-rcd-engine-6e3 increment 1).
    #[test]
    fn residual_code_decoder_matches_the_sequential_baseline() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        let bundle = TestBundle::new(&config);
        let (layers, embeddings, heads) = bundle.views();
        let weights = bundle.weights(&layers, &embeddings, &heads);
        let quant: Vec<MicroLayerQuant> = layers
            .iter()
            .map(|layer| MicroLayerQuant::quantize(&config, layer))
            .collect();
        let quant_heads: Vec<QuantizedMatrix> = heads
            .iter()
            .map(|head| QuantizedMatrix::quantize(head, RESIDUAL_VOCAB, config.hidden_size))
            .collect();

        let mut routes: Vec<(&'static str, Option<MicroQuantRoute<'_>>)> = vec![("f32", None)];
        for tier in ftts_kernels::int8::Int8Tier::available() {
            routes.push((
                concat!("q8/", stringify!(tier)),
                Some(MicroQuantRoute {
                    layers: &quant,
                    heads: None,
                    mode: QuantLinearMode::W8A8(KernelPlanV0::pinned(tier)),
                }),
            ));
            routes.push((
                concat!("q8+heads/", stringify!(tier)),
                Some(MicroQuantRoute {
                    layers: &quant,
                    heads: Some(&quant_heads),
                    mode: QuantLinearMode::W8A8(KernelPlanV0::pinned(tier)),
                }),
            ));
        }

        for (label, route) in &routes {
            let mut engine = ResidualCodeDecoder::new(&config, &rope, &weights, *route);
            for seed in 0..4_u32 {
                let talker_hidden = weights_of(config.hidden_size, 900 + seed);
                let primary = (seed as usize * 29) % TALKER_CODEC_VOCAB;

                let mut reference_state = FrameState::new(&config);
                let mut expected_logits = Vec::new();
                let mut select_reference = |row: &[f32]| {
                    expected_logits
                        .push(row.iter().map(|value| value.to_bits()).collect::<Vec<_>>());
                    argmax(row)
                };
                let expected = match route {
                    Some(route) => decode_frame_with_selector_q8(
                        &config,
                        &rope,
                        &weights,
                        route,
                        &mut reference_state,
                        &talker_hidden,
                        primary,
                        &mut select_reference,
                    ),
                    None => decode_frame_with_selector(
                        &config,
                        &rope,
                        &weights,
                        &mut reference_state,
                        &talker_hidden,
                        primary,
                        &mut select_reference,
                    ),
                };

                engine.reset_frame();
                let mut codes = Vec::new();
                let mut actual_logits = Vec::new();
                engine.decode_frame_into(
                    &talker_hidden,
                    primary,
                    |row| {
                        actual_logits
                            .push(row.iter().map(|value| value.to_bits()).collect::<Vec<_>>());
                        argmax(row)
                    },
                    &mut codes,
                );
                assert_eq!(codes, expected, "route {label} seed {seed}");
                assert_eq!(
                    actual_logits, expected_logits,
                    "logits route {label} seed {seed}"
                );
            }
        }
    }

    fn assert_batch_f32_exact(actual: &[f32], expected: &[f32], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: shape");
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{label}: element {index}, actual {actual:?}, expected {expected:?}"
            );
        }
    }

    fn assert_batch_scratch_exact(
        actual: &ResidualCodeScratch,
        expected: &ResidualCodeScratch,
        label: &str,
    ) {
        assert_batch_f32_exact(&actual.hidden_buf, &expected.hidden_buf, label);
        assert_batch_f32_exact(&actual.next_buf, &expected.next_buf, label);
        assert_batch_f32_exact(&actual.normed_buf, &expected.normed_buf, label);
        assert_batch_f32_exact(&actual.logits_buf, &expected.logits_buf, label);
        for (layer, (actual, expected)) in actual
            .state
            .layers
            .iter()
            .zip(&expected.state.layers)
            .enumerate()
        {
            assert_eq!(
                actual.len(),
                expected.len(),
                "{label}: layer {layer} length"
            );
            for (head, (actual, expected)) in actual.keys.iter().zip(&expected.keys).enumerate() {
                assert_batch_f32_exact(
                    actual,
                    expected,
                    &format!("{label}: layer {layer}, key head {head}"),
                );
            }
            for (head, (actual, expected)) in actual.values.iter().zip(&expected.values).enumerate()
            {
                assert_batch_f32_exact(
                    actual,
                    expected,
                    &format!("{label}: layer {layer}, value head {head}"),
                );
            }
        }
    }

    #[test]
    fn cross_stream_q8_layer_matches_singletons_with_private_ragged_kv() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        let owned = TestLayer::new(&config);
        let weights = owned.borrow();
        let quant = MicroLayerQuant::quantize(&config, &weights);
        let tiers = ftts_kernels::int8::Int8Tier::available();
        let mut modes: Vec<_> = tiers
            .iter()
            .map(|&tier| QuantLinearMode::W8A8(KernelPlanV0::pinned(tier)))
            .collect();
        // Cross the real m > 4 dispatch boundary, not only pinned-tier plans.
        modes.push(QuantLinearMode::W8A8(KernelPlanV0 {
            decode_gemv: ftts_kernels::int8::Int8Tier::Scalar,
            batch_gemm: *tiers.last().expect("scalar is available"),
        }));
        modes.push(QuantLinearMode::W8A16);

        let mut workspace = ResidualBatchScratch::new();
        for mode in modes {
            // End with a smaller cohort to expose stale workspace rows.
            for count in [1, 2, 4, 5, 7, 2] {
                let mut actual: Vec<_> = (0..count)
                    .map(|_| ResidualCodeScratch::new(&config))
                    .collect();
                let mut expected: Vec<_> = (0..count)
                    .map(|_| ResidualCodeScratch::new(&config))
                    .collect();
                let mut codes = vec![Vec::new(); count];
                let inputs: Vec<Vec<f32>> = (0..count)
                    .map(|row| {
                        let magnitude = [0.0, 1e-5, 1.0, 1e3, -1e-3, 64.0, -32.0][row];
                        weights_of(config.hidden_size, 700 + row as u32)
                            .iter()
                            .map(|value| value * magnitude)
                            .collect()
                    })
                    .collect();
                for (index, (actual, expected)) in actual.iter_mut().zip(&mut expected).enumerate()
                {
                    // Histories differ in both length and contents. A shared cache
                    // or a padded mask that exposes a neighbour cannot pass.
                    for position in 0..index % 4 {
                        let prior =
                            weights_of(config.hidden_size, 2_000 + (index * 11 + position) as u32);
                        let (cos, sin) = rope.row(position);
                        let _ = layer_step_q8(
                            &config,
                            &weights,
                            &quant,
                            cos,
                            sin,
                            &prior,
                            &mut expected.state.layers[0],
                            mode,
                        );
                    }
                    actual.state.layers[0] = expected.state.layers[0].clone();
                    actual.hidden_buf.copy_from_slice(&inputs[index]);
                    expected.hidden_buf.copy_from_slice(&inputs[index]);
                }
                for step in 0..3 {
                    if step == 1 {
                        actual.reverse();
                        expected.reverse();
                    }
                    let rotary = rope.row(7 + step);
                    for row in &mut expected {
                        layer_step_q8_into(
                            &config,
                            &weights,
                            &quant,
                            rotary.0,
                            rotary.1,
                            &row.hidden_buf,
                            &mut row.state.layers[0],
                            mode,
                            &mut row.next_buf,
                        );
                        core::mem::swap(&mut row.hidden_buf, &mut row.next_buf);
                    }
                    {
                        let mut rows: Vec<_> = actual
                            .iter_mut()
                            .zip(&inputs)
                            .zip(&mut codes)
                            .map(|((scratch, input), codes_out)| ResidualBatchRow {
                                scratch,
                                talker_hidden: input,
                                primary_code: 0,
                                codes_out,
                            })
                            .collect();
                        workspace
                            .step_layer_q8(&config, &weights, &quant, rotary, 0, &mut rows, mode);
                    }
                    for (row, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                        assert_batch_scratch_exact(
                            actual,
                            expected,
                            &format!("{mode:?}, count {count}, step {step}, row {row}"),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn cross_stream_residual_frames_match_singletons_for_both_samplers_and_head_routes() {
        use crate::sampler::{QwenSampler, SamplingMode};

        let config = tiny();
        let rope = RopeTable::new(&config);
        let bundle = TestBundle::new(&config);
        let (layers, embeddings, heads) = bundle.views();
        let native_heads = vec![&[][..]; RESIDUAL_DEPTHS];
        let quant: Vec<_> = layers
            .iter()
            .map(|layer| MicroLayerQuant::quantize(&config, layer))
            .collect();
        let quant_heads: Vec<_> = heads
            .iter()
            .map(|head| QuantizedMatrix::quantize(head, RESIDUAL_VOCAB, config.hidden_size))
            .collect();
        let quant_embeddings: Vec<_> = embeddings
            .iter()
            .map(|table| QuantizedMatrix::quantize(table, RESIDUAL_VOCAB, config.hidden_size))
            .collect();
        let tiers = ftts_kernels::int8::Int8Tier::available();
        let modes = [
            QuantLinearMode::W8A8(KernelPlanV0 {
                decode_gemv: ftts_kernels::int8::Int8Tier::Scalar,
                batch_gemm: *tiers.last().expect("scalar is available"),
            }),
            QuantLinearMode::W8A16,
        ];
        let mut workspace = ResidualBatchScratch::new();
        for mode in modes {
            for head_route in 0..3 {
                let weights = MicrodecoderWeights {
                    layers: &layers,
                    talker_codec_embedding: &bundle.talker_codec_embedding,
                    residual_embeddings: if head_route == 2 {
                        ResidualEmbeddings::Quantized(&quant_embeddings)
                    } else {
                        ResidualEmbeddings::Widened(embeddings.clone())
                    },
                    heads: if head_route == 2 {
                        &native_heads
                    } else {
                        &heads
                    },
                    final_norm: &bundle.final_norm,
                };
                let route = MicroQuantRoute {
                    layers: &quant,
                    heads: (head_route != 0).then_some(quant_heads.as_slice()),
                    mode,
                };
                for sampling in [SamplingMode::CanonicalGreedy, SamplingMode::Production] {
                    for count in [7, 1, 5, 2, 4] {
                        let mut actual: Vec<_> = (0..count)
                            .map(|_| ResidualCodeScratch::new(&config))
                            .collect();
                        let mut expected: Vec<_> = (0..count)
                            .map(|_| ResidualCodeScratch::new(&config))
                            .collect();
                        let mut actual_codes = vec![Vec::new(); count];
                        let mut expected_codes = vec![Vec::new(); count];
                        let mut actual_samplers: Vec<_> = (0..count)
                            .map(|row| QwenSampler::seeded(900 + row as u64))
                            .collect();
                        let mut expected_samplers: Vec<_> = (0..count)
                            .map(|row| QwenSampler::seeded(900 + row as u64))
                            .collect();
                        // Retain state and RNG across frames: the batch must reset
                        // each KV without resetting or sharing a stream's sampler.
                        for frame in 0..2 {
                            let inputs: Vec<_> = (0..count)
                                .map(|row| {
                                    weights_of(
                                        config.hidden_size,
                                        3_000 + (frame * 101 + row) as u32,
                                    )
                                })
                                .collect();
                            let primaries: Vec<_> =
                                (0..count).map(|row| row * 29 + frame * 11).collect();
                            let mut expected_logits = vec![Vec::new(); count];
                            let mut actual_logits = vec![Vec::new(); count];
                            for row in 0..count {
                                expected[row].decode_frame_into(
                                    &config,
                                    &rope,
                                    &weights,
                                    Some(&route),
                                    &inputs[row],
                                    primaries[row],
                                    |logits| {
                                        expected_logits[row].push(
                                            logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                                        );
                                        expected_samplers[row]
                                            .select_microdecoder(logits, sampling)
                                            .expect("finite fixture logits")
                                            as usize
                                    },
                                    &mut expected_codes[row],
                                );
                            }
                            {
                                let mut rows: Vec<_> = actual
                                    .iter_mut()
                                    .zip(&inputs)
                                    .zip(&primaries)
                                    .zip(&mut actual_codes)
                                    .map(|(((scratch, input), &primary_code), codes_out)| {
                                        ResidualBatchRow {
                                            scratch,
                                            talker_hidden: input,
                                            primary_code,
                                            codes_out,
                                        }
                                    })
                                    .collect();
                                workspace.decode_frames_q8_into(
                                    &config,
                                    &rope,
                                    &weights,
                                    &route,
                                    &mut rows,
                                    |row, logits| {
                                        actual_logits[row].push(
                                            logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                                        );
                                        actual_samplers[row]
                                            .select_microdecoder(logits, sampling)
                                            .expect("finite fixture logits")
                                            as usize
                                    },
                                );
                            }
                            let label = format!(
                                "{mode:?}, head route {head_route}, {sampling:?}, \
                                 count {count}, frame {frame}"
                            );
                            assert_eq!(actual_codes, expected_codes, "{label}: residual codes");
                            for row in 0..count {
                                assert_eq!(
                                    actual_logits[row].len(),
                                    RESIDUAL_DEPTHS,
                                    "{label}: row {row} selector count"
                                );
                                assert_eq!(
                                    actual_logits[row], expected_logits[row],
                                    "{label}: row {row} head logits"
                                );
                                assert_batch_scratch_exact(
                                    &actual[row],
                                    &expected[row],
                                    &format!("{label}: row {row}"),
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cross_stream_empty_residual_cohort_does_not_sample() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        let bundle = TestBundle::new(&config);
        let (layers, embeddings, heads) = bundle.views();
        let weights = bundle.weights(&layers, &embeddings, &heads);
        let route = MicroQuantRoute {
            layers: &[],
            heads: None,
            mode: QuantLinearMode::W8A8(KernelPlanV0::pinned(ftts_kernels::int8::Int8Tier::Scalar)),
        };
        ResidualBatchScratch::new().decode_frames_q8_into(
            &config,
            &rope,
            &weights,
            &route,
            &mut [],
            |_, _| panic!("empty cohort must not sample"),
        );
    }

    /// The done-when's steady-state zero-allocation gate: after a warm-up
    /// frame, `decode_frame_into` performs zero allocations (per-thread
    /// counting allocator; the quant route is the production path).
    #[test]
    fn residual_code_decoder_decode_is_allocation_free_in_steady_state() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        let bundle = TestBundle::new(&config);
        let (layers, embeddings, heads) = bundle.views();
        let weights = bundle.weights(&layers, &embeddings, &heads);
        let quant: Vec<MicroLayerQuant> = layers
            .iter()
            .map(|layer| MicroLayerQuant::quantize(&config, layer))
            .collect();
        let route = MicroQuantRoute {
            layers: &quant,
            heads: None,
            mode: QuantLinearMode::W8A8(KernelPlanV0::pinned(
                ftts_kernels::int8::Int8Tier::available()[0],
            )),
        };
        let mut engine = ResidualCodeDecoder::new(&config, &rope, &weights, Some(route));

        let talker_hidden = weights_of(config.hidden_size, 777);
        let mut codes = Vec::new();
        // Warm-up: the thread-local scratch and the codes vector grow once here.
        engine.decode_frame_into(&talker_hidden, 11, argmax, &mut codes);

        let (_, count) = ftts_kernels::test_alloc::CountingAlloc::with_counting(|| {
            engine.decode_frame_into(&talker_hidden, 11, argmax, &mut codes);
        });
        assert_eq!(count, 0, "steady-state decode must not allocate");
    }

    #[test]
    fn measure_frankenmtp_drafter_greedy_acceptance_across_utterance() {
        let config = tiny();
        let rope = RopeTable::new(&config);
        let bundle = TestBundle::new(&config);
        let (layers, embeddings, heads) = bundle.views();
        let weights = bundle.weights(&layers, &embeddings, &heads);

        let mut drafter = FrankenMtpDrafter::new();
        let mut total_tokens = 0;
        let mut accepted_tokens = 0;
        let mut full_accept_frames = 0;
        let num_frames = 32;

        for frame_idx in 0..num_frames {
            let talker_hidden = weights_of(config.hidden_size, 1000 + frame_idx as u32);
            let primary_code = (frame_idx * 17) % TALKER_CODEC_VOCAB;

            let mut state = FrameState::new(&config);
            let result = decode_frame_greedy_speculative(
                &config,
                &rope,
                &weights,
                None,
                &mut state,
                &mut drafter,
                &talker_hidden,
                primary_code,
            )
            .unwrap();

            total_tokens += RESIDUAL_DEPTHS;
            accepted_tokens += result.accepted_prefix_len;
            if result.accepted_prefix_len == RESIDUAL_DEPTHS {
                full_accept_frames += 1;
            }
        }

        let p_token = accepted_tokens as f64 / total_tokens as f64;
        let alpha_full = full_accept_frames as f64 / num_frames as f64;
        println!(
            "FrankenMTP v1 greedy measurement: num_frames={num_frames}, p_token={p_token:.4}, alpha_full={alpha_full:.4}"
        );
        assert!(p_token <= 1.0);
    }

    #[test]
    fn test_frankenmtp_drafter_roundtrip_through_fttsdraft_abi() {
        let mut original = FrankenMtpDrafter::new();
        let frame1 = [
            10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150,
        ];
        let frame2 = [
            11, 21, 31, 41, 51, 61, 71, 81, 91, 101, 111, 121, 131, 141, 151,
        ];
        original.observe(&frame1);
        original.observe(&frame2);

        let draft1 = original.draft();

        // 1. Export to FttsDraft
        let artifact = original.to_draft_artifact("base_model_sha256_hash_12345");
        assert_eq!(artifact.header.drafter_name, "frankenmtp-v1-drafter");

        // 2. Binary encode
        let encoded_bytes = artifact.encode().expect("encode to binary");

        // 3. Binary decode
        let decoded_artifact = ftts_artifacts::fttsdraft::FttsDraft::decode(&encoded_bytes)
            .expect("decode from binary");
        decoded_artifact
            .verify_compatibility("base_model_sha256_hash_12345", 1)
            .expect("verify compatibility");

        // 4. Reconstruct drafter
        let reconstructed = FrankenMtpDrafter::from_draft_artifact(
            &decoded_artifact,
            "base_model_sha256_hash_12345",
        )
        .expect("reconstruct from artifact");

        // 5. Verify identical drafting behavior
        let draft2 = reconstructed.draft();
        assert_eq!(
            draft1, draft2,
            "draft predictions must be 100% identical after ABI roundtrip"
        );
        assert_eq!(original, reconstructed, "state must be identical");
    }

    #[test]
    fn frankenmtp_loader_enforces_model_compatibility_and_drafter_family() {
        use ftts_artifacts::fttsdraft::{CURRENT_ENGINE_ABI_VERSION, DraftError, DrafterType};

        let artifact = FrankenMtpDrafter::new().to_draft_artifact("model-a");
        assert!(FrankenMtpDrafter::from_draft_artifact(&artifact, "model-a").is_ok());
        assert!(matches!(
            FrankenMtpDrafter::from_draft_artifact(&artifact, "model-b"),
            Err(DraftError::IncompatibleBaseModel { .. })
        ));
        let mut disabled = artifact.clone();
        disabled.header.is_kill_switched = true;
        assert!(matches!(
            FrankenMtpDrafter::from_draft_artifact(&disabled, "model-a"),
            Err(DraftError::KillSwitched(_))
        ));
        let mut newer = artifact.clone();
        newer.header.engine_abi_version = CURRENT_ENGINE_ABI_VERSION + 1;
        assert!(matches!(
            FrankenMtpDrafter::from_draft_artifact(&newer, "model-a"),
            Err(DraftError::IncompatibleAbiVersion { .. })
        ));
        for invalid_header in 0..3 {
            let mut invalid = artifact.clone();
            match invalid_header {
                0 => invalid.header.drafter_type = DrafterType::ParallelHeads,
                1 => {
                    invalid.header.metadata.remove("drafter_family");
                }
                _ => invalid.header.target_layers.swap(0, 1),
            }
            assert!(matches!(
                FrankenMtpDrafter::from_draft_artifact(&invalid, "model-a"),
                Err(DraftError::CorruptHeader(_))
            ));
        }
    }

    #[test]
    fn frankenmtp_loader_rejects_malformed_public_tensors_without_panicking() {
        let artifact = FrankenMtpDrafter::new().to_draft_artifact("model");
        let payload_len = RESIDUAL_DEPTHS * TRANSITION_BUCKETS * 8;
        for length in [0, 1, 7, payload_len - 1, payload_len + 1] {
            let mut malformed = artifact.clone();
            malformed
                .tensors
                .get_mut("transition_buckets")
                .unwrap()
                .data
                .resize(length, 0);
            assert!(FrankenMtpDrafter::from_draft_artifact(&malformed, "model").is_err());
        }
        for defect in 0..6 {
            let mut malformed = artifact.clone();
            let tensor = malformed.tensors.get_mut("transition_buckets").unwrap();
            match defect {
                0 => tensor.name = "another_tensor".into(),
                1 => tensor.rows -= 1,
                2 => tensor.cols -= 1,
                3 => {
                    tensor.scales.pop();
                }
                4 => tensor.scales[0] = 2.0,
                _ => tensor.scales[0] = f32::NAN,
            }
            assert!(FrankenMtpDrafter::from_draft_artifact(&malformed, "model").is_err());
        }
    }

    #[test]
    fn frankenmtp_loader_validates_transition_records_after_container_integrity() {
        use ftts_artifacts::fttsdraft::FttsDraft;

        let cases = [
            (RESIDUAL_VOCAB as u16, 1, 1, false),
            (5, RESIDUAL_VOCAB as u16, 1, false),
            (6, 1, 1, false), // Source belongs to a different hash bucket.
            (u16::MAX, u16::MAX, 1, false),
            (u16::MAX, 5, 0, false),
            (5, u16::MAX, 0, false),
            (5, 99, 0, true),        // A learned counter may decay to zero.
            (5, 99, u32::MAX, true), // Counts saturate during observation.
        ];
        for (source, target, count, valid) in cases {
            let mut artifact = FrankenMtpDrafter::new().to_draft_artifact("model");
            let tensor = artifact.tensors.get_mut("transition_buckets").unwrap();
            let offset = (3 * TRANSITION_BUCKETS + 5) * 8;
            for (byte, value) in tensor.data[offset..offset + 8].iter_mut().zip(
                source
                    .to_le_bytes()
                    .into_iter()
                    .chain(target.to_le_bytes())
                    .chain(count.to_le_bytes()),
            ) {
                *byte = value as i8;
            }
            let decoded = FttsDraft::decode(&artifact.encode().unwrap()).unwrap();
            let restored = FrankenMtpDrafter::from_draft_artifact(&decoded, "model");
            assert_eq!(
                restored.is_ok(),
                valid,
                "source={source} target={target} count={count}"
            );
            if let Ok(restored) = restored {
                assert_eq!(
                    restored.transitions[3][5],
                    TransitionBucket {
                        source,
                        target,
                        count
                    }
                );
                assert!(restored.draft().iter().all(|code| *code < RESIDUAL_VOCAB));
            }
        }
    }

    #[test]
    fn frankenmtp_loader_requires_exact_previous_frame_instead_of_dropping_fields() {
        use ftts_artifacts::fttsdraft::FttsDraft;

        let valid = ["7"; RESIDUAL_DEPTHS].join(",");
        let mut bad_id = ["7"; RESIDUAL_DEPTHS];
        bad_id[7] = "2048";
        for previous in [
            String::new(),
            ["7"; RESIDUAL_DEPTHS - 1].join(","),
            format!("{valid},7"),
            format!("{valid},invalid"),
            format!("invalid,{valid}"),
            bad_id.join(","),
        ] {
            let mut artifact = FrankenMtpDrafter::new().to_draft_artifact("model");
            artifact
                .header
                .metadata
                .insert("previous_frame".into(), previous.clone());
            let decoded = FttsDraft::decode(&artifact.encode().unwrap()).unwrap();
            assert!(
                FrankenMtpDrafter::from_draft_artifact(&decoded, "model").is_err(),
                "accepted invalid previous_frame: {previous:?}"
            );
        }
        let mut artifact = FrankenMtpDrafter::new().to_draft_artifact("model");
        artifact
            .header
            .metadata
            .insert("previous_frame".into(), valid);
        let restored = FrankenMtpDrafter::from_draft_artifact(&artifact, "model").unwrap();
        assert_eq!(restored.draft(), [7; RESIDUAL_DEPTHS]);
    }
}

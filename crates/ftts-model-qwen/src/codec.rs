//! Safe f32 Qwen3-TTS 12 Hz speech-tokenizer decoder primitives.
//!
//! This is the correctness baseline for the codec path: SplitRVQ dequantization, the eight-layer
//! sliding-window pre-transformer, causal convolution, and SnakeBeta. The shipped checkpoint keeps
//! codec weights in f32, including the RVQ codebooks, so this module deliberately does no
//! quantization. Optimized kernels must reproduce this arithmetic before they become selectable.

use ftts_kernels::f32ref;
use ftts_kernels::int8::{KernelPlanV0, QuantizedMatrix, autotuned_plan, linear_q8_dynamic};
use std::collections::HashMap;
use std::ops::ControlFlow;
use std::sync::{Arc, Mutex, OnceLock};

/// The number of codec groups emitted per 80 ms frame.
pub const CODEC_GROUPS: usize = 16;
/// All live codec codebooks have this many entries; `semantic_codebook_size = 4096` is dead config.
pub const CODEBOOK_SIZE: usize = 2_048;
/// Residual-vector codebook width. It is not the 512-wide codec latent.
pub const CODEBOOK_DIM: usize = 256;
/// The codec latent width after each SplitRVQ output projection.
pub const CODEC_LATENT_DIM: usize = 512;
/// The pre-transformer's input/output width before its input projection.
pub const PRE_TRANSFORMER_LATENT_DIM: usize = 1_024;
/// The pre-transformer's hidden width.
pub const PRE_TRANSFORMER_HIDDEN_DIM: usize = 512;
/// The pre-transformer's attention width, deliberately wider than its hidden width.
pub const PRE_TRANSFORMER_ATTENTION_DIM: usize = 1_024;
/// The fixed attention window retained by every codec transformer layer.
pub const PRE_TRANSFORMER_WINDOW: usize = 72;
/// Codec RMSNorm epsilon. This differs from the talker epsilon.
pub const CODEC_RMS_NORM_EPS: f32 = 1e-5;
/// The codec's independent, plain RoPE base.
pub const CODEC_ROPE_THETA: f32 = 10_000.0;
/// Codebook normalisation floor from `EuclideanCodebook.decode`.
pub const CODEBOOK_USAGE_EPSILON: f32 = 1e-5;
/// `decoder.0`: 1024 input channels times a width-seven convolution.
pub const CODEC_MAX_INT8_REDUCTION_K: usize = 7_168;
/// Saturated U8S8 accumulation at the binding codec reduction length.
pub const CODEC_MAX_U8S8_ACCUMULATOR: i64 =
    u8::MAX as i64 * i8::MAX as i64 * CODEC_MAX_INT8_REDUCTION_K as i64;

/// Exact f32 geometry for the Qwen3-TTS 12 Hz codec decoder.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CodecConfig {
    /// Code groups per frame.
    pub groups: usize,
    /// Entries per codebook.
    pub codebook_size: usize,
    /// Codebook vector width.
    pub codebook_dim: usize,
    /// SplitRVQ output width.
    pub codec_latent_dim: usize,
    /// Pre-transformer input/output width.
    pub transformer_latent_dim: usize,
    /// Pre-transformer hidden width.
    pub transformer_hidden_dim: usize,
    /// Number of equal Q and KV heads; codec attention is not GQA.
    pub attention_heads: usize,
    /// Per-head width.
    pub attention_head_dim: usize,
    /// SwiGLU intermediate width.
    pub transformer_intermediate_dim: usize,
    /// Retained causal attention window.
    pub sliding_window: usize,
    /// Weight-only RMSNorm epsilon.
    pub rms_norm_eps: f32,
}

use crate::taps::{tap_emit, tap_hash_f32, taps_active};

impl Default for CodecConfig {
    fn default() -> Self {
        Self {
            groups: CODEC_GROUPS,
            codebook_size: CODEBOOK_SIZE,
            codebook_dim: CODEBOOK_DIM,
            codec_latent_dim: CODEC_LATENT_DIM,
            transformer_latent_dim: PRE_TRANSFORMER_LATENT_DIM,
            transformer_hidden_dim: PRE_TRANSFORMER_HIDDEN_DIM,
            attention_heads: 16,
            attention_head_dim: 64,
            transformer_intermediate_dim: 1_024,
            sliding_window: PRE_TRANSFORMER_WINDOW,
            rms_norm_eps: CODEC_RMS_NORM_EPS,
        }
    }
}

impl CodecConfig {
    /// Total Q/K/V projection width.
    #[must_use]
    pub const fn attention_dim(self) -> usize {
        self.attention_heads * self.attention_head_dim
    }
}

/// A named refusal from codec input or weight validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodecError {
    /// An unnormalised codebook does not match the configured geometry.
    CodebookShape,
    /// A codebook usage row is non-finite and therefore cannot be materialised safely.
    NonFiniteClusterUsage { row: usize },
    /// A codec id lies outside the sole valid range, `0..CODEBOOK_SIZE`.
    InvalidCode {
        frame: usize,
        group: usize,
        code: i32,
    },
    /// A caller supplied a code layout inconsistent with the exact 16-group decoder.
    CodeLayout,
    /// A requested U8S8 reduction cannot safely accumulate in i32.
    I32AccumulatorOverflow { reduction_k: usize },
    /// A retained cohort activation buffer cannot be reserved without exceeding capacity or
    /// available memory. Other packet rows may continue decoding.
    ScratchAllocation { elements: usize },
    /// A saved streaming-state blob does not fit this decoder (truncated, foreign version, or a
    /// buffer whose length this geometry could never hold).
    StateBlob { reason: &'static str },
}

/// Little-endian writer/reader for [`CodecStreamingState::save`] / `restore` blobs.
///
/// f32 values travel as their exact bits, so a restored state is bit-identical to the saved one.
mod state_blob {
    use super::CodecError;

    pub(super) const MAGIC: &[u8; 8] = b"FTCSTATE";
    pub(super) const VERSION: u32 = 1;

    pub(super) fn put_usize(out: &mut Vec<u8>, value: usize) {
        out.extend_from_slice(&(value as u64).to_le_bytes());
    }

    pub(super) fn put_f32s(out: &mut Vec<u8>, values: &[f32]) {
        put_f32_parts(out, values, &[]);
    }

    pub(super) fn put_f32_parts(out: &mut Vec<u8>, first: &[f32], second: &[f32]) {
        put_usize(out, first.len() + second.len());
        for value in first.iter().chain(second) {
            out.extend_from_slice(&value.to_bits().to_le_bytes());
        }
    }

    pub(super) fn take<'a>(input: &mut &'a [u8], len: usize) -> Result<&'a [u8], CodecError> {
        if input.len() < len {
            return Err(CodecError::StateBlob {
                reason: "truncated",
            });
        }
        let (head, rest) = input.split_at(len);
        *input = rest;
        Ok(head)
    }

    pub(super) fn get_usize(input: &mut &[u8]) -> Result<usize, CodecError> {
        let bytes = take(input, 8)?;
        usize::try_from(u64::from_le_bytes(bytes.try_into().expect("8 bytes"))).map_err(|_| {
            CodecError::StateBlob {
                reason: "count exceeds usize",
            }
        })
    }

    /// Reads a float buffer whose length must be a multiple of `stride` and at most `max`.
    pub(super) fn get_f32s(
        input: &mut &[u8],
        stride: usize,
        max: usize,
    ) -> Result<Vec<f32>, CodecError> {
        let len = get_usize(input)?;
        if len > max || (stride > 0 && !len.is_multiple_of(stride)) {
            return Err(CodecError::StateBlob {
                reason: "buffer length outside this decoder's geometry",
            });
        }
        let bytes = take(
            input,
            len.checked_mul(4).ok_or(CodecError::StateBlob {
                reason: "buffer length overflow",
            })?,
        )?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|quad| f32::from_bits(u32::from_le_bytes(*quad)))
            .collect())
    }
}

/// Per-thread scratch buffers for the codec's large per-packet temporaries.
///
/// The im2col columns alone reach ~20 MB per call at `decoder.4` with a four-frame packet
/// (7,680 positions × 672 reductions). Allocating, zero-filling, and freeing that every call made
/// ~14% of codec time kernel page-fault handling (≈595K minor faults per 48 decoded frames on an
/// x86 host). Reusing one buffer per role per thread removes it, and keeps steady-state decode free
/// of allocator activity as the doctrine asks. Contents never leak between calls: every user
/// writes each element it later reads.
mod scratch {
    use std::cell::RefCell;
    use std::thread::LocalKey;

    thread_local! {
        pub(super) static IM2COL: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
        pub(super) static TCONV_COLUMNS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
        pub(super) static STREAM_JOINED: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
        pub(super) static STREAM_OUTPUT: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    }

    /// Lends `slot`'s buffer, sized to `len`, to `body`. The buffer is taken out of the slot for
    /// the duration (and put back after), so a nested use of the same role simply allocates
    /// instead of panicking on a double borrow. Stale contents may remain: `body` must write every
    /// element it reads.
    pub(super) fn with<R>(
        slot: &'static LocalKey<RefCell<Vec<f32>>>,
        len: usize,
        body: impl FnOnce(&mut [f32]) -> R,
    ) -> R {
        let mut buffer = slot.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        if buffer.len() < len {
            buffer.resize(len, 0.0);
        }
        let result = body(&mut buffer[..len]);
        slot.with(|cell| *cell.borrow_mut() = buffer);
        result
    }
}

/// A high-precision codebook materialised from upstream's unnormalised storage.
///
/// The checkpoint stores `embedding_sum` rather than lookup-ready vectors. Materialising the
/// division once preserves the reference's `clamp(cluster_usage, 1e-5)` semantics while keeping
/// the decode loop free of an avoidable branch and division per emitted code.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterializedCodebook {
    entries: Vec<f32>,
    rows: usize,
    dim: usize,
}

impl MaterializedCodebook {
    /// Materialise `embedding_sum / max(cluster_usage, 1e-5)` row by row.
    pub fn from_unnormalized(
        embedding_sum: &[f32],
        cluster_usage: &[f32],
        rows: usize,
        dim: usize,
    ) -> Result<Self, CodecError> {
        let Some(expected_entries) = rows.checked_mul(dim) else {
            return Err(CodecError::CodebookShape);
        };
        if embedding_sum.len() != expected_entries || cluster_usage.len() != rows {
            return Err(CodecError::CodebookShape);
        }
        let mut entries = vec![0.0f32; embedding_sum.len()];
        for row in 0..rows {
            let usage = cluster_usage[row];
            if !usage.is_finite() {
                return Err(CodecError::NonFiniteClusterUsage { row });
            }
            let divisor = usage.max(CODEBOOK_USAGE_EPSILON);
            let input = &embedding_sum[row * dim..row * dim + dim];
            let output = &mut entries[row * dim..row * dim + dim];
            for index in 0..dim {
                output[index] = input[index] / divisor;
            }
        }
        Ok(Self { entries, rows, dim })
    }

    /// Add one code vector to `output`.
    fn add_code(
        &self,
        code: i32,
        frame: usize,
        group: usize,
        output: &mut [f32],
    ) -> Result<(), CodecError> {
        if code < 0
            || usize::try_from(code)
                .ok()
                .is_none_or(|entry| entry >= self.rows)
            || output.len() != self.dim
        {
            return Err(CodecError::InvalidCode { frame, group, code });
        }
        let entry = code as usize;
        let source = &self.entries[entry * self.dim..entry * self.dim + self.dim];
        for index in 0..self.dim {
            output[index] += source[index];
        }
        Ok(())
    }

    /// The materialised lookup table as `[rows, dim]`.
    #[must_use]
    pub fn entries(&self) -> &[f32] {
        &self.entries
    }
}

/// Borrowed SplitRVQ decode weights. The first branch handles group zero; the rest handles groups 1–15.
#[derive(Clone, Copy, Debug)]
pub struct SplitResidualVectorQuantizer<'a> {
    /// The semantic group-zero codebook.
    pub first_codebook: &'a MaterializedCodebook,
    /// The fifteen acoustic codebooks, in code-group order.
    pub rest_codebooks: &'a [MaterializedCodebook],
    /// `rvq_first.output_proj.weight`, `[512, 256]`, bias-free.
    pub first_output_proj: &'a [f32],
    /// `rvq_rest.output_proj.weight`, `[512, 256]`, bias-free.
    pub rest_output_proj: &'a [f32],
}

impl SplitResidualVectorQuantizer<'_> {
    /// Decode `[frames, 16]` identity-mapped codec ids to `[frames, 512]` latents.
    ///
    /// The two output-projected branches are added, exactly as the upstream split quantizer does.
    pub fn decode(
        &self,
        config: CodecConfig,
        codes: &[i32],
        frames: usize,
        output: &mut [f32],
    ) -> Result<(), CodecError> {
        if codes.len() != frames * config.groups
            || self.rest_codebooks.len() != config.groups.saturating_sub(1)
            || self.first_codebook.rows != config.codebook_size
            || self.first_codebook.dim != config.codebook_dim
            || self.first_output_proj.len() != config.codec_latent_dim * config.codebook_dim
            || self.rest_output_proj.len() != config.codec_latent_dim * config.codebook_dim
            || output.len() != frames * config.codec_latent_dim
        {
            return Err(CodecError::CodeLayout);
        }

        let mut first = vec![0.0f32; frames * config.codebook_dim];
        let mut rest = vec![0.0f32; frames * config.codebook_dim];
        for frame in 0..frames {
            self.first_codebook.add_code(
                codes[frame * config.groups],
                frame,
                0,
                &mut first[frame * config.codebook_dim..(frame + 1) * config.codebook_dim],
            )?;
            for (index, codebook) in self.rest_codebooks.iter().enumerate() {
                codebook.add_code(
                    codes[frame * config.groups + index + 1],
                    frame,
                    index + 1,
                    &mut rest[frame * config.codebook_dim..(frame + 1) * config.codebook_dim],
                )?;
            }
        }

        // Both `output_proj` are `Conv1d` with kernel 1 in the checkpoint —
        // `decoder.quantizer.rvq_{first,rest}.output_proj.weight` carry the 3-D shape
        // `[512, 256, 1]`, not the 2-D shape an `nn.Linear` would. So they follow the convolution
        // rule measured in `causal_conv1d`: the reduction belongs to the platform BLAS. At kernel 1
        // the `im2col` unfolding is the identity, so the GEMM is issued directly on the codebook
        // sums; both are bias-free, so it runs at `beta = 0`. Off Apple platforms this degrades to
        // the scalar reduction, which is what these calls did before.
        let mut first_projected = vec![0.0f32; output.len()];
        let mut rest_projected = vec![0.0f32; output.len()];
        f32ref::linear_with_accumulation(
            &first,
            self.first_output_proj,
            None,
            frames,
            config.codebook_dim,
            config.codec_latent_dim,
            if ftts_kernels::f32ref::canonical_norm_requested() {
                f32ref::F32LinearAccumulation::Scalar
            } else {
                f32ref::F32LinearAccumulation::AccelerateRowInvariant
            },
            &mut first_projected,
        );
        f32ref::linear_with_accumulation(
            &rest,
            self.rest_output_proj,
            None,
            frames,
            config.codebook_dim,
            config.codec_latent_dim,
            if ftts_kernels::f32ref::canonical_norm_requested() {
                f32ref::F32LinearAccumulation::Scalar
            } else {
                f32ref::F32LinearAccumulation::AccelerateRowInvariant
            },
            &mut rest_projected,
        );
        for index in 0..output.len() {
            output[index] = first_projected[index] + rest_projected[index];
        }
        Ok(())
    }
}

/// Fill the plain codec RoPE rows for one absolute position.
///
/// The reference uses `rotate_half`, so each pair-frequency row is duplicated into the two halves
/// of `cos` and `sin`. This is intentionally separate from both talker mRoPE and microdecoder RoPE.
pub fn codec_rope_rows(position: usize, head_dim: usize, cos: &mut [f32], sin: &mut [f32]) {
    assert!(
        head_dim.is_multiple_of(2),
        "codec RoPE requires an even head dimension"
    );
    assert_eq!(cos.len(), head_dim, "codec RoPE cos width");
    assert_eq!(sin.len(), head_dim, "codec RoPE sin width");
    let half = head_dim / 2;
    let canonical = ftts_kernels::f32ref::canonical_norm_requested();
    for index in 0..half {
        let angle = if canonical {
            let inv_freq =
                ftts_kernels::f32ref::canonical_rope_inv_freq(CODEC_ROPE_THETA, index, head_dim);
            position as f32 * inv_freq
        } else {
            let exponent = (2 * index) as f32 / head_dim as f32;
            // The reference forms `inv_freq = 1 / theta^(2i/d)` once and multiplies by the
            // position; dividing the position directly lands on different bits.
            let inv_freq = CODEC_ROPE_THETA.powf(exponent).recip();
            position as f32 * inv_freq
        };
        let (sine, cosine) = if canonical {
            ftts_kernels::f32ref::canonical_sin_cos_f32(angle)
        } else {
            (angle.sin(), angle.cos())
        };
        cos[index] = cosine;
        cos[index + half] = cosine;
        sin[index] = sine;
        sin[index + half] = sine;
    }
}

/// One codec pre-transformer layer's borrowed f32 weights.
#[derive(Clone, Copy, Debug)]
pub struct CodecTransformerLayerWeights<'a> {
    /// Input RMSNorm scale, `[512]`.
    pub input_layernorm: &'a [f32],
    /// Query, key, and value projections, each `[1024, 512]` and bias-free.
    pub q_proj: &'a [f32],
    pub k_proj: &'a [f32],
    pub v_proj: &'a [f32],
    /// Attention output projection, `[512, 1024]`, bias-free.
    pub o_proj: &'a [f32],
    /// Learned LayerScale on the attention branch, `[512]`.
    pub self_attn_layer_scale: &'a [f32],
    /// Post-attention RMSNorm scale, `[512]`.
    pub post_attention_layernorm: &'a [f32],
    /// Bias-free SwiGLU projections.
    pub gate_proj: &'a [f32],
    pub up_proj: &'a [f32],
    pub down_proj: &'a [f32],
    /// Learned LayerScale on the MLP branch, `[512]`.
    pub mlp_layer_scale: &'a [f32],
}

/// Bounded per-layer K/V state for causal codec decoding.
#[derive(Clone, Debug)]
pub struct CodecKvCache {
    /// Physical row holding the oldest live position. Zero until the first eviction.
    oldest: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
    positions: usize,
    width: usize,
    capacity: usize,
}

impl CodecKvCache {
    /// Make an empty cache retaining at most the configured sliding window.
    #[must_use]
    pub fn new(config: CodecConfig) -> Self {
        Self {
            oldest: 0,
            keys: Vec::with_capacity(config.sliding_window * config.attention_dim()),
            values: Vec::with_capacity(config.sliding_window * config.attention_dim()),
            positions: 0,
            width: config.attention_dim(),
            capacity: config.sliding_window,
        }
    }

    /// Number of live attention positions.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.positions
    }

    /// Whether no attention positions are live yet.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.positions == 0
    }

    /// Drop all positions while retaining allocation for the next utterance.
    pub fn clear(&mut self) {
        self.keys.clear();
        self.values.clear();
        self.positions = 0;
        self.oldest = 0;
    }

    fn chronological<'a>(&self, buffer: &'a [f32]) -> (&'a [f32], &'a [f32]) {
        let (before, after) = buffer.split_at(self.oldest * self.width);
        (after, before)
    }

    fn rows<'a>(&self, buffer: &'a [f32]) -> impl Iterator<Item = &'a [f32]> {
        let (first, second) = self.chronological(buffer);
        first
            .chunks_exact(self.width)
            .chain(second.chunks_exact(self.width))
    }

    fn save(&self, out: &mut Vec<u8>) {
        // Version 1 stores chronological rows, independent of the physical ring position.
        state_blob::put_usize(out, self.positions);
        for buffer in [&self.keys, &self.values] {
            let (first, second) = self.chronological(buffer);
            state_blob::put_f32_parts(out, first, second);
        }
    }

    fn restore(&mut self, input: &mut &[u8]) -> Result<(), CodecError> {
        let positions = state_blob::get_usize(input)?;
        let max = self.capacity * self.width;
        let keys = state_blob::get_f32s(input, self.width, max)?;
        let values = state_blob::get_f32s(input, self.width, max)?;
        if positions > self.capacity
            || keys.len() != positions * self.width
            || values.len() != keys.len()
        {
            return Err(CodecError::StateBlob {
                reason: "KV cache positions disagree with its buffers",
            });
        }
        self.positions = positions;
        self.oldest = 0;
        self.keys = keys;
        self.values = values;
        Ok(())
    }

    fn push(&mut self, key: &[f32], value: &[f32]) {
        assert_eq!(key.len(), self.width, "codec key width");
        assert_eq!(value.len(), self.width, "codec value width");
        if self.positions == self.capacity {
            let start = self.oldest * self.width;
            self.keys[start..start + self.width].copy_from_slice(key);
            self.values[start..start + self.width].copy_from_slice(value);
            self.oldest += 1;
            if self.oldest == self.capacity {
                self.oldest = 0;
            }
            return;
        }
        self.keys.extend_from_slice(key);
        self.values.extend_from_slice(value);
        self.positions += 1;
    }
}

/// Run a single causal pre-transformer step, mutating its 512-wide residual state.
///
/// Codec attention has 16 Q and 16 KV heads (no GQA, no QK-Norm). Both residual branches carry
/// mandatory LayerScale; omitting either produces plausible but fixture-divergent audio.
pub fn forward_codec_transformer_step(
    config: CodecConfig,
    weights: CodecTransformerLayerWeights<'_>,
    position: usize,
    state: &mut [f32],
    cache: &mut CodecKvCache,
) {
    let hidden = config.transformer_hidden_dim;
    let attention = config.attention_dim();
    let intermediate = config.transformer_intermediate_dim;
    assert_eq!(state.len(), hidden, "codec transformer state width");
    assert_eq!(cache.width, attention, "codec KV cache geometry");
    assert_eq!(
        cache.capacity, config.sliding_window,
        "codec KV cache window"
    );

    // Lanes-4 squared-sum and divide-normalized softmax measurably track the reference's CPU
    // reductions closest on this tier (talker layer-00 bisect evidence, mirrored by the codec L2
    // ratchet); scalar forms sit an order of magnitude further from the oracle.
    let mut normed = vec![0.0f32; hidden];
    f32ref::rms_norm_with_arithmetic(
        state,
        weights.input_layernorm,
        config.rms_norm_eps,
        1,
        hidden,
        f32ref::F32RmsNormArithmetic::Lanes4ReciprocalSqrt,
        &mut normed,
    );
    if crate::taps::taps_active() {
        crate::taps::tap_emit(&format!(
            "ftts-tapT a-norm={:016x}",
            crate::taps::tap_hash_f32(&normed),
        ));
    }
    let mut query = vec![0.0f32; attention];
    let mut key = vec![0.0f32; attention];
    let mut value = vec![0.0f32; attention];
    dense_linear(
        DenseClass::Transformer,
        &normed,
        weights.q_proj,
        None,
        1,
        hidden,
        attention,
        &mut query,
    );
    dense_linear(
        DenseClass::Transformer,
        &normed,
        weights.k_proj,
        None,
        1,
        hidden,
        attention,
        &mut key,
    );
    dense_linear(
        DenseClass::Transformer,
        &normed,
        weights.v_proj,
        None,
        1,
        hidden,
        attention,
        &mut value,
    );

    let mut cos = vec![0.0f32; config.attention_head_dim];
    let mut sin = vec![0.0f32; config.attention_head_dim];
    codec_rope_rows(position, config.attention_head_dim, &mut cos, &mut sin);
    for head in 0..config.attention_heads {
        let offset = head * config.attention_head_dim;
        f32ref::apply_rope_in_place(
            &mut query[offset..offset + config.attention_head_dim],
            &cos,
            &sin,
        );
        f32ref::apply_rope_in_place(
            &mut key[offset..offset + config.attention_head_dim],
            &cos,
            &sin,
        );
    }
    cache.push(&key, &value);

    let mut context = vec![0.0f32; attention];
    let mut scores = vec![0.0f32; cache.len()];
    let scaling = (config.attention_head_dim as f32).sqrt().recip();
    for head in 0..config.attention_heads {
        let head_offset = head * config.attention_head_dim;
        for (score, row) in scores.iter_mut().zip(cache.rows(&cache.keys)) {
            let cached_key = &row[head_offset..head_offset + config.attention_head_dim];
            let mut dot = 0.0f32;
            for lane in 0..config.attention_head_dim {
                dot += query[head_offset + lane] * cached_key[lane];
            }
            *score = dot * scaling;
        }
        f32ref::softmax_rows_with_arithmetic(
            &mut scores,
            1,
            cache.len(),
            if ftts_kernels::f32ref::canonical_norm_requested() {
                f32ref::F32SoftmaxArithmetic::Canonical
            } else {
                f32ref::F32SoftmaxArithmetic::Divide
            },
        );
        let target = &mut context[head_offset..head_offset + config.attention_head_dim];
        target.fill(0.0);
        for (&score, row) in scores.iter().zip(cache.rows(&cache.values)) {
            let cached_value = &row[head_offset..head_offset + config.attention_head_dim];
            for lane in 0..config.attention_head_dim {
                target[lane] += score * cached_value[lane];
            }
        }
    }

    let mut attention_output = vec![0.0f32; hidden];
    dense_linear(
        DenseClass::Transformer,
        &context,
        weights.o_proj,
        None,
        1,
        attention,
        hidden,
        &mut attention_output,
    );
    for index in 0..hidden {
        state[index] += weights.self_attn_layer_scale[index] * attention_output[index];
    }

    f32ref::rms_norm_with_arithmetic(
        state,
        weights.post_attention_layernorm,
        config.rms_norm_eps,
        1,
        hidden,
        f32ref::F32RmsNormArithmetic::Lanes4ReciprocalSqrt,
        &mut normed,
    );
    let mut gate = vec![0.0f32; intermediate];
    let mut up = vec![0.0f32; intermediate];
    dense_linear(
        DenseClass::Transformer,
        &normed,
        weights.gate_proj,
        None,
        1,
        hidden,
        intermediate,
        &mut gate,
    );
    dense_linear(
        DenseClass::Transformer,
        &normed,
        weights.up_proj,
        None,
        1,
        hidden,
        intermediate,
        &mut up,
    );
    f32ref::silu_mul_in_place_with_arithmetic(
        &mut gate,
        &up,
        if ftts_kernels::f32ref::canonical_norm_requested() {
            f32ref::F32SiluArithmetic::Canonical
        } else {
            f32ref::F32SiluArithmetic::Divide
        },
    );
    let mut mlp_output = vec![0.0f32; hidden];
    dense_linear(
        DenseClass::Transformer,
        &gate,
        weights.down_proj,
        None,
        1,
        intermediate,
        hidden,
        &mut mlp_output,
    );
    for index in 0..hidden {
        state[index] += weights.mlp_layer_scale[index] * mlp_output[index];
    }
}

/// Borrowed pre-transformer weights surrounding its eight causal layers.
#[derive(Clone, Debug)]
pub struct CodecPreTransformerWeights<'a> {
    /// Biased 1024→512 input projection.
    pub input_proj: &'a [f32],
    pub input_proj_bias: &'a [f32],
    /// Eight sliding-window layers.
    pub layers: &'a [CodecTransformerLayerWeights<'a>],
    /// Final RMSNorm scale.
    pub final_norm: &'a [f32],
    /// Biased 512→1024 output projection.
    pub output_proj: &'a [f32],
    pub output_proj_bias: &'a [f32],
}

/// Decode codec latents through the streaming pre-transformer.
///
/// `caches` is reused across packets. Calling this once per frame or once for the whole utterance
/// executes the same per-frame operations in the same order.
pub fn forward_codec_pre_transformer(
    config: CodecConfig,
    weights: &CodecPreTransformerWeights<'_>,
    start_position: usize,
    input: &[f32],
    frames: usize,
    caches: &mut [CodecKvCache],
    output: &mut [f32],
) {
    // The infallible caller preserves the original, uninterrupted graph.
    let _ = forward_codec_pre_transformer_checked(
        config,
        weights,
        start_position,
        input,
        frames,
        caches,
        output,
        &mut || Ok::<(), std::convert::Infallible>(()),
    );
}

#[allow(clippy::too_many_arguments)]
fn forward_codec_pre_transformer_checked<E>(
    config: CodecConfig,
    weights: &CodecPreTransformerWeights<'_>,
    start_position: usize,
    input: &[f32],
    frames: usize,
    caches: &mut [CodecKvCache],
    output: &mut [f32],
    checkpoint: &mut impl FnMut() -> Result<(), E>,
) -> Result<(), E> {
    assert_eq!(
        input.len(),
        frames * config.transformer_latent_dim,
        "codec pre-transformer input"
    );
    assert_eq!(
        output.len(),
        frames * config.transformer_latent_dim,
        "codec pre-transformer output"
    );
    assert_eq!(
        weights.layers.len(),
        caches.len(),
        "one cache per codec transformer layer"
    );
    assert_eq!(
        weights.input_proj.len(),
        config.transformer_hidden_dim * config.transformer_latent_dim
    );
    assert_eq!(weights.input_proj_bias.len(), config.transformer_hidden_dim);
    assert_eq!(weights.final_norm.len(), config.transformer_hidden_dim);
    assert_eq!(
        weights.output_proj.len(),
        config.transformer_latent_dim * config.transformer_hidden_dim
    );
    assert_eq!(
        weights.output_proj_bias.len(),
        config.transformer_latent_dim
    );
    let mut hidden = vec![0.0f32; frames * config.transformer_hidden_dim];
    dense_linear(
        DenseClass::Transformer,
        input,
        weights.input_proj,
        Some(weights.input_proj_bias),
        frames,
        config.transformer_latent_dim,
        config.transformer_hidden_dim,
        &mut hidden,
    );
    for frame in 0..frames {
        let state = &mut hidden
            [frame * config.transformer_hidden_dim..(frame + 1) * config.transformer_hidden_dim];
        for (layer, cache) in weights.layers.iter().copied().zip(caches.iter_mut()) {
            checkpoint()?;
            forward_codec_transformer_step(config, layer, start_position + frame, state, cache);
        }
    }
    checkpoint()?;
    let mut normed = vec![0.0f32; hidden.len()];
    f32ref::rms_norm_with_arithmetic(
        &hidden,
        weights.final_norm,
        config.rms_norm_eps,
        frames,
        config.transformer_hidden_dim,
        f32ref::F32RmsNormArithmetic::Lanes4ReciprocalSqrt,
        &mut normed,
    );
    dense_linear(
        DenseClass::Transformer,
        &normed,
        weights.output_proj,
        Some(weights.output_proj_bias),
        frames,
        config.transformer_hidden_dim,
        config.transformer_latent_dim,
        output,
    );
    Ok(())
}

/// The armed codec W8A8 route: dispatch tier plus a per-weight quantization memo.
///
/// The memo is keyed by the weight slice's address and length, with the first and last element
/// bits stored as a fingerprint: checkpoint tensors live for the process, but if an entry's
/// fingerprint ever disagrees (a dropped checkpoint's allocation reused), the entry is
/// requantized rather than trusted. This stays a private implementation detail of
/// [`dense_linear`]; the artifact-fed `.fttspack` route replaces it when that lands.
type QuantMemoKey = (usize, usize, usize, usize);
type QuantMemoEntry = Arc<(u32, u32, QuantizedMatrix)>;
type QuantMemoMap = Mutex<HashMap<QuantMemoKey, QuantMemoEntry>>;

struct CodecInt8Route {
    plan: KernelPlanV0,
    transformer: bool,
    convnext: bool,
    memo: QuantMemoMap,
}

/// Which family of dense projections a [`dense_linear`] call belongs to.
///
/// Kept coarse on purpose: the two families run at very different sample rates (the transformer
/// at 12.5 Hz latent rate, ConvNeXt inside the upsample cascade approaching 24 kHz), so they
/// differ in both cost share and quantization sensitivity. `FTTS_INT8_CODEC` accepts
/// `1`/`all`, `transformer`, or `convnext` so the two can be measured separately.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DenseClass {
    /// Pre-transformer projections and the eight transformer layers.
    Transformer,
    /// ConvNeXt pointwise projections inside the upsample stages.
    ConvNext,
}

/// `FTTS_INT8_CODEC=1` arms W8A8 for the codec's dense projections (staged lever 4).
///
/// Default off: the scalar f32 reduction is the oracle-parity route (see the negative-evidence
/// note above [`causal_conv1d`]). Armed, the dense projections trade that exactness for int8
/// speed; the convolutions keep their parity-pinned BLAS route either way, and the RVQ
/// codebooks are gathers, untouched by any quantization. Read once per process.
fn codec_int8_route() -> Option<&'static CodecInt8Route> {
    static ROUTE: OnceLock<Option<CodecInt8Route>> = OnceLock::new();
    ROUTE
        .get_or_init(|| {
            // Default: NO codec int8 — the dense fall-through's named BLAS reduction measured
            // faster than the convnext int8 arm in every interleaved round (20.5/21.1/21.2 vs
            // 21.1/22.1/22.1 ms/frame, 2026-08-09) while tracking the oracle's own addmm
            // arithmetic more closely (the codec_decode_l2 ratchet tightened at all eight
            // transformer seams). Quantizing the codec now costs speed AND fidelity; the arms
            // stay opt-in for A/B.
            let env_value = std::env::var("FTTS_INT8_CODEC").ok();
            let (transformer, convnext) = codec_int8_route_decision(
                ftts_kernels::route::reference_pinned(),
                env_value.as_deref(),
            )?;
            Some(CodecInt8Route {
                plan: autotuned_plan(),
                transformer,
                convnext,
                memo: Mutex::new(HashMap::new()),
            })
        })
        .as_ref()
}

/// Forget memoized quantizations when an owning codec checkpoint is retired.
///
/// The cache key deliberately uses a borrowed weight's allocation address so the hot path does
/// not hash multi-megabyte tensors on every projection. That is valid only for the lifetime of
/// the checkpoint which owns the allocation: an allocator may later reuse the same address for a
/// different tensor whose shape and endpoint fingerprint happen to match. Clearing at the owner
/// boundary prevents that ABA reuse. Concurrent decodes are safe because they clone the cached
/// `Arc` before releasing the mutex; clearing only removes future lookup entries.
pub(crate) fn clear_codec_int8_memo() {
    if let Some(route) = codec_int8_route() {
        clear_codec_int8_memo_entries(&route.memo);
    }
}

fn clear_codec_int8_memo_entries(memo: &QuantMemoMap) {
    memo.lock().expect("codec int8 memo poisoned").clear();
}

/// The `FTTS_INT8_CODEC` arming decision, as a pure function so its full matrix is testable.
///
/// A pinned reference route (every conformance entry point pins before synthesizing — see
/// [`ftts_kernels::route::pin_reference`]) always disarms the codec: the oracle comparison must
/// never measure the optimized arithmetic it exists to certify against (frankentts-7ozx: this
/// used to read the variable raw, so an exported `FTTS_INT8_CODEC` silently armed the codec
/// inside oracle-pinned suites and moved the ratchet's seams). One default on every target:
/// no codec int8 unless asked for.
fn codec_int8_route_decision(
    reference_pinned: bool,
    env_value: Option<&str>,
) -> Option<(bool, bool)> {
    if reference_pinned {
        return None;
    }
    match env_value {
        Some("1" | "all") => Some((true, true)),
        Some("transformer") => Some((true, false)),
        Some("convnext") => Some((false, true)),
        _ => None,
    }
}

/// Every dense (non-convolution) codec projection goes through here.
///
/// Unarmed, this is byte-for-byte `f32ref::linear` — the scalar reference reduction the parity
/// suite pins. Armed (`FTTS_INT8_CODEC=1`), the weight is quantized once (canonical symmetric
/// per-output-channel Q8) and the activations per row, so streaming and offline decode still
/// agree bit-for-bit: per-row activation quantization is batching-invariant.
#[allow(clippy::too_many_arguments)]
fn dense_linear(
    class: DenseClass,
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    let armed = codec_int8_route().filter(|route| match class {
        DenseClass::Transformer => route.transformer,
        DenseClass::ConvNext => route.convnext,
    });
    let Some(route) = armed else {
        // The reference's dense projections are `nn.Linear` — torch `addmm`, a bias-seeded
        // `beta = 1` BLAS GEMM. The convolution sites measured that exact named form byte-exact
        // against the oracle while every scalar/laned reduction diverged (see the GEMM-bisect
        // table above `causal_conv`), so the f32 dense fall-through asks for the same reduction
        // by name. Off Apple platforms the request degrades to the scalar reference — correct,
        // not exact.
        f32ref::linear_with_accumulation(
            x,
            weight,
            bias,
            m,
            k,
            n,
            if ftts_kernels::f32ref::canonical_norm_requested() {
                f32ref::F32LinearAccumulation::Scalar
            } else {
                f32ref::F32LinearAccumulation::AccelerateBiasSeededRowInvariant
            },
            out,
        );
        return;
    };

    // The shape belongs in the key: an address can be reused by a different tensor (observed
    // with constant-filled tiny test weights whose fingerprints also matched), and a memo hit
    // with the wrong (n, k) would reinterpret the matrix.
    let key = (weight.as_ptr() as usize, weight.len(), n, k);
    let fingerprint = (
        weight.first().map_or(0, |value| value.to_bits()),
        weight.last().map_or(0, |value| value.to_bits()),
    );
    let cached = {
        let memo = route.memo.lock().expect("codec int8 memo poisoned");
        memo.get(&key).cloned()
    };
    let quantized = match cached {
        Some(entry) if (entry.0, entry.1) == fingerprint => entry,
        _ => {
            let entry = Arc::new((
                fingerprint.0,
                fingerprint.1,
                QuantizedMatrix::quantize(weight, n, k),
            ));
            route
                .memo
                .lock()
                .expect("codec int8 memo poisoned")
                .insert(key, Arc::clone(&entry));
            entry
        }
    };
    // Offline decode arrives with m = frames (batch regime); streaming pushes small m.
    let tier = if m > 4 {
        route.plan.batch_gemm
    } else {
        route.plan.decode_gemv
    };
    linear_q8_dynamic(x, &quantized.2, bias, m, out, tier);
}

/// BigVGAN SnakeBeta in time-major `[frames, channels]` storage.
///
/// Upstream stores `alpha` and `beta` as logs. Both must be exponentiated before the reciprocal.
pub fn snake_beta_in_place(values: &mut [f32], frames: usize, alpha_log: &[f32], beta_log: &[f32]) {
    let channels = alpha_log.len();
    assert_eq!(beta_log.len(), channels, "SnakeBeta beta width");
    assert_eq!(values.len(), frames * channels, "SnakeBeta values shape");
    // Canonical parity mode runs the gate-aware scalar walk on every engine;
    // the SLEEF fast path is a default-route-only lever.
    if !ftts_kernels::f32ref::canonical_norm_requested() && fast_snake_armed() {
        snake_beta_fast(values, frames, alpha_log, beta_log);
        return;
    }
    let canonical = ftts_kernels::f32ref::canonical_norm_requested();
    let exp = |v: f32| -> f32 {
        if canonical {
            ftts_kernels::f32ref::canonical_exp_f32(v)
        } else {
            v.exp()
        }
    };
    let sine_of = |v: f32| -> f32 {
        if canonical {
            ftts_kernels::f32ref::canonical_sin_cos_f32(v).0
        } else {
            v.sin()
        }
    };
    for channel in 0..channels {
        let alpha = exp(alpha_log[channel]);
        let beta = exp(beta_log[channel]);
        let scale = (beta + 1e-9).recip();
        for frame in 0..frames {
            let index = frame * channels + channel;
            let sine = sine_of(values[index] * alpha);
            // The reference squares `sin` first (`pow(sin, 2)`) and then applies the reciprocal;
            // associating the scale into the first product lands on different bits.
            values[index] += scale * (sine * sine);
        }
    }
}

/// `FTTS_FAST_SNAKE=1` swaps SnakeBeta's system-libm `sin` for the crate's SLEEF-shaped 1-ulp
/// polynomial and walks the data frame-major (unit stride) with precomputed per-channel
/// constants. Default off: the scalar libm walk above is the parity reference. Read once.
fn fast_snake_armed() -> bool {
    static ARMED: OnceLock<bool> = OnceLock::new();
    *ARMED.get_or_init(|| match std::env::var("FTTS_FAST_SNAKE").as_deref() {
        Ok("1" | "on" | "true") => !ftts_kernels::route::reference_pinned(),
        Ok("0" | "off" | "false") => false,
        // Unset: follow the master optimized-route default.
        _ => ftts_kernels::route::optimized_default("FTTS_INT8"),
    })
}

fn snake_beta_fast(values: &mut [f32], frames: usize, alpha_log: &[f32], beta_log: &[f32]) {
    let channels = alpha_log.len();
    // Per-channel constants once, instead of once per (channel, frame) pair.
    let canonical = ftts_kernels::f32ref::canonical_norm_requested();
    let alpha: Vec<f32> = alpha_log
        .iter()
        .map(|log| {
            if canonical {
                ftts_kernels::f32ref::canonical_exp_f32(*log)
            } else {
                log.exp()
            }
        })
        .collect();
    let scale: Vec<f32> = beta_log
        .iter()
        .map(|log| {
            let beta = if canonical {
                ftts_kernels::f32ref::canonical_exp_f32(*log)
            } else {
                log.exp()
            };
            (beta + 1e-9).recip()
        })
        .collect();
    // The per-element `value += s * sinf_u10(value * a)²` walk, compiled with hardware FMA where
    // the CPU has it (bit-identical; see the kernel's docs).
    ftts_kernels::sleef::snake_beta_frame_major(&mut values[..frames * channels], &alpha, &scale);
}

// NEGATIVE EVIDENCE — the platform-BLAS reduction does NOT generalize from the convolutions to the
// codec's dense projections, and the difference is op-shaped rather than bias-shaped.
//
// The two convolutions below reach exact by issuing the reference's own GEMM (see `causal_conv1d`).
// The obvious next step is to route every `f32ref::linear` here the same way, on the reasoning that
// a biased `nn.Linear` lowers to `addmm` — also a `beta = 1` bias-seeded BLAS call. That was tried
// against the pinned oracle and REJECTED; it moved seams the wrong way:
//
//   bias-free projections (transformer q/k/v/o, gate/up/down), routed at `beta = 0`:
//     transformer_layer_02   2.861e-6 -> 3.815e-6
//     transformer_layer_03   2.384e-7 -> 7.749e-7
//     transformer_layer_05   1.192e-7 -> 8.941e-7
//   biased `nn.Linear` (ConvNeXt pwconv1/pwconv2), routed bias-seeded at `beta = 1`:
//     upsample_1_1           2.480e-5 -> 2.861e-5
//
// So "carries a bias" is the wrong discriminator. `Conv1d`/`ConvTranspose1d` go through
// `slow_conv2d`/`slow_conv_transpose2d`, whose GEMM shape and blocking the convolutions below now
// reproduce exactly; `nn.Linear` does not land on that same blocking, and why is still open — a
// batched 3-D `baddbmm` lowering is the leading suspect. Until that is measured, the dense
// projections keep the scalar reduction, which is the closer of the two.
//
// That earlier run left one question open — whether the `k = 1` projections follow the conv rule or
// the `nn.Linear` rule — because it moved them together with the dense sites. The pinned checkpoint
// settles which is which: `decoder.quantizer.rvq_{first,rest}.output_proj.weight` carry the 3-D
// shape `[512, 256, 1]` and so are `Conv1d`, whereas `decoder.pre_transformer.{input,output}_proj`
// are 2-D and so are genuinely `nn.Linear`. Routing ONLY the two RVQ projections at `beta = 0`
// (below, in `SplitResidualVectorQuantizer::decode`) took `rvq+pre_conv+input_proj` from 1.639e-7 to
// 5.960e-8 and left every other seam bit-identical, which is the isolation the earlier run lacked.
// `decode_codec_offline[xvector]` moved the wrong way by a ulp (4.005e-8 -> 5.402e-8) while
// `[icl]` improved (2.198e-7 -> 1.788e-7); both are pinned.

/// Reference causal Conv1d for time-major `[frames, channels]` data.
///
/// Weights retain PyTorch's `[out_channel, in_channel, kernel]` checkpoint layout.
// The argument list mirrors the reference convolution's checkpoint-facing signature; bundling
// them into a struct is a refactor for the codec engine bead, not the parity reference.
#[allow(clippy::too_many_arguments)]
pub fn causal_conv1d(
    input: &[f32],
    frames: usize,
    input_channels: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    output_channels: usize,
    kernel: usize,
    dilation: usize,
    output: &mut [f32],
) {
    causal_conv1d_suffix(
        input,
        frames,
        0,
        input_channels,
        weight,
        bias,
        output_channels,
        kernel,
        dilation,
        output,
    );
}

/// Evaluate only the requested output rows, retaining the full input's causal context.
///
/// Unfolding a suffix keeps every row's `[input_channel, tap]` reduction unchanged, including
/// left-padding zeros. This is safe for the scalar-order kernels; callers using a platform BLAS
/// must separately preserve its row-count-dependent arithmetic contract.
#[allow(clippy::too_many_arguments)]
fn causal_conv1d_suffix(
    input: &[f32],
    frames: usize,
    first_output: usize,
    input_channels: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    output_channels: usize,
    kernel: usize,
    dilation: usize,
    output: &mut [f32],
) {
    assert_eq!(
        input.len(),
        frames * input_channels,
        "causal conv input shape"
    );
    assert!(first_output <= frames, "causal conv output range");
    let output_frames = frames - first_output;
    assert_eq!(
        weight.len(),
        output_channels * input_channels * kernel,
        "causal conv weight shape"
    );
    assert_eq!(
        output.len(),
        output_frames * output_channels,
        "causal conv output shape"
    );
    assert!(
        kernel > 0 && dilation > 0,
        "causal conv geometry must be positive"
    );
    if let Some(bias) = bias {
        assert_eq!(bias.len(), output_channels, "causal conv bias shape");
    }
    // A pointwise convolution already has the GEMM input layout.
    if kernel == 1 {
        causal_conv1d_gemm(
            &input[first_output * input_channels..],
            output_frames,
            input_channels,
            weight,
            bias,
            output_channels,
            output,
        );
        return;
    }
    // The decoder's 96 -> 1 waveform projection visits every output sample. On scalar-order
    // backends compute adjacent samples together, without materializing seven copies of the
    // waveform-stage activations. Preserve the complete GEMM call on the Apple BLAS route.
    if output_channels == 1
        && kernel == 7
        && dilation == 1
        && input_channels > 0
        && output_frames >= MONO_TILE
        && (!cfg!(any(target_os = "macos", target_os = "ios"))
            || f32ref::canonical_norm_requested())
    {
        causal_mono7(input, first_output, input_channels, weight, bias, output);
        return;
    }
    // `slow_conv2d_update_output_frame` issues this convolution as ONE GEMM over an `im2col`
    // unfolding: columns ordered `[in_channel, tap]`-major and zero-padded on the left, with the
    // bias reaching the GEMM as its `beta = 1` accumulator seed rather than as a trailing add.
    //
    // Reproducing that call is what takes this seam to exact. Measured on the pinned oracle at
    // `codec_decoder.block_00` (1024 -> 1536, kernel 7, K = 7168, the codec's binding worst case),
    // over 86_016 elements:
    //
    //   scalar left-to-right dot           max_abs 1.240e-5   83_663 over tolerance
    //   4-lane / 8-lane partial sums       max_abs 3.815e-5  ~84_300 over tolerance
    //   BLAS, bias added after `beta = 0`  max_abs 1.335e-5   83_351 over tolerance
    //   BLAS, bias seeded under `beta = 1` max_abs 0.0             0 over tolerance
    //
    // Only the last is exact, and the `beta = 0` row is what rules out "any BLAS will do": the
    // seeding is load-bearing, not incidental. The reduction order therefore belongs to the
    // platform BLAS, so `linear_with_accumulation` is asked for it by name. Off Apple platforms
    // that request degrades to the scalar reduction, which is the first row above — correct, not
    // exact. See `ftts-conformance/tests/codec_gemm_bisect.rs`, which is the probe that measured
    // this.
    let reduction = input_channels * kernel;
    scratch::with(&scratch::IM2COL, output_frames * reduction, |columns| {
        for output_frame in 0..output_frames {
            let frame = first_output + output_frame;
            let target = &mut columns[output_frame * reduction..][..reduction];
            for tap in 0..kernel {
                let past = (kernel - 1 - tap) * dilation;
                let Some(source_frame) = frame.checked_sub(past) else {
                    // Left padding. The zero column must be materialized, not skipped: the
                    // reference's GEMM reduces over the full `K`, and a shortened reduction blocks
                    // differently. Written explicitly because the scratch buffer is reused.
                    for input_channel in 0..input_channels {
                        target[input_channel * kernel + tap] = 0.0;
                    }
                    continue;
                };
                let source = &input[source_frame * input_channels..][..input_channels];
                for (input_channel, &value) in source.iter().enumerate() {
                    target[input_channel * kernel + tap] = value;
                }
            }
        }
        causal_conv1d_gemm(
            columns,
            output_frames,
            reduction,
            weight,
            bias,
            output_channels,
            output,
        );
    });
}

const MONO_TILE: usize = 32;

/// Accumulate across independent output samples. Each lane visits the same (channel, tap)
/// sequence as a scalar GEMM row, including the six left-padding samples at stream start.
fn causal_mono7(
    input: &[f32],
    first_output: usize,
    channels: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    output: &mut [f32],
) {
    for (tile, target) in output.chunks_mut(MONO_TILE).enumerate() {
        let start = first_output + tile * MONO_TILE;
        let padding = 6usize.saturating_sub(start);
        let source = &input[start.saturating_sub(6) * channels..(start + target.len()) * channels];
        let mut sums = [0.0; MONO_TILE];
        let mut window = [0.0; MONO_TILE + 6];
        for (channel, taps) in weight.as_chunks::<7>().0.iter().enumerate() {
            // Gather a channel once per tile. Each sample feeds up to seven neighboring outputs.
            for (slot, frame) in window[padding..]
                .iter_mut()
                .zip(source.chunks_exact(channels))
            {
                *slot = frame[channel];
            }
            for (tap, &scale) in taps.iter().enumerate() {
                for (sum, &sample) in sums.iter_mut().zip(&window[tap..]) {
                    *sum += sample * scale;
                }
            }
        }
        if let Some(bias) = bias {
            for sum in &mut sums[..target.len()] {
                *sum += bias[0];
            }
        }
        target.copy_from_slice(&sums[..target.len()]);
    }
}

/// The GEMM half of [`causal_conv1d`] over already-unfolded `columns`.
#[allow(clippy::too_many_arguments)]
fn causal_conv1d_gemm(
    columns: &[f32],
    frames: usize,
    reduction: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    output_channels: usize,
    output: &mut [f32],
) {
    f32ref::linear_with_accumulation(
        columns,
        weight,
        bias,
        frames,
        reduction,
        output_channels,
        if ftts_kernels::f32ref::canonical_norm_requested() {
            f32ref::F32LinearAccumulation::Scalar
        } else {
            f32ref::F32LinearAccumulation::AccelerateBiasSeededRowInvariant
        },
        output,
    );
}

/// Rearrange `[in_channel, out_channel, tap]` into the `[n, k]` the column GEMM wants.
///
/// A pure permutation — every value survives unchanged, so any caller that supplies the result
/// instead of re-deriving it gets bit-identical output by construction, not by tolerance.
///
/// Worth hoisting because the operand is INVARIANT: the same upsample weights were permuted once
/// per packet, roughly a dozen times per utterance, purely to be consumed identically each time.
#[must_use]
pub fn column_layout(
    weight: &[f32],
    input_channels: usize,
    output_channels: usize,
    kernel: usize,
) -> Vec<f32> {
    let mut column_weight = vec![0.0f32; output_channels * kernel * input_channels];
    for input_channel in 0..input_channels {
        for output_channel in 0..output_channels {
            for tap in 0..kernel {
                let source = (input_channel * output_channels + output_channel) * kernel + tap;
                let target = (output_channel * kernel + tap) * input_channels + input_channel;
                column_weight[target] = weight[source];
            }
        }
    }
    column_weight
}

/// Reference causal ConvTranspose1d for time-major data.
///
/// PyTorch stores transposed-convolution weights `[in_channel, out_channel, kernel]`. The Qwen
/// causal wrapper trims exactly `kernel - stride` samples from the right, leaving `frames * stride`.
#[allow(clippy::too_many_arguments)]
pub fn causal_transpose_conv1d(
    input: &[f32],
    frames: usize,
    input_channels: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    output_channels: usize,
    kernel: usize,
    stride: usize,
    output: &mut [f32],
) {
    assert_eq!(
        input.len(),
        frames * input_channels,
        "causal tconv input shape"
    );
    assert_eq!(
        weight.len(),
        input_channels * output_channels * kernel,
        "causal tconv weight shape"
    );
    assert_eq!(
        output.len(),
        frames * stride * output_channels,
        "causal tconv output shape"
    );
    assert!(kernel >= stride && stride > 0, "causal tconv geometry");
    if let Some(bias) = bias {
        assert_eq!(bias.len(), output_channels, "causal tconv bias shape");
    }
    // `slow_conv_transpose2d` reduces in two levels: ONE GEMM over the input channels materializes
    // the whole `[frames, output_channel * tap]` column tensor, then `col2im` sums those columns
    // into the output in ascending tap order. Bias is added only after both levels, matching the
    // reference's trailing `output.add_(bias)` — unlike the forward convolution above, this GEMM
    // runs at `beta = 0` with no bias in it.
    //
    // The column GEMM's reduction order belongs to the platform BLAS for the same measured reason
    // the forward convolution's does (see `causal_conv1d`); a scalar left-to-right sum over the
    // input channels is correct but not bit-exact. Off Apple platforms this degrades to that
    // scalar sum.
    //
    // The reference's weight is `[in_channel, out_channel, tap]`, which is `[k, n]`; the GEMM
    // helper wants `[n, k]`, so the columns' operand is transposed once up front.
    let column_weight = column_layout(weight, input_channels, output_channels, kernel);
    causal_transpose_conv1d_columns(
        input,
        frames,
        input_channels,
        &column_weight,
        bias,
        output_channels,
        kernel,
        stride,
        output,
    );
}

/// [`causal_transpose_conv1d`] for a caller that already holds the column layout.
///
/// Identical arithmetic; the only difference is who owns the permutation. Streaming decode reuses
/// one layout for the whole utterance instead of rebuilding it per packet.
#[allow(clippy::too_many_arguments)]
pub fn causal_transpose_conv1d_columns(
    input: &[f32],
    frames: usize,
    input_channels: usize,
    column_weight: &[f32],
    bias: Option<&[f32]>,
    output_channels: usize,
    kernel: usize,
    stride: usize,
    output: &mut [f32],
) {
    transpose_conv_columns_suffix(
        input,
        frames,
        0,
        input_channels,
        column_weight,
        bias,
        output_channels,
        kernel,
        stride,
        output,
    );
}

/// Project all rows so platform GEMM sees the original shape. Collect samples beginning
/// at `first_frame * stride`, preserving their ascending tap order.
#[allow(clippy::too_many_arguments)]
fn transpose_conv_columns_suffix(
    input: &[f32],
    frames: usize,
    first_frame: usize,
    input_channels: usize,
    column_weight: &[f32],
    bias: Option<&[f32]>,
    output_channels: usize,
    kernel: usize,
    stride: usize,
    output: &mut [f32],
) {
    let column_width = output_channels * kernel;
    // The GEMM below writes every element of `columns`, so the reused scratch needs no clearing.
    scratch::with(&scratch::TCONV_COLUMNS, frames * column_width, |columns| {
        f32ref::linear_with_accumulation(
            input,
            column_weight,
            None,
            frames,
            input_channels,
            column_width,
            if ftts_kernels::f32ref::canonical_norm_requested() {
                f32ref::F32LinearAccumulation::Scalar
            } else {
                f32ref::F32LinearAccumulation::AccelerateRowInvariant
            },
            columns,
        );

        // Each input frame produces `stride` phases. For phase p only taps p, p+stride, ...
        // contribute, from successively older frames. Visit exactly those taps in order.
        for frame in first_frame..frames {
            for phase in 0..stride {
                let start = ((frame - first_frame) * stride + phase) * output_channels;
                for (channel, sample) in output[start..start + output_channels]
                    .iter_mut()
                    .enumerate()
                {
                    let mut total = 0.0;
                    for (source, tap) in (0..=frame).rev().zip((phase..kernel).step_by(stride)) {
                        total += columns[source * column_width + channel * kernel + tap];
                    }
                    *sample = bias.map_or(total, |values| total + values[channel]);
                }
            }
        }
    });
}

/// Persistent left context for one causal Conv1d stage.
#[derive(Clone, Debug)]
pub struct CausalConvStream {
    input_channels: usize,
    kernel: usize,
    dilation: usize,
    history: Vec<f32>,
}

impl CausalConvStream {
    /// Construct an empty stream. Its retained context is `(kernel - 1) * dilation` input frames.
    #[must_use]
    pub fn new(input_channels: usize, kernel: usize, dilation: usize) -> Self {
        assert!(
            input_channels > 0 && kernel > 0 && dilation > 0,
            "causal stream geometry"
        );
        Self {
            input_channels,
            kernel,
            dilation,
            history: Vec::with_capacity((kernel - 1) * dilation * input_channels),
        }
    }

    /// Process a packet and emit only its newly produced output frames.
    pub fn push(
        &mut self,
        input: &[f32],
        frames: usize,
        weight: &[f32],
        bias: Option<&[f32]>,
        output_channels: usize,
        output: &mut Vec<f32>,
    ) {
        assert_eq!(
            input.len(),
            frames * self.input_channels,
            "causal stream input shape"
        );
        let history_frames = self.history.len() / self.input_channels;
        let joined_frames = history_frames + frames;
        let history_len = self.history.len();
        // The history supplies context, not new output. Scalar/packed kernels reduce each row
        // identically regardless of M, so avoid unfolding and computing rows we would discard.
        // Keep the existing M on Apple's fast path: Accelerate can change its reduction with
        // the row count, even when requesting the row-invariant route on some OS versions.
        let first_output = if cfg!(any(target_os = "macos", target_os = "ios"))
            && !f32ref::canonical_norm_requested()
        {
            0
        } else {
            history_frames
        };
        // Both scratch buffers are fully written before they are read: `joined` by the two
        // copies, `all` by the convolution's GEMM.
        scratch::with(
            &scratch::STREAM_JOINED,
            history_len + input.len(),
            |joined| {
                joined[..history_len].copy_from_slice(&self.history);
                joined[history_len..].copy_from_slice(input);
                scratch::with(
                    &scratch::STREAM_OUTPUT,
                    (joined_frames - first_output) * output_channels,
                    |all| {
                        causal_conv1d_suffix(
                            joined,
                            joined_frames,
                            first_output,
                            self.input_channels,
                            weight,
                            bias,
                            output_channels,
                            self.kernel,
                            self.dilation,
                            all,
                        );
                        output.clear();
                        output.extend_from_slice(
                            &all[(history_frames - first_output) * output_channels..],
                        );
                    },
                );
                let retain = ((self.kernel - 1) * self.dilation).min(joined_frames);
                self.history.clear();
                self.history
                    .extend_from_slice(&joined[(joined_frames - retain) * self.input_channels..]);
            },
        );
    }

    /// Discard retained left context without releasing its allocation.
    pub fn clear(&mut self) {
        self.history.clear();
    }

    fn save(&self, out: &mut Vec<u8>) {
        state_blob::put_f32s(out, &self.history);
    }

    fn restore(&mut self, input: &mut &[u8]) -> Result<(), CodecError> {
        let max = (self.kernel - 1) * self.dilation * self.input_channels;
        self.history = state_blob::get_f32s(input, self.input_channels, max)?;
        Ok(())
    }
}

/// Persistent causal right-trimmed ConvTranspose1d state.
///
/// The Qwen codec emits exactly `stride` finalized samples for every new input frame.  Contributions
/// to those samples come only from the current and earlier input frames, so the stream retains the
/// `(kernel - 1) / stride` input frames that can still reach a future sample and recomputes each
/// packet through [`causal_transpose_conv1d`].  Carrying *summed* partial outputs instead would
/// finalize each sample in the opposite tap order from the offline reduction and therefore land on
/// different bits; retaining the inputs keeps the two paths bit-identical.
#[derive(Clone, Debug)]
pub struct CausalTransposeConvStream {
    input_channels: usize,
    output_channels: usize,
    kernel: usize,
    stride: usize,
    /// The retained input frames, time-major `[retained, input_channels]`.
    history: Vec<f32>,
    /// Immutable GEMM-ready weights, derived lazily so hydration does not allocate a second
    /// layout. Checkpoint-backed streams share this slot; only their causal histories differ.
    columns: Arc<OnceLock<Vec<f32>>>,
}

impl CausalTransposeConvStream {
    /// Construct an empty stream for one causal transposed convolution.
    #[must_use]
    pub fn new(
        input_channels: usize,
        output_channels: usize,
        kernel: usize,
        stride: usize,
    ) -> Self {
        assert!(
            input_channels > 0 && output_channels > 0 && kernel >= stride && stride > 0,
            "causal transposed stream geometry"
        );
        Self {
            input_channels,
            output_channels,
            kernel,
            stride,
            history: Vec::with_capacity(((kernel - 1) / stride) * input_channels),
            columns: Arc::new(OnceLock::new()),
        }
    }

    /// Discard retained left context without releasing its allocation.
    ///
    /// Detach this stream from its cached layout without clearing any peer's immutable weights.
    /// A standalone cleared stream may be re-driven with a different weight. Checkpoint entry
    /// points reattach their own shared layout before decoding again.
    pub fn clear(&mut self) {
        self.history.clear();
        self.columns = Arc::new(OnceLock::new());
    }

    /// Saved state excludes `columns`: it is a weight permutation, rebuilt on first use.
    fn save(&self, out: &mut Vec<u8>) {
        state_blob::put_f32s(out, &self.history);
    }

    fn restore(&mut self, input: &mut &[u8]) -> Result<(), CodecError> {
        let max = ((self.kernel - 1) / self.stride) * self.input_channels;
        self.history = state_blob::get_f32s(input, self.input_channels, max)?;
        Ok(())
    }

    /// Process a packet and write its finalized output frames to `output`.
    ///
    /// Weights retain PyTorch's `[in_channel, out_channel, kernel]` layout.  `output` receives
    /// time-major `[frames * stride, output_channels]` samples, exactly matching
    /// [`causal_transpose_conv1d`] on the concatenation of all packets seen so far.
    pub fn push(
        &mut self,
        input: &[f32],
        frames: usize,
        weight: &[f32],
        bias: Option<&[f32]>,
        output: &mut Vec<f32>,
    ) {
        assert_eq!(
            input.len(),
            frames * self.input_channels,
            "causal transposed stream input shape"
        );
        assert_eq!(
            weight.len(),
            self.input_channels * self.output_channels * self.kernel,
            "causal transposed stream weight shape"
        );
        if let Some(bias) = bias {
            assert_eq!(
                bias.len(),
                self.output_channels,
                "causal transposed stream bias shape"
            );
        }

        let history_frames = self.history.len() / self.input_channels;
        let joined_frames = history_frames + frames;
        let history_len = self.history.len();
        scratch::with(
            &scratch::STREAM_JOINED,
            history_len + input.len(),
            |joined| {
                joined[..history_len].copy_from_slice(&self.history);
                joined[history_len..].copy_from_slice(input);
                if crate::taps::taps_active() {
                    // Packet-level input probe (frankentts-uuac): hash the history
                    // window, the new packet, and the joined GEMM operand separately,
                    // so a packet-1 divergence attributes to retained history versus
                    // the new packet versus the GEMM itself.
                    crate::taps::tap_emit(&format!(
                        "ftts-tapJ hf={history_frames} his={:016x} in={:016x} j={:016x}",
                        crate::taps::tap_hash_f32(&self.history),
                        crate::taps::tap_hash_f32(input),
                        crate::taps::tap_hash_f32(joined),
                    ));
                }
                // Sharing changes ownership only: the permutation and the GEMM operands are identical
                // to the former private layout. OnceLock also prevents concurrent streams from packing
                // the same checkpoint matrix more than once.
                let columns = self.columns.get_or_init(|| {
                    column_layout(
                        weight,
                        self.input_channels,
                        self.output_channels,
                        self.kernel,
                    )
                });
                output.resize(frames * self.stride * self.output_channels, 0.0);
                transpose_conv_columns_suffix(
                    joined,
                    joined_frames,
                    history_frames,
                    self.input_channels,
                    columns,
                    bias,
                    self.output_channels,
                    self.kernel,
                    self.stride,
                    output,
                );
                let retain = ((self.kernel - 1) / self.stride).min(joined_frames);
                self.history.clear();
                self.history
                    .extend_from_slice(&joined[(joined_frames - retain) * self.input_channels..]);
            },
        );
    }
}

/// Persistent left context for one causal depthwise Conv1d stage.
#[derive(Clone, Debug)]
struct CausalDepthwiseConvStream {
    channels: usize,
    kernel: usize,
    history: Vec<f32>,
}

impl CausalDepthwiseConvStream {
    fn new(channels: usize, kernel: usize) -> Self {
        assert!(channels > 0 && kernel > 0, "depthwise stream geometry");
        Self {
            channels,
            kernel,
            history: Vec::with_capacity((kernel - 1) * channels),
        }
    }

    fn clear(&mut self) {
        self.history.clear();
    }

    fn save(&self, out: &mut Vec<u8>) {
        state_blob::put_f32s(out, &self.history);
    }

    fn restore(&mut self, input: &mut &[u8]) -> Result<(), CodecError> {
        let max = (self.kernel - 1) * self.channels;
        self.history = state_blob::get_f32s(input, self.channels, max)?;
        Ok(())
    }

    fn push(
        &mut self,
        input: &[f32],
        frames: usize,
        weight: &[f32],
        bias: &[f32],
        output: &mut Vec<f32>,
    ) {
        assert_eq!(
            input.len(),
            frames * self.channels,
            "depthwise stream input shape"
        );
        let history_frames = self.history.len() / self.channels;
        let mut joined = Vec::with_capacity(self.history.len() + input.len());
        joined.extend_from_slice(&self.history);
        joined.extend_from_slice(input);
        let joined_frames = history_frames + frames;
        let mut all = vec![0.0f32; joined_frames * self.channels];
        causal_depthwise_conv1d(
            &joined,
            joined_frames,
            self.channels,
            weight,
            bias,
            self.kernel,
            &mut all,
        );
        output.clear();
        output.extend_from_slice(&all[history_frames * self.channels..]);
        let retain = (self.kernel - 1).min(joined_frames);
        self.history.clear();
        self.history
            .extend_from_slice(&joined[(joined_frames - retain) * self.channels..]);
    }
}

/// Refuse an int8 kernel whose U8S8 accumulation cannot fit in i32.
pub fn require_i32_safe_u8s8_reduction(reduction_k: usize) -> Result<(), CodecError> {
    let worst = i64::from(u8::MAX) * i64::from(i8::MAX) * reduction_k as i64;
    if worst > i64::from(i32::MAX) {
        return Err(CodecError::I32AccumulatorOverflow { reduction_k });
    }
    Ok(())
}

/// Borrowed causal Conv1d weights in their original PyTorch layout.
#[derive(Clone, Copy, Debug)]
pub struct CausalConvWeights<'a> {
    /// `[out_channel, in_channel, kernel]`.
    pub weight: &'a [f32],
    /// Conv1d bias, `[out_channel]`.
    pub bias: &'a [f32],
    pub input_channels: usize,
    pub output_channels: usize,
    pub kernel: usize,
    pub dilation: usize,
}

impl CausalConvWeights<'_> {
    fn forward(&self, input: &[f32], frames: usize) -> Vec<f32> {
        let mut output = vec![0.0f32; frames * self.output_channels];
        causal_conv1d(
            input,
            frames,
            self.input_channels,
            self.weight,
            Some(self.bias),
            self.output_channels,
            self.kernel,
            self.dilation,
            &mut output,
        );
        output
    }
}

/// Borrowed causal ConvTranspose1d weights in their original PyTorch layout.
#[derive(Clone, Copy, Debug)]
pub struct CausalTransposeConvWeights<'a> {
    /// `[in_channel, out_channel, kernel]`.
    pub weight: &'a [f32],
    /// ConvTranspose1d bias, `[out_channel]`.
    pub bias: &'a [f32],
    pub input_channels: usize,
    pub output_channels: usize,
    pub kernel: usize,
    pub stride: usize,
}

impl CausalTransposeConvWeights<'_> {
    fn forward(&self, input: &[f32], frames: usize) -> Vec<f32> {
        let mut output = vec![0.0f32; frames * self.stride * self.output_channels];
        causal_transpose_conv1d(
            input,
            frames,
            self.input_channels,
            self.weight,
            Some(self.bias),
            self.output_channels,
            self.kernel,
            self.stride,
            &mut output,
        );
        output
    }
}

/// One causal ConvNeXt block between the two latent upsample stages.
#[derive(Clone, Copy, Debug)]
pub struct CodecConvNextWeights<'a> {
    /// Depthwise Conv1d `[channels, 1, 7]` and its bias.
    pub depthwise_weight: &'a [f32],
    pub depthwise_bias: &'a [f32],
    /// Per-time-step LayerNorm parameters, each `[channels]`.
    pub norm_weight: &'a [f32],
    pub norm_bias: &'a [f32],
    /// Biased pointwise 1024→4096 and 4096→1024 linear layers.
    pub pwconv1: &'a [f32],
    pub pwconv1_bias: &'a [f32],
    pub pwconv2: &'a [f32],
    pub pwconv2_bias: &'a [f32],
    /// Learned residual gamma, `[channels]`.
    pub gamma: &'a [f32],
}

/// One `upsample.{0,1}` stage: causal transposed convolution then causal ConvNeXt.
#[derive(Clone, Copy, Debug)]
pub struct CodecUpsampleStageWeights<'a> {
    pub transposed: CausalTransposeConvWeights<'a>,
    pub convnext: CodecConvNextWeights<'a>,
}

/// One SnakeBeta → causal-conv → SnakeBeta → causal-conv residual unit.
#[derive(Clone, Copy, Debug)]
pub struct CodecResidualUnitWeights<'a> {
    pub first_alpha_log: &'a [f32],
    pub first_beta_log: &'a [f32],
    pub first_conv: CausalConvWeights<'a>,
    pub second_alpha_log: &'a [f32],
    pub second_beta_log: &'a [f32],
    pub second_conv: CausalConvWeights<'a>,
}

/// One of the four BigVGAN decoder upsampling blocks.
#[derive(Clone, Copy, Debug)]
pub struct CodecDecoderBlockWeights<'a> {
    pub alpha_log: &'a [f32],
    pub beta_log: &'a [f32],
    pub transposed: CausalTransposeConvWeights<'a>,
    /// The exactly three residual units at dilations 1, 3, and 9.
    pub residual_units: [CodecResidualUnitWeights<'a>; 3],
}

/// Complete borrowed f32 decoder weights after SplitRVQ.
#[derive(Clone, Debug)]
pub struct CodecDecoderWeights<'a> {
    /// Causal 512→1024 convolution before the transformer.
    pub pre_conv: CausalConvWeights<'a>,
    pub pre_transformer: CodecPreTransformerWeights<'a>,
    /// Two 2× latent upsample stages.
    pub latent_upsample: [CodecUpsampleStageWeights<'a>; 2],
    /// Causal 1024→1536 convolution before BigVGAN blocks.
    pub decoder_input: CausalConvWeights<'a>,
    /// 8×, 5×, 4×, 3× BigVGAN blocks.
    pub decoder_blocks: [CodecDecoderBlockWeights<'a>; 4],
    /// Final 96-channel SnakeBeta and causal 96→1 output convolution.
    pub final_alpha_log: &'a [f32],
    pub final_beta_log: &'a [f32],
    pub final_conv: CausalConvWeights<'a>,
}

/// Exact f32 GELU (`approximate='none'`), used by codec ConvNeXt blocks.
///
/// The reference scales by the constant `M_SQRT1_2` rather than dividing by `sqrt(2)`; the two land
/// on different bits because `1/sqrt(2)` is not exactly representable.
#[must_use]
pub fn gelu(x: f32) -> f32 {
    if ftts_kernels::f32ref::canonical_norm_requested() {
        // Canonical mode: the pure-Rust libm erf, same implementation on every
        // target (std erf = system libm on macOS vs pure-Rust on wasm — the
        // per-target divergence source; frankentts-uuac).
        return ftts_kernels::f32ref::canonical_gelu_f32(x);
    }
    0.5 * x * (1.0 + (x * core::f32::consts::FRAC_1_SQRT_2).erf())
}

fn causal_depthwise_conv1d(
    input: &[f32],
    frames: usize,
    channels: usize,
    weight: &[f32],
    bias: &[f32],
    kernel: usize,
    output: &mut [f32],
) {
    assert_eq!(input.len(), frames * channels, "depthwise input shape");
    assert_eq!(weight.len(), channels * kernel, "depthwise weight shape");
    assert_eq!(bias.len(), channels, "depthwise bias shape");
    assert_eq!(output.len(), frames * channels, "depthwise output shape");
    let canonical = ftts_kernels::f32ref::canonical_norm_requested();
    for frame in 0..frames {
        for channel in 0..channels {
            if canonical {
                // f64 accumulation, narrowed once: native f32 fmadd
                // contraction cannot diverge from wasm's unfused adds when
                // both compute in f64 (differences land below f32
                // visibility; frankentts-uuac).
                let mut total = f64::from(bias[channel]);
                for tap in 0..kernel {
                    if let Some(source_frame) = frame.checked_sub(kernel - 1 - tap) {
                        total += f64::from(input[source_frame * channels + channel])
                            * f64::from(weight[channel * kernel + tap]);
                    }
                }
                output[frame * channels + channel] = total as f32;
            } else {
                let mut total = bias[channel];
                for tap in 0..kernel {
                    if let Some(source_frame) = frame.checked_sub(kernel - 1 - tap) {
                        total += input[source_frame * channels + channel]
                            * weight[channel * kernel + tap];
                    }
                }
                output[frame * channels + channel] = total;
            }
        }
    }
}

fn layer_norm_in_place(values: &mut [f32], frames: usize, weight: &[f32], bias: &[f32], eps: f32) {
    let channels = weight.len();
    assert_eq!(bias.len(), channels, "LayerNorm bias width");
    assert_eq!(values.len(), frames * channels, "LayerNorm values shape");
    let canonical = ftts_kernels::f32ref::canonical_norm_requested();
    for frame in 0..frames {
        let row = &mut values[frame * channels..(frame + 1) * channels];
        if canonical {
            // f64 statistics, one narrowing per element: the native f32 path
            // contracts (fmadd) while wasm cannot, so the canonical gate
            // computes in f64 where that latitude vanishes below f32
            // visibility (frankentts-uuac).
            let mut mean = 0.0_f64;
            for value in row.iter() {
                mean += f64::from(*value);
            }
            mean /= channels as f64;
            let mut variance = 0.0_f64;
            for value in row.iter() {
                let centered = f64::from(*value) - mean;
                variance += centered * centered;
            }
            let scale = (variance / channels as f64 + f64::from(eps)).sqrt().recip();
            for (index, slot) in row.iter_mut().enumerate() {
                *slot = ((f64::from(*slot) - mean) * scale * f64::from(weight[index])
                    + f64::from(bias[index])) as f32;
            }
        } else {
            let mut mean = 0.0f32;
            for value in row.iter() {
                mean += *value;
            }
            mean /= channels as f32;
            let mut variance = 0.0f32;
            for value in row.iter() {
                let centered = *value - mean;
                variance += centered * centered;
            }
            let scale = (variance / channels as f32 + eps).sqrt().recip();
            for channel in 0..channels {
                row[channel] = (row[channel] - mean) * scale * weight[channel] + bias[channel];
            }
        }
    }
}

/// Run one causal ConvNeXt block. Public so the conformance harness can gate this exact seam.
#[must_use]
pub fn forward_convnext(
    input: &[f32],
    frames: usize,
    channels: usize,
    weights: CodecConvNextWeights<'_>,
) -> Vec<f32> {
    assert_eq!(input.len(), frames * channels, "ConvNeXt input shape");
    assert_eq!(weights.norm_weight.len(), channels, "ConvNeXt norm width");
    assert_eq!(weights.gamma.len(), channels, "ConvNeXt gamma width");
    let mut hidden = vec![0.0f32; input.len()];
    causal_depthwise_conv1d(
        input,
        frames,
        channels,
        weights.depthwise_weight,
        weights.depthwise_bias,
        7,
        &mut hidden,
    );
    layer_norm_in_place(
        &mut hidden,
        frames,
        weights.norm_weight,
        weights.norm_bias,
        1e-6,
    );
    let mut expanded = vec![0.0f32; frames * 4 * channels];
    dense_linear(
        DenseClass::ConvNext,
        &hidden,
        weights.pwconv1,
        Some(weights.pwconv1_bias),
        frames,
        channels,
        4 * channels,
        &mut expanded,
    );
    for value in &mut expanded {
        *value = gelu(*value);
    }
    dense_linear(
        DenseClass::ConvNext,
        &expanded,
        weights.pwconv2,
        Some(weights.pwconv2_bias),
        frames,
        4 * channels,
        channels,
        &mut hidden,
    );
    let mut output = input.to_vec();
    for frame in 0..frames {
        for (channel, &gamma) in weights.gamma.iter().enumerate().take(channels) {
            let index = frame * channels + channel;
            output[index] += gamma * hidden[index];
        }
    }
    output
}

fn forward_residual_unit(
    input: &[f32],
    frames: usize,
    channels: usize,
    weights: CodecResidualUnitWeights<'_>,
) -> Vec<f32> {
    let mut hidden = input.to_vec();
    snake_beta_in_place(
        &mut hidden,
        frames,
        weights.first_alpha_log,
        weights.first_beta_log,
    );
    hidden = weights.first_conv.forward(&hidden, frames);
    snake_beta_in_place(
        &mut hidden,
        frames,
        weights.second_alpha_log,
        weights.second_beta_log,
    );
    hidden = weights.second_conv.forward(&hidden, frames);
    assert_eq!(
        hidden.len(),
        frames * channels,
        "residual unit output shape"
    );
    for index in 0..hidden.len() {
        hidden[index] += input[index];
    }
    hidden
}

/// Run one BigVGAN upsampling block, returning its output and new frame count.
/// Public so the conformance harness can gate this exact seam.
#[must_use]
pub fn forward_decoder_block(
    input: &[f32],
    frames: usize,
    input_channels: usize,
    weights: CodecDecoderBlockWeights<'_>,
) -> (Vec<f32>, usize) {
    let mut hidden = input.to_vec();
    snake_beta_in_place(&mut hidden, frames, weights.alpha_log, weights.beta_log);
    hidden = weights.transposed.forward(&hidden, frames);
    let output_frames = frames * weights.transposed.stride;
    let output_channels = weights.transposed.output_channels;
    assert_eq!(
        hidden.len(),
        output_frames * output_channels,
        "decoder tconv output shape"
    );
    assert_eq!(
        weights.transposed.input_channels, input_channels,
        "decoder tconv input width"
    );
    for unit in weights.residual_units {
        hidden = forward_residual_unit(&hidden, output_frames, output_channels, unit);
    }
    (hidden, output_frames)
}

/// Retained causal context for a codec ConvNeXt block.
#[derive(Clone, Debug)]
struct CodecConvNextStream {
    depthwise: CausalDepthwiseConvStream,
}

impl CodecConvNextStream {
    fn new(channels: usize) -> Self {
        Self {
            depthwise: CausalDepthwiseConvStream::new(channels, 7),
        }
    }

    fn clear(&mut self) {
        self.depthwise.clear();
    }

    fn save(&self, out: &mut Vec<u8>) {
        self.depthwise.save(out);
    }

    fn restore(&mut self, input: &mut &[u8]) -> Result<(), CodecError> {
        self.depthwise.restore(input)
    }

    fn push(
        &mut self,
        input: &[f32],
        frames: usize,
        weights: CodecConvNextWeights<'_>,
        output: &mut Vec<f32>,
    ) {
        let channels = weights.norm_weight.len();
        assert_eq!(
            input.len(),
            frames * channels,
            "streaming ConvNeXt input shape"
        );
        self.depthwise.push(
            input,
            frames,
            weights.depthwise_weight,
            weights.depthwise_bias,
            output,
        );
        let tap_sub = |tag: &str, buf: &[f32]| {
            if taps_active() {
                tap_emit(&format!("ftts-tapD b={tag} h={:016x}", tap_hash_f32(buf),));
            }
        };
        tap_sub("dw", output);
        layer_norm_in_place(output, frames, weights.norm_weight, weights.norm_bias, 1e-6);
        tap_sub("ln", output);
        let mut expanded = vec![0.0f32; frames * 4 * channels];
        dense_linear(
            DenseClass::ConvNext,
            output,
            weights.pwconv1,
            Some(weights.pwconv1_bias),
            frames,
            channels,
            4 * channels,
            &mut expanded,
        );
        tap_sub("pw1", &expanded);
        for value in &mut expanded {
            *value = gelu(*value);
        }
        tap_sub("gelu", &expanded);
        let mut residual = vec![0.0f32; input.len()];
        dense_linear(
            DenseClass::ConvNext,
            &expanded,
            weights.pwconv2,
            Some(weights.pwconv2_bias),
            frames,
            4 * channels,
            channels,
            &mut residual,
        );
        tap_sub("pw2", &residual);
        output.clear();
        output.reserve(residual.len());
        let gamma_add = ftts_kernels::f32ref::canonical_norm_requested();
        for index in 0..residual.len() {
            let value = if gamma_add {
                // f64 accumulate, narrow once: the native f32 form contracts
                // (fmadd) while wasm double-rounds, and this LayerScale
                // residual is where that latitude straddled an i16 rounding
                // boundary (frankentts-uuac — the last 2 golden samples).
                (f64::from(input[index])
                    + f64::from(weights.gamma[index % channels]) * f64::from(residual[index]))
                    as f32
            } else {
                input[index] + weights.gamma[index % channels] * residual[index]
            };
            output.push(value);
        }
        tap_sub("gamma", output);
    }
}

/// Retained causal context for one BigVGAN residual unit.
#[derive(Clone, Debug)]
struct CodecResidualUnitStream {
    first_conv: CausalConvStream,
    second_conv: CausalConvStream,
}

impl CodecResidualUnitStream {
    fn new(weights: CodecResidualUnitWeights<'_>) -> Self {
        Self {
            first_conv: CausalConvStream::new(
                weights.first_conv.input_channels,
                weights.first_conv.kernel,
                weights.first_conv.dilation,
            ),
            second_conv: CausalConvStream::new(
                weights.second_conv.input_channels,
                weights.second_conv.kernel,
                weights.second_conv.dilation,
            ),
        }
    }

    fn clear(&mut self) {
        self.first_conv.clear();
        self.second_conv.clear();
    }

    fn save(&self, out: &mut Vec<u8>) {
        self.first_conv.save(out);
        self.second_conv.save(out);
    }

    fn restore(&mut self, input: &mut &[u8]) -> Result<(), CodecError> {
        self.first_conv.restore(input)?;
        self.second_conv.restore(input)
    }

    fn push(
        &mut self,
        input: &[f32],
        frames: usize,
        weights: CodecResidualUnitWeights<'_>,
        output: &mut Vec<f32>,
    ) {
        let mut hidden = input.to_vec();
        snake_beta_in_place(
            &mut hidden,
            frames,
            weights.first_alpha_log,
            weights.first_beta_log,
        );
        self.first_conv.push(
            &hidden,
            frames,
            weights.first_conv.weight,
            Some(weights.first_conv.bias),
            weights.first_conv.output_channels,
            output,
        );
        snake_beta_in_place(
            output,
            frames,
            weights.second_alpha_log,
            weights.second_beta_log,
        );
        hidden.clear();
        self.second_conv.push(
            output,
            frames,
            weights.second_conv.weight,
            Some(weights.second_conv.bias),
            weights.second_conv.output_channels,
            &mut hidden,
        );
        assert_eq!(hidden.len(), input.len(), "streaming residual output shape");
        output.clear();
        output.reserve(hidden.len());
        for index in 0..hidden.len() {
            output.push(hidden[index] + input[index]);
        }
    }
}

/// Retained causal context for one BigVGAN transposed-convolution block.
#[derive(Clone, Debug)]
struct CodecDecoderBlockStream {
    transposed: CausalTransposeConvStream,
    residual_units: [CodecResidualUnitStream; 3],
}

impl CodecDecoderBlockStream {
    fn new(weights: CodecDecoderBlockWeights<'_>) -> Self {
        Self {
            transposed: CausalTransposeConvStream::new(
                weights.transposed.input_channels,
                weights.transposed.output_channels,
                weights.transposed.kernel,
                weights.transposed.stride,
            ),
            residual_units: weights.residual_units.map(CodecResidualUnitStream::new),
        }
    }

    fn clear(&mut self) {
        self.transposed.clear();
        for unit in &mut self.residual_units {
            unit.clear();
        }
    }

    fn save(&self, out: &mut Vec<u8>) {
        self.transposed.save(out);
        for unit in &self.residual_units {
            unit.save(out);
        }
    }

    fn restore(&mut self, input: &mut &[u8]) -> Result<(), CodecError> {
        self.transposed.restore(input)?;
        for unit in &mut self.residual_units {
            unit.restore(input)?;
        }
        Ok(())
    }

    fn push(
        &mut self,
        input: &[f32],
        frames: usize,
        weights: CodecDecoderBlockWeights<'_>,
        output: &mut Vec<f32>,
    ) -> usize {
        let mut hidden = input.to_vec();
        snake_beta_in_place(&mut hidden, frames, weights.alpha_log, weights.beta_log);
        self.transposed.push(
            &hidden,
            frames,
            weights.transposed.weight,
            Some(weights.transposed.bias),
            output,
        );
        let output_frames = frames * weights.transposed.stride;
        for (unit_state, unit_weights) in self.residual_units.iter_mut().zip(weights.residual_units)
        {
            hidden.clear();
            hidden.extend_from_slice(output);
            unit_state.push(&hidden, output_frames, unit_weights, output);
        }
        output_frames
    }
}

/// Retained causal context for a latent 2× upsample plus ConvNeXt stage.
#[derive(Clone, Debug)]
struct CodecUpsampleStageStream {
    transposed: CausalTransposeConvStream,
    convnext: CodecConvNextStream,
}

impl CodecUpsampleStageStream {
    fn new(weights: CodecUpsampleStageWeights<'_>) -> Self {
        Self {
            transposed: CausalTransposeConvStream::new(
                weights.transposed.input_channels,
                weights.transposed.output_channels,
                weights.transposed.kernel,
                weights.transposed.stride,
            ),
            convnext: CodecConvNextStream::new(weights.transposed.output_channels),
        }
    }

    fn clear(&mut self) {
        self.transposed.clear();
        self.convnext.clear();
    }

    fn save(&self, out: &mut Vec<u8>) {
        self.transposed.save(out);
        self.convnext.save(out);
    }

    fn restore(&mut self, input: &mut &[u8]) -> Result<(), CodecError> {
        self.transposed.restore(input)?;
        self.convnext.restore(input)
    }

    fn push(
        &mut self,
        input: &[f32],
        frames: usize,
        weights: CodecUpsampleStageWeights<'_>,
        output: &mut Vec<f32>,
    ) -> usize {
        let mut hidden = Vec::new();
        self.transposed.push(
            input,
            frames,
            weights.transposed.weight,
            Some(weights.transposed.bias),
            &mut hidden,
        );
        if crate::taps::taps_active() {
            crate::taps::tap_emit(&format!(
                "ftts-tapU t={:016x}",
                crate::taps::tap_hash_f32(&hidden),
            ));
        }
        let output_frames = frames * weights.transposed.stride;
        self.convnext
            .push(&hidden, output_frames, weights.convnext, output);
        if crate::taps::taps_active() {
            crate::taps::tap_emit(&format!(
                "ftts-tapU c={:016x}",
                crate::taps::tap_hash_f32(output),
            ));
        }
        output_frames
    }
}

/// Checkpoint-owned execution layouts, separate from every utterance's causal state.
///
/// The six permutations contain 106,872,832 bytes at the pinned Qwen geometry. Keeping one lazy
/// set per checkpoint avoids that duplicate for every additional stream or primed-state clone.
/// Empty slots allocate no tensor storage; the first decode fills each slot on demand.
/// Warm layouts stay resident while the checkpoint or a bound stream owns them, including
/// between utterances. This removes concurrent copies, not the idle single-stream footprint.
#[derive(Debug, Default)]
pub(crate) struct CodecExecutionWeights {
    latent_columns: [Arc<OnceLock<Vec<f32>>>; 2],
    decoder_columns: [Arc<OnceLock<Vec<f32>>>; 4],
}

/// Stateful exact-f32 codec decoder for packeted token frames.
///
/// Each call emits all PCM samples made final by the supplied codec frames. The state preserves
/// the causal convolution contexts, transposed-convolution overlap, and per-layer 72-position KV
/// caches so concatenated packets match [`decode_codec_offline`] on the same token stream.
#[derive(Clone, Debug)]
pub struct CodecStreamingState {
    config: CodecConfig,
    frames_seen: usize,
    pre_conv: CausalConvStream,
    transformer_caches: Vec<CodecKvCache>,
    latent_upsample: [CodecUpsampleStageStream; 2],
    decoder_input: CausalConvStream,
    decoder_blocks: [CodecDecoderBlockStream; 4],
    final_conv: CausalConvStream,
}

/// One independently cancellable packet in a shared-checkpoint codec cohort.
///
/// Each row keeps its own causal state, absolute transformer position, packet shape and output.
/// A failed row is cleared without publishing partial samples or changing another row's history.
pub struct CodecBatchPacket<'a, E> {
    /// This utterance's exclusive convolution histories and transformer caches.
    pub state: &'a mut CodecStreamingState,
    /// Complete frame-major codec rows for this packet only.
    pub codes: &'a [i32],
    /// Number of new codec frames; peers may submit different packet sizes.
    pub frames: usize,
    /// Replaced with finalized PCM, or cleared when this row fails.
    pub output: &'a mut Vec<f32>,
    /// Preserves the caller's cancellation or resource-budget error unchanged.
    pub checkpoint: &'a dyn Fn() -> Result<(), E>,
    /// Engine-owned activity clock, when this packet participates in a finite or
    /// live batch. The typed checkpoint above preserves generic codec errors.
    pub work: Option<ftts_core::WorkCheckpoint<'a>>,
}

/// Capacity of either retained activation buffer, including every waveform expansion. Operator
/// internals still use their existing transient scratch; only these two buffers live per row.
pub(crate) fn codec_batch_buffer_elements(
    config: CodecConfig,
    weights: &CodecDecoderWeights<'_>,
    frames: usize,
) -> Option<usize> {
    let mut width = config
        .codec_latent_dim
        .max(config.transformer_hidden_dim)
        .max(config.transformer_latent_dim)
        .max(weights.pre_conv.output_channels);
    let mut rate = 1usize;
    for stage in &weights.latent_upsample {
        rate = rate.checked_mul(stage.transposed.stride)?;
        width = width.max(rate.checked_mul(stage.transposed.output_channels)?);
    }
    width = width.max(rate.checked_mul(weights.decoder_input.output_channels)?);
    for block in &weights.decoder_blocks {
        rate = rate.checked_mul(block.transposed.stride)?;
        width = width.max(rate.checked_mul(block.transposed.output_channels)?);
        for unit in &block.residual_units {
            width = width.max(rate.checked_mul(unit.first_conv.output_channels)?);
            width = width.max(rate.checked_mul(unit.second_conv.output_channels)?);
        }
    }
    width = width.max(rate.checked_mul(weights.final_conv.output_channels)?);
    width.checked_mul(frames)
}

struct CodecBatchWork {
    hidden: Vec<f32>,
    next: Vec<f32>,
    frames: usize,
}

impl CodecBatchWork {
    fn new(frames: usize, capacity: usize) -> Result<Self, CodecError> {
        let reserve = || {
            let mut buffer = Vec::new();
            buffer
                .try_reserve_exact(capacity)
                .map_err(|_| CodecError::ScratchAllocation { elements: capacity })?;
            Ok::<_, CodecError>(buffer)
        };
        Ok(Self {
            hidden: reserve()?,
            next: reserve()?,
            frames,
        })
    }
}

fn run_codec_batch_stage<E>(
    packets: &mut [CodecBatchPacket<'_, E>],
    work: &mut [Option<CodecBatchWork>],
    outcomes: &mut [Result<(), E>],
    mut run: impl FnMut(&mut CodecBatchPacket<'_, E>, &mut CodecBatchWork) -> Result<(), E>,
) {
    for ((packet, work), outcome) in packets.iter_mut().zip(work).zip(outcomes) {
        let Some(buffers) = work.as_mut() else {
            continue;
        };
        // Codec batching visits one packet at a time within each stage. Charging
        // the whole cohort would expire a short packet behind a valid long peer.
        let _scope = packet.work.as_ref().map(ftts_core::WorkCheckpoint::scope);
        let result = (packet.checkpoint)().and_then(|()| {
            let result = run(packet, buffers);
            (packet.checkpoint)().and(result)
        });
        if let Err(error) = result {
            packet.output.clear();
            packet.state.clear();
            *outcome = Err(error);
            *work = None;
        }
    }
}

/// Visit each codec stage across compatible rows before moving to the next stage. Every kernel
/// sees its original per-packet shape and reduction order: sharing changes scheduling only.
pub(crate) fn push_codec_batch_checked<E: From<CodecError>>(
    config: CodecConfig,
    quantizer: SplitResidualVectorQuantizer<'_>,
    weights: &CodecDecoderWeights<'_>,
    packets: &mut [CodecBatchPacket<'_, E>],
    outcomes: &mut [Result<(), E>],
) {
    assert_eq!(
        packets.len(),
        outcomes.len(),
        "one codec outcome per packet"
    );
    // Unlabelled diagnostic taps must retain the serial trace. A lone row also needs no gather
    // workspace and follows the existing checked path directly.
    if packets.len() <= 1 || taps_active() {
        for (packet, outcome) in packets.iter_mut().zip(outcomes) {
            let _scope = packet.work.as_ref().map(ftts_core::WorkCheckpoint::scope);
            packet.output.clear();
            *outcome = if packet.state.config != config
                || config.groups == 0
                || packet
                    .state
                    .frames_seen
                    .checked_add(packet.frames)
                    .is_none()
                || codec_batch_buffer_elements(config, weights, packet.frames).is_none()
            {
                packet.state.clear();
                Err(CodecError::CodeLayout.into())
            } else {
                packet.state.push_checked(
                    quantizer,
                    weights,
                    packet.codes,
                    packet.frames,
                    packet.output,
                    packet.checkpoint,
                )
            };
        }
        return;
    }

    let mut work = Vec::with_capacity(packets.len());
    for (packet, outcome) in packets.iter_mut().zip(outcomes.iter_mut()) {
        let _scope = packet.work.as_ref().map(ftts_core::WorkCheckpoint::scope);
        packet.output.clear();
        let capacity = codec_batch_buffer_elements(config, weights, packet.frames);
        let result = (packet.checkpoint)().and_then(|()| {
            if packet.state.config != config
                || config.groups == 0
                || packet.frames == 0
                || packet.frames.checked_mul(config.groups) != Some(packet.codes.len())
                || packet
                    .state
                    .frames_seen
                    .checked_add(packet.frames)
                    .is_none()
                || capacity.is_none()
            {
                Err(CodecError::CodeLayout.into())
            } else {
                Ok(())
            }
        });
        let result = result.and_then(|()| {
            CodecBatchWork::new(
                packet.frames,
                capacity.expect("validated activation geometry"),
            )
            .map_err(E::from)
        });
        match result {
            Ok(buffers) => {
                work.push(Some(buffers));
                *outcome = Ok(());
            }
            Err(error) => {
                packet.state.clear();
                work.push(None);
                *outcome = Err(error);
            }
        }
    }

    run_codec_batch_stage(packets, &mut work, outcomes, |packet, buffers| {
        buffers
            .hidden
            .resize(packet.frames * config.codec_latent_dim, 0.0);
        quantizer.decode(config, packet.codes, packet.frames, &mut buffers.hidden)?;
        tap_block("quant", &buffers.hidden);
        Ok(())
    });
    run_codec_batch_stage(packets, &mut work, outcomes, |packet, buffers| {
        packet.state.pre_conv.push(
            &buffers.hidden,
            packet.frames,
            weights.pre_conv.weight,
            Some(weights.pre_conv.bias),
            weights.pre_conv.output_channels,
            &mut buffers.next,
        );
        core::mem::swap(&mut buffers.hidden, &mut buffers.next);
        tap_block("preconv", &buffers.hidden);
        Ok(())
    });
    run_codec_batch_stage(packets, &mut work, outcomes, |packet, buffers| {
        buffers
            .next
            .resize(packet.frames * config.transformer_hidden_dim, 0.0);
        dense_linear(
            DenseClass::Transformer,
            &buffers.hidden,
            weights.pre_transformer.input_proj,
            Some(weights.pre_transformer.input_proj_bias),
            packet.frames,
            config.transformer_latent_dim,
            config.transformer_hidden_dim,
            &mut buffers.next,
        );
        core::mem::swap(&mut buffers.hidden, &mut buffers.next);
        Ok(())
    });

    let max_frames = work
        .iter()
        .flatten()
        .map(|buffers| buffers.frames)
        .max()
        .unwrap_or(0);
    // Preserve the original frame -> layer order within every stream. Interleave only the
    // independent stream dimension; ragged packets never receive padded transformer positions.
    for frame in 0..max_frames {
        for (layer_index, layer) in weights.pre_transformer.layers.iter().copied().enumerate() {
            run_codec_batch_stage(packets, &mut work, outcomes, |packet, buffers| {
                if frame < packet.frames {
                    let start = frame * config.transformer_hidden_dim;
                    forward_codec_transformer_step(
                        config,
                        layer,
                        packet.state.frames_seen + frame,
                        &mut buffers.hidden[start..start + config.transformer_hidden_dim],
                        &mut packet.state.transformer_caches[layer_index],
                    );
                }
                Ok(())
            });
        }
    }
    run_codec_batch_stage(packets, &mut work, outcomes, |packet, buffers| {
        buffers.next.resize(buffers.hidden.len(), 0.0);
        f32ref::rms_norm_with_arithmetic(
            &buffers.hidden,
            weights.pre_transformer.final_norm,
            config.rms_norm_eps,
            packet.frames,
            config.transformer_hidden_dim,
            f32ref::F32RmsNormArithmetic::Lanes4ReciprocalSqrt,
            &mut buffers.next,
        );
        buffers
            .hidden
            .resize(packet.frames * config.transformer_latent_dim, 0.0);
        dense_linear(
            DenseClass::Transformer,
            &buffers.next,
            weights.pre_transformer.output_proj,
            Some(weights.pre_transformer.output_proj_bias),
            packet.frames,
            config.transformer_hidden_dim,
            config.transformer_latent_dim,
            &mut buffers.hidden,
        );
        packet.state.frames_seen += packet.frames;
        tap_block("pretrans", &buffers.hidden);
        Ok(())
    });
    for (stage_index, stage_weights) in weights.latent_upsample.iter().copied().enumerate() {
        run_codec_batch_stage(packets, &mut work, outcomes, |packet, buffers| {
            buffers.frames = packet.state.latent_upsample[stage_index].push(
                &buffers.hidden,
                buffers.frames,
                stage_weights,
                &mut buffers.next,
            );
            core::mem::swap(&mut buffers.hidden, &mut buffers.next);
            tap_block(&format!("up{stage_index}"), &buffers.hidden);
            Ok(())
        });
    }
    run_codec_batch_stage(packets, &mut work, outcomes, |packet, buffers| {
        packet.state.decoder_input.push(
            &buffers.hidden,
            buffers.frames,
            weights.decoder_input.weight,
            Some(weights.decoder_input.bias),
            weights.decoder_input.output_channels,
            &mut buffers.next,
        );
        core::mem::swap(&mut buffers.hidden, &mut buffers.next);
        tap_block("decin", &buffers.hidden);
        Ok(())
    });
    for (block_index, block_weights) in weights.decoder_blocks.iter().copied().enumerate() {
        run_codec_batch_stage(packets, &mut work, outcomes, |packet, buffers| {
            buffers.frames = packet.state.decoder_blocks[block_index].push(
                &buffers.hidden,
                buffers.frames,
                block_weights,
                &mut buffers.next,
            );
            core::mem::swap(&mut buffers.hidden, &mut buffers.next);
            tap_block(&format!("dec{block_index}"), &buffers.hidden);
            Ok(())
        });
    }
    run_codec_batch_stage(packets, &mut work, outcomes, |_packet, buffers| {
        snake_beta_in_place(
            &mut buffers.hidden,
            buffers.frames,
            weights.final_alpha_log,
            weights.final_beta_log,
        );
        tap_block("snake", &buffers.hidden);
        Ok(())
    });
    run_codec_batch_stage(packets, &mut work, outcomes, |packet, buffers| {
        packet.state.final_conv.push(
            &buffers.hidden,
            buffers.frames,
            weights.final_conv.weight,
            Some(weights.final_conv.bias),
            weights.final_conv.output_channels,
            packet.output,
        );
        assert_eq!(
            packet.output.len(),
            buffers.frames,
            "streaming codec output must be mono"
        );
        tap_block("fin", packet.output);
        for sample in packet.output.iter_mut() {
            *sample = sample.clamp(-1.0, 1.0);
        }
        (packet.checkpoint)()
    });
}

fn tap_block(tag: &str, buf: &[f32]) {
    if taps_active() {
        tap_emit(&format!("ftts-tapC b={tag} h={:016x}", tap_hash_f32(buf)));
    }
}

impl CodecStreamingState {
    /// Allocate persistent state for one decoder instance, retaining no checkpoint data.
    #[must_use]
    pub fn new(config: CodecConfig, weights: &CodecDecoderWeights<'_>) -> Self {
        Self {
            config,
            frames_seen: 0,
            pre_conv: CausalConvStream::new(
                weights.pre_conv.input_channels,
                weights.pre_conv.kernel,
                weights.pre_conv.dilation,
            ),
            transformer_caches: vec![
                CodecKvCache::new(config);
                weights.pre_transformer.layers.len()
            ],
            latent_upsample: weights.latent_upsample.map(CodecUpsampleStageStream::new),
            decoder_input: CausalConvStream::new(
                weights.decoder_input.input_channels,
                weights.decoder_input.kernel,
                weights.decoder_input.dilation,
            ),
            decoder_blocks: weights.decoder_blocks.map(CodecDecoderBlockStream::new),
            final_conv: CausalConvStream::new(
                weights.final_conv.input_channels,
                weights.final_conv.kernel,
                weights.final_conv.dilation,
            ),
        }
    }

    /// Select the owning checkpoint's immutable layouts without touching causal history.
    /// Checkpoint entry points call this after resets too, because the standalone `clear`
    /// contract permits a stream to be reused with a different set of weights.
    pub(crate) fn bind_execution_weights(&mut self, weights: &CodecExecutionWeights) {
        for (stage, columns) in self.latent_upsample.iter_mut().zip(&weights.latent_columns) {
            if !Arc::ptr_eq(&stage.transposed.columns, columns) {
                stage.transposed.columns = Arc::clone(columns);
            }
        }
        for (block, columns) in self.decoder_blocks.iter_mut().zip(&weights.decoder_columns) {
            if !Arc::ptr_eq(&block.transposed.columns, columns) {
                block.transposed.columns = Arc::clone(columns);
            }
        }
    }

    /// Serializes the decoder's live streaming state — every retained history, the transformer
    /// KV windows, and the frame counter — as a versioned little-endian blob.
    ///
    /// This is the `.ftvoice-cache` payload for an ICL voice's primed codec context: priming
    /// decodes the whole reference (codec spec §5.3), which costs seconds, and depends only on
    /// the reference codes, the weights, and the codec route — so it is computed once per voice.
    /// f32 values are stored as exact bits; [`Self::restore`] reproduces this state bit for bit,
    /// so decoding after a restore is identical to decoding after the original priming.
    #[must_use]
    pub fn save(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(state_blob::MAGIC);
        out.extend_from_slice(&state_blob::VERSION.to_le_bytes());
        state_blob::put_usize(&mut out, self.frames_seen);
        self.pre_conv.save(&mut out);
        state_blob::put_usize(&mut out, self.transformer_caches.len());
        for cache in &self.transformer_caches {
            cache.save(&mut out);
        }
        for stage in &self.latent_upsample {
            stage.save(&mut out);
        }
        self.decoder_input.save(&mut out);
        for block in &self.decoder_blocks {
            block.save(&mut out);
        }
        self.final_conv.save(&mut out);
        out
    }

    /// Replaces this state's live contents with a [`Self::save`] blob.
    ///
    /// `self` must be a state built for the same decoder ([`Self::new`] / `stream_state`): its
    /// geometry bounds every buffer the blob may carry. The blob is treated as untrusted — a
    /// truncated, trailing, foreign-version, or wrongly sized blob is refused, and on refusal the
    /// state is left cleared rather than half-restored.
    ///
    /// # Errors
    ///
    /// [`CodecError::StateBlob`] naming the first violation.
    pub fn restore(&mut self, blob: &[u8]) -> Result<(), CodecError> {
        let outcome = self.restore_inner(blob);
        if outcome.is_err() {
            self.clear();
        }
        outcome
    }

    fn restore_inner(&mut self, blob: &[u8]) -> Result<(), CodecError> {
        let mut input = blob;
        if state_blob::take(&mut input, 8)? != state_blob::MAGIC {
            return Err(CodecError::StateBlob {
                reason: "not a codec state blob",
            });
        }
        let version = u32::from_le_bytes(
            state_blob::take(&mut input, 4)?
                .try_into()
                .expect("4 bytes"),
        );
        if version != state_blob::VERSION {
            return Err(CodecError::StateBlob {
                reason: "unsupported codec state version",
            });
        }
        self.frames_seen = state_blob::get_usize(&mut input)?;
        self.pre_conv.restore(&mut input)?;
        if state_blob::get_usize(&mut input)? != self.transformer_caches.len() {
            return Err(CodecError::StateBlob {
                reason: "transformer layer count differs",
            });
        }
        for cache in &mut self.transformer_caches {
            cache.restore(&mut input)?;
        }
        for stage in &mut self.latent_upsample {
            stage.restore(&mut input)?;
        }
        self.decoder_input.restore(&mut input)?;
        for block in &mut self.decoder_blocks {
            block.restore(&mut input)?;
        }
        self.final_conv.restore(&mut input)?;
        if !input.is_empty() {
            return Err(CodecError::StateBlob {
                reason: "trailing bytes",
            });
        }
        Ok(())
    }

    /// Reset this state for a fresh utterance without releasing its retained allocations.
    pub fn clear(&mut self) {
        self.frames_seen = 0;
        self.pre_conv.clear();
        for cache in &mut self.transformer_caches {
            cache.clear();
        }
        for stage in &mut self.latent_upsample {
            stage.clear();
        }
        self.decoder_input.clear();
        for block in &mut self.decoder_blocks {
            block.clear();
        }
        self.final_conv.clear();
    }

    /// Prime this state with an ICL reference's codec codes, discarding their waveform.
    ///
    /// The official ICL path (`INF:612-631`, spec §5.3) PREPENDS the reference codes to the
    /// generated codes, decodes the concatenation as one sequence, and cuts the leading
    /// `round(ref_len / total_len * wav_len)` samples in the waveform domain. On this decoder the
    /// proportional rule collapses to exactness (§5.3's derived paragraph): every frame emits
    /// exactly 1,920 samples with full-context causal state, so `wav_len == total_len * 1920` and
    /// the cut is `ref_len * 1920` — precisely the samples this method decodes and drops. Pushing
    /// the generated frames afterwards therefore produces the official ICL waveform, bit for bit,
    /// with no concatenation buffer and no post-hoc trim.
    ///
    /// The primed state is the `.ftvoice-cache` seam: [`CodecStreamingState`] is `Clone`, so a
    /// caller may prime once per voice, keep the clone, and start every utterance from it —
    /// skipping the reference re-decode that would otherwise sit inside TTFA.
    ///
    /// Returns the number of reference samples discarded (`frames * 1920`).
    ///
    /// # Errors
    ///
    /// As [`CodecStreamingState::push`], on an invalid code id.
    pub fn prime_reference(
        &mut self,
        quantizer: SplitResidualVectorQuantizer<'_>,
        weights: &CodecDecoderWeights<'_>,
        codes: &[i32],
        frames: usize,
    ) -> Result<usize, CodecError> {
        let mut discarded = Vec::new();
        self.push(quantizer, weights, codes, frames, &mut discarded)?;
        Ok(discarded.len())
    }

    /// Count the full input packets needed to replace every downstream convolution history.
    /// Once a layer has received its whole history in exact inputs, its *next* packet sees
    /// the same operands and GEMM shape as continuous decode. Rounding each layer's warmup
    /// to whole codec frames also covers backends that select arithmetic by packet shape.
    fn waveform_warmup(&self) -> Result<(usize, usize), CodecError> {
        let mut warmup = 0usize;
        let mut rate = 1usize;
        let transposed = |layer: &CausalTransposeConvStream,
                          warmup: &mut usize,
                          rate: &mut usize|
         -> Result<(), CodecError> {
            let history = (layer.kernel - 1) / layer.stride;
            *warmup = warmup.saturating_add(history.div_ceil(*rate));
            *rate = rate
                .checked_mul(layer.stride)
                .ok_or(CodecError::CodeLayout)?;
            Ok(())
        };
        let history = |layer: &CausalConvStream| (layer.kernel - 1).saturating_mul(layer.dilation);
        for stage in &self.latent_upsample {
            transposed(&stage.transposed, &mut warmup, &mut rate)?;
            warmup = warmup.saturating_add((stage.convnext.depthwise.kernel - 1).div_ceil(rate));
        }
        warmup = warmup.saturating_add(history(&self.decoder_input).div_ceil(rate));
        for block in &self.decoder_blocks {
            transposed(&block.transposed, &mut warmup, &mut rate)?;
            for unit in &block.residual_units {
                warmup = warmup.saturating_add(history(&unit.first_conv).div_ceil(rate));
                warmup = warmup.saturating_add(history(&unit.second_conv).div_ceil(rate));
            }
        }
        warmup = warmup.saturating_add(history(&self.final_conv).div_ceil(rate));
        Ok((warmup, rate))
    }

    /// Prime one reference frame, skipping waveform work outside the retained histories.
    ///
    /// `frames_remaining` includes this frame. Call once per reference frame, decreasing that
    /// count to one, before using the state for generated audio. Every frame still reaches the
    /// RVQ and transformer at its absolute position; only the finite-history waveform network
    /// may skip early frames. Diagnostic taps request the complete intermediate trace.
    ///
    /// This is the cooperative counterpart of [`Self::prime_reference_interruptible`]: a host
    /// may await cancellation or backpressure between calls. A cancelled host must clear or drop
    /// the incomplete state. `discarded` reuses one frame's PCM allocation and is empty on return.
    ///
    /// # Errors
    ///
    /// On an incomplete code row, a zero remaining count, or an invalid code. Any error clears
    /// the partial reference state. Invalid-code coordinates are local to this single frame.
    pub fn prime_reference_frame(
        &mut self,
        quantizer: SplitResidualVectorQuantizer<'_>,
        weights: &CodecDecoderWeights<'_>,
        codes: &[i32],
        frames_remaining: usize,
        discarded: &mut Vec<f32>,
    ) -> Result<(), CodecError> {
        discarded.clear();
        let outcome = (|| {
            if frames_remaining == 0 || self.config.groups == 0 || codes.len() != self.config.groups
            {
                return Err(CodecError::CodeLayout);
            }
            let (warmup, _) = self.waveform_warmup()?;
            if !taps_active() && frames_remaining > warmup {
                self.decode_latents(quantizer, weights, codes, 1, &mut || Ok(()))
                    .map(drop)
            } else {
                self.push(quantizer, weights, codes, 1, discarded)
            }
        })();
        discarded.clear();
        if outcome.is_err() {
            self.clear();
        }
        outcome
    }

    /// Prime a reference one frame at a time, checking for interruption at every boundary.
    ///
    /// The streaming codec's packet-invariance contract makes a completed prime identical to
    /// [`Self::prime_reference`], while discarded PCM and transient decode buffers cover only
    /// one frame. `checkpoint` runs before the first frame and after every decoded frame,
    /// including the last. Returning [`ControlFlow::Break`] clears all partial reference state
    /// and returns `Break(())`; only `Continue(discarded_samples)` is a cacheable result.
    ///
    /// # Errors
    ///
    /// As [`Self::push`], on malformed codes. Any error clears the state; invalid-code coordinates
    /// refer to the whole reference, rather than the individual one-frame packet.
    pub fn prime_reference_interruptible(
        &mut self,
        quantizer: SplitResidualVectorQuantizer<'_>,
        weights: &CodecDecoderWeights<'_>,
        codes: &[i32],
        frames: usize,
        mut checkpoint: impl FnMut() -> ControlFlow<()>,
    ) -> Result<ControlFlow<(), usize>, CodecError> {
        if checkpoint().is_break() {
            self.clear();
            return Ok(ControlFlow::Break(()));
        }
        if self.config.groups == 0 || frames.checked_mul(self.config.groups) != Some(codes.len()) {
            self.clear();
            return Err(CodecError::CodeLayout);
        }

        let Some(discarded_samples) = self
            .waveform_warmup()
            .ok()
            .and_then(|(_, rate)| frames.checked_mul(rate))
        else {
            self.clear();
            return Err(CodecError::CodeLayout);
        };
        let mut discarded = Vec::new();
        for (frame, row) in codes.chunks_exact(self.config.groups).enumerate() {
            let step =
                self.prime_reference_frame(quantizer, weights, row, frames - frame, &mut discarded);
            if let Err(error) = step {
                self.clear();
                return Err(match error {
                    CodecError::InvalidCode { group, code, .. } => {
                        CodecError::InvalidCode { frame, group, code }
                    }
                    error => error,
                });
            }
            if checkpoint().is_break() {
                self.clear();
                return Ok(ControlFlow::Break(()));
            }
        }
        Ok(ControlFlow::Continue(discarded_samples))
    }

    /// Decode a nonempty packet of `frames` code rows and write its finalized PCM to `output`.
    pub fn push(
        &mut self,
        quantizer: SplitResidualVectorQuantizer<'_>,
        weights: &CodecDecoderWeights<'_>,
        codes: &[i32],
        frames: usize,
        output: &mut Vec<f32>,
    ) -> Result<(), CodecError> {
        self.push_stages(quantizer, weights, codes, frames, output, &mut || Ok(()))
    }

    /// Run the same packet graph with cooperative cancellation. On error drop
    /// partial transform caches, waveform history, and unpublished samples.
    pub(crate) fn push_checked<E: From<CodecError>>(
        &mut self,
        quantizer: SplitResidualVectorQuantizer<'_>,
        weights: &CodecDecoderWeights<'_>,
        codes: &[i32],
        frames: usize,
        output: &mut Vec<f32>,
        mut checkpoint: impl FnMut() -> Result<(), E>,
    ) -> Result<(), E> {
        let result = if frames == 0 || frames.checked_mul(self.config.groups) != Some(codes.len()) {
            Err(CodecError::CodeLayout.into())
        } else {
            self.push_stages(quantizer, weights, codes, frames, output, &mut checkpoint)
        };
        if result.is_err() {
            output.clear();
            self.clear();
        }
        result
    }

    fn push_stages<E: From<CodecError>>(
        &mut self,
        quantizer: SplitResidualVectorQuantizer<'_>,
        weights: &CodecDecoderWeights<'_>,
        codes: &[i32],
        frames: usize,
        output: &mut Vec<f32>,
        checkpoint: &mut impl FnMut() -> Result<(), E>,
    ) -> Result<(), E> {
        let mut hidden = self.decode_latents(quantizer, weights, codes, frames, checkpoint)?;
        let mut next = Vec::new();
        let mut current_frames = frames;
        for (stage_index, (stage_state, stage_weights)) in self
            .latent_upsample
            .iter_mut()
            .zip(weights.latent_upsample)
            .enumerate()
        {
            checkpoint()?;
            current_frames = stage_state.push(&hidden, current_frames, stage_weights, &mut next);
            core::mem::swap(&mut hidden, &mut next);
            tap_block(&format!("up{stage_index}"), &hidden);
        }
        checkpoint()?;
        self.decoder_input.push(
            &hidden,
            current_frames,
            weights.decoder_input.weight,
            Some(weights.decoder_input.bias),
            weights.decoder_input.output_channels,
            &mut next,
        );
        core::mem::swap(&mut hidden, &mut next);
        tap_block("decin", &hidden);

        let mut waveform_frames = current_frames;
        for (block_index, (block_state, block_weights)) in self
            .decoder_blocks
            .iter_mut()
            .zip(weights.decoder_blocks)
            .enumerate()
        {
            checkpoint()?;
            waveform_frames = block_state.push(&hidden, waveform_frames, block_weights, &mut next);
            core::mem::swap(&mut hidden, &mut next);
            tap_block(&format!("dec{block_index}"), &hidden);
        }
        checkpoint()?;
        snake_beta_in_place(
            &mut hidden,
            waveform_frames,
            weights.final_alpha_log,
            weights.final_beta_log,
        );
        tap_block("snake", &hidden);
        checkpoint()?;
        self.final_conv.push(
            &hidden,
            waveform_frames,
            weights.final_conv.weight,
            Some(weights.final_conv.bias),
            weights.final_conv.output_channels,
            output,
        );
        assert_eq!(
            output.len(),
            waveform_frames,
            "streaming codec output must be mono"
        );
        tap_block("fin", output);
        for sample in output {
            *sample = sample.clamp(-1.0, 1.0);
        }
        checkpoint()
    }

    fn decode_latents<E: From<CodecError>>(
        &mut self,
        quantizer: SplitResidualVectorQuantizer<'_>,
        weights: &CodecDecoderWeights<'_>,
        codes: &[i32],
        frames: usize,
        checkpoint: &mut impl FnMut() -> Result<(), E>,
    ) -> Result<Vec<f32>, E> {
        checkpoint()?;
        assert!(frames > 0, "streaming codec packets must contain a frame");
        let mut hidden = vec![0.0f32; frames * self.config.codec_latent_dim];
        quantizer.decode(self.config, codes, frames, &mut hidden)?;
        tap_block("quant", &hidden);

        let mut next = Vec::new();
        checkpoint()?;
        self.pre_conv.push(
            &hidden,
            frames,
            weights.pre_conv.weight,
            Some(weights.pre_conv.bias),
            weights.pre_conv.output_channels,
            &mut next,
        );
        hidden = next;
        tap_block("preconv", &hidden);
        next = vec![0.0f32; frames * self.config.transformer_latent_dim];
        checkpoint()?;
        forward_codec_pre_transformer_checked(
            self.config,
            &weights.pre_transformer,
            self.frames_seen,
            &hidden,
            frames,
            &mut self.transformer_caches,
            &mut next,
            checkpoint,
        )?;
        self.frames_seen += frames;
        tap_block("pretrans", &next);
        Ok(next)
    }
}

/// Decode an entire fixed codec-token stream to clamped PCM with the exact safe f32 graph.
///
/// This is deliberately the whole-sequence reference path. The full packet-at-a-time engine will
/// reuse [`CausalConvStream`] for every convolutional seam and retain the same 72-position K/V
/// state; it must prove equality against this function rather than against upstream's 25-frame
/// chunk approximation.
pub fn decode_codec_offline(
    config: CodecConfig,
    quantizer: SplitResidualVectorQuantizer<'_>,
    weights: &CodecDecoderWeights<'_>,
    codes: &[i32],
    frames: usize,
) -> Result<Vec<f32>, CodecError> {
    let mut codec_latents = vec![0.0f32; frames * config.codec_latent_dim];
    quantizer.decode(config, codes, frames, &mut codec_latents)?;
    let tap_block = |tag: &str, buf: &[f32]| {
        if taps_active() {
            tap_emit(&format!("ftts-tapC b={tag} h={:016x}", tap_hash_f32(buf),));
        }
    };
    tap_block("quant", &codec_latents);
    let pre_transformer_input = weights.pre_conv.forward(&codec_latents, frames);
    tap_block("preconv", &pre_transformer_input);
    let mut caches = vec![CodecKvCache::new(config); weights.pre_transformer.layers.len()];
    let mut hidden = vec![0.0f32; frames * config.transformer_latent_dim];
    forward_codec_pre_transformer(
        config,
        &weights.pre_transformer,
        0,
        &pre_transformer_input,
        frames,
        &mut caches,
        &mut hidden,
    );
    tap_block("pretrans", &hidden);

    let mut latent_frames = frames;
    for (stage_index, stage) in weights.latent_upsample.iter().enumerate() {
        hidden = stage.transposed.forward(&hidden, latent_frames);
        latent_frames *= stage.transposed.stride;
        hidden = forward_convnext(
            &hidden,
            latent_frames,
            stage.transposed.output_channels,
            stage.convnext,
        );
        tap_block(&format!("up{stage_index}"), &hidden);
    }
    hidden = weights.decoder_input.forward(&hidden, latent_frames);
    tap_block("decin", &hidden);
    let mut waveform_frames = latent_frames;
    let mut channels = weights.decoder_input.output_channels;
    for (block_index, block) in weights.decoder_blocks.into_iter().enumerate() {
        let (next, next_frames) = forward_decoder_block(&hidden, waveform_frames, channels, block);
        hidden = next;
        waveform_frames = next_frames;
        channels = block.transposed.output_channels;
        tap_block(&format!("dec{block_index}"), &hidden);
    }
    snake_beta_in_place(
        &mut hidden,
        waveform_frames,
        weights.final_alpha_log,
        weights.final_beta_log,
    );
    tap_block("snake", &hidden);
    hidden = weights.final_conv.forward(&hidden, waveform_frames);
    tap_block("fin", &hidden);
    assert_eq!(
        hidden.len(),
        waveform_frames,
        "final codec output must be mono"
    );
    for sample in &mut hidden {
        *sample = sample.clamp(-1.0, 1.0);
    }
    Ok(hidden)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_config() -> CodecConfig {
        CodecConfig {
            groups: 2,
            codebook_size: 2,
            codebook_dim: 2,
            codec_latent_dim: 2,
            transformer_latent_dim: 2,
            transformer_hidden_dim: 2,
            attention_heads: 1,
            attention_head_dim: 2,
            transformer_intermediate_dim: 2,
            sliding_window: 2,
            rms_norm_eps: 1e-5,
        }
    }

    #[test]
    fn codebook_materialization_clamps_usage_before_lookup() {
        let table =
            MaterializedCodebook::from_unnormalized(&[2.0, 4.0, 3.0, 6.0], &[2.0, 1e-8], 2, 2)
                .expect("well-shaped table materializes");
        assert_eq!(&table.entries()[..2], &[1.0, 2.0]);
        assert_eq!(&table.entries()[2..], &[300_000.0, 600_000.0]);
    }

    #[test]
    fn codebook_materialization_refuses_overflowing_geometry() {
        assert_eq!(
            MaterializedCodebook::from_unnormalized(&[], &[], usize::MAX, 2),
            Err(CodecError::CodebookShape)
        );
    }

    #[test]
    fn split_rvq_adds_semantic_and_acoustic_projected_branches() {
        let config = small_config();
        let first =
            MaterializedCodebook::from_unnormalized(&[2.0, 4.0, 0.0, 0.0], &[2.0, 1.0], 2, 2)
                .expect("first table");
        let rest =
            MaterializedCodebook::from_unnormalized(&[3.0, 6.0, 0.0, 0.0], &[3.0, 1.0], 2, 2)
                .expect("rest table");
        let quantizer = SplitResidualVectorQuantizer {
            first_codebook: &first,
            rest_codebooks: std::slice::from_ref(&rest),
            first_output_proj: &[1.0, 0.0, 0.0, 1.0],
            rest_output_proj: &[1.0, 0.0, 0.0, 1.0],
        };
        let mut output = [0.0f32; 2];
        quantizer
            .decode(config, &[0, 0], 1, &mut output)
            .expect("valid ids");
        assert_eq!(output, [2.0, 4.0]);
    }

    #[test]
    fn codec_rope_is_identity_at_zero_and_uses_theta_10000() {
        let mut cos = [0.0f32; 4];
        let mut sin = [0.0f32; 4];
        codec_rope_rows(0, 4, &mut cos, &mut sin);
        assert_eq!(cos, [1.0; 4]);
        assert_eq!(sin, [0.0; 4]);
        codec_rope_rows(1, 4, &mut cos, &mut sin);
        assert!((cos[0] - 1.0f32.cos()).abs() < 1e-6);
        assert!((cos[1] - (1.0f32 / 100.0).cos()).abs() < 1e-6);
        assert_eq!(cos[0], cos[2]);
        assert_eq!(sin[1], sin[3]);
    }

    #[test]
    fn snake_beta_exponentiates_log_parameters() {
        let mut values = [core::f32::consts::FRAC_PI_2];
        snake_beta_in_place(&mut values, 1, &[0.0], &[0.0]);
        assert!((values[0] - (core::f32::consts::FRAC_PI_2 + 1.0)).abs() < 1e-5);
    }

    #[test]
    fn waveform_projection_matches_materialized_columns_bit_for_bit() {
        let mut state = 937u32;
        let mut signal = |len| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 8) as f32 / 8_388_608.0 - 1.0
                })
                .collect()
        };
        for channels in [1, 5, 96] {
            let input = signal(137 * channels);
            let weight = signal(channels * 7);
            for (start, count) in [(0, 32), (0, 97), (2, 33), (6, 65), (41, 96)] {
                let columns: Vec<_> = (start..start + count)
                    .flat_map(|frame: usize| {
                        let input = &input;
                        (0..channels).flat_map(move |channel| {
                            (0..7).map(move |tap| {
                                frame
                                    .checked_sub(6 - tap)
                                    .map_or(0.0, |index| input[index * channels + channel])
                            })
                        })
                    })
                    .collect();
                for bias in [None, Some(&[0.123f32][..])] {
                    let mut expected = vec![f32::NAN; count];
                    causal_conv1d_gemm(
                        &columns,
                        count,
                        channels * 7,
                        &weight,
                        bias,
                        1,
                        &mut expected,
                    );
                    let mut actual = vec![f32::NAN; count];
                    causal_conv1d_suffix(
                        &input[..(start + count) * channels],
                        start + count,
                        start,
                        channels,
                        &weight,
                        bias,
                        1,
                        7,
                        1,
                        &mut actual,
                    );
                    assert!(
                        actual
                            .iter()
                            .zip(expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "channels={channels}, start={start}, count={count}, bias={bias:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn causal_conv_streaming_equals_one_shot() {
        let input = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        let weight = [1.0f32, 2.0, 3.0];
        let mut offline = [0.0f32; 5];
        causal_conv1d(&input, 5, 1, &weight, None, 1, 3, 1, &mut offline);
        assert_eq!(offline, [3.0, 8.0, 14.0, 20.0, 26.0]);
        let mut stream = CausalConvStream::new(1, 3, 1);
        let mut first = Vec::new();
        let mut second = Vec::new();
        stream.push(&input[..2], 2, &weight, None, 1, &mut first);
        stream.push(&input[2..], 3, &weight, None, 1, &mut second);
        first.extend(second);
        assert_eq!(first, offline);
    }

    #[test]
    fn causal_conv_stream_matches_legacy_history_recomputation_bit_for_bit() {
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        let signal = |len: usize, seed: u32| {
            let mut state = seed;
            (0..len)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 8) as f32 / 8_388_608.0 - 1.0
                })
                .collect::<Vec<_>>()
        };
        const FRAMES: usize = 37;
        for (input_channels, output_channels) in [(1, 1), (3, 5), (8, 17)] {
            let input = signal(FRAMES * input_channels, 73);
            let bias_values = signal(output_channels, 91);
            for (kernel, dilation) in [(1, 1), (3, 1), (7, 1), (3, 5), (7, 5)] {
                let weight = signal(output_channels * input_channels * kernel, 107);
                for bias in [None, Some(bias_values.as_slice())] {
                    for schedule in [&[1][..], &[4][..], &[0, 1, 0, 2, 4, 7, 3][..]] {
                        let mut stream = CausalConvStream::new(input_channels, kernel, dilation);
                        let mut history = Vec::new();
                        let mut packet = vec![f32::NAN; output_channels];
                        let mut collected = Vec::new();
                        let mut consumed = 0;
                        let mut restored = false;
                        for requested in schedule.iter().cycle() {
                            let frames = (*requested).min(FRAMES - consumed);
                            let incoming = &input
                                [consumed * input_channels..(consumed + frames) * input_channels];
                            let history_frames = history.len() / input_channels;
                            let mut joined = history.clone();
                            joined.extend_from_slice(incoming);
                            let joined_frames = history_frames + frames;
                            let mut legacy = vec![0.0; joined_frames * output_channels];
                            causal_conv1d(
                                &joined,
                                joined_frames,
                                input_channels,
                                &weight,
                                bias,
                                output_channels,
                                kernel,
                                dilation,
                                &mut legacy,
                            );
                            stream.push(
                                incoming,
                                frames,
                                &weight,
                                bias,
                                output_channels,
                                &mut packet,
                            );
                            assert_eq!(
                                bits(&packet),
                                bits(&legacy[history_frames * output_channels..]),
                                "channels={input_channels}->{output_channels}, kernel={kernel}, \
                                 dilation={dilation}, biased={}, schedule={schedule:?}, at={consumed}",
                                bias.is_some(),
                            );
                            let retain = ((kernel - 1) * dilation).min(joined_frames);
                            history = joined[(joined_frames - retain) * input_channels..].to_vec();
                            assert_eq!(bits(&stream.history), bits(&history));
                            collected.extend_from_slice(&packet);
                            consumed += frames;
                            if !restored && consumed >= FRAMES / 2 {
                                let mut saved = Vec::new();
                                stream.save(&mut saved);
                                let mut reader = saved.as_slice();
                                let mut resumed =
                                    CausalConvStream::new(input_channels, kernel, dilation);
                                resumed.restore(&mut reader).expect("own convolution state");
                                assert!(reader.is_empty());
                                stream = resumed;
                                restored = true;
                            }
                            if consumed == FRAMES {
                                break;
                            }
                        }
                        stream.push(&[], 0, &weight, bias, output_channels, &mut packet);
                        assert!(packet.is_empty(), "an empty packet must not replay history");
                        assert_eq!(bits(&stream.history), bits(&history));
                        // The scalar-order routes are also independent of packet boundaries.
                        // Apple's fast route above is compared to its unchanged legacy M.
                        if !cfg!(any(target_os = "macos", target_os = "ios"))
                            || f32ref::canonical_norm_requested()
                        {
                            let mut offline = vec![0.0; FRAMES * output_channels];
                            causal_conv1d(
                                &input,
                                FRAMES,
                                input_channels,
                                &weight,
                                bias,
                                output_channels,
                                kernel,
                                dilation,
                                &mut offline,
                            );
                            assert_eq!(bits(&collected), bits(&offline));
                        }
                    }
                }
            }
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    #[test]
    fn causal_conv_projection_scratch_is_bounded_by_new_packet_rows() {
        // A separate thread starts with empty TLS scratch. Growing causal context must not
        // increase the projection rows or its unfolded input for a fixed one-frame packet.
        std::thread::spawn(|| {
            let mut stream = CausalConvStream::new(3, 7, 5);
            let weight = vec![0.125; 5 * 3 * 7];
            let mut packet = Vec::new();
            for _ in 0..40 {
                stream.push(&[0.2, -0.3, 0.7], 1, &weight, None, 5, &mut packet);
                assert_eq!(packet.len(), 5);
            }
            assert_eq!(stream.history.len(), 30 * 3, "the full context is retained");
            scratch::IM2COL.with(|buffer| assert_eq!(buffer.borrow().len(), 3 * 7));
            scratch::STREAM_OUTPUT.with(|buffer| assert_eq!(buffer.borrow().len(), 5));
        })
        .join()
        .expect("convolution scratch check");
    }

    #[test]
    fn transposed_stream_matches_full_tap_scan_across_packet_boundaries() {
        for (kernel, stride) in [(1, 1), (5, 1), (4, 2), (7, 3), (8, 8), (16, 8)] {
            let (cin, cout) = (3, 5);
            let weight: Vec<_> = (0..cin * cout * kernel)
                .map(|i| ((i % 17) as f32 - 8.0) / 7.0)
                .collect();
            let columns = column_layout(&weight, cin, cout, kernel);
            let bias = [0.07, 0.21, -0.5, 0.0, 0.6];
            for offsets in [Some(bias.as_slice()), None] {
                let mut stream = CausalTransposeConvStream::new(cin, cout, kernel, stride);
                let mut output = vec![f32::NAN; 17];
                let mut seen = 0;
                for frames in [0, 1, 3, 0, 1, 7] {
                    let input: Vec<_> = (seen * cin..(seen + frames) * cin)
                        .map(|i| (i as f32 - 11.0) / 19.0)
                        .collect();
                    let mut joined = stream.history.clone();
                    let first = joined.len() / cin;
                    joined.extend_from_slice(&input);
                    let width = cout * kernel;
                    let mut projected = vec![0.0; (first + frames) * width];
                    f32ref::linear_with_accumulation(
                        &joined,
                        &columns,
                        None,
                        first + frames,
                        cin,
                        width,
                        if f32ref::canonical_norm_requested() {
                            f32ref::F32LinearAccumulation::Scalar
                        } else {
                            f32ref::F32LinearAccumulation::AccelerateRowInvariant
                        },
                        &mut projected,
                    );
                    let mut expected = Vec::new();
                    for sample in first * stride..(first + frames) * stride {
                        for ch in 0..cout {
                            let mut sum = 0.0;
                            for tap in 0..kernel {
                                if let Some(i) = sample.checked_sub(tap)
                                    && i.is_multiple_of(stride)
                                {
                                    sum += projected[(i / stride) * width + ch * kernel + tap];
                                }
                            }
                            expected.push(offsets.map_or(sum, |b| sum + b[ch]).to_bits());
                        }
                    }
                    stream.push(&input, frames, &weight, offsets, &mut output);
                    assert_eq!(
                        output.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        expected
                    );
                    seen += frames;
                }
            }
        }
    }

    #[test]
    fn causal_transpose_trims_the_right_padding() {
        let input = [1.0f32, 2.0];
        let weight = [1.0f32, 10.0, 100.0, 1_000.0];
        let mut output = [0.0f32; 4];
        causal_transpose_conv1d(&input, 2, 1, &weight, None, 1, 4, 2, &mut output);
        assert_eq!(output, [1.0, 10.0, 102.0, 1_020.0]);
    }

    #[test]
    fn causal_transpose_streaming_equals_one_shot_with_overlap() {
        let input = [1.0f32, 2.0, 3.0];
        let weight = [1.0f32, 10.0, 100.0, 1_000.0];
        let mut offline = [0.0f32; 6];
        causal_transpose_conv1d(&input, 3, 1, &weight, None, 1, 4, 2, &mut offline);

        let mut stream = CausalTransposeConvStream::new(1, 1, 4, 2);
        let mut packet = Vec::new();
        let mut packeted = Vec::new();
        stream.push(&input[..1], 1, &weight, None, &mut packet);
        packeted.extend_from_slice(&packet);
        stream.push(&input[1..], 2, &weight, None, &mut packet);
        packeted.extend_from_slice(&packet);

        assert_eq!(packeted, offline);
        stream.clear();
        stream.push(&input, 3, &weight, None, &mut packet);
        assert_eq!(packet, offline);
    }

    #[test]
    fn causal_transpose_clones_share_weights_but_clear_can_select_different_weights() {
        let weight = [1.0f32, 10.0, 100.0, 1_000.0];
        let replacement = [-2.0f32, 3.0, -5.0, 7.0];
        let mut original = CausalTransposeConvStream::new(1, 1, 4, 2);
        let mut output = Vec::new();
        original.push(&[1.0], 1, &weight, None, &mut output);
        let mut cloned = original.clone();
        assert!(Arc::ptr_eq(&original.columns, &cloned.columns));

        cloned.clear();
        assert!(!Arc::ptr_eq(&original.columns, &cloned.columns));
        assert!(cloned.columns.get().is_none());
        assert_eq!(
            original.columns.get().unwrap(),
            &column_layout(&weight, 1, 1, 4)
        );
        cloned.push(&[2.0], 1, &replacement, None, &mut output);
        assert_eq!(output, [-4.0, 6.0]);
        original.push(&[2.0], 1, &weight, None, &mut output);
        assert_eq!(
            output,
            [102.0, 1_020.0],
            "the peer retains its own history and weights"
        );
    }

    #[test]
    fn codec_k_7168_has_the_documented_i32_headroom() {
        require_i32_safe_u8s8_reduction(CODEC_MAX_INT8_REDUCTION_K).expect("binding K fits i32");
        assert_eq!(CODEC_MAX_U8S8_ACCUMULATOR, 232_135_680);
        assert!(CODEC_MAX_U8S8_ACCUMULATOR < i64::from(i32::MAX));
        assert_eq!(
            require_i32_safe_u8s8_reduction(CODEC_MAX_INT8_REDUCTION_K * 10),
            Err(CodecError::I32AccumulatorOverflow {
                reduction_k: CODEC_MAX_INT8_REDUCTION_K * 10
            })
        );
    }

    #[test]
    fn codec_kv_ring_matches_chronological_rows_and_version_one_state() {
        for window in [1, 2, 3, 72] {
            let config = CodecConfig {
                sliding_window: window,
                ..small_config()
            };
            let mut cache = CodecKvCache::new(config);
            let mut keys = Vec::new();
            let mut values = Vec::new();
            for position in 0..3 * window + 1 {
                let key = [position as f32, -0.0];
                let value = [-(position as f32), 0.5];
                if keys.len() == window * 2 {
                    keys.drain(..2);
                    values.drain(..2);
                }
                keys.extend_from_slice(&key);
                values.extend_from_slice(&value);
                cache.push(&key, &value);
                assert!(cache.rows(&cache.keys).flatten().eq(&keys));
                assert!(cache.rows(&cache.values).flatten().eq(&values));

                let mut legacy = Vec::new();
                state_blob::put_usize(&mut legacy, keys.len() / 2);
                state_blob::put_f32s(&mut legacy, &keys);
                state_blob::put_f32s(&mut legacy, &values);
                let mut saved = Vec::new();
                cache.save(&mut saved);
                assert_eq!(saved, legacy);
                if position == window + 1 {
                    cache.restore(&mut &legacy[..]).unwrap();
                }
            }
            cache.clear();
            cache.push(&[1.0, 2.0], &[3.0, 4.0]);
            assert!(cache.rows(&cache.keys).flatten().copied().eq([1.0, 2.0]));
        }
    }

    #[test]
    fn transformer_keeps_a_bounded_cache_and_layerscale_branches() {
        let config = small_config();
        let norm = [1.0f32; 2];
        let zeros_hidden = [0.0f32; 4];
        let zeros_attention = [0.0f32; 4];
        let zero_down = [0.0f32; 4];
        let scales = [0.01f32; 2];
        let weights = CodecTransformerLayerWeights {
            input_layernorm: &norm,
            q_proj: &zeros_hidden,
            k_proj: &zeros_hidden,
            v_proj: &zeros_hidden,
            o_proj: &zeros_attention,
            self_attn_layer_scale: &scales,
            post_attention_layernorm: &norm,
            gate_proj: &zeros_hidden,
            up_proj: &zeros_hidden,
            down_proj: &zero_down,
            mlp_layer_scale: &scales,
        };
        let mut cache = CodecKvCache::new(config);
        let mut state = [3.0f32, -4.0];
        for position in 0..3 {
            forward_codec_transformer_step(config, weights, position, &mut state, &mut cache);
        }
        assert_eq!(state, [3.0, -4.0]);
        assert_eq!(
            cache.len(),
            2,
            "cache evicts exactly the oldest position at the window"
        );
    }

    #[test]
    fn pre_transformer_packet_execution_is_exactly_whole_sequence_execution() {
        let config = small_config();
        let norm = [1.0f32; 2];
        let identity = [1.0f32, 0.0, 0.0, 1.0];
        let zero = [0.0f32; 4];
        let scale = [1.0f32; 2];
        let layer = CodecTransformerLayerWeights {
            input_layernorm: &norm,
            q_proj: &identity,
            k_proj: &identity,
            v_proj: &identity,
            o_proj: &identity,
            self_attn_layer_scale: &scale,
            post_attention_layernorm: &norm,
            gate_proj: &zero,
            up_proj: &zero,
            down_proj: &zero,
            mlp_layer_scale: &scale,
        };
        let layers = [layer];
        let weights = CodecPreTransformerWeights {
            input_proj: &identity,
            input_proj_bias: &[0.0; 2],
            layers: &layers,
            final_norm: &norm,
            output_proj: &identity,
            output_proj_bias: &[0.0; 2],
        };
        let input = [1.0f32, -2.0, 3.0, 4.0, -5.0, 6.0];
        let mut whole_sequence = [0.0f32; 6];
        let mut whole_cache = [CodecKvCache::new(config)];
        forward_codec_pre_transformer(
            config,
            &weights,
            0,
            &input,
            3,
            &mut whole_cache,
            &mut whole_sequence,
        );

        let mut packet_cache = [CodecKvCache::new(config)];
        let mut packeted = [0.0f32; 6];
        for frame in 0..3 {
            forward_codec_pre_transformer(
                config,
                &weights,
                frame,
                &input[frame * 2..(frame + 1) * 2],
                1,
                &mut packet_cache,
                &mut packeted[frame * 2..(frame + 1) * 2],
            );
        }
        assert_eq!(packeted, whole_sequence);
    }

    #[test]
    fn a_single_codec_frame_can_stop_between_transformer_layers() {
        let config = small_config();
        let identity = [1.0, 0.0, 0.0, 1.0];
        let layer = CodecTransformerLayerWeights {
            input_layernorm: &[1.0; 2],
            q_proj: &identity,
            k_proj: &identity,
            v_proj: &identity,
            o_proj: &identity,
            self_attn_layer_scale: &[0.1; 2],
            post_attention_layernorm: &[1.0; 2],
            gate_proj: &identity,
            up_proj: &identity,
            down_proj: &identity,
            mlp_layer_scale: &[0.1; 2],
        };
        let layers = [layer; 2];
        let weights = CodecPreTransformerWeights {
            input_proj: &identity,
            input_proj_bias: &[0.0; 2],
            layers: &layers,
            final_norm: &[1.0; 2],
            output_proj: &identity,
            output_proj_bias: &[0.0; 2],
        };
        let mut caches = [CodecKvCache::new(config), CodecKvCache::new(config)];
        let mut checks = 0;
        let interrupted = forward_codec_pre_transformer_checked(
            config,
            &weights,
            0,
            &[1.0, -2.0],
            1,
            &mut caches,
            &mut [0.0; 2],
            &mut || {
                checks += 1;
                if checks == 2 {
                    Err(ftts_core::EngineError::Cancelled)
                } else {
                    Ok(())
                }
            },
        );
        assert!(matches!(
            interrupted,
            Err(ftts_core::EngineError::Cancelled)
        ));
        assert_eq!(caches[0].len(), 1);
        assert_eq!(caches[1].len(), 0);
    }

    fn with_small_decoder(
        run: impl FnOnce(CodecConfig, SplitResidualVectorQuantizer<'_>, CodecDecoderWeights<'_>),
    ) {
        let config = small_config();
        let first = MaterializedCodebook::from_unnormalized(&[1.0, 0.0, 0.0, 0.0], &[1.0; 2], 2, 2)
            .expect("first codebook");
        let rest = MaterializedCodebook::from_unnormalized(&[0.0; 4], &[1.0; 2], 2, 2)
            .expect("rest codebook");
        let rest_codebooks = [rest];
        let quantizer = SplitResidualVectorQuantizer {
            first_codebook: &first,
            rest_codebooks: &rest_codebooks,
            first_output_proj: &[1.0, 0.0, 0.0, 1.0],
            rest_output_proj: &[0.0; 4],
        };

        let two_channels = [0.0f32; 2];
        let two_by_two = [1.0f32, 0.0, 0.0, 1.0];
        let pre_conv_weight = [
            0.0f32, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let pre_conv = CausalConvWeights {
            weight: &pre_conv_weight,
            bias: &two_channels,
            input_channels: 2,
            output_channels: 2,
            kernel: 3,
            dilation: 1,
        };
        let pre_transformer = CodecPreTransformerWeights {
            input_proj: &two_by_two,
            input_proj_bias: &two_channels,
            layers: &[],
            final_norm: &[1.0; 2],
            output_proj: &two_by_two,
            output_proj_bias: &two_channels,
        };
        let latent_transposed_weight = [0.1f32, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let latent_transposed = CausalTransposeConvWeights {
            weight: &latent_transposed_weight,
            bias: &two_channels,
            input_channels: 2,
            output_channels: 2,
            kernel: 2,
            stride: 2,
        };
        let convnext = CodecConvNextWeights {
            depthwise_weight: &[0.0; 14],
            depthwise_bias: &two_channels,
            norm_weight: &[1.0; 2],
            norm_bias: &two_channels,
            pwconv1: &[0.0; 16],
            pwconv1_bias: &[0.0; 8],
            pwconv2: &[0.0; 16],
            pwconv2_bias: &two_channels,
            gamma: &two_channels,
        };
        let latent_upsample = [
            CodecUpsampleStageWeights {
                transposed: latent_transposed,
                convnext,
            },
            CodecUpsampleStageWeights {
                transposed: latent_transposed,
                convnext,
            },
        ];
        let decoder_input_weight = [
            0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let decoder_input = CausalConvWeights {
            weight: &decoder_input_weight,
            bias: &[0.0],
            input_channels: 2,
            output_channels: 1,
            kernel: 7,
            dilation: 1,
        };
        let one_channel = [0.0f32; 1];
        let residual_at_dilation = |dilation| CodecResidualUnitWeights {
            first_alpha_log: &one_channel,
            first_beta_log: &one_channel,
            first_conv: CausalConvWeights {
                weight: &[0.0; 7],
                bias: &one_channel,
                input_channels: 1,
                output_channels: 1,
                kernel: 7,
                dilation,
            },
            second_alpha_log: &one_channel,
            second_beta_log: &one_channel,
            second_conv: CausalConvWeights {
                weight: &[0.0],
                bias: &one_channel,
                input_channels: 1,
                output_channels: 1,
                kernel: 1,
                dilation: 1,
            },
        };
        let residual_units = [
            residual_at_dilation(1),
            residual_at_dilation(3),
            residual_at_dilation(9),
        ];
        let block_8_weight = [
            0.1f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let block_5_weight = [0.1f32, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0];
        let block_4_weight = [0.1f32, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0];
        let block_3_weight = [0.1f32, 0.0, 0.0, 0.1, 0.0, 0.0];
        let decoder_blocks = [
            CodecDecoderBlockWeights {
                alpha_log: &one_channel,
                beta_log: &one_channel,
                transposed: CausalTransposeConvWeights {
                    weight: &block_8_weight,
                    bias: &one_channel,
                    input_channels: 1,
                    output_channels: 1,
                    kernel: 16,
                    stride: 8,
                },
                residual_units,
            },
            CodecDecoderBlockWeights {
                alpha_log: &one_channel,
                beta_log: &one_channel,
                transposed: CausalTransposeConvWeights {
                    weight: &block_5_weight,
                    bias: &one_channel,
                    input_channels: 1,
                    output_channels: 1,
                    kernel: 10,
                    stride: 5,
                },
                residual_units,
            },
            CodecDecoderBlockWeights {
                alpha_log: &one_channel,
                beta_log: &one_channel,
                transposed: CausalTransposeConvWeights {
                    weight: &block_4_weight,
                    bias: &one_channel,
                    input_channels: 1,
                    output_channels: 1,
                    kernel: 8,
                    stride: 4,
                },
                residual_units,
            },
            CodecDecoderBlockWeights {
                alpha_log: &one_channel,
                beta_log: &one_channel,
                transposed: CausalTransposeConvWeights {
                    weight: &block_3_weight,
                    bias: &one_channel,
                    input_channels: 1,
                    output_channels: 1,
                    kernel: 6,
                    stride: 3,
                },
                residual_units,
            },
        ];
        let weights = CodecDecoderWeights {
            pre_conv,
            pre_transformer,
            latent_upsample,
            decoder_input,
            decoder_blocks,
            final_alpha_log: &one_channel,
            final_beta_log: &one_channel,
            final_conv: CausalConvWeights {
                weight: &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1],
                bias: &one_channel,
                input_channels: 1,
                output_channels: 1,
                kernel: 7,
                dilation: 1,
            },
        };

        run(config, quantizer, weights);
    }

    fn with_small_attention_decoder(
        run: impl FnOnce(CodecConfig, SplitResidualVectorQuantizer<'_>, CodecDecoderWeights<'_>),
    ) {
        with_small_decoder(|config, quantizer, weights| {
            let mut weights = weights.clone();
            let projection = [0.07, -0.03, 0.02, 0.04];
            let layer = CodecTransformerLayerWeights {
                input_layernorm: &[1.0; 2],
                q_proj: &projection,
                k_proj: &projection,
                v_proj: &projection,
                o_proj: &projection,
                self_attn_layer_scale: &[0.1, 0.2],
                post_attention_layernorm: &[1.0; 2],
                gate_proj: &projection,
                up_proj: &projection,
                down_proj: &projection,
                mlp_layer_scale: &[0.2, 0.1],
            };
            let layers = [layer; 2];
            weights.pre_transformer.layers = &layers;
            run(config, quantizer, weights);
        });
    }

    #[test]
    fn codec_batch_preserves_ragged_packet_shapes_histories_and_state_bits() {
        with_small_attention_decoder(|config, quantizer, weights| {
            use std::cell::RefCell;

            let execution = CodecExecutionWeights::default();
            let mut shared: Vec<_> = (0..3)
                .map(|_| CodecStreamingState::new(config, &weights))
                .collect();
            let mut private = shared.clone();
            for (index, (shared, private)) in shared.iter_mut().zip(&mut private).enumerate() {
                shared.bind_execution_weights(&execution);
                let reference: Vec<i32> = (0..index * 3)
                    .flat_map(|frame| [(frame % 2) as i32, 0])
                    .collect();
                if !reference.is_empty() {
                    shared
                        .prime_reference(quantizer, &weights, &reference, reference.len() / 2)
                        .unwrap();
                    private
                        .prime_reference(quantizer, &weights, &reference, reference.len() / 2)
                        .unwrap();
                }
            }
            for (round, sizes) in [[1, 2, 4], [4, 1, 3], [2, 3, 1]].into_iter().enumerate() {
                let codes: Vec<Vec<i32>> = sizes
                    .iter()
                    .enumerate()
                    .map(|(row, frames)| {
                        (0..*frames)
                            .flat_map(|frame| [((frame + row + round) % 2) as i32, 0])
                            .collect()
                    })
                    .collect();
                let mut actual = [Vec::new(), Vec::new(), Vec::new()];
                let visits = RefCell::new(Vec::new());
                let checkpoints: Vec<_> = (0..3)
                    .map(|row| {
                        let visits = &visits;
                        move || {
                            visits.borrow_mut().push(row);
                            Ok::<(), CodecError>(())
                        }
                    })
                    .collect();
                let mut packets: Vec<_> = shared
                    .iter_mut()
                    .zip(&codes)
                    .zip(&mut actual)
                    .zip(&checkpoints)
                    .enumerate()
                    .map(
                        |(row, (((state, codes), output), checkpoint))| CodecBatchPacket {
                            state,
                            codes,
                            frames: sizes[row],
                            output,
                            checkpoint,
                            work: None,
                        },
                    )
                    .collect();
                // Cohort membership order is independent of absolute frame positions and histories.
                if round == 1 {
                    packets.rotate_left(1);
                }
                let mut outcomes = [Ok(()), Ok(()), Ok(())];
                push_codec_batch_checked(config, quantizer, &weights, &mut packets, &mut outcomes);
                assert!(outcomes.iter().all(Result::is_ok));
                drop(packets);
                if round == 0 {
                    // Validation visits each row once. Each stage then checks
                    // before and after its row's work, before advancing peers.
                    assert_eq!(
                        &visits.borrow()[..9],
                        &[0, 1, 2, 0, 0, 1, 1, 2, 2],
                        "ready rows must share stage execution rather than finish one utterance first"
                    );
                }
                for row in 0..3 {
                    let mut expected = Vec::new();
                    private[row]
                        .push(quantizer, &weights, &codes[row], sizes[row], &mut expected)
                        .unwrap();
                    assert_eq!(
                        actual[row]
                            .iter()
                            .map(|sample| sample.to_bits())
                            .collect::<Vec<_>>(),
                        expected
                            .iter()
                            .map(|sample| sample.to_bits())
                            .collect::<Vec<_>>(),
                        "PCM differs at round {round}, row {row}"
                    );
                    assert_eq!(
                        shared[row].save(),
                        private[row].save(),
                        "history differs at round {round}, row {row}"
                    );
                    let expected_window = shared[row].frames_seen.min(config.sliding_window);
                    assert!(
                        shared[row]
                            .transformer_caches
                            .iter()
                            .all(|cache| cache.len() == expected_window)
                    );
                }
            }
        });
    }

    #[test]
    fn codec_batch_clears_failed_rows_and_continues_healthy_peers() {
        #[derive(Debug, PartialEq, Eq)]
        enum Failure {
            Codec(CodecError),
            Cancelled(&'static str),
        }
        impl From<CodecError> for Failure {
            fn from(error: CodecError) -> Self {
                Self::Codec(error)
            }
        }
        with_small_attention_decoder(|config, quantizer, weights| {
            let mut states = [
                CodecStreamingState::new(config, &weights),
                CodecStreamingState::new(config, &weights),
                CodecStreamingState::new(config, &weights),
            ];
            let mut expected_state = CodecStreamingState::new(config, &weights);
            let good = || Ok::<(), Failure>(());
            let calls = std::cell::Cell::new(0);
            let cancel = || {
                calls.set(calls.get() + 1);
                if calls.get() == 7 {
                    Err(Failure::Cancelled("row two"))
                } else {
                    Ok(())
                }
            };
            let (mut healthy_pcm, mut invalid_pcm, mut cancelled_pcm) =
                (vec![99.0], vec![99.0], vec![99.0]);
            let [healthy, invalid, cancelled] = &mut states;
            let mut packets = [
                CodecBatchPacket {
                    state: healthy,
                    codes: &[0, 0, 1, 0],
                    frames: 2,
                    output: &mut healthy_pcm,
                    checkpoint: &good,
                    work: None,
                },
                CodecBatchPacket {
                    state: invalid,
                    codes: &[2, 0],
                    frames: 1,
                    output: &mut invalid_pcm,
                    checkpoint: &good,
                    work: None,
                },
                CodecBatchPacket {
                    state: cancelled,
                    codes: &[0, 0, 1, 0],
                    frames: 2,
                    output: &mut cancelled_pcm,
                    checkpoint: &cancel,
                    work: None,
                },
            ];
            let mut outcomes = [Ok(()), Ok(()), Ok(())];
            push_codec_batch_checked(config, quantizer, &weights, &mut packets, &mut outcomes);
            assert!(outcomes[0].is_ok());
            assert!(matches!(
                outcomes[1],
                Err(Failure::Codec(CodecError::InvalidCode { .. }))
            ));
            assert_eq!(outcomes[2], Err(Failure::Cancelled("row two")));
            assert!(invalid_pcm.is_empty() && cancelled_pcm.is_empty());
            let mut expected = Vec::new();
            expected_state
                .push(quantizer, &weights, &[0, 0, 1, 0], 2, &mut expected)
                .unwrap();
            assert_eq!(
                healthy_pcm.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(states[0].save(), expected_state.save());
            let fresh = CodecStreamingState::new(config, &weights).save();
            assert_eq!(states[1].save(), fresh);
            assert_eq!(
                states[2].save(),
                fresh,
                "partial transformer work must not survive cancellation"
            );
        });
    }

    #[test]
    fn codec_batch_workspace_bound_is_checked_and_reservation_is_fallible() {
        with_small_decoder(|config, quantizer, weights| {
            assert_eq!(
                codec_batch_buffer_elements(config, &weights, 4),
                Some(4 * 1_920)
            );
            assert_eq!(
                codec_batch_buffer_elements(config, &weights, usize::MAX),
                None
            );
            assert!(matches!(
                CodecBatchWork::new(1, usize::MAX),
                Err(CodecError::ScratchAllocation {
                    elements: usize::MAX
                })
            ));
            push_codec_batch_checked::<CodecError>(config, quantizer, &weights, &mut [], &mut []);
        });
    }

    #[test]
    fn shared_codec_layouts_are_lazy_and_preserve_independent_streams_and_restores() {
        with_small_decoder(|config, quantizer, weights| {
            let execution = CodecExecutionWeights::default();
            let assert_binding = |state: &CodecStreamingState, initialized: bool| {
                for (stream, slot) in state
                    .latent_upsample
                    .iter()
                    .map(|s| &s.transposed)
                    .zip(&execution.latent_columns)
                    .chain(
                        state
                            .decoder_blocks
                            .iter()
                            .map(|s| &s.transposed)
                            .zip(&execution.decoder_columns),
                    )
                {
                    assert!(Arc::ptr_eq(&stream.columns, slot));
                    assert_eq!(slot.get().is_some(), initialized);
                }
            };
            let compare_packet = |shared: &mut CodecStreamingState,
                                  private: &mut CodecStreamingState,
                                  codes: &[i32],
                                  frames: usize| {
                let (mut actual, mut expected) = (Vec::new(), Vec::new());
                shared
                    .push(quantizer, &weights, codes, frames, &mut actual)
                    .unwrap();
                private
                    .push(quantizer, &weights, codes, frames, &mut expected)
                    .unwrap();
                assert_eq!(
                    actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
                assert_eq!(
                    shared.save(),
                    private.save(),
                    "causal state must remain private and exact"
                );
            };
            let mut first = CodecStreamingState::new(config, &weights);
            let mut second = CodecStreamingState::new(config, &weights);
            first.bind_execution_weights(&execution);
            second.bind_execution_weights(&execution);
            assert_binding(&first, false);
            assert_binding(&second, false);
            let mut private_first = CodecStreamingState::new(config, &weights);
            let mut private_second = CodecStreamingState::new(config, &weights);

            // The second stream starts with its own ICL history; the first stays cold.
            second
                .prime_reference(quantizer, &weights, &[0, 0, 1, 0], 2)
                .unwrap();
            private_second
                .prime_reference(quantizer, &weights, &[0, 0, 1, 0], 2)
                .unwrap();
            assert_eq!(second.save(), private_second.save());
            assert_eq!(first.save(), private_first.save());
            assert_binding(&first, true);
            assert_binding(&second, true);
            compare_packet(&mut first, &mut private_first, &[0, 0], 1);
            compare_packet(&mut second, &mut private_second, &[1, 0, 0, 0], 2);
            compare_packet(&mut first, &mut private_first, &[1, 0, 0, 0], 2);

            // A saved/restored or cloned voice context reuses immutable layouts, never history.
            let saved_first = first.save();
            let mut cloned = first.clone();
            assert_binding(&cloned, true);
            let mut restored = CodecStreamingState::new(config, &weights);
            restored.bind_execution_weights(&execution);
            restored.restore(&saved_first).unwrap();
            assert_binding(&restored, true);
            compare_packet(&mut restored, &mut cloned, &[0, 0], 1);
            assert_eq!(
                first.save(),
                saved_first,
                "decoding a clone must not advance its source"
            );

            // A failed restore clears just that stream; the checkpoint's layouts remain warm.
            let saved_second = second.save();
            assert!(
                restored
                    .restore(&saved_first[..saved_first.len() - 1])
                    .is_err()
            );
            assert_eq!(second.save(), saved_second);
            assert_binding(&second, true);
            restored.bind_execution_weights(&execution);
            assert_binding(&restored, true);
            let mut fresh = CodecStreamingState::new(config, &weights);
            compare_packet(&mut restored, &mut fresh, &[1, 0], 1);
            first.clear();
            first.bind_execution_weights(&execution);
            assert_binding(&first, true);
            compare_packet(
                &mut first,
                &mut CodecStreamingState::new(config, &weights),
                &[0, 0],
                1,
            );

            let other_checkpoint = CodecExecutionWeights::default();
            let replacement: Vec<_> = weights.latent_upsample[0]
                .transposed
                .weight
                .iter()
                .map(|value| -0.5 * value)
                .collect();
            let mut other_weights = weights.clone();
            other_weights.latent_upsample[0].transposed.weight = &replacement;
            let mut unrelated = CodecStreamingState::new(config, &other_weights);
            unrelated.bind_execution_weights(&other_checkpoint);
            assert!(!Arc::ptr_eq(
                &first.latent_upsample[0].transposed.columns,
                &unrelated.latent_upsample[0].transposed.columns
            ));
            assert!(other_checkpoint.latent_columns[0].get().is_none());
            first.clear();
            first.bind_execution_weights(&other_checkpoint);
            let (mut actual, mut expected) = (Vec::new(), Vec::new());
            first
                .push(quantizer, &other_weights, &[0, 0], 1, &mut actual)
                .unwrap();
            unrelated
                .push(quantizer, &other_weights, &[0, 0], 1, &mut expected)
                .unwrap();
            assert_eq!(
                actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(first.save(), unrelated.save());
            assert!(Arc::ptr_eq(
                &first.latent_upsample[0].transposed.columns,
                &other_checkpoint.latent_columns[0]
            ));
            assert_ne!(
                execution.latent_columns[0].get().unwrap(),
                other_checkpoint.latent_columns[0].get().unwrap(),
                "a new checkpoint must never inherit the previous checkpoint's layout"
            );
            assert_eq!(second.save(), saved_second);
            assert_binding(&second, true);
        });
    }

    #[test]
    fn offline_codec_graph_emits_exactly_1920_samples_per_frame() {
        with_small_decoder(|config, quantizer, weights| {
            let codes = [0, 0, 0, 0];
            let waveform = decode_codec_offline(config, quantizer, &weights, &codes, 2)
                .expect("well-shaped model graph");
            assert_eq!(waveform.len(), 3_840);
            assert!(waveform.iter().all(|sample| sample.is_finite()));
            assert!(
                waveform
                    .iter()
                    .any(|sample| sample.is_normal() || sample.is_subnormal())
            );

            let mut stream = CodecStreamingState::new(config, &weights);
            let mut packet = Vec::new();
            let mut packeted = Vec::new();
            stream
                .push(quantizer, &weights, &codes[..2], 1, &mut packet)
                .expect("first codec packet");
            packeted.extend_from_slice(&packet);
            stream
                .push(quantizer, &weights, &codes[2..], 1, &mut packet)
                .expect("second codec packet");
            packeted.extend_from_slice(&packet);
            assert_eq!(packeted, waveform);

            stream.clear();
            stream
                .push(quantizer, &weights, &codes, 2, &mut packet)
                .expect("reset codec stream");
            assert_eq!(packet, waveform);

            // Save/restore (the `.ftvoice-cache` primed-state payload): a state restored from a
            // saved blob continues bit-identically to the state it was saved from.
            stream.clear();
            stream
                .push(quantizer, &weights, &codes[..2], 1, &mut packet)
                .expect("priming packet");
            let blob = stream.save();
            let mut restored = CodecStreamingState::new(config, &weights);
            restored
                .restore(&blob)
                .expect("a state accepts its own blob");
            assert_eq!(
                restored.save(),
                blob,
                "restore must reproduce the saved state exactly"
            );
            let (mut continued, mut resumed) = (Vec::new(), Vec::new());
            stream
                .push(quantizer, &weights, &codes[2..], 1, &mut continued)
                .expect("continuation");
            restored
                .push(quantizer, &weights, &codes[2..], 1, &mut resumed)
                .expect("restored continuation");
            assert_eq!(
                continued.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                resumed.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(continued, waveform[1_920..]);

            // Untrusted blobs: truncation, trailing bytes, a foreign magic, and an impossible buffer
            // length are refused, and a refused restore leaves the state cleared, not half-written.
            let mut trailing = blob.clone();
            trailing.push(0);
            let mut foreign = blob.clone();
            foreign[0] ^= 0xff;
            let mut oversized = blob.clone();
            // frames_seen (8) + pre_conv history length lives right after magic (8) + version (4).
            oversized[20..28].copy_from_slice(&u64::MAX.to_le_bytes());
            for hostile in [
                &blob[..blob.len() - 1],
                &trailing[..],
                &foreign[..],
                &oversized[..],
            ] {
                let mut target = CodecStreamingState::new(config, &weights);
                target.restore(&blob).expect("valid blob");
                assert!(matches!(
                    target.restore(hostile),
                    Err(CodecError::StateBlob { .. })
                ));
                let mut fresh = CodecStreamingState::new(config, &weights);
                let (mut from_target, mut from_fresh) = (Vec::new(), Vec::new());
                target
                    .push(quantizer, &weights, &codes[..2], 1, &mut from_target)
                    .expect("cleared state decodes");
                fresh
                    .push(quantizer, &weights, &codes[..2], 1, &mut from_fresh)
                    .expect("fresh state decodes");
                assert_eq!(
                    from_target, from_fresh,
                    "a refused restore must leave a clear state"
                );
            }
        });
    }

    #[test]
    fn long_reference_skips_only_waveform_packets_outside_retained_histories() {
        with_small_decoder(|config, quantizer, mut weights| {
            // Exercise delayed taps and the residual branches, including both ends
            // of a dilated kernel. A memoryless waveform fixture can hide an early cut.
            const FIRST: [f32; 7] = [0.015, -0.010, 0.012, 0.009, 0.014, 0.010, 0.011];
            const SECOND: [f32; 1] = [0.08];
            const IDENTITY: &[f32] = &[1.0, 0.0, 0.0, 1.0];
            const LAYERS: &[CodecTransformerLayerWeights<'static>] =
                &[CodecTransformerLayerWeights {
                    input_layernorm: &[1.0; 2],
                    q_proj: IDENTITY,
                    k_proj: IDENTITY,
                    v_proj: IDENTITY,
                    o_proj: IDENTITY,
                    self_attn_layer_scale: &[0.1; 2],
                    post_attention_layernorm: &[1.0; 2],
                    gate_proj: IDENTITY,
                    up_proj: IDENTITY,
                    down_proj: IDENTITY,
                    mlp_layer_scale: &[0.1; 2],
                }];
            weights.pre_transformer.layers = LAYERS;
            for block in &mut weights.decoder_blocks {
                for unit in &mut block.residual_units {
                    unit.first_conv.weight = &FIRST;
                    unit.second_conv.weight = &SECOND;
                }
            }
            let mut exact = CodecStreamingState::new(config, &weights);
            let (warmup, samples_per_frame) = exact.waveform_warmup().unwrap();
            assert_eq!(samples_per_frame, 1920);
            assert!(warmup > 0 && warmup < 40);
            let mut pcm = Vec::new();
            exact
                .push(quantizer, &weights, &[1, 0], 1, &mut pcm)
                .unwrap();
            for frames in [warmup - 1, warmup, warmup + 1, 3 * warmup] {
                // Start with live history to cover priming an existing stream.
                let mut fast = exact.clone();
                let mut stepped = exact.clone();
                let codes: Vec<i32> = (0..frames * config.groups)
                    .map(|i| ((i * 17 + i / 5) % 7 < 3) as i32)
                    .collect();
                for row in codes.chunks_exact(config.groups) {
                    exact.push(quantizer, &weights, row, 1, &mut pcm).unwrap();
                }
                let mut checks = 0;
                let outcome = fast
                    .prime_reference_interruptible(quantizer, &weights, &codes, frames, || {
                        checks += 1;
                        ControlFlow::Continue(())
                    })
                    .unwrap();
                assert_eq!(checks, frames + 1);
                assert_eq!(outcome, ControlFlow::Continue(frames * samples_per_frame));
                assert_eq!(
                    fast.save(),
                    exact.save(),
                    "state at {frames} reference frames"
                );
                let mut discarded = Vec::new();
                for (frame, row) in codes.chunks_exact(config.groups).enumerate() {
                    stepped
                        .prime_reference_frame(
                            quantizer,
                            &weights,
                            row,
                            frames - frame,
                            &mut discarded,
                        )
                        .unwrap();
                    assert!(discarded.is_empty(), "reference PCM must remain private");
                    if frame + warmup < frames {
                        assert_eq!(
                            discarded.capacity(),
                            0,
                            "early reference frames must not materialize waveform PCM"
                        );
                    }
                }
                assert_eq!(
                    stepped.save(),
                    exact.save(),
                    "cooperative state at {frames} reference frames"
                );
                let mut continued = Vec::new();
                fast.push(quantizer, &weights, &[0, 0], 1, &mut continued)
                    .unwrap();
                exact
                    .push(quantizer, &weights, &[0, 0], 1, &mut pcm)
                    .unwrap();
                assert!(
                    continued
                        .iter()
                        .zip(&pcm)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                stepped
                    .push(quantizer, &weights, &[0, 0], 1, &mut continued)
                    .unwrap();
                assert!(
                    continued
                        .iter()
                        .zip(&pcm)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        });
    }

    #[test]
    fn reference_priming_frame_errors_clear_partial_state_and_discarded_pcm() {
        with_small_decoder(|config, quantizer, weights| {
            let fresh = CodecStreamingState::new(config, &weights);
            for (codes, remaining) in [(&[0, 0][..], 0), (&[0][..], 1), (&[0, 2][..], 1)] {
                let mut state = fresh.clone();
                let mut discarded = Vec::new();
                state
                    .prime_reference_frame(quantizer, &weights, &[1, 0], 2, &mut discarded)
                    .unwrap();
                assert_ne!(state.save(), fresh.save());
                discarded.push(0.5);
                assert!(
                    state
                        .prime_reference_frame(
                            quantizer,
                            &weights,
                            codes,
                            remaining,
                            &mut discarded
                        )
                        .is_err()
                );
                assert_eq!(state.save(), fresh.save());
                assert!(discarded.is_empty());
            }
        });
    }

    #[test]
    fn a_checked_packet_preserves_samples_and_cache_and_discards_interrupted_audio() {
        for frames in [1, 2, 4, 8] {
            check_packet_cancellation(frames);
        }
    }

    fn check_packet_cancellation(frames: usize) {
        with_small_decoder(|config, quantizer, weights| {
            let weights = &weights;
            let codes: Vec<_> = (0..frames * config.groups)
                .map(|index| (index % 2) as i32)
                .collect();
            let mut control = CodecStreamingState::new(config, weights);
            let mut expected = Vec::new();
            control
                .push(quantizer, weights, &codes, frames, &mut expected)
                .unwrap();
            assert!(!expected.is_empty());

            let mut state = CodecStreamingState::new(config, weights);
            let mut observed = Vec::new();
            let mut checks = 0;
            state
                .push_checked(quantizer, weights, &codes, frames, &mut observed, || {
                    checks += 1;
                    Ok::<(), CodecError>(())
                })
                .unwrap();
            assert_eq!(state.save(), control.save());
            assert_eq!(expected.len(), observed.len());
            assert!(
                expected
                    .iter()
                    .zip(&observed)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            assert!(checks > frames);

            let empty = CodecStreamingState::new(config, weights).save();
            for stop in [0, 3, checks / 2, checks - 2, checks - 1] {
                // Exercise cancellation with a previously primed state and a dirty output buffer.
                state
                    .push(quantizer, weights, &codes, frames, &mut observed)
                    .unwrap();
                let mut visited = 0;
                let error = state
                    .push_checked(quantizer, weights, &codes, frames, &mut observed, || {
                        let current = visited;
                        visited += 1;
                        if current == stop {
                            Err(ftts_core::EngineError::Cancelled)
                        } else {
                            Ok(())
                        }
                    })
                    .unwrap_err();
                assert_eq!(error, ftts_core::EngineError::Cancelled);
                assert_eq!(visited, stop + 1);
                assert!(observed.is_empty());
                assert_eq!(state.save(), empty);
            }
            let error = state
                .push_checked(quantizer, weights, &[], usize::MAX, &mut observed, || {
                    Ok::<(), CodecError>(())
                })
                .unwrap_err();
            assert_eq!(error, CodecError::CodeLayout);
            assert!(observed.is_empty());
            assert_eq!(state.save(), empty);
        });
    }

    #[test]
    fn interruptible_reference_prime_preserves_pcm_and_clears_partial_state() {
        with_small_decoder(|config, quantizer, weights| {
            let weights = &weights;
            const FRAMES: usize = 9;
            let codes: Vec<i32> = (0..FRAMES * config.groups)
                .map(|index| (index % 3 == 0) as i32)
                .collect();
            let mut whole = CodecStreamingState::new(config, weights);
            let discarded = whole
                .prime_reference(quantizer, weights, &codes, FRAMES)
                .expect("whole-reference prime");
            let mut bounded = CodecStreamingState::new(config, weights);
            let mut boundaries = 0;
            let outcome = bounded
                .prime_reference_interruptible(quantizer, weights, &codes, FRAMES, || {
                    boundaries += 1;
                    ControlFlow::Continue(())
                })
                .expect("bounded reference prime");
            assert_eq!(outcome, ControlFlow::Continue(discarded));
            assert_eq!(
                boundaries,
                FRAMES + 1,
                "before-first and after-each-frame checks"
            );
            assert_eq!(
                bounded.save(),
                whole.save(),
                "the complete state stays bit-exact"
            );
            let (mut whole_pcm, mut bounded_pcm) = (Vec::new(), Vec::new());
            whole
                .push(quantizer, weights, &[0, 1], 1, &mut whole_pcm)
                .expect("whole-prime continuation");
            bounded
                .push(quantizer, weights, &[0, 1], 1, &mut bounded_pcm)
                .expect("bounded-prime continuation");
            assert_eq!(
                whole_pcm
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                bounded_pcm
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "priming packetization cannot change the generated waveform"
            );

            let empty = CodecStreamingState::new(config, weights).save();
            for stop_after in [0, 1, 4, FRAMES] {
                let mut interrupted = CodecStreamingState::new(config, weights);
                let mut boundary = 0;
                let outcome = interrupted
                    .prime_reference_interruptible(quantizer, weights, &codes, FRAMES, || {
                        if boundary == stop_after {
                            ControlFlow::Break(())
                        } else {
                            boundary += 1;
                            ControlFlow::Continue(())
                        }
                    })
                    .expect("interruption is not a malformed-reference error");
                assert_eq!(
                    outcome,
                    ControlFlow::Break(()),
                    "cancel after {stop_after} frames"
                );
                assert_eq!(
                    boundary, stop_after,
                    "no frame after cancellation was started"
                );
                assert_eq!(
                    interrupted.save(),
                    empty,
                    "partial reference must not survive cancellation"
                );
            }

            let mut invalid = codes;
            invalid[5 * config.groups + 1] = 99;
            let mut state = CodecStreamingState::new(config, weights);
            assert_eq!(
                state.prime_reference_interruptible(quantizer, weights, &invalid, FRAMES, || {
                    ControlFlow::Continue(())
                }),
                Err(CodecError::InvalidCode {
                    frame: 5,
                    group: 1,
                    code: 99
                }),
                "invalid-code coordinates stay relative to the full reference"
            );
            assert_eq!(
                state.save(),
                empty,
                "an invalid later frame clears earlier priming"
            );
            assert_eq!(
                state.prime_reference_interruptible(quantizer, weights, &[], usize::MAX, || {
                    ControlFlow::Continue(())
                }),
                Err(CodecError::CodeLayout),
                "layout overflow is rejected before allocation or slicing"
            );
        });
    }

    #[test]
    fn int8_codec_route_decision_matrix() {
        // The pin always wins: an exported FTTS_INT8_CODEC must never arm the codec inside an
        // oracle-pinned run (frankentts-7ozx — the raw env read used to leak exactly there).
        for env in [
            None,
            Some("0"),
            Some("1"),
            Some("all"),
            Some("transformer"),
            Some("convnext"),
            Some("yes"),
        ] {
            assert_eq!(
                codec_int8_route_decision(true, env),
                None,
                "env {env:?}: a pinned reference route must disarm the codec"
            );
        }
        // Unpinned: the documented opt-in values, and everything else disarmed.
        assert_eq!(codec_int8_route_decision(false, None), None);
        assert_eq!(codec_int8_route_decision(false, Some("0")), None);
        assert_eq!(codec_int8_route_decision(false, Some("garbage")), None);
        assert_eq!(
            codec_int8_route_decision(false, Some("1")),
            Some((true, true))
        );
        assert_eq!(
            codec_int8_route_decision(false, Some("all")),
            Some((true, true))
        );
        assert_eq!(
            codec_int8_route_decision(false, Some("transformer")),
            Some((true, false))
        );
        assert_eq!(
            codec_int8_route_decision(false, Some("convnext")),
            Some((false, true))
        );
    }

    #[test]
    fn retiring_codec_owner_clears_address_keyed_quantizations() {
        let memo = Mutex::new(HashMap::new());
        memo.lock().expect("test memo").insert(
            (0x1234, 2, 1, 2),
            Arc::new((
                1.0_f32.to_bits(),
                2.0_f32.to_bits(),
                QuantizedMatrix {
                    data: vec![64, 127],
                    scales: vec![2.0 / 127.0],
                    n: 1,
                    k: 2,
                },
            )),
        );

        clear_codec_int8_memo_entries(&memo);

        assert!(memo.lock().expect("test memo").is_empty());
    }
}

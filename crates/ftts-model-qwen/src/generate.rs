//! `QwenGenerator`: the model side of `ftts_core`'s [`FrameGenerator`] seam.
//!
//! `begin_utterance` runs the cold path once per request — wrapper stripping, cold text embedding,
//! the SiLU text projection, exact prompt assembly, and the full talker prefill — and parks the
//! last position's hidden state and primary logits. `next_frame` then advances one frame at a
//! time: sample `c0`, run the 15-step microdecoder for `c1..=c15`, and feed the 16 code embeddings
//! (plus one consumed trailing-text hidden, or `tts_pad` once the text stream is exhausted) back
//! through a single-position talker step.
//!
//! Everything heavy is borrowed: checkpoint hydration owns the tensors and this type holds `&[f32]`
//! views, so an utterance never clones a weight table.

use ftts_core::{
    CodeFrame, EngineError, FrameGenerator, FrameStep, GenerationError, PreparedText,
    PromptGeometry, SynthesisLanguage, UtteranceStart,
};

use crate::microdecoder::{
    self, FrankenMtpDrafter, FrankenMtpEProcessMonitor, MicroLayerQuant, MicrodecoderConfig,
    MicrodecoderWeights, RESIDUAL_VOCAB, ResidualBatchRow, ResidualBatchScratch,
    ResidualCodeScratch, RopeTable,
};
use crate::prompt::{
    self, CloneMode, HiddenState, PromptAssemblyInput, PromptError, PromptHeader, PromptMode,
};
use crate::sampler::{CODEC_EOS_TOKEN_ID, QwenSampler, SamplingMode};
use crate::talker::{
    self, CODE_GROUP_COUNT, PRIMARY_CODE_VOCAB_SIZE, RotaryRows, TalkerBatchRow,
    TalkerBatchScratch, TalkerConfig, TalkerKvCache, TalkerLayerQuant, TalkerWeights,
};
use ftts_artifacts::fttsq::{MappedFttsq, StoredDtype};
use ftts_kernels::f32ref::AttentionMask;
use ftts_kernels::int8::{QuantLinearMode, QuantizedMatrix};
use std::sync::OnceLock;
use std::time::Duration;

// Bound projection and attention intermediates for long offline and ICL prompts.
// One 128-row Q8 gate/up buffer at the pinned 3072-wide MLP is 3 MiB.
const PREFILL_BLOCK_ROWS: usize = 128;

/// Monotonic stage timer on native targets; zero-cost no-op on `wasm32`,
/// where `std::time::Instant::now` traps (`time not implemented on this platform`)
/// and browser bindings keep timing on JavaScript clocks.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct StageTimer(std::time::Instant);

#[cfg(not(target_arch = "wasm32"))]
impl StageTimer {
    #[inline]
    fn start() -> Self {
        Self(std::time::Instant::now())
    }

    #[inline]
    fn elapsed(self) -> Duration {
        self.0.elapsed()
    }
}

#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy)]
struct StageTimer;

#[cfg(target_arch = "wasm32")]
impl StageTimer {
    #[inline]
    fn start() -> Self {
        Self
    }

    #[inline]
    fn elapsed(self) -> Duration {
        Duration::ZERO
    }
}

/// The talker's pinned mRoPE base. The microdecoder and codec each use a different theta; crossing
/// them is a silent correctness failure, so the constant lives next to its only call sites.
const MROPE_THETA: f32 = 1.0e6;

/// Largest per-row scale that keeps every representable signed Q8 byte finite.
/// Canonical quantization emits only `[-127, 127]`, but an integrity-valid external
/// artifact can still contain `i8::MIN`; validating against 128 avoids a multi-gigabyte
/// payload scan while making even that hostile value safe to dequantize.
pub(crate) const MAX_FINITE_Q8_SCALE: f32 = f32::MAX / 128.0;

pub(crate) fn q8_scale_is_executable(scale: f32) -> bool {
    scale.is_finite() && scale > 0.0 && scale <= MAX_FINITE_Q8_SCALE
}

/// Permanent, low-overhead attribution for one generator invocation.
///
/// These durations are active CPU-stage times, not additive wall time: the codec runs on a
/// separate thread and is measured by the caller. Keeping the model split here makes a physical
/// iPhone profile name the stage worth optimizing instead of inheriting a desktop hotspot list.
/// A shared cohort stage records its elapsed latency on each participating stream; those
/// durations must not be summed across streams to estimate CPU work.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GenerationTimings {
    /// Text projection, prompt assembly, and talker prefill.
    pub prefill: Duration,
    /// The fifteen dependent residual-code steps for emitted frames.
    pub microdecoder: Duration,
    /// Feedback-row gathering and assembly between residual decode and the talker.
    pub feedback: Duration,
    /// Single-position talker forwards after each emitted frame.
    pub talker: Duration,
    /// Frames that reached the talker feedback step.
    pub frames: u64,
    /// Emitted frames whose residual body shared matrix operations with another stream.
    pub batched_microdecoder_frames: u64,
    /// Emitted frames whose talker body shared matrix operations with another stream.
    pub batched_talker_frames: u64,
}

thread_local! {
    // One matrix workspace per calling thread, not one copy per admitted stream.
    // The synchronous cohort call retains the existing kernel team as its sole
    // parallel owner. Sampling and KV state never enter this shared scratch.
    static RESIDUAL_BATCH_SCRATCH: std::cell::RefCell<ResidualBatchScratch> =
        const { std::cell::RefCell::new(ResidualBatchScratch::new()) };
    static TALKER_BATCH_SCRATCH: std::cell::RefCell<TalkerBatchScratch> =
        std::cell::RefCell::new(TalkerBatchScratch::default());
}

/// Cross-target seam taps: the machinery lives in [`crate::taps`] so `talker.rs` can tap
/// inside the prefill layer loop; this module re-exports the public surface the wasm bindings
/// import and emits the generator-level lines (prefill outputs, per-frame seam hashes).
pub use crate::taps::{install_tap_sink, set_taps_enabled};
use crate::taps::{tap_emit, tap_hash_f32, tap_hash_u32, taps_active};

/// Reads one Q8 tensor out of a canonical artifact as an executable [`QuantizedMatrix`].
///
/// The artifact's payload IS the canonical quantization — the converter and the runtime share one
/// quantizer, pinned byte-identical by a cross-crate test — so consuming it directly skips both
/// the bf16→f32 widen and the f32→int8 requantize the runtime route would otherwise pay at
/// startup. `None` (wrong dtype, missing scales, geometry mismatch) sends the caller to the
/// runtime-quantization fallback rather than failing hydration.
pub(crate) fn q8_from_artifact(
    artifact: &MappedFttsq,
    name: &str,
    n: usize,
    k: usize,
) -> Option<QuantizedMatrix> {
    let rows = artifact_q8_rows(artifact, name)?.with_shape(n, k)?;
    materialize_q8_rows(&[rows])
}

/// Borrow the mapped data and little-endian row scales until the final executable
/// layout is known. Views never own a projection-sized buffer.
struct ArtifactQ8Rows<'a> {
    data: &'a [u8],
    scales: &'a [[u8; 4]],
    width: usize,
}

impl ArtifactQ8Rows<'_> {
    fn with_shape(self, n: usize, k: usize) -> Option<Self> {
        (self.scales.len() == n && self.width == k).then_some(self)
    }
}

/// Stack validated views directly in kernel row order. Allocate each final
/// buffer once, preserving signed byte patterns and little-endian scale bits.
fn materialize_q8_rows(parts: &[ArtifactQ8Rows<'_>]) -> Option<QuantizedMatrix> {
    let k = parts.first()?.width;
    let mut n = 0usize;
    for part in parts {
        if part.width != k {
            return None;
        }
        n = n.checked_add(part.scales.len())?;
    }
    let mut data = Vec::new();
    let mut scales = Vec::new();
    data.try_reserve_exact(n.checked_mul(k)?).ok()?;
    scales.try_reserve_exact(n).ok()?;
    for part in parts {
        data.extend(part.data.iter().map(|&byte| byte as i8));
        scales.extend(part.scales.iter().map(|&bytes| f32::from_le_bytes(bytes)));
    }
    Some(QuantizedMatrix { data, scales, n, k })
}

/// Checkpoint elision and executable hydration use the same geometry, dtype,
/// payload-length and finite-scale checks.
pub(crate) fn q8_artifact_matrix_shape(
    artifact: &MappedFttsq,
    name: &str,
) -> Option<(usize, usize)> {
    let rows = artifact_q8_rows(artifact, name)?;
    Some((rows.scales.len(), rows.width))
}

fn artifact_q8_rows<'a>(artifact: &'a MappedFttsq, name: &str) -> Option<ArtifactQ8Rows<'a>> {
    let entry = artifact.reader().tensor(name)?;
    if entry.dtype != StoredDtype::Q8 || entry.shape.len() != 2 {
        return None;
    }
    let rows = usize::try_from(entry.shape[0])
        .ok()
        .filter(|value| *value > 0)?;
    let width = usize::try_from(entry.shape[1])
        .ok()
        .filter(|value| *value > 0)?;
    let elements = rows.checked_mul(width)?;
    let data = artifact.tensor_bytes(name).ok()?;
    if data.len() != elements {
        return None;
    }

    let scales_name = entry.scales.as_deref()?;
    let scales_entry = artifact.reader().tensor(scales_name)?;
    if scales_entry.dtype != StoredDtype::F32
        || scales_entry.shape.as_slice() != [entry.shape[0]]
        || scales_entry.scales.is_some()
    {
        return None;
    }
    let scales = artifact.tensor_bytes(scales_name).ok()?;
    if scales.len() != rows.checked_mul(std::mem::size_of::<f32>())? {
        return None;
    }
    let (scales, _) = scales.as_chunks::<4>();
    if !scales.iter().all(|chunk| {
        let scale = f32::from_le_bytes(*chunk);
        q8_scale_is_executable(scale)
    }) {
        return None;
    }
    Some(ArtifactQ8Rows {
        data,
        scales,
        width,
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Int8Scope {
    Both,
    Talker,
    Micro,
}

impl Int8Scope {
    const fn armed_stacks(self) -> (bool, bool) {
        match self {
            Self::Both => (true, true),
            Self::Talker => (true, false),
            Self::Micro => (false, true),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Int8ProcessConfiguration {
    route_enabled: bool,
    artifact_q8_enabled: bool,
    scope: Int8Scope,
}

fn int8_configuration_from_values(
    route_enabled: bool,
    artifact_q8: Option<&str>,
    scope: Option<&str>,
) -> Int8ProcessConfiguration {
    let artifact_q8_enabled = !matches!(artifact_q8, Some("0" | "off" | "false"));
    let scope = match scope {
        Some("talker") => Int8Scope::Talker,
        Some("micro") => Int8Scope::Micro,
        _ => Int8Scope::Both,
    };
    Int8ProcessConfiguration {
        route_enabled,
        artifact_q8_enabled,
        scope,
    }
}

/// One immutable snapshot drives both load-time elision and runtime route hydration.
/// The project treats environment variables as process configuration, never mutable
/// per-call controls; sharing this snapshot makes that rule a correctness invariant.
fn int8_process_configuration() -> &'static Int8ProcessConfiguration {
    static CONFIGURATION: OnceLock<Int8ProcessConfiguration> = OnceLock::new();
    CONFIGURATION.get_or_init(|| {
        let artifact_q8 = std::env::var("FTTS_ARTIFACT_Q8").ok();
        let scope = std::env::var("FTTS_INT8_SCOPE").ok();
        int8_configuration_from_values(
            ftts_kernels::route::optimized_default("FTTS_INT8"),
            artifact_q8.as_deref(),
            scope.as_deref(),
        )
    })
}

/// The seven projections of one attention layer, artifact-native, in the same fused shape
/// [`TalkerLayerQuant::quantize`] produces. `None` if any tensor is absent, letting mixed or
/// older artifacts fall back to runtime quantization for the whole layer.
fn fused_layer_from_artifact(
    artifact: &MappedFttsq,
    base: &str,
    hidden: usize,
    q_width: usize,
    kv_width: usize,
    intermediate: usize,
) -> Option<(
    QuantizedMatrix,
    QuantizedMatrix,
    QuantizedMatrix,
    QuantizedMatrix,
)> {
    let projection = |suffix: &str, n, k| {
        artifact_q8_rows(artifact, &format!("{base}.{suffix}.weight"))?.with_shape(n, k)
    };
    // Check all seven views before committing memory to a whole-layer route.
    let q = projection("self_attn.q_proj", q_width, hidden)?;
    let k = projection("self_attn.k_proj", kv_width, hidden)?;
    let v = projection("self_attn.v_proj", kv_width, hidden)?;
    let o = projection("self_attn.o_proj", hidden, q_width)?;
    let gate = projection("mlp.gate_proj", intermediate, hidden)?;
    let up = projection("mlp.up_proj", intermediate, hidden)?;
    let down = projection("mlp.down_proj", hidden, intermediate)?;
    Some((
        materialize_q8_rows(&[q, k, v])?,
        materialize_q8_rows(&[o])?,
        materialize_q8_rows(&[gate, up])?,
        materialize_q8_rows(&[down])?,
    ))
}

/// Every talker layer's fused int8 tables read artifact-natively, or `None` if any tensor is
/// missing. Public for the hydration parity gate (`examples/artifact_q8_hydration.rs`).
#[must_use]
pub fn talker_layers_from_artifact(
    artifact: &MappedFttsq,
    config: &TalkerConfig,
    layer_count: usize,
) -> Option<Vec<TalkerLayerQuant>> {
    (0..layer_count)
        .map(|index| {
            fused_layer_from_artifact(
                artifact,
                &format!("talker.model.layers.{index}"),
                config.hidden_size,
                config.query_width(),
                config.kv_width(),
                config.intermediate_size,
            )
            .map(|(qkv, o_proj, gate_up, down_proj)| TalkerLayerQuant {
                qkv,
                o_proj,
                gate_up,
                down_proj,
            })
        })
        .collect()
}

/// Every microdecoder layer's fused int8 tables read artifact-natively, or `None` if any tensor
/// is missing. Public for the hydration parity gate.
#[must_use]
pub fn micro_layers_from_artifact(
    artifact: &MappedFttsq,
    config: &MicrodecoderConfig,
    layer_count: usize,
) -> Option<Vec<MicroLayerQuant>> {
    (0..layer_count)
        .map(|index| {
            fused_layer_from_artifact(
                artifact,
                &format!("talker.code_predictor.model.layers.{index}"),
                config.hidden_size,
                config.q_width(),
                config.kv_width(),
                config.intermediate_size,
            )
            .map(|(qkv, o_proj, gate_up, down_proj)| MicroLayerQuant {
                qkv,
                o_proj,
                gate_up,
                down_proj,
            })
        })
        .collect()
}

/// The hot-projection elision the process-stable environment snapshot permits.
///
/// This is the load-time mirror of the generator's own hydration decision: a stack's f32
/// projections may be skipped exactly when that stack will run int8 with artifact-native tables
/// (route armed for it, artifact hydration not kill-switched). Callers pass the result to
/// [`crate::checkpoint::TalkerCheckpoint::load_fttsq_elided`]; the checkpoint additionally
/// verifies per tensor that the artifact really carries the Q8 payload before eliding it.
#[must_use]
pub fn hot_elision_from_environment() -> crate::checkpoint::HotElision {
    let configuration = int8_process_configuration();
    if !configuration.route_enabled || !configuration.artifact_q8_enabled {
        return crate::checkpoint::HotElision::default();
    }
    let (talker, micro) = configuration.scope.armed_stacks();
    crate::checkpoint::HotElision {
        talker,
        micro,
        // The per-depth heads feed only the int8 coarse-score path, and the per-depth
        // residual tables feed the microdecoder gather plus the feedback sum — those
        // consumers dequantize artifact-native Q8 rows on demand with bit-exact parity
        // (frankentts-x7bt), so widening them is pure startup/resident cost whenever
        // the artifact verifiably carries them as Q8 — the load-time closures enforce
        // that all-or-nothing and keep widened forms otherwise.
        micro_heads: micro,
        residual_embeddings: micro,
    }
}

/// The cold text embedding table and the learned biased SiLU text projection.
///
/// Production widths are `(embed_width, intermediate, hidden) = (2048, 2048, 1024)`; the fields
/// stay explicit so tiny-geometry tests exercise the same code path.
#[derive(Clone, Copy, Debug)]
pub struct TextEmbeddingWeights<'a> {
    /// Compact row-major `[gathered.len(), embed_width]` cold-embedding rows, one per entry of
    /// `gathered`, in the same order. Compact rather than vocab-strided: a full-stride table is
    /// 1.24 GB of address space per utterance, which wasm linear memory must actually commit.
    pub table: &'a [f32],
    /// The token ids materialized in `table`, ascending. Lookups binary-search this.
    pub gathered: &'a [u32],
    /// Width of one embedding row.
    pub embed_width: usize,
    /// Projection fc1 weight, `[intermediate, embed_width]`.
    pub fc1_weight: &'a [f32],
    /// Projection fc1 bias, `[intermediate]`.
    pub fc1_bias: &'a [f32],
    /// Projection fc2 weight, `[hidden, intermediate]`.
    pub fc2_weight: &'a [f32],
    /// Projection fc2 bias, `[hidden]`.
    pub fc2_bias: &'a [f32],
}

/// The 16 feedback embedding tables summed into every next-frame talker input.
///
/// Table 0 is the talker's own codec embedding (`[3072, hidden]`); tables 1..=15 are
/// the residual feedback tables (`[2048, hidden]` each), widened or artifact-native Q8.
/// These are talker-input tables, distinct from the microdecoder's internal per-depth
/// embeddings.
#[derive(Clone, Debug)]
pub struct FeedbackTables<'a> {
    /// `[PRIMARY_CODE_VOCAB_SIZE, hidden]`, indexed by `c0`.
    pub talker_codec: &'a [f32],
    /// Fifteen `[RESIDUAL_VOCAB, hidden]` tables, indexed by `c1..=c15` in depth order.
    pub residual: FeedbackResidual<'a>,
}

impl FeedbackTables<'_> {
    /// Add the primary row, then the fifteen residual rows, to the text/pad
    /// input in model order. Only the current Q8 row needs widening.
    fn add_to_frame(
        &self,
        codes: &[u32],
        output: &mut [f32],
        q8_row: &mut Vec<f32>,
        mut tapped_rows: Option<&mut Vec<f32>>,
    ) {
        assert_eq!(codes.len(), CODE_GROUP_COUNT);
        let hidden = output.len();
        let mut add = |row: &[f32]| {
            talker::add_frame_embedding(output, row);
            if let Some(flat) = tapped_rows.as_mut() {
                flat.extend_from_slice(row);
            }
        };
        let start = codes[0] as usize * hidden;
        add(&self.talker_codec[start..start + hidden]);
        match &self.residual {
            FeedbackResidual::Widened(tables) => {
                for (depth, &code) in codes[1..].iter().enumerate() {
                    let start = code as usize * hidden;
                    add(&tables[depth][start..start + hidden]);
                }
            }
            FeedbackResidual::Quantized(tables) => {
                q8_row.resize(hidden, 0.0);
                for (depth, &code) in codes[1..].iter().enumerate() {
                    microdecoder::residual_embedding_row_into(
                        &tables[depth],
                        code as usize,
                        hidden,
                        q8_row,
                    );
                    add(q8_row);
                }
            }
        }
    }
}

/// The fifteen per-depth residual feedback tables, widened or artifact-native Q8.
///
/// The quantized arm carries the exact [`QuantizedMatrix`] bytes the converter's
/// per-row Q8 recipe writes; a gathered row dequantizes to precisely the f32 the
/// widened hydration would have held (bead frankentts-x7bt), so the choice is a
/// memory decision, never a numerics one.
#[derive(Clone, Debug)]
pub enum FeedbackResidual<'a> {
    /// Widened f32 rows, one `[RESIDUAL_VOCAB, hidden]` table per depth.
    Widened(Vec<&'a [f32]>),
    /// Per-row Q8 tables, dequantized on gather.
    Quantized(&'a [QuantizedMatrix]),
}

impl FeedbackResidual<'_> {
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
}

/// Reference-voice conditioning for ICL clone mode.
#[derive(Clone, Debug)]
pub struct ReferencePrompt {
    /// The reference transcript with its official assistant wrapper still attached.
    pub wrapped_ids: Vec<u32>,
    /// Per-frame sums of the sixteen reference-code embeddings, already computed.
    pub codec: Vec<HiddenState>,
}

/// A source of cold text-embedding rows for token ids that were NOT part of the initial
/// utterance gather — the continuation-append analog of the wasm playground's cold-row
/// injection. The generator batch-gathers missing ids through this at `append_text`
/// time, on the synthesis thread between frames (never inside the frame hot loop), and
/// keeps them in a private overlay consulted when the compact primary table misses.
/// Absent a source, an append reaching ungathered ids keeps today's fail-closed error.
pub trait ColdTextRows {
    /// Returns `(sorted ids, row-major rows at the text embed width)` covering `ids`.
    ///
    /// # Errors
    ///
    /// If any id cannot be produced; partial coverage is an error, not a silent gap.
    fn gather_rows(&self, ids: &[u32]) -> Result<(Vec<u32>, Vec<f32>), GenerationError>;
}

impl std::fmt::Debug for dyn ColdTextRows + '_ {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("ColdTextRows")
    }
}

/// Everything a [`QwenGenerator`] borrows or owns for its lifetime.
pub struct QwenGeneratorConfig<'a> {
    pub talker_config: TalkerConfig,
    pub talker_weights: TalkerWeights<'a>,
    pub text: TextEmbeddingWeights<'a>,
    /// Cold-row source for continuation appends; `None` keeps appends restricted to the
    /// initially gathered id set (fail-closed).
    pub cold_rows: Option<&'a dyn ColdTextRows>,
    pub feedback: FeedbackTables<'a>,
    pub microdecoder_config: MicrodecoderConfig,
    pub microdecoder_weights: MicrodecoderWeights<'a>,
    pub prompt_mode: PromptMode,
    /// Prepared conditioning for the same language as the eventual synthesis request.
    /// The engine validates this header's language and does not rebuild its embeddings.
    pub header: PromptHeader,
    pub tts_eos: HiddenState,
    pub reference: Option<ReferencePrompt>,
    pub sampling_mode: SamplingMode,
    /// Seed for the production sampler; canonical greedy never consumes RNG state.
    pub seed: u64,
}

/// Per-utterance autoregressive state, dropped and rebuilt by every `begin_utterance`.
#[derive(Debug, PartialEq)]
struct UtteranceState {
    /// Final-norm hidden of the newest talker position, `[hidden]`.
    pending_hidden: Vec<f32>,
    /// Primary-code logits of the newest talker position, `[3072]`.
    pending_logits: Vec<f32>,
    /// One projected text hidden consumed per generated frame; `tts_pad` afterwards.
    trailing_text_hidden: Vec<HiddenState>,
    next_position: usize,
    frames_emitted: usize,
    /// Group-0 codes only — residuals never enter the repetition-penalty history.
    group_zero_history: Vec<u32>,
    finished: bool,
    /// Whether this utterance accepts text chunks and holds its terminal EOS back.
    continuation: bool,
    /// The terminal EOS marker is inside the trailing stream: true for fresh utterances from
    /// the start, and for continuations once `finish_text` releases it.
    text_finished: bool,
    /// Unused projection budget after the ICL header, reference, target, and eventual EOS.
    /// Appended rows do not grow the original talker prefill, but do occupy this budget.
    icl_append_budget: Option<usize>,
}

#[derive(Clone, Copy)]
struct SelectedFrame {
    primary: u32,
    frame_index: usize,
    entry_logits_hash: u64,
}

struct PreparedFrameFeedback {
    selected: SelectedFrame,
    codes: Vec<u32>,
}

enum FrameStart {
    Ready(SelectedFrame),
    Step(FrameStep),
}

/// Request-local talker KV for the causal prompt positions before an x-vector speaker slot.
///
/// Voice Lab compares many speakers against one exact text. The text-role rows plus the
/// `think`/language rows before the speaker are byte-identical for every entry, and causality
/// guarantees that their KV cannot depend on the later speaker row. This snapshot lets the
/// comparison compute those positions once. It carries both an input hash and a generator
/// identity so a cache from another prompt, model hydration, or int8 route fails closed.
#[derive(Clone, Debug, PartialEq)]
pub struct TalkerPromptPrefix {
    kv: TalkerKvCache,
    positions: usize,
    input_hash: u64,
    identity: TalkerPromptPrefixIdentity,
}

impl TalkerPromptPrefix {
    /// Number of cached causal positions.
    #[must_use]
    pub const fn positions(&self) -> usize {
        self.positions
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct TalkerPromptPrefixIdentity {
    first_q_weight: usize,
    final_norm_weight: usize,
    int8_route: usize,
    hidden_size: usize,
    head_dim: usize,
}

/// The armed W8A8 int8 route: quantized projection tables for both stacks plus the dot tier.
///
/// Built once at construction when the `FTTS_INT8=1` kill-switch is armed (staged levers 2a+2b);
/// `None` leaves the f32 reference path structurally untouched. Norms, QK-Norm, rotary,
/// attention, per-depth heads/embeddings, the final norms, and the primary head remain f32 in
/// both stacks per the fixed doctrine recipe.
#[derive(Debug)]
pub struct Int8Route {
    talker: Vec<TalkerLayerQuant>,
    micro: Vec<MicroLayerQuant>,
    /// Quantized per-depth heads for the int8+f32-refine scoring path (empty when the
    /// microdecoder stack is not armed).
    micro_heads: Vec<ftts_kernels::int8::QuantizedMatrix>,
    mode: QuantLinearMode,
}

/// Build the fused W8A8 tables ONCE, so they can outlive the artifact they were read from.
///
/// # Why this is separable, and why it matters on a phone
///
/// Fusing QKV and gate‖up into one matrix each is a copy by definition — the whole point is that
/// the three projections end up contiguous. Read artifact-natively that copy is ~0.46 GB of Q8,
/// duplicating bytes that are already resident in the staged artifact, and it was being rebuilt on
/// every single synthesize call, landing on top of the existing high-water mark. Measured in
/// WebKit: entry 1.61 GB, after the generator 2.07 GB, and the tab died there.
///
/// The route owns everything it returns — `Vec<TalkerLayerQuant>`, `Vec<MicroLayerQuant>`,
/// `Vec<QuantizedMatrix>` — and borrows nothing from `artifact`. So a caller can build it during
/// hydration, drop the artifact, and keep synthesizing: the fused tables are the only reader of
/// those hot bytes once they exist.
#[must_use]
pub fn prepare_int8_route(
    talker_config: &TalkerConfig,
    talker_weights: &TalkerWeights<'_>,
    microdecoder_config: &MicrodecoderConfig,
    microdecoder_weights: &MicrodecoderWeights<'_>,
    artifact: Option<&MappedFttsq>,
) -> Option<Int8Route> {
    prepare_int8_route_with_micro_pack(
        talker_config,
        talker_weights,
        microdecoder_config,
        microdecoder_weights,
        artifact,
        None,
    )
}

/// Prepare a deterministic W8A8 [`Int8Route`] explicitly using the supplied [`ftts_kernels::int8::Int8Tier`],
/// independent of ambient `FTTS_INT8*` environment variables.
///
/// Used by certification and A/B verification harnesses that compare the default optimized W8A8
/// route against the independent f32 reference route in the same process on identical weights.
#[must_use]
pub fn prepare_int8_route_explicit(
    talker_config: &TalkerConfig,
    talker_weights: &TalkerWeights<'_>,
    microdecoder_config: &MicrodecoderConfig,
    microdecoder_weights: &MicrodecoderWeights<'_>,
    tier: ftts_kernels::int8::Int8Tier,
) -> Int8Route {
    Int8Route {
        talker: talker_weights
            .layers
            .iter()
            .map(|layer| TalkerLayerQuant::quantize(talker_config, layer))
            .collect(),
        micro: microdecoder_weights
            .layers
            .iter()
            .map(|layer| MicroLayerQuant::quantize(microdecoder_config, layer))
            .collect(),
        micro_heads: (0..microdecoder_weights.heads.len())
            .map(|head| {
                ftts_kernels::int8::QuantizedMatrix::quantize(
                    microdecoder_weights.heads[head],
                    RESIDUAL_VOCAB,
                    microdecoder_config.hidden_size,
                )
            })
            .collect(),
        mode: ftts_kernels::int8::QuantLinearMode::W8A8(ftts_kernels::int8::KernelPlanV0::pinned(
            tier,
        )),
    }
}

/// Prepare the route with optional pre-fused microdecoder tables from this exact artifact.
/// The caller must verify the execution-cache key before handing over the bound tables.
/// The process arithmetic policy and checkpoint-backed high-precision surfaces are unchanged.
#[must_use]
pub fn prepare_int8_route_with_micro_pack(
    talker_config: &TalkerConfig,
    talker_weights: &TalkerWeights<'_>,
    microdecoder_config: &MicrodecoderConfig,
    microdecoder_weights: &MicrodecoderWeights<'_>,
    artifact: Option<&MappedFttsq>,
    prepared: Option<crate::hot_pack::PreparedMicrodecoder>,
) -> Option<Int8Route> {
    let configuration = int8_process_configuration();
    configuration.route_enabled.then(|| {
        // FTTS_INT8_SCOPE narrows the lever for sensitivity attribution: `talker` or
        // `micro` quantizes one stack and leaves the other on the f32 reference. An empty
        // table below means "this stack stays f32" at the branch sites.
        let (arm_talker, arm_micro) = configuration.scope.armed_stacks();
        let artifact = artifact.filter(|_| configuration.artifact_q8_enabled);
        let (packed_layers, packed_heads) = prepared
            .filter(|_| {
                arm_micro
                    && artifact.is_some()
                    && *microdecoder_config == MicrodecoderConfig::default()
                    && microdecoder_weights.layers.len() == microdecoder_config.num_layers
                    && microdecoder_weights.heads.len() == microdecoder::RESIDUAL_DEPTHS
            })
            .map(|pack| (pack.layers, pack.heads))
            .unzip();
        Int8Route {
            talker: if arm_talker {
                talker_weights
                    .layers
                    .iter()
                    .enumerate()
                    .map(|(index, layer)| {
                        artifact
                            .and_then(|artifact| {
                                let talker = &*talker_config;
                                fused_layer_from_artifact(
                                    artifact,
                                    &format!("talker.model.layers.{index}"),
                                    talker.hidden_size,
                                    talker.query_width(),
                                    talker.kv_width(),
                                    talker.intermediate_size,
                                )
                            })
                            .map(|(qkv, o_proj, gate_up, down_proj)| TalkerLayerQuant {
                                qkv,
                                o_proj,
                                gate_up,
                                down_proj,
                            })
                            .unwrap_or_else(|| TalkerLayerQuant::quantize(&*talker_config, layer))
                    })
                    .collect()
            } else {
                Vec::new()
            },
            micro: if let Some(layers) = packed_layers {
                layers
            } else if arm_micro {
                microdecoder_weights
                    .layers
                    .iter()
                    .enumerate()
                    .map(|(index, layer)| {
                        artifact
                            .and_then(|artifact| {
                                let micro = &*microdecoder_config;
                                fused_layer_from_artifact(
                                    artifact,
                                    &format!("talker.code_predictor.model.layers.{index}"),
                                    micro.hidden_size,
                                    micro.q_width(),
                                    micro.kv_width(),
                                    micro.intermediate_size,
                                )
                            })
                            .map(|(qkv, o_proj, gate_up, down_proj)| MicroLayerQuant {
                                qkv,
                                o_proj,
                                gate_up,
                                down_proj,
                            })
                            .unwrap_or_else(|| {
                                MicroLayerQuant::quantize(&*microdecoder_config, layer)
                            })
                    })
                    .collect()
            } else {
                Vec::new()
            },
            micro_heads: if let Some(heads) = packed_heads {
                heads
            } else if arm_micro {
                (0..microdecoder_weights.heads.len())
                    .map(|head| {
                        // A --micro-q8 artifact carries the head verbatim as per-row Q8
                        // (frankentts-x7bt): consuming those bytes skips the requantize
                        // pass and makes the stored bytes authoritative. The fallback is
                        // bit-identical — quantizing the widened form of the same rows
                        // reproduces scale (max|row| = 127·scale) and values exactly — so
                        // this is a startup-cost lever, never a numerics one.
                        artifact
                            .and_then(|artifact| {
                                q8_from_artifact(
                                    artifact,
                                    &format!("talker.code_predictor.lm_head.{head}.weight"),
                                    RESIDUAL_VOCAB,
                                    microdecoder_config.hidden_size,
                                )
                            })
                            .unwrap_or_else(|| {
                                ftts_kernels::int8::QuantizedMatrix::quantize(
                                    microdecoder_weights.heads[head],
                                    RESIDUAL_VOCAB,
                                    microdecoder_config.hidden_size,
                                )
                            })
                    })
                    .collect()
            } else {
                Vec::new()
            },
            mode: ftts_kernels::int8::quant_mode_from_environment(),
        }
    })
}

/// The Qwen3-TTS Base implementation of [`FrameGenerator`].
///
/// Compatible generators can share model matrix operations through
/// [`FrameGenerator::next_frames`] while retaining independent KV and sampler state.
/// Construct them with [`Self::new_with_prepared_int8`] and clones of one shared
/// `Arc<Int8Route>` prepared once by [`prepare_int8_route`].
#[derive(Debug)]
pub struct QwenGenerator<'a> {
    talker_config: TalkerConfig,
    talker_weights: TalkerWeights<'a>,
    text: TextEmbeddingWeights<'a>,
    /// Cold-row source for continuation appends (see [`ColdTextRows`]).
    cold_rows: Option<&'a dyn ColdTextRows>,
    /// Overlay for rows gathered after construction: sorted ids and their row-major
    /// embeddings at `text.embed_width`, consulted when the primary table misses.
    overlay_ids: Vec<u32>,
    overlay_rows: Vec<f32>,
    feedback: FeedbackTables<'a>,
    feedback_q8_row: Vec<f32>,
    microdecoder_config: MicrodecoderConfig,
    microdecoder_weights: MicrodecoderWeights<'a>,
    microdecoder_rope: RopeTable,
    prompt_mode: PromptMode,
    header: PromptHeader,
    tts_eos: HiddenState,
    reference: Option<ReferencePrompt>,
    sampler: QwenSampler,
    sampling_mode: SamplingMode,
    kv: TalkerKvCache,
    /// Holds only single-position activations between frames.
    talker_decode_scratch: talker::TalkerQ8Scratch,
    decode_cos: Vec<f32>,
    decode_sin: Vec<f32>,
    decode_mask: Vec<f32>,
    /// Reusable storage for the 16-position residual-code walk. The old shipping
    /// path allocated a hidden vector per layer and fresh norm/logit vectors per
    /// residual depth; these outer-loop buffers stay resident for the generator's
    /// life. Layer-internal scratch has its own independent allocation gate.
    microdecoder_scratch: ResidualCodeScratch,
    microdecoder_codes: Vec<usize>,
    mtp_drafter: FrankenMtpDrafter,
    mtp_monitor: FrankenMtpEProcessMonitor,
    utterance: Option<UtteranceState>,
    /// Shared rather than owned: the engine builds these once during hydration and lends the
    /// same tables to every utterance, which is what lets the artifact they came from be dropped.
    int8: Option<std::sync::Arc<Int8Route>>,
    timings: GenerationTimings,
}

impl<'a> QwenGenerator<'a> {
    /// Builds a generator over borrowed weights.
    ///
    /// When Q8 execution is enabled, each call builds an independent route. Such
    /// generators retain singleton execution in a scheduling cohort; use
    /// [`Self::new_with_prepared_int8`] with one shared route to enable shared work.
    ///
    /// # Panics
    ///
    /// Panics when the feedback tables or text projection disagree with the talker geometry —
    /// these are checkpoint-hydration bugs, not runtime conditions.
    #[must_use]
    pub fn new(config: QwenGeneratorConfig<'a>) -> Self {
        Self::new_with_artifact(config, None)
    }

    /// [`QwenGenerator::new`] with the fused int8 tables supplied rather than built.
    ///
    /// The memory-frugal entry point, and the one the browser uses. Building the route costs a
    /// ~0.46 GB Q8 copy of the hot weights; doing it per utterance rebuilt that copy on top of an
    /// already-peaked heap, and wasm memory never shrinks, so every press ratcheted the tab
    /// upward. A caller that prepared the route once with [`prepare_int8_route`] lends the same
    /// tables here for free — and, because the route borrows nothing from the artifact, can have
    /// dropped the artifact entirely by now.
    ///
    /// For shared-model batching, wrap the prepared route in one [`std::sync::Arc`]
    /// and clone that same Arc for every generator, borrowing the same model norm,
    /// embedding and head views. [`FrameGenerator::next_frames`] then shares the
    /// compatible Q8 bodies across requests. Separately built routes, incompatible
    /// model views and f32-only generators keep their ordinary singleton behavior.
    #[must_use]
    pub fn new_with_prepared_int8(
        config: QwenGeneratorConfig<'a>,
        int8: Option<std::sync::Arc<Int8Route>>,
    ) -> Self {
        Self::assemble(config, int8)
    }

    /// Adopt request-local sparse text rows before beginning an utterance.
    ///
    /// Model and projection weights remain borrowed. The token ids and embeddings
    /// move into this generator's existing cold-row overlay without copying or
    /// changing the projection path, so a live request need not borrow a caller's
    /// temporary text table. Continuation appends may still gather additional rows
    /// through the configured [`ColdTextRows`] source.
    ///
    /// # Errors
    ///
    /// Requires an unstarted generator with empty primary and overlay tables.
    /// Ids must be strictly ascending and unique, with exactly `embed_width`
    /// finite values per id. Invalid input never enters generator state.
    pub fn with_owned_text_rows(
        mut self,
        ids: Vec<u32>,
        rows: Vec<f32>,
    ) -> Result<Self, GenerationError> {
        if self.utterance.is_some()
            || !self.kv.is_empty()
            || !self.text.table.is_empty()
            || !self.text.gathered.is_empty()
            || !self.overlay_ids.is_empty()
            || !self.overlay_rows.is_empty()
        {
            return Err(GenerationError::new(
                "owned text rows require an unstarted generator with empty text tables",
            ));
        }
        if ids.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(GenerationError::new(
                "owned text row ids must be strictly ascending and unique",
            ));
        }
        if ids.len().checked_mul(self.text.embed_width) != Some(rows.len()) {
            return Err(GenerationError::new(
                "owned text rows must contain exactly one embedding-width row per id",
            ));
        }
        if rows.iter().any(|value| !value.is_finite()) {
            return Err(GenerationError::new(
                "owned text rows must contain only finite values",
            ));
        }
        self.overlay_ids = ids;
        self.overlay_rows = rows;
        Ok(self)
    }

    /// [`QwenGenerator::new`], additionally offered the mapped canonical artifact the checkpoint
    /// was hydrated from.
    ///
    /// When the int8 route is armed and the artifact carries a layer's Q8 tensors, that layer's
    /// projections hydrate directly from the artifact payload — the canonical quantization
    /// itself — instead of re-quantizing widened f32 copies. Payload bytes are identical to the
    /// runtime quantizer's output by the shared-quantizer contract; scales are the converter's
    /// own (the requantize round trip can drift a scale by an ulp, so the artifact is the more
    /// canonical of the two). `FTTS_ARTIFACT_Q8=0` forces the old path for A/B.
    #[must_use]
    pub fn new_with_artifact(
        config: QwenGeneratorConfig<'a>,
        artifact: Option<&MappedFttsq>,
    ) -> Self {
        let int8 = prepare_int8_route(
            &config.talker_config,
            &config.talker_weights,
            &config.microdecoder_config,
            &config.microdecoder_weights,
            artifact,
        )
        .map(std::sync::Arc::new);
        Self::assemble(config, int8)
    }

    /// Validate the config and build everything that is not the int8 route.
    ///
    /// Split out so the route can either be built here or handed in already built — the two
    /// constructors differ in nothing else, and duplicating a dozen shape assertions between them
    /// is how the two paths would quietly stop agreeing.
    fn assemble(config: QwenGeneratorConfig<'a>, int8: Option<std::sync::Arc<Int8Route>>) -> Self {
        let hidden = config.talker_config.hidden_size;
        assert_eq!(
            config.feedback.talker_codec.len(),
            PRIMARY_CODE_VOCAB_SIZE * hidden,
            "feedback table 0 must be [{PRIMARY_CODE_VOCAB_SIZE}, hidden]"
        );
        assert_eq!(
            config.feedback.residual.len(),
            CODE_GROUP_COUNT - 1,
            "expected {} residual feedback tables",
            CODE_GROUP_COUNT - 1
        );
        match &config.feedback.residual {
            FeedbackResidual::Widened(tables) => {
                for table in tables {
                    assert_eq!(
                        table.len(),
                        RESIDUAL_VOCAB * hidden,
                        "each residual feedback table must be [{RESIDUAL_VOCAB}, hidden]"
                    );
                }
            }
            FeedbackResidual::Quantized(tables) => {
                for matrix in tables.iter() {
                    assert_eq!(
                        matrix.k, hidden,
                        "each Q8 residual feedback table must gather {hidden}-wide rows"
                    );
                    assert_eq!(
                        matrix.n, RESIDUAL_VOCAB,
                        "each Q8 residual feedback table must have {RESIDUAL_VOCAB} rows"
                    );
                }
            }
        }
        assert_eq!(
            config.text.fc2_bias.len(),
            hidden,
            "text projection must land on the talker width"
        );
        assert!(
            config.text.embed_width > 0
                && config
                    .text
                    .table
                    .len()
                    .is_multiple_of(config.text.embed_width),
            "text embedding table must be [vocab, embed_width]"
        );
        assert_eq!(config.header.tts_pad.len(), hidden, "header width");
        assert_eq!(config.tts_eos.len(), hidden, "tts_eos width");
        assert_eq!(
            config.microdecoder_config.hidden_size, hidden,
            "the microdecoder conditions on talker hiddens, so widths must agree"
        );

        let microdecoder_rope = RopeTable::new(&config.microdecoder_config);
        let microdecoder_scratch = ResidualCodeScratch::new(&config.microdecoder_config);

        // Staged levers 2a+2b: runtime W8A8, armed only by the explicit kill-switch. The default
        // path quantizes nothing and calls the untouched f32 reference functions.
        // The optimized route is the library default; `FTTS_INT8=0` or a conformance
        // reference-pin selects the f32 reference instead (ftts_kernels::route).

        Self {
            talker_config: config.talker_config,
            talker_weights: config.talker_weights,
            text: config.text,
            feedback: config.feedback,
            feedback_q8_row: Vec::new(),
            microdecoder_config: config.microdecoder_config,
            microdecoder_weights: config.microdecoder_weights,
            microdecoder_rope,
            prompt_mode: config.prompt_mode,
            header: config.header,
            tts_eos: config.tts_eos,
            reference: config.reference,
            sampler: QwenSampler::seeded(config.seed),
            sampling_mode: config.sampling_mode,
            kv: TalkerKvCache::new(),
            talker_decode_scratch: talker::TalkerQ8Scratch::default(),
            decode_cos: vec![0.0; config.talker_config.head_dim],
            decode_sin: vec![0.0; config.talker_config.head_dim],
            decode_mask: Vec::new(),
            microdecoder_scratch,
            microdecoder_codes: Vec::with_capacity(microdecoder::RESIDUAL_DEPTHS),
            mtp_drafter: FrankenMtpDrafter::new(),
            mtp_monitor: FrankenMtpEProcessMonitor::from_env(),
            utterance: None,
            cold_rows: config.cold_rows,
            overlay_ids: Vec::new(),
            overlay_rows: Vec::new(),
            int8,
            timings: GenerationTimings::default(),
        }
    }

    /// Active model-stage timings for the current or most recently completed utterance.
    #[must_use]
    pub const fn timings(&self) -> GenerationTimings {
        self.timings
    }

    /// Talker positions currently cached, exposed for geometry tests.
    #[must_use]
    pub fn cached_positions(&self) -> usize {
        self.kv.len()
    }

    /// Returns a reference to the AF-3 e-process reliability monitor.
    #[must_use]
    pub const fn mtp_monitor(&self) -> &FrankenMtpEProcessMonitor {
        &self.mtp_monitor
    }

    /// Returns a mutable reference to the AF-3 e-process reliability monitor.
    pub fn mtp_monitor_mut(&mut self) -> &mut FrankenMtpEProcessMonitor {
        &mut self.mtp_monitor
    }

    /// Injects a deliberately broken drafter for AF-3 reliability monitor testing.
    pub fn set_mtp_drafter_fault_injected(&mut self, fault: bool) {
        self.mtp_drafter.set_fault_injected(fault);
    }

    fn prompt_prefix_identity(&self) -> TalkerPromptPrefixIdentity {
        let first_q_weight = self
            .talker_weights
            .layers
            .first()
            .map_or(0, |layer| layer.q_proj.as_ptr() as usize);
        let int8_route = self
            .int8
            .as_ref()
            .map_or(0, |route| std::sync::Arc::as_ptr(route) as usize);
        TalkerPromptPrefixIdentity {
            first_q_weight,
            final_norm_weight: self.talker_weights.final_norm.as_ptr() as usize,
            int8_route,
            hidden_size: self.talker_config.hidden_size,
            head_dim: self.talker_config.head_dim,
        }
    }

    /// Gather missing continuation embeddings in bounded batches. Successfully
    /// read rows may remain cached after interruption; accepting spoken text and
    /// spending the ICL append allowance happen only after projection completes.
    fn ensure_text_rows(
        &mut self,
        ids: &[u32],
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let mut missing = Vec::new();
        for &id in ids {
            checkpoint()?;
            if self.text.gathered.binary_search(&id).is_err()
                && self.overlay_ids.binary_search(&id).is_err()
            {
                missing.push(id);
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        missing.sort_unstable();
        missing.dedup();
        let Some(source) = self.cold_rows else {
            return Err(EngineError::Generation(GenerationError::new(format!(
                "append reaches {} text id(s) outside the gathered table (first: {}) and no \
                 cold-row source is attached; construct the generator with `cold_rows` to \
                 support continuation appends over the open vocabulary",
                missing.len(),
                missing[0]
            ))));
        };
        let width = self.text.embed_width;
        for batch in missing.chunks(32) {
            checkpoint()?;
            let gathered = source.gather_rows(batch);
            checkpoint()?;
            let (got_ids, rows) = gathered.map_err(EngineError::Generation)?;
            if got_ids.len().checked_mul(width) != Some(rows.len()) {
                return Err(EngineError::Generation(GenerationError::new(format!(
                    "cold-row source returned {} rows worth of data for {} ids at width {width}",
                    rows.len() / width.max(1),
                    got_ids.len()
                ))));
            }
            for id in batch {
                if got_ids.binary_search(id).is_err() {
                    return Err(EngineError::Generation(GenerationError::new(format!(
                        "cold-row source did not cover text id {id}"
                    ))));
                }
            }
            for (slot, id) in got_ids.iter().enumerate() {
                checkpoint()?;
                if let Err(at) = self.overlay_ids.binary_search(id) {
                    self.overlay_ids.insert(at, *id);
                    let row = &rows[slot * width..(slot + 1) * width];
                    self.overlay_rows
                        .splice(at * width..at * width, row.iter().copied());
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn project_text_ids(&self, ids: &[u32]) -> Result<Vec<HiddenState>, GenerationError> {
        self.project_text_ids_with_checkpoint(ids, &|| Ok(()))
            .map_err(initialization_error)
    }

    fn project_text_ids_with_checkpoint(
        &self,
        ids: &[u32],
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<Vec<HiddenState>, EngineError> {
        checkpoint()?;
        let embed_width = self.text.embed_width;
        let hidden = self.talker_config.hidden_size;
        let block_rows = ids.len().min(talker::TEXT_PROJECTION_BLOCK_ROWS);
        let mut embedded = Vec::with_capacity(block_rows * embed_width);
        let mut projected = vec![0.0; block_rows * hidden];
        let mut rows = Vec::with_capacity(ids.len());
        let mut taps = talker::TextProjectionTaps::enabled();
        let mut gathered_hash = tap_hash_f32(&[]);
        for block in ids.chunks(talker::TEXT_PROJECTION_BLOCK_ROWS) {
            embedded.clear();
            for &id in block {
                checkpoint()?;
                let row = if let Ok(slot) = self.text.gathered.binary_search(&id) {
                    &self.text.table[slot * embed_width..(slot + 1) * embed_width]
                } else if let Ok(slot) = self.overlay_ids.binary_search(&id) {
                    // Continuation appends can fetch additional cold rows.
                    &self.overlay_rows[slot * embed_width..(slot + 1) * embed_width]
                } else {
                    return Err(EngineError::Generation(GenerationError::new(format!(
                        "text token {id} was not gathered into the compact embedding table; the \
                         utterance id set must cover every id the prompt can reach, or a cold-row \
                         source must be attached for continuation appends"
                    ))));
                };
                embedded.extend_from_slice(row);
            }
            if taps.is_some() {
                gathered_hash = crate::taps::extend_f32_hash(gathered_hash, &embedded);
            }
            let out = &mut projected[..block.len() * hidden];
            talker::project_text_rows_with_checkpoint(
                &embedded,
                block.len(),
                embed_width,
                self.text.fc1_bias.len(),
                hidden,
                self.text.fc1_weight,
                self.text.fc1_bias,
                self.text.fc2_weight,
                self.text.fc2_bias,
                out,
                taps.as_mut(),
                checkpoint,
            )?;
            rows.extend(out.chunks_exact(hidden).map(<[f32]>::to_vec));
        }
        if let Some(taps) = taps {
            tap_emit(&format!(
                "ftts-tapP rows={} g={gathered_hash:016x}",
                ids.len()
            ));
            if !ids.is_empty() {
                taps.emit();
            }
            tap_emit(&format!("ftts-tapP p={:016x}", taps.fc2));
        }
        checkpoint()?;
        Ok(rows)
    }
    /// Begins an utterance from an externally assembled prefill.
    ///
    /// This is the conformance seam for the exact ladder: the oracle fixtures capture the fully
    /// assembled `[seq, hidden]` talker input (`kwargs.inputs_embeds`) and the trailing text
    /// stream, so parity tests can drive the real prefill/decode path from the oracle's own
    /// prompt without re-deriving header construction. `prefill` is row-major `[seq, hidden]`,
    /// consumed at positions `0..seq`. Production callers use [`FrameGenerator::begin_utterance`].
    pub fn begin_with_prefill(
        &mut self,
        prefill: &[f32],
        seq: usize,
        trailing_text_hidden: Vec<HiddenState>,
    ) -> Result<(), GenerationError> {
        let hidden_size = self.talker_config.hidden_size;
        if seq == 0 || seq.checked_mul(hidden_size) != Some(prefill.len()) {
            return Err(GenerationError::new(format!(
                "prefill must be a non-empty [seq, {hidden_size}] buffer; got {} values for seq {seq}",
                prefill.len()
            )));
        }
        self.run_prefill(prefill.to_vec(), seq, trailing_text_hidden);
        Ok(())
    }

    /// Runs one contiguous prefill segment after the positions already present in `self.kv`.
    ///
    /// Splitting a causal prefill at any row is exact: every query in this segment sees all
    /// cached prefix keys plus only preceding keys in this segment. The model's existing
    /// cached-vs-batched bit-exact gate proves that this execution shape preserves the bytes.
    fn run_prefill_segment(&mut self, hidden: Vec<f32>, seq: usize) -> (Vec<f32>, Vec<f32>) {
        self.run_prefill_segment_with_checkpoint(hidden, seq, &|| Ok(()))
            .expect("an unconditional prefill checkpoint cannot fail")
    }

    fn run_prefill_segment_with_checkpoint(
        &mut self,
        mut hidden: Vec<f32>,
        seq: usize,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
        checkpoint()?;
        debug_assert!(seq > 0, "a prefill segment cannot be empty");
        let hidden_size = self.talker_config.hidden_size;
        debug_assert_eq!(hidden.len(), seq * hidden_size, "prefill segment shape");
        let mut logits = vec![0.0_f32; PRIMARY_CODE_VOCAB_SIZE];
        let block_width = PREFILL_BLOCK_ROWS * hidden_size;
        // Share activations across layers and blocks, then release prompt-sized
        // buffers before entering the much smaller single-position frame loop.
        let mut scratch = talker::TalkerQ8Scratch::default();
        let mut blocks = hidden.chunks_mut(block_width).peekable();
        while let Some(block) = blocks.next() {
            // Earlier blocks contribute only KV. The next block consumes its own
            // prompt rows, so normalizing/projecting the previous output is wasted.
            let head = blocks.peek().is_none().then_some(logits.as_mut_slice());
            self.run_prefill_block(block, head, &mut scratch, checkpoint)?;
        }
        Ok((hidden, logits))
    }

    fn run_prefill_block(
        &mut self,
        hidden: &mut [f32],
        logits: Option<&mut [f32]>,
        scratch: &mut talker::TalkerQ8Scratch,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        checkpoint()?;
        let seq = hidden.len() / self.talker_config.hidden_size;
        let past = self.kv.len();
        let positions: Vec<i64> = (past as i64..(past + seq) as i64).collect();
        let (cos, sin) = talker::mrope_rows(&positions, self.talker_config.head_dim, MROPE_THETA);
        let storage = AttentionMask::causal_storage(past, seq);
        let mask = AttentionMask::Causal(&storage);
        let rotary = RotaryRows {
            cos: &cos,
            sin: &sin,
        };
        match self.int8.as_ref().filter(|route| !route.talker.is_empty()) {
            Some(route) => talker::forward_talker_q8_masked_with_checkpoint(
                &self.talker_config,
                &self.talker_weights,
                &route.talker,
                rotary,
                mask,
                hidden,
                seq,
                &mut self.kv,
                logits,
                route.mode,
                scratch,
                checkpoint,
            ),
            None => talker::forward_talker_masked_with_checkpoint(
                &self.talker_config,
                &self.talker_weights,
                rotary,
                mask,
                hidden,
                seq,
                &mut self.kv,
                logits,
                checkpoint,
            ),
        }
    }

    fn park_prefill(
        &mut self,
        hidden: &[f32],
        logits: Vec<f32>,
        trailing: Vec<HiddenState>,
        next_position: usize,
    ) {
        let hidden_size = self.talker_config.hidden_size;
        self.utterance = Some(UtteranceState {
            pending_hidden: hidden[hidden.len() - hidden_size..].to_vec(),
            pending_logits: logits,
            trailing_text_hidden: trailing,
            next_position,
            frames_emitted: 0,
            group_zero_history: Vec::new(),
            finished: false,
            // Fresh semantics by default; `begin_utterance` overrides for continuations.
            continuation: false,
            text_finished: true,
            icl_append_budget: None,
        });
        if taps_active() {
            let parked = self.utterance.as_ref().expect("just constructed above");
            tap_emit(&format!(
                "ftts-tap prefill ph={:016x} plog={:016x}",
                tap_hash_f32(&parked.pending_hidden),
                tap_hash_f32(&parked.pending_logits),
            ));
        }
    }

    /// Runs the talker over an assembled prefill and parks the newest position's state.
    fn run_prefill(&mut self, hidden: Vec<f32>, seq: usize, trailing: Vec<HiddenState>) {
        self.utterance = None;
        self.kv.clear();
        let (hidden, logits) = self.run_prefill_segment(hidden, seq);
        self.park_prefill(&hidden, logits, trailing, seq);
    }

    /// Begins one fresh x-vector utterance from text rows projected once for a voice batch.
    ///
    /// When `shared_prefix` is absent, this call computes and returns the causal KV immediately
    /// before the speaker slot while also using it for the current voice. Later voices pass that
    /// snapshot back and skip those positions. The snapshot is rejected unless its prompt bytes,
    /// model hydration, execution route, and geometry all match this generator.
    ///
    /// # Errors
    ///
    /// Rejects non-x-vector/continuation modes, malformed projected rows, an invalid prefix
    /// boundary, or a snapshot from another prompt/model/route.
    pub fn begin_xvector_with_shared_prefix(
        &mut self,
        target_text: &[HiddenState],
        mode: UtteranceStart,
        speaker_independent_prefix_len: usize,
        shared_prefix: Option<&TalkerPromptPrefix>,
    ) -> Result<Option<TalkerPromptPrefix>, GenerationError> {
        self.begin_xvector_with_shared_prefix_with_checkpoint(
            target_text,
            mode,
            speaker_independent_prefix_len,
            shared_prefix,
            &|| Ok(()),
        )
        .map_err(initialization_error)
    }

    /// Initializes a shared-prefix voice while observing cancellation and deadlines.
    ///
    /// An interrupted prefix or suffix is discarded, and a new shared snapshot is
    /// returned only after the entire utterance has been initialized successfully.
    pub fn begin_xvector_with_shared_prefix_with_checkpoint(
        &mut self,
        target_text: &[HiddenState],
        mode: UtteranceStart,
        speaker_independent_prefix_len: usize,
        shared_prefix: Option<&TalkerPromptPrefix>,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<Option<TalkerPromptPrefix>, EngineError> {
        if let Err(error) = checkpoint() {
            self.utterance = None;
            self.kv.clear();
            return Err(error);
        }
        if self.prompt_mode.clone_mode != CloneMode::XVector {
            return Err(EngineError::Generation(GenerationError::new(
                "shared cross-voice prefixes require x-vector prompt assembly",
            )));
        }
        if !matches!(mode, UtteranceStart::Fresh) {
            return Err(EngineError::Generation(GenerationError::new(
                "shared cross-voice prefixes are only valid for fresh utterances",
            )));
        }
        let initialized = (|| {
            checkpoint()?;
            self.timings = GenerationTimings::default();
            let prefill_started = StageTimer::start();
            self.utterance = None;

            let assembly = prompt::assemble_prompt(PromptAssemblyInput {
                mode: self.prompt_mode,
                header: self.header.clone(),
                target_text: target_text.to_vec(),
                reference_text: None,
                reference_codec: None,
                tts_eos: self.tts_eos.clone(),
                hold_tts_eos: false,
            })
            .map_err(|error| EngineError::Generation(generation_error(error)))?;
            let hidden_size = self.talker_config.hidden_size;
            let seq = assembly.prefill.len();
            if speaker_independent_prefix_len == 0
                || speaker_independent_prefix_len >= seq
                || speaker_independent_prefix_len > assembly.target_independent_prefix_len
            {
                return Err(EngineError::Generation(GenerationError::new(format!(
                    "speaker-independent prefix length {speaker_independent_prefix_len} is invalid \
                     for a {seq}-position prompt with target-independent boundary {}",
                    assembly.target_independent_prefix_len
                ))));
            }

            let mut hidden = Vec::with_capacity(seq * hidden_size);
            for state in &assembly.prefill {
                checkpoint()?;
                if state.len() != hidden_size {
                    return Err(EngineError::Generation(generation_error(
                        PromptError::WidthMismatch {
                            expected: hidden_size,
                            actual: state.len(),
                        },
                    )));
                }
                hidden.extend_from_slice(state);
            }
            if taps_active() {
                tap_emit(&format!("ftts-tapP h={:016x}", tap_hash_f32(&hidden)));
            }

            let prefix_values = speaker_independent_prefix_len * hidden_size;
            let input_hash = tap_hash_f32(&hidden[..prefix_values]);
            let identity = self.prompt_prefix_identity();
            let newly_prepared = if let Some(prefix) = shared_prefix {
                if prefix.positions != speaker_independent_prefix_len
                    || prefix.kv.len() != speaker_independent_prefix_len
                    || prefix.input_hash != input_hash
                    || prefix.identity != identity
                {
                    return Err(EngineError::Generation(GenerationError::new(
                        "shared cross-voice prefix does not match this prompt, model, or route",
                    )));
                }
                checkpoint()?;
                self.kv = prefix.kv.clone();
                None
            } else {
                self.kv.clear();
                let _ = self.run_prefill_segment_with_checkpoint(
                    hidden[..prefix_values].to_vec(),
                    speaker_independent_prefix_len,
                    checkpoint,
                )?;
                checkpoint()?;
                let prefix = TalkerPromptPrefix {
                    kv: self.kv.clone(),
                    positions: speaker_independent_prefix_len,
                    input_hash,
                    identity,
                };
                Some(prefix)
            };

            let suffix_seq = seq - speaker_independent_prefix_len;
            let (suffix_hidden, logits) = self.run_prefill_segment_with_checkpoint(
                hidden[prefix_values..].to_vec(),
                suffix_seq,
                checkpoint,
            )?;
            checkpoint()?;
            self.park_prefill(&suffix_hidden, logits, assembly.trailing_text_hidden, seq);
            self.timings.prefill = prefill_started.elapsed();
            checkpoint()?;
            Ok(newly_prepared)
        })();
        if initialized.is_err() {
            self.utterance = None;
            self.kv.clear();
        }
        initialized
    }
}

fn generation_error(error: impl std::fmt::Display) -> GenerationError {
    GenerationError::new(error.to_string())
}

fn initialization_error(error: EngineError) -> GenerationError {
    match error {
        EngineError::Generation(error) => error,
        other => generation_error(other),
    }
}

impl FrameGenerator for QwenGenerator<'_> {
    fn validate_request_language(
        &self,
        language: SynthesisLanguage,
    ) -> Result<(), GenerationError> {
        if language == self.header.language {
            Ok(())
        } else {
            Err(GenerationError::new(format!(
                "requested synthesis language {language} does not match prepared Qwen prompt \
                 language {}; rebuild the prompt header for the requested language",
                self.header.language
            )))
        }
    }

    fn prompt_geometry(
        &self,
        prepared: &PreparedText,
        mode: UtteranceStart,
    ) -> Result<PromptGeometry, GenerationError> {
        let (target_tokens, reference_tokens) = prompt::prompt_text_lengths(
            &prepared.token_ids,
            self.reference
                .as_ref()
                .map(|reference| reference.wrapped_ids.as_slice()),
        )
        .map_err(generation_error)?;
        let positions = prompt::prefill_positions(
            self.prompt_mode,
            &self.header,
            target_tokens,
            reference_tokens,
            self.reference
                .as_ref()
                .map(|reference| reference.codec.len()),
            matches!(mode, UtteranceStart::Continuation),
        )
        .map_err(generation_error)?;
        Ok(PromptGeometry {
            prefill_positions: positions as u64,
            // Weight quantization does not change the Vec<f32> talker KV buffers.
            kv_dtype: Some(ftts_core::admission::KvDtype::F32),
            continuation_prefills_text: false,
        })
    }

    fn begin_utterance(
        &mut self,
        prepared: &PreparedText,
        mode: UtteranceStart,
    ) -> Result<(), GenerationError> {
        self.begin_utterance_with_checkpoint(prepared, mode, &|| Ok(()))
            .map_err(initialization_error)
    }

    fn begin_utterance_with_checkpoint(
        &mut self,
        prepared: &PreparedText,
        mode: UtteranceStart,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        if let Err(error) = checkpoint() {
            self.utterance = None;
            self.kv.clear();
            return Err(error);
        }
        // Reject invalid wrappers or incomplete ICL before changing a prior utterance.
        // Such input can be retried; interrupted partial prefill must instead be discarded.
        self.prompt_geometry(prepared, mode)
            .map_err(EngineError::Generation)?;
        let initialized = (|| {
            checkpoint()?;
            self.timings = GenerationTimings::default();
            let prefill_started = StageTimer::start();
            self.utterance = None;
            self.mtp_drafter = FrankenMtpDrafter::new();
            self.mtp_monitor.reset();

            let ids = prompt::extract_prompt_text_ids(
                &prepared.token_ids,
                self.reference.as_ref().map(|r| r.wrapped_ids.as_slice()),
            )
            .map_err(|error| EngineError::Generation(generation_error(error)))?;
            let target_text = self.project_text_ids_with_checkpoint(&ids.target, checkpoint)?;
            let reference_text = match &ids.reference {
                Some(reference_ids) => {
                    Some(self.project_text_ids_with_checkpoint(reference_ids, checkpoint)?)
                }
                None => None,
            };
            checkpoint()?;
            let assembly = prompt::assemble_prompt(PromptAssemblyInput {
                mode: self.prompt_mode,
                header: self.header.clone(),
                target_text,
                reference_text,
                reference_codec: self.reference.as_ref().map(|r| r.codec.clone()),
                tts_eos: self.tts_eos.clone(),
                hold_tts_eos: matches!(mode, UtteranceStart::Continuation),
            })
            .map_err(|error| EngineError::Generation(generation_error(error)))?;

            let hidden_size = self.talker_config.hidden_size;
            let seq = assembly.prefill.len();
            if seq == 0 {
                return Err(EngineError::Generation(GenerationError::new(
                    "assembled prompt prefill is empty",
                )));
            }
            let mut hidden = Vec::with_capacity(seq * hidden_size);
            for state in &assembly.prefill {
                checkpoint()?;
                if state.len() != hidden_size {
                    return Err(EngineError::Generation(generation_error(
                        PromptError::WidthMismatch {
                            expected: hidden_size,
                            actual: state.len(),
                        },
                    )));
                }
                hidden.extend_from_slice(state);
            }

            if taps_active() {
                tap_emit(&format!("ftts-tapP h={:016x}", tap_hash_f32(&hidden)));
            }
            self.kv.clear();
            let (hidden, logits) =
                self.run_prefill_segment_with_checkpoint(hidden, seq, checkpoint)?;
            checkpoint()?;
            self.park_prefill(&hidden, logits, assembly.trailing_text_hidden, seq);
            if matches!(mode, UtteranceStart::Continuation)
                && let Some(utterance) = self.utterance.as_mut()
            {
                utterance.continuation = true;
                utterance.text_finished = false;
                if self.prompt_mode == PromptMode::STREAMING_ICL {
                    // At an admissible start, prefill plus trailing rows equals
                    // header + reference text + target. Geometry reserved one EOS.
                    utterance.icl_append_budget = Some(
                        ftts_core::admission::MAX_CONTEXT_TOKENS as usize
                            - seq
                            - utterance.trailing_text_hidden.len()
                            - 1,
                    );
                }
            }
            self.timings.prefill = prefill_started.elapsed();
            checkpoint()
        })();
        if initialized.is_err() {
            self.utterance = None;
            self.kv.clear();
        }
        initialized
    }

    fn appended_text_tokens(&self, prepared: &PreparedText) -> Result<u64, GenerationError> {
        let added = prompt::target_text_ids(&prepared.token_ids)
            .map_err(generation_error)?
            .len();
        if let Some(remaining) = self.utterance.as_ref().and_then(|u| u.icl_append_budget)
            && added > remaining
        {
            return Err(GenerationError::new(format!(
                "ICL continuation has room for {remaining} more target tokens after reserving EOS; append has {added}"
            )));
        }
        Ok(added as u64)
    }

    fn append_text(&mut self, prepared: &PreparedText) -> Result<(), GenerationError> {
        self.append_text_with_checkpoint(prepared, &|| Ok(()))
            .map_err(initialization_error)
    }

    fn append_text_with_checkpoint(
        &mut self,
        prepared: &PreparedText,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        checkpoint()?;
        if self.utterance.is_none() {
            return Err(EngineError::Generation(GenerationError::new(
                "append_text called before begin_utterance",
            )));
        }
        let (continuation, text_finished, finished) = match &self.utterance {
            Some(utterance) => (
                utterance.continuation,
                utterance.text_finished,
                utterance.finished,
            ),
            None => unreachable!("checked above"),
        };
        if finished {
            return Err(EngineError::Generation(GenerationError::new(
                "append_text after the model emitted codec EOS; the utterance is over",
            )));
        }
        if !continuation {
            return Err(EngineError::Generation(GenerationError::new(
                "append_text on a fresh utterance whose terminal EOS already rode in the prompt",
            )));
        }
        if text_finished {
            return Err(EngineError::Generation(GenerationError::new(
                "append_text after finish_text: the terminal EOS is already reachable",
            )));
        }
        self.appended_text_tokens(prepared)
            .map_err(EngineError::Generation)?;
        let ids = prompt::target_text_ids(&prepared.token_ids)
            .map_err(|error| EngineError::Generation(generation_error(error)))?;
        self.ensure_text_rows(ids, checkpoint)?;
        let rows = self.project_text_ids_with_checkpoint(ids, checkpoint)?;
        checkpoint()?;
        // Appended rows join the trailing stream and are consumed at their index — position
        // numbering (`next_position`, the KV cache) is untouched by construction, which the
        // chunked-versus-whole test pins bit-for-bit.
        if let Some(utterance) = self.utterance.as_mut() {
            if let Some(remaining) = &mut utterance.icl_append_budget {
                *remaining -= rows.len();
            }
            utterance.trailing_text_hidden.extend(rows);
        }
        Ok(())
    }

    fn finish_text(&mut self) -> Result<(), GenerationError> {
        let Some(utterance) = self.utterance.as_mut() else {
            return Err(GenerationError::new(
                "finish_text called before begin_utterance",
            ));
        };
        if !utterance.continuation {
            return Err(GenerationError::new(
                "finish_text on a fresh utterance: its terminal EOS was never held back",
            ));
        }
        if utterance.text_finished {
            return Err(GenerationError::new(
                "finish_text called twice on one utterance",
            ));
        }
        utterance.trailing_text_hidden.push(self.tts_eos.clone());
        utterance.text_finished = true;
        Ok(())
    }

    fn next_frame(&mut self) -> Result<FrameStep, GenerationError> {
        match self.prepare_next_frame()? {
            FrameStart::Ready(selected) => self.decode_selected_frame(selected),
            FrameStart::Step(step) => Ok(step),
        }
    }

    fn next_frame_with_checkpoint(
        &mut self,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<FrameStep, EngineError> {
        let interrupted = std::cell::Cell::new(false);
        let check = || checkpoint().inspect_err(|_| interrupted.set(true));
        let result = (|| {
            check()?;
            let selected = self.prepare_next_frame();
            check()?;
            let selected = selected.map_err(EngineError::Generation)?;
            let stepped = match selected {
                FrameStart::Ready(selected) => {
                    self.decode_selected_frame_with_checkpoint(selected, &check)
                }
                FrameStart::Step(step) => Ok(step),
            };
            if interrupted.get() {
                stepped
            } else {
                check().and(stepped)
            }
        })();
        if interrupted.get() {
            self.discard_interrupted_frame();
        }
        result
    }

    fn next_frames(
        generators: &mut [&mut Self],
        outputs: &mut [Result<FrameStep, GenerationError>],
    ) {
        let ready = || Ok(());
        let checkpoints = vec![ftts_core::WorkCheckpoint::untracked(&ready); generators.len()];
        let mut guarded = (0..outputs.len())
            .map(|_| {
                Err(EngineError::Generation(GenerationError::new(
                    "batch generator did not report a result",
                )))
            })
            .collect::<Vec<_>>();
        Self::next_frames_with_checkpoints(generators, &checkpoints, &mut guarded);
        for (output, result) in outputs.iter_mut().zip(guarded) {
            *output = result.map_err(initialization_error);
        }
    }

    fn next_frames_with_checkpoints(
        generators: &mut [&mut Self],
        checkpoints: &[ftts_core::WorkCheckpoint<'_>],
        outputs: &mut [Result<FrameStep, EngineError>],
    ) {
        assert_eq!(generators.len(), outputs.len());
        assert_eq!(generators.len(), checkpoints.len());
        // Preserve the singleton policy for ordinary model errors. Only a
        // checkpoint interruption invalidates the utterance, regardless of the
        // EngineError variant returned by that caller-owned checkpoint.
        let interrupted: Vec<_> = generators
            .iter()
            .map(|generator| (std::cell::Cell::new(false), generator.timings.frames))
            .collect();
        let checks: Vec<_> = interrupted
            .iter()
            .map(|(interrupted, _)| move |_: &EngineError| interrupted.set(true))
            .collect();
        let checkpoints: Vec<_> = checkpoints
            .iter()
            .zip(&checks)
            .map(|(checkpoint, check)| checkpoint.observing_errors(check))
            .collect();
        Self::advance_checked_batch(generators, &checkpoints, outputs);
        for (((generator, (interrupted, published_frames)), checkpoint), output) in generators
            .iter_mut()
            .zip(&interrupted)
            .zip(&checkpoints)
            .zip(outputs)
        {
            if output.is_ok()
                && let Err(error) = checkpoint.check()
            {
                *output = Err(error);
            }
            if interrupted.get() {
                // Publication remains private until the complete cohort check
                // succeeds. Keep actual work timings, but a late interruption
                // cannot count this rejected frame as published.
                generator.timings.frames = *published_frames;
                generator.discard_interrupted_frame();
            }
        }
    }
}

impl QwenGenerator<'_> {
    fn advance_checked_batch(
        generators: &mut [&mut Self],
        checkpoints: &[ftts_core::WorkCheckpoint<'_>],
        outputs: &mut [Result<FrameStep, EngineError>],
    ) {
        // Diagnostic lines and the shadow drafter have singleton ordering and
        // no stream identifier. Keep their existing behavior when enabled.
        if generators.len() < 2 || taps_active() || microdecoder::spec_probe_enabled() {
            for ((generator, output), checkpoint) in
                generators.iter_mut().zip(outputs).zip(checkpoints)
            {
                let _scope = checkpoint.scope();
                *output = generator.next_frame_with_checkpoint(&|| checkpoint.check());
            }
            return;
        }

        let mut remaining: Vec<_> = generators
            .iter_mut()
            .enumerate()
            .map(|(index, generator)| (index, &mut **generator))
            .collect();
        while !remaining.is_empty() {
            let first = remaining.remove(0);
            if !first.1.micro_batch_eligible() {
                let checkpoint = checkpoints[first.0];
                let _scope = checkpoint.scope();
                outputs[first.0] = first.1.next_frame_with_checkpoint(&|| checkpoint.check());
                continue;
            }
            let mut cohort = vec![first];
            let mut index = 0;
            while index < remaining.len() {
                if remaining[index].1.micro_batch_eligible()
                    && cohort[0].1.shares_batch_model(remaining[index].1)
                {
                    cohort.push(remaining.remove(index));
                } else {
                    index += 1;
                }
            }
            Self::next_compatible_frames(cohort, checkpoints, outputs);
        }
    }
}

impl QwenGenerator<'_> {
    fn discard_interrupted_frame(&mut self) {
        self.utterance = None;
        self.kv.clear();
        self.microdecoder_scratch.reset_frame();
        self.microdecoder_codes.clear();
        self.mtp_drafter = FrankenMtpDrafter::new();
        self.mtp_monitor.reset();
    }

    fn micro_batch_eligible(&self) -> bool {
        self.int8
            .as_ref()
            .is_some_and(|route| !route.micro.is_empty())
            && !(self.sampling_mode == SamplingMode::CanonicalGreedy
                && microdecoder::spec_mtp_enabled()
                && !self.mtp_monitor.is_demoted())
    }

    /// Shared quantized projections are necessary but insufficient: two callers
    /// can lend the same route alongside different high-precision norms or heads.
    /// Compare every other shared model input by identity before reusing it.
    fn shares_batch_model(&self, other: &Self) -> bool {
        let (Some(left_route), Some(right_route)) = (&self.int8, &other.int8) else {
            return false;
        };
        if !std::sync::Arc::ptr_eq(left_route, right_route)
            || self.microdecoder_config != other.microdecoder_config
            || self.talker_config != other.talker_config
        {
            return false;
        }
        let left = &self.microdecoder_weights;
        let right = &other.microdecoder_weights;
        let same_rows = |left: &[&[f32]], right: &[&[f32]]| {
            left.len() == right.len() && left.iter().zip(right).all(|(a, b)| std::ptr::eq(*a, *b))
        };
        let same_embeddings = match (&left.residual_embeddings, &right.residual_embeddings) {
            (
                microdecoder::ResidualEmbeddings::Widened(left),
                microdecoder::ResidualEmbeddings::Widened(right),
            ) => same_rows(left, right),
            (
                microdecoder::ResidualEmbeddings::Quantized(left),
                microdecoder::ResidualEmbeddings::Quantized(right),
            ) => std::ptr::eq(*left, *right),
            _ => false,
        };
        let same_micro_norms = left.layers.len() == right.layers.len()
            && left.layers.iter().zip(right.layers).all(|(a, b)| {
                std::ptr::eq(a.input_norm, b.input_norm)
                    && std::ptr::eq(a.q_norm, b.q_norm)
                    && std::ptr::eq(a.k_norm, b.k_norm)
                    && std::ptr::eq(a.post_attention_norm, b.post_attention_norm)
            });
        let talker_left = &self.talker_weights;
        let talker_right = &other.talker_weights;
        let same_talker_norms = talker_left.layers.len() == talker_right.layers.len()
            && talker_left
                .layers
                .iter()
                .zip(&talker_right.layers)
                .all(|(a, b)| {
                    std::ptr::eq(a.input_layernorm, b.input_layernorm)
                        && std::ptr::eq(a.q_norm, b.q_norm)
                        && std::ptr::eq(a.k_norm, b.k_norm)
                        && std::ptr::eq(a.post_attention_layernorm, b.post_attention_layernorm)
                });
        same_embeddings
            && same_micro_norms
            && same_talker_norms
            && same_rows(left.heads, right.heads)
            && std::ptr::eq(left.talker_codec_embedding, right.talker_codec_embedding)
            && std::ptr::eq(left.final_norm, right.final_norm)
            && std::ptr::eq(talker_left.final_norm, talker_right.final_norm)
            && std::ptr::eq(talker_left.codec_head, talker_right.codec_head)
            // The table is captured at generator construction. A caller can
            // change canonical arithmetic before constructing another generator,
            // so equal geometry alone does not establish identical rotary rows.
            && (0..microdecoder::FRAME_POSITIONS).all(|position| {
                let (left_cos, left_sin) = self.microdecoder_rope.row(position);
                let (right_cos, right_sin) = other.microdecoder_rope.row(position);
                left_cos
                    .iter()
                    .chain(left_sin)
                    .map(|value| value.to_bits())
                    .eq(right_cos.iter().chain(right_sin).map(|value| value.to_bits()))
            })
    }

    fn next_compatible_frames(
        cohort: Vec<(usize, &mut Self)>,
        checkpoints: &[ftts_core::WorkCheckpoint<'_>],
        outputs: &mut [Result<FrameStep, EngineError>],
    ) {
        let mut selected = Vec::with_capacity(cohort.len());
        for (index, generator) in cohort {
            let _scope = checkpoints[index].scope();
            let prepared = checkpoints[index].check().and_then(|()| {
                let prepared = generator
                    .prepare_next_frame()
                    .map_err(EngineError::Generation);
                checkpoints[index].check().and(prepared)
            });
            match prepared {
                Ok(FrameStart::Ready(frame)) => selected.push((index, generator, frame)),
                Ok(FrameStart::Step(step)) => outputs[index] = Ok(step),
                Err(error) => outputs[index] = Err(error),
            }
        }
        if selected.len() < 2 {
            for (index, generator, frame) in selected {
                // Primary selection already happened; never draw it a second time
                // when EOS or a text stall shrinks a cohort to one active row.
                let _scope = checkpoints[index].scope();
                match generator
                    .decode_selected_frame_with_checkpoint(frame, &|| checkpoints[index].check())
                {
                    Ok(step) => outputs[index] = Ok(step),
                    Err(error) => outputs[index] = Err(error),
                }
            }
            return;
        }

        let count = selected.len();
        let started = StageTimer::start();
        let indices: Vec<_> = selected.iter().map(|(index, _, _)| *index).collect();
        let scopes: Vec<_> = indices
            .iter()
            .map(|&index| checkpoints[index].scope())
            .collect();
        let (failures, outcomes) = {
            let (first, peers) = selected.split_first_mut().expect("nonempty active cohort");
            let first_generator = &mut *first.1;
            let config = &first_generator.microdecoder_config;
            let rope = &first_generator.microdecoder_rope;
            let weights = &first_generator.microdecoder_weights;
            let route = first_generator.int8.as_ref().expect("eligible Q8 route");
            let quant = microdecoder::MicroQuantRoute {
                layers: &route.micro,
                heads: (!route.micro_heads.is_empty()).then_some(route.micro_heads.as_slice()),
                mode: route.mode,
            };
            let mut rows = Vec::with_capacity(count);
            let mut samplers = Vec::with_capacity(count);
            rows.push(ResidualBatchRow {
                scratch: &mut first_generator.microdecoder_scratch,
                talker_hidden: &first_generator
                    .utterance
                    .as_ref()
                    .expect("selected frame has an utterance")
                    .pending_hidden,
                primary_code: first.2.primary as usize,
                codes_out: &mut first_generator.microdecoder_codes,
            });
            samplers.push((
                &mut first_generator.sampler,
                first_generator.sampling_mode,
                None::<crate::sampler::SamplerError>,
            ));
            for (_, generator, frame) in peers {
                rows.push(ResidualBatchRow {
                    scratch: &mut generator.microdecoder_scratch,
                    talker_hidden: &generator
                        .utterance
                        .as_ref()
                        .expect("selected frame has an utterance")
                        .pending_hidden,
                    primary_code: frame.primary as usize,
                    codes_out: &mut generator.microdecoder_codes,
                });
                samplers.push((&mut generator.sampler, generator.sampling_mode, None));
            }
            let outcomes = RESIDUAL_BATCH_SCRATCH.with_borrow_mut(|scratch| {
                scratch.decode_frames_q8_into_with_checkpoints(
                    config,
                    rope,
                    weights,
                    &quant,
                    &mut rows,
                    |index, logits| {
                        let (sampler, mode, failure) = &mut samplers[index];
                        match sampler.select_microdecoder(logits, *mode) {
                            Ok(code) => code as usize,
                            Err(error) => {
                                failure.get_or_insert(error);
                                0
                            }
                        }
                    },
                    |index| checkpoints[indices[index]].check(),
                )
            });
            let failures = samplers
                .into_iter()
                .map(|(_, _, failure)| failure)
                .collect::<Vec<_>>();
            (failures, outcomes)
        };
        drop(scopes);
        let elapsed = started.elapsed();
        let mut healthy = Vec::with_capacity(count);
        for (((index, generator, frame), failure), outcome) in
            selected.into_iter().zip(failures).zip(outcomes)
        {
            let _scope = checkpoints[index].scope();
            let result = outcome
                .and_then(|()| checkpoints[index].check())
                .and_then(|()| {
                    failure.map_or(Ok(()), |error| {
                        Err(EngineError::Generation(generation_error(error)))
                    })
                });
            match result {
                Err(error) => outputs[index] = Err(error),
                Ok(()) => {
                    generator.timings.microdecoder += elapsed;
                    generator.timings.batched_microdecoder_frames += 1;
                    healthy.push((index, generator, frame));
                }
            }
        }
        Self::finish_compatible_frames(healthy, checkpoints, outputs);
    }

    fn finish_compatible_frames(
        selected: Vec<(usize, &mut Self, SelectedFrame)>,
        checkpoints: &[ftts_core::WorkCheckpoint<'_>],
        outputs: &mut [Result<FrameStep, EngineError>],
    ) {
        if selected.len() < 2
            || selected[0]
                .1
                .int8
                .as_ref()
                .is_none_or(|route| route.talker.is_empty())
        {
            for (index, generator, frame) in selected {
                // Residual codes have already been selected. A failed neighbour
                // must never cause this survivor to draw any token a second time.
                let _scope = checkpoints[index].scope();
                match generator
                    .finish_generated_frame_with_checkpoint(frame, &|| checkpoints[index].check())
                {
                    Ok(step) => outputs[index] = Ok(step),
                    Err(error) => outputs[index] = Err(error),
                }
            }
            return;
        }

        let mut prepared = Vec::with_capacity(selected.len());
        for (index, generator, frame) in selected {
            let _scope = checkpoints[index].scope();
            let feedback = checkpoints[index].check().and_then(|()| {
                let feedback = generator.prepare_frame_feedback(frame);
                checkpoints[index].check().map(|()| feedback)
            });
            match feedback {
                Ok(feedback) => prepared.push((index, generator, feedback)),
                Err(error) => outputs[index] = Err(error),
            }
        }
        if prepared.is_empty() {
            return;
        }
        let indices: Vec<_> = prepared.iter().map(|(index, _, _)| *index).collect();
        let started = StageTimer::start();
        for (index, generator, _) in &mut prepared {
            let _scope = checkpoints[*index].scope();
            generator.prepare_decode_rotary();
        }
        let scopes: Vec<_> = indices
            .iter()
            .map(|&index| checkpoints[index].scope())
            .collect();
        let outcomes = {
            let count = prepared.len();
            let (first, peers) = prepared.split_first_mut().expect("nonempty talker cohort");
            let generator = &mut *first.1;
            let config = &generator.talker_config;
            let weights = &generator.talker_weights;
            let route = generator.int8.as_ref().expect("eligible Q8 route");
            let mut rows = Vec::with_capacity(count);
            let utterance = generator.utterance.as_mut().expect("selected utterance");
            rows.push(TalkerBatchRow {
                rotary: RotaryRows {
                    cos: &generator.decode_cos,
                    sin: &generator.decode_sin,
                },
                hidden: &mut utterance.pending_hidden,
                cache: &mut generator.kv,
                logits: &mut utterance.pending_logits,
            });
            for (_, generator, _) in peers {
                let utterance = generator.utterance.as_mut().expect("selected utterance");
                rows.push(TalkerBatchRow {
                    rotary: RotaryRows {
                        cos: &generator.decode_cos,
                        sin: &generator.decode_sin,
                    },
                    hidden: &mut utterance.pending_hidden,
                    cache: &mut generator.kv,
                    logits: &mut utterance.pending_logits,
                });
            }
            TALKER_BATCH_SCRATCH.with_borrow_mut(|scratch| {
                talker::forward_talker_batch_q8_with_checkpoints(
                    config,
                    weights,
                    &route.talker,
                    &mut rows,
                    route.mode,
                    scratch,
                    |index| checkpoints[indices[index]].check(),
                )
            })
        };
        drop(scopes);
        let elapsed = started.elapsed();
        for ((index, generator, feedback), outcome) in prepared.into_iter().zip(outcomes) {
            let _scope = checkpoints[index].scope();
            match outcome.and_then(|()| checkpoints[index].check()) {
                Ok(()) => {
                    generator.timings.talker += elapsed;
                    generator.timings.batched_talker_frames += 1;
                    outputs[index] = Ok(generator.publish_generated_frame(feedback));
                }
                Err(error) => outputs[index] = Err(error),
            }
        }
    }

    fn prepare_next_frame(&mut self) -> Result<FrameStart, GenerationError> {
        let Some(utterance) = self.utterance.as_mut() else {
            return Err(GenerationError::new(
                "next_frame called before begin_utterance",
            ));
        };
        if utterance.finished {
            return Ok(FrameStart::Step(FrameStep::Finished));
        }
        // ENTRY GATE, before anything stateful: this call's feedback step would consume
        // trailing text row `frames_emitted` (see the `.get(utterance.frames_emitted)`
        // read below). If that row does not exist yet on an open continuation, proceeding
        // would substitute `tts_pad` — the model's "text is over" signal — and wind the
        // utterance down early because the caller's LLM was slow. Stall instead. Placed
        // before `select_talker` so no RNG is drawn: a stalled-then-resumed run stays
        // bit-identical to a never-stalled one, which the parity gate pins.
        if utterance.continuation
            && !utterance.text_finished
            && utterance.frames_emitted >= utterance.trailing_text_hidden.len()
        {
            return Ok(FrameStart::Step(FrameStep::AwaitingText));
        }
        let entry_logits_hash = tap_hash_f32(&utterance.pending_logits);
        let frame_index = utterance.frames_emitted;
        let primary = self
            .sampler
            .select_talker(
                &utterance.pending_logits,
                &utterance.group_zero_history,
                self.sampling_mode,
            )
            .map_err(generation_error)?;
        if primary == CODEC_EOS_TOKEN_ID {
            utterance.finished = true;
            return Ok(FrameStart::Step(FrameStep::Finished));
        }

        Ok(FrameStart::Ready(SelectedFrame {
            primary,
            frame_index,
            entry_logits_hash,
        }))
    }

    fn decode_selected_frame(
        &mut self,
        selected: SelectedFrame,
    ) -> Result<FrameStep, GenerationError> {
        self.decode_selected_frame_with_checkpoint(selected, &|| Ok(()))
            .map_err(|error| match error {
                EngineError::Generation(error) => error,
                error => generation_error(error),
            })
    }

    fn decode_selected_frame_with_checkpoint(
        &mut self,
        selected: SelectedFrame,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<FrameStep, EngineError> {
        checkpoint()?;
        let primary = selected.primary;
        let utterance = self
            .utterance
            .as_ref()
            .expect("selected frame has an utterance");

        // The subtalker follows the run's decode mode: greedy conformance stays zero-RNG, while
        // production SAMPLES every residual depth exactly as upstream's subtalker_dosample=true
        // does — greedy residuals under a sampled talker sit in a measured silence attractor
        // (frankentts-p7r; the reference reproduces it in that mismatched configuration).
        let microdecoder_started = StageTimer::start();
        let sampler = &mut self.sampler;
        let sampling_mode = self.sampling_mode;
        // A non-finite residual logit (corrupt checkpoint, numeric blowup) must surface as a
        // `GenerationError` like every other failure in this function, not a panic. The selector
        // signature is infallible, so the first failure is parked here and re-raised after the
        // frame call returns; the fallback index 0 is never emitted because the error wins.
        let mut sampler_failure: Option<crate::sampler::SamplerError> = None;
        let select = |logits: &[f32]| match sampler.select_microdecoder(logits, sampling_mode) {
            Ok(code) => code as usize,
            Err(error) => {
                sampler_failure.get_or_insert(error);
                0
            }
        };
        let quant = self
            .int8
            .as_ref()
            .filter(|route| !route.micro.is_empty())
            .map(|route| microdecoder::MicroQuantRoute {
                layers: &route.micro,
                heads: (!route.micro_heads.is_empty()).then_some(route.micro_heads.as_slice()),
                mode: route.mode,
            });
        let spec_mtp = sampling_mode == SamplingMode::CanonicalGreedy
            && microdecoder::spec_mtp_enabled()
            && !self.mtp_monitor.is_demoted();
        if spec_mtp {
            let spec_frame = self
                .microdecoder_scratch
                .decode_frame_greedy_speculative_with_checkpoint(
                    &self.microdecoder_config,
                    &self.microdecoder_rope,
                    &self.microdecoder_weights,
                    quant.as_ref(),
                    &mut self.mtp_drafter,
                    &utterance.pending_hidden,
                    primary as usize,
                    &mut self.microdecoder_codes,
                    checkpoint,
                )?;
            let is_anomaly = spec_frame.accepted_prefix_len == 0;
            self.mtp_monitor.observe(is_anomaly);
        } else {
            self.microdecoder_scratch
                .decode_frame_into_with_checkpoint(
                    &self.microdecoder_config,
                    &self.microdecoder_rope,
                    &self.microdecoder_weights,
                    quant.as_ref(),
                    &utterance.pending_hidden,
                    primary as usize,
                    select,
                    &mut self.microdecoder_codes,
                    checkpoint,
                )?;
        }
        if let Some(error) = sampler_failure {
            return Err(EngineError::Generation(generation_error(error)));
        }
        self.timings.microdecoder += microdecoder_started.elapsed();
        checkpoint()?;
        let feedback = self.prepare_frame_feedback(selected);
        checkpoint()?;
        let started = StageTimer::start();
        self.step_talker_feedback_with_checkpoint(checkpoint)?;
        self.timings.talker += started.elapsed();
        checkpoint()?;
        Ok(self.publish_generated_frame(feedback))
    }

    fn finish_generated_frame_with_checkpoint(
        &mut self,
        selected: SelectedFrame,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<FrameStep, EngineError> {
        checkpoint()?;
        let feedback = self.prepare_frame_feedback(selected);
        checkpoint()?;
        let started = StageTimer::start();
        self.step_talker_feedback_with_checkpoint(checkpoint)?;
        self.timings.talker += started.elapsed();
        checkpoint()?;
        Ok(self.publish_generated_frame(feedback))
    }

    fn prepare_frame_feedback(&mut self, selected: SelectedFrame) -> PreparedFrameFeedback {
        let primary = selected.primary;
        let utterance = self
            .utterance
            .as_mut()
            .expect("selected frame has an utterance");
        let feedback_started = StageTimer::start();
        let mut codes = Vec::with_capacity(CODE_GROUP_COUNT);
        codes.push(primary);
        codes.extend(self.microdecoder_codes.iter().map(|&code| code as u32));

        let text_row = utterance
            .trailing_text_hidden
            .get(utterance.frames_emitted)
            .map(Vec::as_slice);
        // The residual decoder has consumed the previous hidden row. Rebuild
        // its replacement directly in the utterance's retained allocation.
        let next_input = &mut utterance.pending_hidden;
        next_input.copy_from_slice(text_row.unwrap_or(&self.header.tts_pad));
        let mut tapped_rows =
            taps_active().then(|| Vec::with_capacity(CODE_GROUP_COUNT * next_input.len()));
        self.feedback.add_to_frame(
            &codes,
            next_input,
            &mut self.feedback_q8_row,
            tapped_rows.as_mut(),
        );
        if let Some(flat) = tapped_rows {
            let text_tag = text_row
                .map(|row| format!("{:016x}", tap_hash_f32(row)))
                .unwrap_or_else(|| "pad".to_owned());
            tap_emit(&format!(
                "ftts-tapF fi={} rh={:016x} t={text_tag}",
                utterance.frames_emitted,
                tap_hash_f32(&flat),
            ));
            tap_emit(&format!(
                "ftts-tapI fi={} h={:016x}",
                utterance.frames_emitted,
                tap_hash_f32(next_input),
            ));
        }

        self.timings.feedback += feedback_started.elapsed();
        PreparedFrameFeedback { selected, codes }
    }

    fn prepare_decode_rotary(&mut self) {
        let position = self
            .utterance
            .as_ref()
            .expect("selected utterance")
            .next_position;
        talker::mrope_rows_into(
            &[position as i64],
            self.talker_config.head_dim,
            MROPE_THETA,
            &mut self.decode_cos,
            &mut self.decode_sin,
        );
    }

    fn step_talker_feedback_with_checkpoint<E>(
        &mut self,
        checkpoint: &dyn Fn() -> Result<(), E>,
    ) -> Result<(), E> {
        checkpoint()?;
        self.prepare_decode_rotary();
        self.decode_mask.resize(self.kv.len() + 1, 0.0);
        let mask = AttentionMask::Dense(&self.decode_mask);
        let utterance = self.utterance.as_mut().expect("selected utterance");
        let rotary = RotaryRows {
            cos: &self.decode_cos,
            sin: &self.decode_sin,
        };
        match self.int8.as_ref().filter(|route| !route.talker.is_empty()) {
            Some(route) => talker::forward_talker_q8_masked_with_checkpoint(
                &self.talker_config,
                &self.talker_weights,
                &route.talker,
                rotary,
                mask,
                &mut utterance.pending_hidden,
                1,
                &mut self.kv,
                Some(&mut utterance.pending_logits),
                route.mode,
                &mut self.talker_decode_scratch,
                checkpoint,
            ),
            None => talker::forward_talker_masked_with_checkpoint(
                &self.talker_config,
                &self.talker_weights,
                rotary,
                mask,
                &mut utterance.pending_hidden,
                1,
                &mut self.kv,
                Some(&mut utterance.pending_logits),
                checkpoint,
            ),
        }
    }

    fn publish_generated_frame(&mut self, feedback: PreparedFrameFeedback) -> FrameStep {
        let SelectedFrame {
            primary,
            frame_index,
            entry_logits_hash,
        } = feedback.selected;
        let codes = feedback.codes;
        let utterance = self
            .utterance
            .as_mut()
            .expect("selected frame has an utterance");
        self.timings.frames += 1;

        utterance.next_position += 1;
        utterance.frames_emitted += 1;
        utterance.group_zero_history.push(primary);
        if taps_active() {
            tap_emit(&format!(
                "ftts-tap f={frame_index} pl={entry_logits_hash:016x} p={primary} \
                 r={:016x} nh={:016x} nl={:016x}",
                tap_hash_u32(&codes),
                tap_hash_f32(&utterance.pending_hidden),
                tap_hash_f32(&utterance.pending_logits),
            ));
        }
        FrameStep::Frame(CodeFrame { codes })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::microdecoder::{LayerWeights, RESIDUAL_DEPTHS};
    use crate::prompt::CloneMode;
    use crate::talker::{TALKER_LAYER_COUNT, TalkerLayerWeights};
    use ftts_core::{NormalizationMode, NormalizationTrace};

    #[test]
    fn artifact_row_fusion_preserves_signed_bytes_and_scale_bits() {
        let first_scales = [f32::from_bits(1).to_le_bytes(), 0.25_f32.to_le_bytes()];
        let second_scales = [MAX_FINITE_Q8_SCALE.to_le_bytes()];
        let first = ArtifactQ8Rows {
            data: &[0x80, 0xff, 0x00, 0x7f],
            scales: &first_scales,
            width: 2,
        };
        let second = ArtifactQ8Rows {
            data: &[0x81, 0x01],
            scales: &second_scales,
            width: 2,
        };
        let fused = materialize_q8_rows(&[first, second]).unwrap();
        assert_eq!((fused.n, fused.k), (3, 2));
        assert_eq!(fused.data, [-128, -1, 0, 127, -127, 1]);
        assert_eq!(
            fused.scales.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            [1, 0.25_f32.to_bits(), MAX_FINITE_Q8_SCALE.to_bits()]
        );
    }

    #[test]
    fn int8_process_configuration_parses_once_shared_route_semantics() {
        let default = int8_configuration_from_values(true, None, None);
        assert!(default.route_enabled);
        assert!(default.artifact_q8_enabled);
        assert_eq!(default.scope, Int8Scope::Both);

        let talker_only = int8_configuration_from_values(true, Some("0"), Some("talker"));
        assert!(!talker_only.artifact_q8_enabled);
        assert_eq!(talker_only.scope.armed_stacks(), (true, false));

        let micro_only = int8_configuration_from_values(false, Some("false"), Some("micro"));
        assert!(!micro_only.route_enabled);
        assert_eq!(micro_only.scope.armed_stacks(), (false, true));
    }

    #[test]
    fn q8_scale_validation_keeps_the_full_signed_byte_domain_finite() {
        assert!(q8_scale_is_executable(MAX_FINITE_Q8_SCALE));
        assert!((f32::from(i8::MIN) * MAX_FINITE_Q8_SCALE).is_finite());
        assert!(!q8_scale_is_executable(f32::MAX / 127.0));
        assert!(!q8_scale_is_executable(f32::NAN));
        assert!(!q8_scale_is_executable(0.0));
    }

    /// The feedback sum must be BIT-identical whether the fifteen per-depth tables are
    /// widened f32 or artifact-native Q8 dequantized on demand — elision (bead
    /// frankentts-x7bt) is a memory decision, never a numerics one. Pins the exact
    /// scale-multiply contract both consumers share.
    #[test]
    fn feedback_sum_is_bit_identical_across_widened_and_q8_tables() {
        let hidden = 64_usize;
        let codes: Vec<u32> = (0..CODE_GROUP_COUNT)
            .map(|depth| u32::try_from((depth * 197 + 13) % RESIDUAL_VOCAB).expect("in vocab"))
            .collect();
        // Source rows only seed the quantizer; both arms below read the STORED bytes,
        // exactly like the real pipeline: hydration widens dequant(artifact Q8) once,
        // elision dequantizes per gather.
        let seeds: Vec<Vec<f32>> = (0..CODE_GROUP_COUNT - 1)
            .map(|depth| {
                (0..RESIDUAL_VOCAB * hidden)
                    .map(|index| {
                        ((index as i64 * (depth as i64 + 3) + 7) % 991) as f32 / 31.0 - 16.0
                    })
                    .collect()
            })
            .collect();
        let q8_tables: Vec<ftts_kernels::int8::QuantizedMatrix> = seeds
            .iter()
            .map(|table| {
                ftts_kernels::int8::QuantizedMatrix::quantize(table, RESIDUAL_VOCAB, hidden)
            })
            .collect();
        // What non-elided hydration would hold: full dequantize of the stored bytes.
        let hydrated: Vec<Vec<f32>> = q8_tables
            .iter()
            .map(|matrix| {
                matrix
                    .data
                    .chunks_exact(hidden)
                    .zip(matrix.scales.iter())
                    .flat_map(|(row, scale)| row.iter().map(move |value| *value as f32 * scale))
                    .collect()
            })
            .collect();

        let talker_codec = vec![0.5_f32; PRIMARY_CODE_VOCAB_SIZE * hidden];
        let tts_pad = vec![-0.25_f32; hidden];

        // Widened arm: slices straight off the hydrated rows.
        let mut widened_rows: Vec<&[f32]> = Vec::with_capacity(CODE_GROUP_COUNT);
        for (depth, &code) in codes.iter().enumerate() {
            let table: &[f32] = if depth == 0 {
                &talker_codec
            } else {
                &hydrated[depth - 1]
            };
            widened_rows.push(&table[code as usize * hidden..(code as usize + 1) * hidden]);
        }
        let mut widened_sum = vec![0.0_f32; hidden];
        crate::talker::form_frame_input(&widened_rows, None, &tts_pad, &mut widened_sum);

        let widened = FeedbackTables {
            talker_codec: &talker_codec,
            residual: FeedbackResidual::Widened(hydrated.iter().map(Vec::as_slice).collect()),
        };
        let q8 = FeedbackTables {
            talker_codec: &talker_codec,
            residual: FeedbackResidual::Quantized(&q8_tables),
        };
        let expected_tap: Vec<f32> = widened_rows
            .iter()
            .flat_map(|row| row.iter().copied())
            .collect();
        let mut row_scratch = Vec::new();
        for tables in [&widened, &q8] {
            let mut tapped = Vec::new();
            let mut output = tts_pad.clone();
            tables.add_to_frame(&codes, &mut output, &mut row_scratch, Some(&mut tapped));
            assert_eq!(tapped, expected_tap);
            assert!(
                output
                    .iter()
                    .zip(&widened_sum)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            // Warm feedback gathering and accumulation use no heap allocations
            // when seam taps are disabled, including the native Q8 route.
            let (_, allocations) = ftts_kernels::test_alloc::CountingAlloc::with_counting(|| {
                output.copy_from_slice(&tts_pad);
                tables.add_to_frame(&codes, &mut output, &mut row_scratch, None);
            });
            assert_eq!(allocations, 0);
            assert!(
                output
                    .iter()
                    .zip(&widened_sum)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }

    /// Tiny but structurally complete geometry: talker width 8 with the mandatory 28 layers and
    /// the hardcoded 3072/2048 vocabularies, microdecoder width 8 with 2 layers.
    const HIDDEN: usize = 8;

    fn talker_config() -> TalkerConfig {
        TalkerConfig {
            hidden_size: HIDDEN,
            intermediate_size: 4,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            rms_norm_eps: 1e-6,
            qk_norm_eps: 1e-6,
        }
    }

    fn microdecoder_config() -> MicrodecoderConfig {
        MicrodecoderConfig {
            hidden_size: HIDDEN,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 4,
            intermediate_size: 16,
            rope_theta: 1.0e6,
            rms_eps: 1e-6,
        }
    }

    /// Owns every tensor the generator borrows. Zeroed projections make each transformer layer an
    /// identity over the residual stream, so the test controls outputs through the heads alone.
    struct TinyWeights {
        norm: Vec<f32>,
        talker_q: Vec<f32>,
        talker_kv: Vec<f32>,
        head_norm: Vec<f32>,
        talker_o: Vec<f32>,
        talker_mlp: Vec<f32>,
        talker_down: Vec<f32>,
        codec_head: Vec<f32>,
        micro_q: Vec<f32>,
        micro_kv: Vec<f32>,
        micro_o: Vec<f32>,
        micro_mlp: Vec<f32>,
        micro_down: Vec<f32>,
        talker_codec_embedding: Vec<f32>,
        residual_feedback: Vec<Vec<f32>>,
        micro_residual_embeddings: Vec<Vec<f32>>,
        micro_heads: Vec<Vec<f32>>,
        text_table: Vec<f32>,
        text_fc1: Vec<f32>,
        text_fc1_bias: Vec<f32>,
        text_fc2: Vec<f32>,
        text_fc2_bias: Vec<f32>,
    }

    impl TinyWeights {
        fn new(eos_logit: f32) -> Box<Self> {
            let talker = talker_config();
            let micro = microdecoder_config();
            let mut codec_head = vec![0.0_f32; PRIMARY_CODE_VOCAB_SIZE * HIDDEN];
            if eos_logit != 0.0 {
                let row = CODEC_EOS_TOKEN_ID as usize * HIDDEN;
                codec_head[row..row + HIDDEN].fill(eos_logit);
            }
            Box::new(Self {
                norm: vec![1.0; HIDDEN],
                talker_q: vec![0.0; talker.query_width() * HIDDEN],
                talker_kv: vec![0.0; talker.kv_width() * HIDDEN],
                head_norm: vec![1.0; talker.head_dim],
                talker_o: vec![0.0; HIDDEN * talker.query_width()],
                talker_mlp: vec![0.0; talker.intermediate_size * HIDDEN],
                talker_down: vec![0.0; HIDDEN * talker.intermediate_size],
                codec_head,
                micro_q: vec![0.0; micro.q_width() * HIDDEN],
                micro_kv: vec![0.0; micro.kv_width() * HIDDEN],
                micro_o: vec![0.0; HIDDEN * micro.q_width()],
                micro_mlp: vec![0.0; micro.intermediate_size * HIDDEN],
                micro_down: vec![0.0; HIDDEN * micro.intermediate_size],
                talker_codec_embedding: vec![0.0; PRIMARY_CODE_VOCAB_SIZE * HIDDEN],
                residual_feedback: vec![vec![0.0; RESIDUAL_VOCAB * HIDDEN]; CODE_GROUP_COUNT - 1],
                micro_residual_embeddings: vec![
                    vec![0.0; RESIDUAL_VOCAB * HIDDEN];
                    RESIDUAL_DEPTHS - 1
                ],
                micro_heads: vec![vec![0.0; RESIDUAL_VOCAB * HIDDEN]; RESIDUAL_DEPTHS],
                text_table: (0..4 * 4).map(|v| 0.01 * v as f32).collect(),
                text_fc1: vec![0.1; 4 * 4],
                text_fc1_bias: vec![0.0; 4],
                text_fc2: vec![0.1; HIDDEN * 4],
                text_fc2_bias: vec![0.5; HIDDEN],
            })
        }

        fn talker_layer(&self) -> TalkerLayerWeights<'_> {
            TalkerLayerWeights {
                input_layernorm: &self.norm,
                q_proj: &self.talker_q,
                k_proj: &self.talker_kv,
                v_proj: &self.talker_kv,
                q_norm: &self.head_norm,
                k_norm: &self.head_norm,
                o_proj: &self.talker_o,
                post_attention_layernorm: &self.norm,
                gate_proj: &self.talker_mlp,
                up_proj: &self.talker_mlp,
                down_proj: &self.talker_down,
            }
        }

        fn micro_layer(&self) -> LayerWeights<'_> {
            LayerWeights {
                input_norm: &self.norm,
                q_proj: &self.micro_q,
                k_proj: &self.micro_kv,
                v_proj: &self.micro_kv,
                q_norm: &self.head_norm,
                k_norm: &self.head_norm,
                o_proj: &self.micro_o,
                post_attention_norm: &self.norm,
                gate_proj: &self.micro_mlp,
                up_proj: &self.micro_mlp,
                down_proj: &self.micro_down,
            }
        }
    }

    fn header() -> PromptHeader {
        PromptHeader {
            language: SynthesisLanguage::English,
            role: vec![vec![0.5; HIDDEN]; 3],
            codec_prefill: vec![vec![0.25; HIDDEN]; 3],
            tts_bos: vec![0.5; HIDDEN],
            tts_pad: vec![0.5; HIDDEN],
        }
    }

    fn generator<'w>(
        weights: &'w TinyWeights,
        micro_layers: &'w [LayerWeights<'w>],
        micro_residual: &'w [&'w [f32]],
        micro_heads: &'w [&'w [f32]],
        residual_feedback: Vec<&'w [f32]>,
        seed: u64,
        mode: SamplingMode,
    ) -> QwenGenerator<'w> {
        QwenGenerator::new(QwenGeneratorConfig {
            talker_config: talker_config(),
            talker_weights: TalkerWeights {
                layers: vec![weights.talker_layer(); TALKER_LAYER_COUNT],
                final_norm: &weights.norm,
                codec_head: &weights.codec_head,
            },
            text: TextEmbeddingWeights {
                table: &weights.text_table,
                gathered: &[0, 1, 2, 3],
                embed_width: 4,
                fc1_weight: &weights.text_fc1,
                fc1_bias: &weights.text_fc1_bias,
                fc2_weight: &weights.text_fc2,
                fc2_bias: &weights.text_fc2_bias,
            },
            cold_rows: None,
            feedback: FeedbackTables {
                talker_codec: &weights.talker_codec_embedding,
                residual: crate::generate::FeedbackResidual::Widened(residual_feedback),
            },
            microdecoder_config: microdecoder_config(),
            microdecoder_weights: MicrodecoderWeights {
                layers: micro_layers,
                talker_codec_embedding: &weights.talker_codec_embedding,
                residual_embeddings: crate::microdecoder::ResidualEmbeddings::Widened(
                    micro_residual.to_vec(),
                ),
                heads: micro_heads,
                final_norm: &weights.norm,
            },
            prompt_mode: PromptMode {
                clone_mode: CloneMode::XVector,
                non_streaming_mode: false,
            },
            header: header(),
            tts_eos: vec![0.5; HIDDEN],
            reference: None,
            sampling_mode: mode,
            seed,
        })
    }

    fn prepared(body: &[u32]) -> PreparedText {
        let mut ids = vec![151_644, 77_091, 198];
        ids.extend_from_slice(body);
        ids.extend_from_slice(&[151_645, 198, 151_644, 77_091, 198]);
        PreparedText::new(
            ids,
            NormalizationTrace {
                mode: NormalizationMode::Verbatim,
                unicode_version: "16.0".to_owned(),
                changes: Vec::new(),
            },
        )
    }

    fn drive(
        weights: &TinyWeights,
        seed: u64,
        mode: SamplingMode,
        max_frames: usize,
    ) -> Vec<CodeFrame> {
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let residual_feedback: Vec<&[f32]> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();
        let mut generator = generator(
            weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback,
            seed,
            mode,
        );
        generator
            .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
            .expect("valid tiny prompt");
        let mut frames = Vec::new();
        for _ in 0..max_frames {
            match generator.next_frame().expect("frame generation succeeds") {
                FrameStep::Frame(frame) => frames.push(frame),
                FrameStep::Finished => break,
                FrameStep::AwaitingText => panic!("fresh utterance must never await text"),
            }
        }
        frames
    }

    fn shared_batch_weights() -> Box<TinyWeights> {
        let mut weights = TinyWeights::new(0.0);
        let mut state = 73_u32;
        let mut fill = |values: &mut [f32], amplitude: f32| {
            for value in values {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *value = ((state >> 8) as f32 / 16_777_216.0 - 0.5) * amplitude;
            }
        };
        // Nonzero projections make independent KV histories observable, instead
        // of testing batching only through identity layers and all-tied heads.
        for matrix in [
            &mut weights.talker_q,
            &mut weights.talker_kv,
            &mut weights.talker_o,
            &mut weights.talker_mlp,
            &mut weights.talker_down,
            &mut weights.micro_q,
            &mut weights.micro_kv,
            &mut weights.micro_o,
            &mut weights.micro_mlp,
            &mut weights.micro_down,
        ] {
            fill(matrix, 0.1);
        }
        fill(&mut weights.talker_codec_embedding, 0.3);
        fill(&mut weights.codec_head, 0.4);
        for table in &mut weights.residual_feedback {
            fill(table, 0.3);
        }
        for table in &mut weights.micro_residual_embeddings {
            fill(table, 0.3);
        }
        for head in &mut weights.micro_heads {
            fill(head, 0.4);
        }
        weights
    }

    fn shared_batch_route(weights: &TinyWeights) -> std::sync::Arc<Int8Route> {
        let tiers = ftts_kernels::int8::Int8Tier::available();
        std::sync::Arc::new(Int8Route {
            talker: (0..TALKER_LAYER_COUNT)
                .map(|_| TalkerLayerQuant::quantize(&talker_config(), &weights.talker_layer()))
                .collect(),
            micro: (0..microdecoder_config().num_layers)
                .map(|_| MicroLayerQuant::quantize(&microdecoder_config(), &weights.micro_layer()))
                .collect(),
            micro_heads: weights
                .micro_heads
                .iter()
                .map(|head| {
                    ftts_kernels::int8::QuantizedMatrix::quantize(head, RESIDUAL_VOCAB, HIDDEN)
                })
                .collect(),
            mode: QuantLinearMode::W8A8(ftts_kernels::int8::KernelPlanV0 {
                decode_gemv: ftts_kernels::int8::Int8Tier::Scalar,
                batch_gemm: *tiers.last().expect("scalar is available"),
            }),
        })
    }

    fn shared_batch_generator<'w>(
        weights: &'w TinyWeights,
        layers: &'w [LayerWeights<'w>],
        residual: &'w [&'w [f32]],
        heads: &'w [&'w [f32]],
        route: &std::sync::Arc<Int8Route>,
        seed: u64,
        sampling: SamplingMode,
    ) -> QwenGenerator<'w> {
        let feedback = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();
        let mut generator = generator(weights, layers, residual, heads, feedback, seed, sampling);
        // Explicit route ownership makes this test independent of FTTS_INT8 and
        // ensures the cohort sees one actual shared weight pack.
        generator.int8 = Some(std::sync::Arc::clone(route));
        generator
    }

    fn drive_shared_batch(
        generators: &mut [QwenGenerator<'_>],
    ) -> Vec<Result<FrameStep, GenerationError>> {
        let mut outputs =
            vec![Err(GenerationError::new("test row was not replaced")); generators.len()];
        let mut rows: Vec<_> = generators.iter_mut().collect();
        QwenGenerator::next_frames(&mut rows, &mut outputs);
        outputs
    }

    fn drive_shared_batch_with_checkpoints(
        generators: &mut [QwenGenerator<'_>],
        checkpoints: &[&dyn Fn() -> Result<(), EngineError>],
    ) -> Vec<Result<FrameStep, EngineError>> {
        let mut outputs = vec![
            Err(EngineError::Generation(GenerationError::new(
                "test row was not replaced",
            )));
            generators.len()
        ];
        let mut rows: Vec<_> = generators.iter_mut().collect();
        let checkpoints: Vec<_> = checkpoints
            .iter()
            .map(|checkpoint| ftts_core::WorkCheckpoint::untracked(*checkpoint))
            .collect();
        QwenGenerator::next_frames_with_checkpoints(&mut rows, &checkpoints, &mut outputs);
        outputs
    }

    fn assert_shared_batch_state(
        actual: &QwenGenerator<'_>,
        expected: &QwenGenerator<'_>,
        label: &str,
    ) {
        assert_eq!(actual.kv, expected.kv, "{label}: talker KV");
        assert_eq!(
            actual.microdecoder_codes, expected.microdecoder_codes,
            "{label}: residual codes"
        );
        assert_eq!(
            actual.timings.frames, expected.timings.frames,
            "{label}: frames"
        );
        match (&actual.utterance, &expected.utterance) {
            (None, None) => {}
            (Some(actual), Some(expected)) => {
                for (name, actual, expected) in [
                    ("hidden", &actual.pending_hidden, &expected.pending_hidden),
                    ("logits", &actual.pending_logits, &expected.pending_logits),
                ] {
                    assert_eq!(actual.len(), expected.len(), "{label}: {name} shape");
                    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                        assert_eq!(
                            actual.to_bits(),
                            expected.to_bits(),
                            "{label}: {name} element {index}"
                        );
                    }
                }
                assert_eq!(actual.trailing_text_hidden, expected.trailing_text_hidden);
                assert_eq!(actual.next_position, expected.next_position);
                assert_eq!(actual.frames_emitted, expected.frames_emitted);
                assert_eq!(actual.group_zero_history, expected.group_zero_history);
                assert_eq!(actual.finished, expected.finished);
                assert_eq!(actual.continuation, expected.continuation);
                assert_eq!(actual.text_finished, expected.text_finished);
                assert_eq!(actual.icl_append_budget, expected.icl_append_budget);
            }
            _ => panic!("{label}: utterance presence differs"),
        }
    }

    #[test]
    fn warmed_production_q8_frame_allocates_only_its_returned_codes() {
        let weights = shared_batch_weights();
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let mut route = shared_batch_route(&weights);
        for mode in [route.mode, QuantLinearMode::W8A16] {
            std::sync::Arc::get_mut(&mut route).unwrap().mode = mode;
            let mut generator = shared_batch_generator(
                &weights,
                &layers,
                &residual,
                &heads,
                &route,
                42,
                SamplingMode::Production,
            );
            generator
                .begin_with_prefill(&[0.25; HIDDEN], 1, Vec::new())
                .unwrap();
            // Five frames warm the kernels and leave room in the growing KV
            // caches, mask, and group-zero history for the next two frames.
            for _ in 0..5 {
                assert!(matches!(
                    generator.next_frame().unwrap(),
                    FrameStep::Frame(_)
                ));
            }
            for _ in 0..2 {
                let (step, allocations) =
                    ftts_kernels::test_alloc::CountingAlloc::with_counting(|| {
                        generator.next_frame_with_checkpoint(&|| Ok(())).unwrap()
                    });
                let FrameStep::Frame(frame) = step else {
                    panic!("expected a generated frame")
                };
                assert_eq!(frame.codes.len(), CODE_GROUP_COUNT);
                if !taps_active() && !microdecoder::spec_probe_enabled() {
                    assert_eq!(allocations, 1, "{mode:?}: the caller owns the code vector");
                }
            }
        }
    }

    #[test]
    fn long_prefill_matches_single_pass_kv_logits_and_seeded_continuation() {
        let weights = shared_batch_weights();
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let mut route = shared_batch_route(&weights);
        for mode in [None, Some(route.mode), Some(QuantLinearMode::W8A16)] {
            if let Some(mode) = mode {
                std::sync::Arc::get_mut(&mut route).unwrap().mode = mode;
            }
            let make = || {
                let mut generator = shared_batch_generator(
                    &weights,
                    &layers,
                    &residual,
                    &heads,
                    &route,
                    42,
                    SamplingMode::Production,
                );
                if mode.is_none() {
                    generator.int8 = None;
                }
                generator
            };
            let mut blocked = make();
            let mut whole = make();
            // An uneven final block exercises the batch-to-singleton GEMM switch.
            let rows = PREFILL_BLOCK_ROWS * 2 + 1;
            let prompt: Vec<f32> = (0..rows * HIDDEN)
                .map(|i| ((i * 13 + i / 7) % 41) as f32 / 20.0 - 1.0)
                .collect();
            let mut reference = prompt.clone();
            let mut logits = vec![0.0; PRIMARY_CODE_VOCAB_SIZE];
            whole
                .run_prefill_block(
                    &mut reference,
                    Some(&mut logits),
                    &mut talker::TalkerQ8Scratch::default(),
                    &|| Ok(()),
                )
                .unwrap();
            whole.park_prefill(&reference, logits, Vec::new(), rows);
            blocked
                .begin_with_prefill(&prompt, rows, Vec::new())
                .unwrap();
            assert_shared_batch_state(&blocked, &whole, "blocked prefill");
            for _ in 0..3 {
                assert_eq!(blocked.next_frame().unwrap(), whole.next_frame().unwrap());
                assert_shared_batch_state(&blocked, &whole, "after blocked prefill");
            }
        }
    }

    #[test]
    fn interrupted_prefill_discards_partial_kv_and_retries_bit_exactly() {
        microdecoder::set_spec_mtp_override(Some(false));
        let weights = shared_batch_weights();
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let route = shared_batch_route(&weights);
        let text = prepared(&[1, 2, 1, 3]);
        for quantized in [false, true] {
            for icl in [false, true] {
                let make = || {
                    let mut generator = shared_batch_generator(
                        &weights,
                        &layers,
                        &residual,
                        &heads,
                        &route,
                        42,
                        SamplingMode::Production,
                    );
                    if !quantized {
                        generator.int8 = None;
                    }
                    if icl {
                        generator.prompt_mode = PromptMode::STREAMING_ICL;
                        generator.reference = Some(ReferencePrompt {
                            wrapped_ids: vec![151_644, 77_091, 198, 1, 2, 151_645, 198],
                            codec: vec![vec![0.25; HIDDEN]; 3],
                        });
                    }
                    generator
                };
                let mode = if icl {
                    UtteranceStart::Continuation
                } else {
                    UtteranceStart::Fresh
                };
                let calls = std::cell::Cell::new(0);
                make()
                    .begin_utterance_with_checkpoint(&text, mode, &|| {
                        calls.set(calls.get() + 1);
                        Ok(())
                    })
                    .unwrap();
                let total = calls.get();
                assert!(total > TALKER_LAYER_COUNT + 4);
                // These include the first check, partial-layer KV, the completed
                // layer stack before its head, and the final check after parking.
                for stop_at in [
                    1,
                    total - TALKER_LAYER_COUNT,
                    total - TALKER_LAYER_COUNT / 2,
                    total - 3,
                    total,
                ] {
                    for error in [
                        EngineError::Cancelled,
                        EngineError::BudgetExceeded(ftts_core::EngineStage::Synthesis),
                    ] {
                        let calls = std::cell::Cell::new(0);
                        let mut interrupted = make();
                        let actual = interrupted
                            .begin_utterance_with_checkpoint(&text, mode, &|| {
                                let next = calls.get() + 1;
                                calls.set(next);
                                if next == stop_at {
                                    Err(error.clone())
                                } else {
                                    Ok(())
                                }
                            })
                            .unwrap_err();
                        assert_eq!(actual, error);
                        assert_eq!(calls.get(), stop_at, "no work after interruption");
                        assert!(interrupted.kv.is_empty(), "all KV layers must be cleared");
                        assert!(interrupted.utterance.is_none());
                        assert!(interrupted.next_frame().is_err());

                        interrupted
                            .begin_utterance_with_checkpoint(&text, mode, &|| Ok(()))
                            .unwrap();
                        let mut expected = make();
                        expected.begin_utterance(&text, mode).unwrap();
                        assert_shared_batch_state(&interrupted, &expected, "retried prefill");
                        for frame in 0..3 {
                            assert_eq!(
                                interrupted.next_frame().unwrap(),
                                expected.next_frame().unwrap(),
                                "Q8={quantized}, ICL={icl}, checkpoint={stop_at}, frame={frame}"
                            );
                            assert_shared_batch_state(
                                &interrupted,
                                &expected,
                                "retried frame state",
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn checked_prefill_preserves_prior_state_on_preflight_input_refusal() {
        let weights = shared_batch_weights();
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let route = shared_batch_route(&weights);
        let mut generator = shared_batch_generator(
            &weights,
            &layers,
            &residual,
            &heads,
            &route,
            42,
            SamplingMode::CanonicalGreedy,
        );
        generator
            .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
            .unwrap();
        let mut expected = shared_batch_generator(
            &weights,
            &layers,
            &residual,
            &heads,
            &route,
            42,
            SamplingMode::CanonicalGreedy,
        );
        expected
            .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
            .unwrap();
        let mut malformed = prepared(&[1, 2]);
        malformed.token_ids.clear();
        let error = generator
            .begin_utterance_with_checkpoint(&malformed, UtteranceStart::Fresh, &|| Ok(()))
            .unwrap_err();
        assert!(matches!(error, EngineError::Generation(_)));
        assert_shared_batch_state(&generator, &expected, "preflight refusal");

        // A cancelled start has different semantics: it must invalidate parked state.
        assert_eq!(
            generator.begin_utterance_with_checkpoint(
                &prepared(&[1, 2]),
                UtteranceStart::Fresh,
                &|| Err(EngineError::Cancelled),
            ),
            Err(EngineError::Cancelled)
        );
        assert!(generator.kv.is_empty());
        assert!(generator.utterance.is_none());
    }

    #[test]
    fn shared_prefix_suffix_cancellation_never_publishes_or_retains_partial_state() {
        microdecoder::set_spec_mtp_override(Some(false));
        let weights = shared_batch_weights();
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let route = shared_batch_route(&weights);
        for quantized in [false, true] {
            let make = || {
                let mut generator = shared_batch_generator(
                    &weights,
                    &layers,
                    &residual,
                    &heads,
                    &route,
                    42,
                    SamplingMode::Production,
                );
                if !quantized {
                    generator.int8 = None;
                }
                generator
            };
            let projected = make().project_text_ids(&[1, 2]).unwrap();
            let snapshot = make()
                .begin_xvector_with_shared_prefix(&projected, UtteranceStart::Fresh, 4, None)
                .unwrap()
                .unwrap();
            let original_prefix_kv = snapshot.kv.clone();
            for cached in [false, true] {
                let prefix = cached.then_some(&snapshot);
                let calls = std::cell::Cell::new(0);
                make()
                    .begin_xvector_with_shared_prefix_with_checkpoint(
                        &projected,
                        UtteranceStart::Fresh,
                        4,
                        prefix,
                        &|| {
                            calls.set(calls.get() + 1);
                            Ok(())
                        },
                    )
                    .unwrap();
                let total = calls.get();
                for stop_at in [total - TALKER_LAYER_COUNT / 2, total] {
                    let mut interrupted = make();
                    let calls = std::cell::Cell::new(0);
                    let result = interrupted.begin_xvector_with_shared_prefix_with_checkpoint(
                        &projected,
                        UtteranceStart::Fresh,
                        4,
                        prefix,
                        &|| {
                            let next = calls.get() + 1;
                            calls.set(next);
                            if next == stop_at {
                                Err(EngineError::Cancelled)
                            } else {
                                Ok(())
                            }
                        },
                    );
                    let Err(error) = result else {
                        panic!("cancelled suffix must not return a publishable prefix");
                    };
                    assert_eq!(error, EngineError::Cancelled);
                    assert_eq!(calls.get(), stop_at);
                    assert!(interrupted.kv.is_empty());
                    assert!(interrupted.utterance.is_none());
                    assert_eq!(snapshot.kv, original_prefix_kv, "shared input is immutable");

                    let recovered = interrupted
                        .begin_xvector_with_shared_prefix_with_checkpoint(
                            &projected,
                            UtteranceStart::Fresh,
                            4,
                            prefix,
                            &|| Ok(()),
                        )
                        .unwrap();
                    assert_eq!(recovered.is_some(), !cached);
                    let mut expected = make();
                    expected
                        .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
                        .unwrap();
                    assert_shared_batch_state(&interrupted, &expected, "shared prefix retry");
                    for _ in 0..3 {
                        assert_eq!(
                            interrupted.next_frame().unwrap(),
                            expected.next_frame().unwrap()
                        );
                    }
                    assert_shared_batch_state(
                        &interrupted,
                        &expected,
                        "shared prefix retry frames",
                    );
                }
            }
        }
    }

    #[test]
    fn checked_shared_batch_interruptions_preserve_peer_tokens_state_and_rng() {
        microdecoder::set_spec_mtp_override(Some(false));
        let weights = shared_batch_weights();
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let route = shared_batch_route(&weights);
        let other_route = shared_batch_route(&weights);

        for interleaved in [false, true] {
            let count = if interleaved { 5 } else { 3 };
            let make = || {
                (0..count)
                    .map(|row| {
                        // Interleaving two weight packs tests the mapping from
                        // compacted layer rows through cohort indices to callers.
                        let row_route = if interleaved && row % 2 == 1 {
                            &other_route
                        } else {
                            &route
                        };
                        let mut generator = shared_batch_generator(
                            &weights,
                            &layers,
                            &residual,
                            &heads,
                            row_route,
                            100 + row as u64,
                            SamplingMode::Production,
                        );
                        let positions = row + 1;
                        generator
                            .begin_with_prefill(
                                &vec![0.25 + row as f32 * 0.03; positions * HIDDEN],
                                positions,
                                vec![vec![0.5; HIDDEN]; 4],
                            )
                            .unwrap();
                        generator.utterance.as_mut().unwrap().pending_logits
                            [CODEC_EOS_TOKEN_ID as usize] = f32::NEG_INFINITY;
                        generator
                    })
                    .collect::<Vec<_>>()
            };

            let calls: Vec<_> = (0..count).map(|_| std::cell::Cell::new(0_usize)).collect();
            let counters: Vec<_> = calls
                .iter()
                .map(|calls| {
                    move || {
                        calls.set(calls.get() + 1);
                        Ok(())
                    }
                })
                .collect();
            let checkpoints: Vec<&dyn Fn() -> Result<(), EngineError>> = counters
                .iter()
                .map(|check| check as &dyn Fn() -> Result<(), EngineError>)
                .collect();
            assert!(
                drive_shared_batch_with_checkpoints(&mut make(), &checkpoints)
                    .iter()
                    .all(|result| matches!(result, Ok(FrameStep::Frame(_))))
            );
            let cancelled_rows = if interleaved { [0, 2, 4] } else { [0, 1, 2] };
            for cancelled_row in cancelled_rows {
                let total = calls[cancelled_row].get();
                assert!(total > TALKER_LAYER_COUNT + 10);
                // Cover admission, residual layers, later residual depths,
                // partially appended talker KV, the final head, and publication.
                for stop_at in [
                    1,
                    5,
                    total / 2,
                    total - TALKER_LAYER_COUNT / 2,
                    total - 2,
                    total,
                ] {
                    for error in [
                        EngineError::Cancelled,
                        EngineError::BudgetExceeded(ftts_core::EngineStage::Synthesis),
                        EngineError::Generation(GenerationError::new("caller checkpoint stopped")),
                    ] {
                        let mut actual = make();
                        let mut expected = make();
                        let calls: Vec<_> =
                            (0..count).map(|_| std::cell::Cell::new(0_usize)).collect();
                        let controls: Vec<_> = calls
                            .iter()
                            .enumerate()
                            .map(|(row, calls)| {
                                let error = error.clone();
                                move || {
                                    calls.set(calls.get() + 1);
                                    if row == cancelled_row && calls.get() == stop_at {
                                        Err(error.clone())
                                    } else {
                                        Ok(())
                                    }
                                }
                            })
                            .collect();
                        let checkpoints: Vec<&dyn Fn() -> Result<(), EngineError>> = controls
                            .iter()
                            .map(|check| check as &dyn Fn() -> Result<(), EngineError>)
                            .collect();
                        let expected_steps: Vec<_> = expected
                            .iter_mut()
                            .map(|generator| {
                                generator.next_frame().map_err(EngineError::Generation)
                            })
                            .collect();
                        let outputs =
                            drive_shared_batch_with_checkpoints(&mut actual, &checkpoints);
                        assert_eq!(outputs[cancelled_row], Err(error));
                        assert_eq!(calls[cancelled_row].get(), stop_at);
                        let interrupted = &actual[cancelled_row];
                        assert!(interrupted.utterance.is_none());
                        assert!(interrupted.kv.is_empty());
                        assert!(interrupted.microdecoder_codes.is_empty());
                        assert_eq!(
                            interrupted.timings.frames, 0,
                            "no partial frame publication"
                        );

                        for row in 0..count {
                            if row == cancelled_row {
                                continue;
                            }
                            assert_eq!(outputs[row], expected_steps[row]);
                            assert_shared_batch_state(
                                &actual[row],
                                &expected[row],
                                "surviving row",
                            );
                            assert!(actual[row].timings.batched_microdecoder_frames > 0);
                            assert!(actual[row].timings.batched_talker_frames > 0);
                            // Subsequent tokens expose an accidental extra primary
                            // draw or a sampler reassigned by row compaction.
                            for _ in 0..2 {
                                assert_eq!(actual[row].next_frame(), expected[row].next_frame());
                                assert_shared_batch_state(
                                    &actual[row],
                                    &expected[row],
                                    "surviving continuation",
                                );
                            }
                        }
                        actual[cancelled_row]
                            .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
                            .unwrap();
                        assert!(actual[cancelled_row].next_frame().is_ok());
                    }
                }
            }

            // Removing consecutive active rows in one residual-layer sweep must
            // leave the final survivor on its own sampler and selected primary.
            let mut actual = make();
            let mut expected = make();
            let calls: Vec<_> = (0..count).map(|_| std::cell::Cell::new(0_usize)).collect();
            let controls: Vec<_> = calls
                .iter()
                .enumerate()
                .map(|(row, calls)| {
                    move || {
                        calls.set(calls.get() + 1);
                        if calls.get() == 5 && row == cancelled_rows[0] {
                            Err(EngineError::Cancelled)
                        } else if calls.get() == 5 && row == cancelled_rows[1] {
                            Err(EngineError::BudgetExceeded(
                                ftts_core::EngineStage::Synthesis,
                            ))
                        } else {
                            Ok(())
                        }
                    }
                })
                .collect();
            let checkpoints: Vec<&dyn Fn() -> Result<(), EngineError>> = controls
                .iter()
                .map(|check| check as &dyn Fn() -> Result<(), EngineError>)
                .collect();
            let outputs = drive_shared_batch_with_checkpoints(&mut actual, &checkpoints);
            assert_eq!(outputs[cancelled_rows[0]], Err(EngineError::Cancelled));
            assert_eq!(
                outputs[cancelled_rows[1]],
                Err(EngineError::BudgetExceeded(
                    ftts_core::EngineStage::Synthesis
                ))
            );
            for row in 0..count {
                if cancelled_rows[..2].contains(&row) {
                    assert!(actual[row].utterance.is_none());
                    assert!(actual[row].kv.is_empty());
                    assert!(actual[row].microdecoder_codes.is_empty());
                    assert_eq!(calls[row].get(), 5);
                } else {
                    assert_eq!(
                        outputs[row],
                        expected[row].next_frame().map_err(EngineError::Generation)
                    );
                    assert_shared_batch_state(&actual[row], &expected[row], "last survivor");
                    for _ in 0..2 {
                        assert_eq!(actual[row].next_frame(), expected[row].next_frame());
                        assert_shared_batch_state(
                            &actual[row],
                            &expected[row],
                            "last survivor continuation",
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn shared_model_batch_matches_singleton_tokens_and_state_with_ragged_positions() {
        microdecoder::set_spec_mtp_override(Some(false));
        let weights = shared_batch_weights();
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let route = shared_batch_route(&weights);
        for sampling in [SamplingMode::Production, SamplingMode::CanonicalGreedy] {
            for count in [2, 5, 7] {
                let make = || {
                    (0..count)
                        .map(|row| {
                            let mut generator = shared_batch_generator(
                                &weights,
                                &layers,
                                &residual,
                                &heads,
                                &route,
                                100 + row as u64,
                                sampling,
                            );
                            let positions = row + 1;
                            generator
                                .begin_with_prefill(
                                    &vec![0.25 + row as f32 * 0.03; positions * HIDDEN],
                                    positions,
                                    vec![vec![0.5; HIDDEN]; 4],
                                )
                                .unwrap();
                            generator
                        })
                        .collect::<Vec<_>>()
                };
                let mut actual = make();
                let mut expected = make();
                for frame in 0..4 {
                    if frame == 2 {
                        actual.reverse();
                        expected.reverse();
                    }
                    let singleton: Vec<_> = expected
                        .iter_mut()
                        .map(FrameGenerator::next_frame)
                        .collect();
                    assert_eq!(
                        drive_shared_batch(&mut actual),
                        singleton,
                        "{sampling:?}, count {count}, frame {frame}"
                    );
                    for (row, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                        assert_shared_batch_state(
                            actual,
                            expected,
                            &format!("{sampling:?}, count {count}, frame {frame}, row {row}"),
                        );
                    }
                }
                assert!(
                    actual
                        .iter()
                        .all(|generator| { generator.timings.batched_microdecoder_frames > 0 }),
                    "the test must execute shared residual projections"
                );
                assert!(
                    actual
                        .iter()
                        .all(|generator| generator.timings.batched_talker_frames > 0),
                    "the test must execute shared talker projections"
                );
                // Compare the next draw as well as past tokens. Extra primary draws
                // can otherwise hide until a later continuation.
                let logits: Vec<_> = (0..RESIDUAL_VOCAB)
                    .map(|token| (token % 17) as f32 * 0.01)
                    .collect();
                for (actual, expected) in actual.iter_mut().zip(&mut expected) {
                    assert_eq!(
                        actual
                            .sampler
                            .select_microdecoder(&logits, SamplingMode::Production),
                        expected
                            .sampler
                            .select_microdecoder(&logits, SamplingMode::Production),
                        "cohort execution must preserve each stream's RNG"
                    );
                }
            }
        }
        microdecoder::set_spec_mtp_override(None);
    }

    #[test]
    fn shared_model_batch_preserves_waiting_eos_and_shrinking_cohorts() {
        let weights = shared_batch_weights();
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let route = shared_batch_route(&weights);
        let make = || {
            (0..3)
                .map(|row| {
                    let mut generator = shared_batch_generator(
                        &weights,
                        &layers,
                        &residual,
                        &heads,
                        &route,
                        70 + row as u64,
                        SamplingMode::Production,
                    );
                    if row == 0 {
                        generator
                            .begin_utterance(&prepared(&[1]), UtteranceStart::Continuation)
                            .unwrap();
                    } else {
                        generator
                            .begin_utterance(&prepared(&[1, 2, 3]), UtteranceStart::Fresh)
                            .unwrap();
                    }
                    generator
                })
                .collect::<Vec<_>>()
        };
        let mut actual = make();
        let mut expected = make();
        let stalled_kv = actual[0].kv.clone();
        for _ in 0..crate::sampler::TALKER_MIN_NEW_TOKENS {
            let singleton: Vec<_> = expected
                .iter_mut()
                .map(FrameGenerator::next_frame)
                .collect();
            let batch = drive_shared_batch(&mut actual);
            assert_eq!(batch[0], Ok(FrameStep::AwaitingText));
            assert_eq!(batch, singleton);
            for (actual, expected) in actual.iter().zip(&expected) {
                assert_shared_batch_state(actual, expected, "waiting peer");
            }
        }
        assert_eq!(actual[0].kv, stalled_kv, "waiting must not grow KV");
        assert_eq!(actual[0].timings.frames, 0);
        assert_eq!(actual[0].timings.batched_talker_frames, 0);
        assert!(actual[1].timings.batched_microdecoder_frames > 0);
        assert!(actual[1].timings.batched_talker_frames > 0);
        let before = actual[2].timings.batched_microdecoder_frames;
        let talker_before = actual[2].timings.batched_talker_frames;
        for generator in [&mut actual[1], &mut expected[1]] {
            let utterance = generator.utterance.as_mut().unwrap();
            utterance.pending_logits.fill(f32::NEG_INFINITY);
            utterance.pending_logits[CODEC_EOS_TOKEN_ID as usize] = 0.0;
        }
        let singleton: Vec<_> = expected
            .iter_mut()
            .map(FrameGenerator::next_frame)
            .collect();
        let batch = drive_shared_batch(&mut actual);
        assert_eq!(batch[1], Ok(FrameStep::Finished));
        assert_eq!(batch, singleton);
        assert_eq!(
            actual[2].timings.batched_microdecoder_frames, before,
            "one remaining ready row uses the already-selected singleton continuation"
        );
        assert_eq!(actual[2].timings.batched_talker_frames, talker_before);
        for (actual, expected) in actual.iter().zip(&expected) {
            assert_shared_batch_state(actual, expected, "EOS shrinks cohort");
        }

        // Retire the finished member and resume the previously waiting stream;
        // both survivors retain their own positions, history, and seeded RNG.
        actual.remove(1);
        expected.remove(1);
        for generator in [&mut actual[0], &mut expected[0]] {
            generator.append_text(&prepared(&[2, 3])).unwrap();
        }
        for _ in 0..2 {
            let singleton: Vec<_> = expected
                .iter_mut()
                .map(FrameGenerator::next_frame)
                .collect();
            assert_eq!(drive_shared_batch(&mut actual), singleton);
            for (actual, expected) in actual.iter().zip(&expected) {
                assert_shared_batch_state(actual, expected, "resumed survivor");
            }
        }
        assert!(actual[0].timings.batched_microdecoder_frames > 0);
        assert!(actual[0].timings.batched_talker_frames > 0);
        for generator in [&mut actual[0], &mut expected[0]] {
            generator.finish_text().unwrap();
        }
        let singleton: Vec<_> = expected
            .iter_mut()
            .map(FrameGenerator::next_frame)
            .collect();
        assert_eq!(drive_shared_batch(&mut actual), singleton);
        for (actual, expected) in actual.iter().zip(&expected) {
            assert_shared_batch_state(actual, expected, "finished continuation text");
        }
    }

    #[test]
    fn shared_model_batch_falls_back_for_different_routes_norms_rotary_or_f32() {
        let weights = shared_batch_weights();
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let route = shared_batch_route(&weights);
        let other_route = shared_batch_route(&weights);
        let other_norm = vec![0.75; HIDDEN];
        let other_head: Vec<_> = weights.codec_head.iter().map(|value| value * 0.9).collect();
        for mismatch in 0..6 {
            let make = || {
                let mut generators: Vec<_> = (0..2)
                    .map(|row| {
                        shared_batch_generator(
                            &weights,
                            &layers,
                            &residual,
                            &heads,
                            &route,
                            200 + row as u64,
                            SamplingMode::Production,
                        )
                    })
                    .collect();
                let peer = &mut generators[1];
                match mismatch {
                    0 => peer.int8 = Some(std::sync::Arc::clone(&other_route)),
                    1 => peer.microdecoder_weights.final_norm = &other_norm,
                    2 => {
                        peer.microdecoder_rope = RopeTable::new(&MicrodecoderConfig {
                            rope_theta: 97.0,
                            ..microdecoder_config()
                        })
                    }
                    3 => peer.int8 = None,
                    4 => peer.talker_weights.final_norm = &other_norm,
                    _ => peer.talker_weights.codec_head = &other_head,
                }
                for generator in &mut generators {
                    generator
                        .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
                        .unwrap();
                }
                generators
            };
            let mut actual = make();
            let mut expected = make();
            assert!(
                !actual[0].shares_batch_model(&actual[1]),
                "mismatch {mismatch}"
            );
            for frame in 0..2 {
                let singleton: Vec<_> = expected
                    .iter_mut()
                    .map(FrameGenerator::next_frame)
                    .collect();
                assert_eq!(
                    drive_shared_batch(&mut actual),
                    singleton,
                    "mismatch {mismatch}, frame {frame}"
                );
                for (actual, expected) in actual.iter().zip(&expected) {
                    assert_shared_batch_state(actual, expected, "incompatible cohort");
                    assert_eq!(actual.timings.batched_microdecoder_frames, 0);
                    assert_eq!(actual.timings.batched_talker_frames, 0);
                }
            }
        }
    }

    #[test]
    fn shared_model_batch_reports_failed_rows_and_advances_healthy_peers() {
        let weights = shared_batch_weights();
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let route = shared_batch_route(&weights);
        let make = || {
            (0..4)
                .map(|row| {
                    let mut generator = shared_batch_generator(
                        &weights,
                        &layers,
                        &residual,
                        &heads,
                        &route,
                        300 + row as u64,
                        SamplingMode::Production,
                    );
                    if row != 1 {
                        generator
                            .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
                            .unwrap();
                    }
                    if row == 2 {
                        generator.utterance.as_mut().unwrap().pending_logits[0] = f32::NAN;
                    }
                    generator
                })
                .collect::<Vec<_>>()
        };
        let mut actual = make();
        let mut expected = make();
        let singleton: Vec<_> = expected
            .iter_mut()
            .map(FrameGenerator::next_frame)
            .collect();
        let batch = drive_shared_batch(&mut actual);
        assert_eq!(batch, singleton);
        assert!(batch[1].is_err());
        assert!(batch[2].is_err());
        for row in [0, 3] {
            assert!(matches!(batch[row], Ok(FrameStep::Frame(_))));
            assert_eq!(actual[row].timings.batched_microdecoder_frames, 1);
            assert_eq!(actual[row].timings.batched_talker_frames, 1);
        }
        for (actual, expected) in actual.iter().zip(&expected) {
            assert_shared_batch_state(actual, expected, "failed neighbours");
        }
        // A scheduler retires failed rows. The healthy generators can immediately
        // form another cohort without replaying a primary draw or losing history.
        actual.remove(2);
        actual.remove(1);
        expected.remove(2);
        expected.remove(1);
        actual.reverse();
        expected.reverse();
        let singleton: Vec<_> = expected
            .iter_mut()
            .map(FrameGenerator::next_frame)
            .collect();
        assert_eq!(drive_shared_batch(&mut actual), singleton);
        for (actual, expected) in actual.iter().zip(&expected) {
            assert_shared_batch_state(actual, expected, "healthy follow-up");
            assert_eq!(actual.timings.batched_microdecoder_frames, 2);
            assert_eq!(actual.timings.batched_talker_frames, 2);
        }
    }

    #[test]
    fn shared_model_batch_keeps_micro_only_routes_on_the_singleton_talker() {
        let weights = shared_batch_weights();
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let mut route = shared_batch_route(&weights);
        std::sync::Arc::get_mut(&mut route).unwrap().talker.clear();
        let make = || {
            (0..3)
                .map(|row| {
                    let mut generator = shared_batch_generator(
                        &weights,
                        &layers,
                        &residual,
                        &heads,
                        &route,
                        410 + row as u64,
                        SamplingMode::Production,
                    );
                    generator
                        .begin_with_prefill(
                            &vec![0.25 + row as f32 * 0.03; (row + 1) * HIDDEN],
                            row + 1,
                            vec![vec![0.5; HIDDEN]; 3],
                        )
                        .unwrap();
                    generator
                })
                .collect::<Vec<_>>()
        };
        let mut actual = make();
        let mut expected = make();
        for _ in 0..2 {
            let singleton: Vec<_> = expected
                .iter_mut()
                .map(FrameGenerator::next_frame)
                .collect();
            assert_eq!(drive_shared_batch(&mut actual), singleton);
            for (actual, expected) in actual.iter().zip(&expected) {
                assert_shared_batch_state(actual, expected, "micro-only Q8 route");
                assert_eq!(actual.timings.batched_talker_frames, 0);
                assert_eq!(
                    actual.timings.batched_microdecoder_frames,
                    actual.timings.frames
                );
                assert!(actual.timings.batched_microdecoder_frames > 0);
            }
        }
    }

    #[test]
    fn shared_talker_single_survivor_never_resamples_decoded_codes() {
        let weights = shared_batch_weights();
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let route = shared_batch_route(&weights);
        let make = || {
            let mut generator = shared_batch_generator(
                &weights,
                &layers,
                &residual,
                &heads,
                &route,
                511,
                SamplingMode::Production,
            );
            generator
                .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
                .unwrap();
            generator
        };
        let mut actual = make();
        let mut expected = make();
        let FrameStart::Ready(selected) = actual.prepare_next_frame().unwrap() else {
            panic!("the first frame must select a primary code");
        };
        let singleton = expected.next_frame().map_err(EngineError::Generation);
        assert!(matches!(singleton, Ok(FrameStep::Frame(_))));
        // Model the boundary after a residual cohort has decoded this survivor
        // but its neighbours failed. The saved sampler includes every residual
        // draw; the remaining operation may only run feedback and the talker.
        actual
            .microdecoder_codes
            .clone_from(&expected.microdecoder_codes);
        actual.sampler = expected.sampler.clone();
        let mut outputs = vec![Err(EngineError::Generation(GenerationError::new(
            "unreported survivor",
        )))];
        QwenGenerator::finish_compatible_frames(
            vec![(0, &mut actual, selected)],
            &[ftts_core::WorkCheckpoint::untracked(&|| Ok(()))],
            &mut outputs,
        );
        assert_eq!(outputs, vec![singleton]);
        assert_shared_batch_state(&actual, &expected, "already decoded survivor");
        assert_eq!(actual.timings.batched_talker_frames, 0);
        let logits: Vec<_> = (0..RESIDUAL_VOCAB)
            .map(|token| (token % 17) as f32 * 0.01)
            .collect();
        assert_eq!(
            actual
                .sampler
                .select_microdecoder(&logits, SamplingMode::Production),
            expected
                .sampler
                .select_microdecoder(&logits, SamplingMode::Production),
            "finishing a shrinking cohort must not consume any further random draw"
        );
    }

    #[test]
    fn shared_talker_filters_residual_errors_before_advancing_any_stream() {
        microdecoder::set_spec_mtp_override(Some(false));
        let weights = shared_batch_weights();
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let mut route = shared_batch_route(&weights);
        std::sync::Arc::get_mut(&mut route)
            .unwrap()
            .micro_heads
            .clear();
        let mut broken_head = weights.micro_heads[0].clone();
        broken_head[0] = f32::NAN;
        let mut broken_heads = heads.clone();
        broken_heads[0] = &broken_head;
        for count in [2, 3] {
            let make = || {
                (0..count)
                    .map(|row| {
                        let mut generator = shared_batch_generator(
                            &weights,
                            &layers,
                            &residual,
                            &heads,
                            &route,
                            600 + row as u64,
                            if row == 0 {
                                SamplingMode::Production
                            } else {
                                SamplingMode::CanonicalGreedy
                            },
                        );
                        // Every stream shares a malformed model head. Greedy and
                        // production must both refuse before publishing a frame.
                        generator.microdecoder_weights.heads = &broken_heads;
                        generator
                            .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
                            .unwrap();
                        generator
                    })
                    .collect::<Vec<_>>()
            };
            let mut actual = make();
            let mut expected = make();
            let failed_kv: Vec<_> = actual
                .iter()
                .map(|generator| generator.kv.clone())
                .collect();
            let singleton: Vec<_> = expected
                .iter_mut()
                .map(FrameGenerator::next_frame)
                .collect();
            let batch = drive_shared_batch(&mut actual);
            assert_eq!(batch, singleton);
            for (row, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert_shared_batch_state(actual, expected, "residual sampler failure");
                assert!(batch[row].is_err());
                assert_eq!(actual.kv, failed_kv[row]);
                assert_eq!(actual.timings.frames, 0);
                assert_eq!(actual.timings.batched_talker_frames, 0);
            }
        }
        microdecoder::set_spec_mtp_override(None);
    }

    #[test]
    fn strict_residual_failures_never_publish_codec_frames_or_train_the_drafter() {
        let mut weights = TinyWeights::new(0.0);
        weights.talker_codec_embedding.fill(0.25);
        for table in &mut weights.micro_residual_embeddings {
            table.fill(0.25);
        }
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let mut route = shared_batch_route(&weights);
        std::sync::Arc::get_mut(&mut route)
            .unwrap()
            .micro_heads
            .clear();
        crate::af3::set_af3_monitor_override(Some(true));
        for speculative in [false, true] {
            microdecoder::set_spec_mtp_override(Some(speculative));
            for quantized in [false, true] {
                for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    let broken_head = vec![bad; RESIDUAL_VOCAB * HIDDEN];
                    let mut broken_heads = heads.clone();
                    broken_heads[7] = &broken_head;
                    let mut generator = shared_batch_generator(
                        &weights,
                        &layers,
                        &residual,
                        &heads,
                        &route,
                        73,
                        SamplingMode::CanonicalGreedy,
                    );
                    if !quantized {
                        generator.int8 = None;
                    }
                    generator.microdecoder_weights.heads = &broken_heads;
                    generator
                        .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
                        .unwrap();
                    let kv = generator.kv.clone();
                    let drafter = generator.mtp_drafter.clone();
                    let error = generator
                        .next_frame()
                        .expect_err("invalid residual logits must fail");
                    assert!(
                        error.to_string().contains(if bad == f32::NEG_INFINITY {
                            "all sampler candidates were masked"
                        } else {
                            "not finite"
                        }),
                        "speculative={speculative} quantized={quantized}: {error}"
                    );
                    assert_eq!(generator.kv, kv);
                    assert_eq!(generator.mtp_drafter, drafter);
                    assert_eq!(generator.timings.frames, 0);
                    assert!(
                        generator
                            .utterance
                            .as_ref()
                            .unwrap()
                            .group_zero_history
                            .is_empty()
                    );
                }
            }
        }
        microdecoder::set_spec_mtp_override(None);
        crate::af3::set_af3_monitor_override(None);
    }

    #[test]
    fn residual_overflow_isolated_inside_a_shared_cohort_preserves_healthy_streams() {
        microdecoder::set_spec_mtp_override(Some(false));
        let mut weights = TinyWeights::new(0.0);
        // The same finite head overflows only for primary code 0. Primary code 1
        // alternates signs, so its bounded products cancel without overflowing.
        // This induces a per-stream failure inside one genuinely shared model.
        weights.talker_codec_embedding[..HIDDEN].fill(0.25);
        for (index, value) in weights.talker_codec_embedding[HIDDEN..2 * HIDDEN]
            .iter_mut()
            .enumerate()
        {
            *value = if index % 2 == 0 { -0.25 } else { 0.25 };
        }
        weights.micro_heads[0][..HIDDEN].fill(f32::MAX / 4.0);
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let mut route = shared_batch_route(&weights);
        std::sync::Arc::get_mut(&mut route)
            .unwrap()
            .micro_heads
            .clear();
        for count in [2, 3] {
            for mode in [SamplingMode::CanonicalGreedy, SamplingMode::Production] {
                let make = || {
                    (0..count)
                        .map(|row| {
                            let mut generator = shared_batch_generator(
                                &weights,
                                &layers,
                                &residual,
                                &heads,
                                &route,
                                500 + row as u64,
                                mode,
                            );
                            generator
                                .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
                                .unwrap();
                            let logits = &mut generator.utterance.as_mut().unwrap().pending_logits;
                            logits.fill(f32::NEG_INFINITY);
                            logits[usize::from(row != 0)] = 1.0;
                            generator
                        })
                        .collect::<Vec<_>>()
                };
                let mut actual = make();
                let mut expected = make();
                let failed_kv = actual[0].kv.clone();
                let singleton: Vec<_> = expected
                    .iter_mut()
                    .map(FrameGenerator::next_frame)
                    .collect();
                let batch = drive_shared_batch(&mut actual);
                assert_eq!(batch, singleton);
                assert!(batch[0].is_err());
                assert_eq!(actual[0].kv, failed_kv);
                assert_eq!(actual[0].timings.frames, 0);
                assert_eq!(actual[0].timings.batched_talker_frames, 0);
                for row in 1..count {
                    assert!(matches!(batch[row], Ok(FrameStep::Frame(_))));
                    assert_shared_batch_state(&actual[row], &expected[row], "overflow neighbour");
                    assert_eq!(actual[row].timings.batched_microdecoder_frames, 1);
                    assert_eq!(
                        actual[row].timings.batched_talker_frames,
                        u64::from(count > 2)
                    );
                    let scores = vec![0.0; RESIDUAL_VOCAB];
                    assert_eq!(
                        actual[row]
                            .sampler
                            .select_microdecoder(&scores, SamplingMode::Production),
                        expected[row]
                            .sampler
                            .select_microdecoder(&scores, SamplingMode::Production),
                        "failed peers must not change healthy sampler state"
                    );
                }
            }
        }
        microdecoder::set_spec_mtp_override(None);
    }

    // The facade consumes requests. Reborrow real generators so the test can
    // inspect their exact KV, sampler and execution counters after it returns.
    struct BorrowedBatchGenerator<'g, 'w>(&'g mut QwenGenerator<'w>);

    impl FrameGenerator for BorrowedBatchGenerator<'_, '_> {
        fn prompt_geometry(
            &self,
            prepared: &PreparedText,
            mode: UtteranceStart,
        ) -> Result<PromptGeometry, GenerationError> {
            self.0.prompt_geometry(prepared, mode)
        }

        fn begin_utterance(
            &mut self,
            prepared: &PreparedText,
            mode: UtteranceStart,
        ) -> Result<(), GenerationError> {
            self.0.begin_utterance(prepared, mode)
        }

        fn appended_text_tokens(&self, prepared: &PreparedText) -> Result<u64, GenerationError> {
            self.0.appended_text_tokens(prepared)
        }

        fn append_text(&mut self, prepared: &PreparedText) -> Result<(), GenerationError> {
            self.0.append_text(prepared)
        }

        fn finish_text(&mut self) -> Result<(), GenerationError> {
            self.0.finish_text()
        }

        fn next_frame(&mut self) -> Result<FrameStep, GenerationError> {
            self.0.next_frame()
        }

        fn next_frames(
            generators: &mut [&mut Self],
            outputs: &mut [Result<FrameStep, GenerationError>],
        ) {
            let mut rows: Vec<_> = generators.iter_mut().map(|row| &mut *row.0).collect();
            QwenGenerator::next_frames(&mut rows, outputs);
        }

        fn next_frames_with_checkpoints(
            generators: &mut [&mut Self],
            checkpoints: &[ftts_core::WorkCheckpoint<'_>],
            outputs: &mut [Result<FrameStep, EngineError>],
        ) {
            let mut rows: Vec<_> = generators.iter_mut().map(|row| &mut *row.0).collect();
            QwenGenerator::next_frames_with_checkpoints(&mut rows, checkpoints, outputs);
        }
    }

    #[test]
    fn prepared_batch_engine_runs_shared_qwen_and_isolates_callback_cancellation() {
        use ftts_core::{
            CancellationToken, EngineConfig, EngineError, PreparedBatchRequest, TtsEngine,
            admission::{AdmissionPolicy, StopReason},
            batching::{BatchSchedulerConfig, BatchingPolicy},
        };

        let weights = shared_batch_weights();
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let route = shared_batch_route(&weights);
        let make = || {
            (0..3)
                .map(|row| {
                    shared_batch_generator(
                        &weights,
                        &layers,
                        &residual,
                        &heads,
                        &route,
                        700 + row as u64,
                        SamplingMode::Production,
                    )
                })
                .collect::<Vec<_>>()
        };
        let texts = [prepared(&[1, 2]), prepared(&[2]), prepared(&[3, 2, 1])];
        let engine = TtsEngine::new(EngineConfig {
            admission: AdmissionPolicy {
                budget_bytes: 64 * 1024 * 1024,
                max_new_tokens: 2,
                heuristic_eos_backstop: false,
                ..AdmissionPolicy::default()
            },
            synthesis_stage_budget: Duration::from_secs(60),
            ..EngineConfig::default()
        })
        .unwrap();
        let config = BatchSchedulerConfig {
            policy: BatchingPolicy::Throughput {
                max_batch_size: 3,
                queue_delay: Duration::ZERO,
            },
            max_admitted_streams: 3,
            quantum_slice: Duration::ZERO,
        };

        for cancel_peer in [false, true] {
            let mut actual = make();
            let mut expected = make();
            let cancellations: [_; 3] = std::array::from_fn(|_| CancellationToken::new());
            // A skipped middle input must not renumber callbacks or results.
            cancellations[1].cancel();
            let mut expected_frames = [Vec::new(), Vec::new(), Vec::new()];
            for row in [0, 2] {
                expected[row]
                    .begin_utterance(&texts[row], UtteranceStart::Fresh)
                    .unwrap();
                let frames = if cancel_peer && row == 2 { 1 } else { 2 };
                for _ in 0..frames {
                    let FrameStep::Frame(frame) = expected[row].next_frame().unwrap() else {
                        panic!("the admitted first two frames cannot reach EOS");
                    };
                    expected_frames[row].push(frame);
                }
            }
            let requests = actual
                .iter_mut()
                .enumerate()
                .map(|(index, generator)| PreparedBatchRequest {
                    prepared: texts[index].clone(),
                    generator: BorrowedBatchGenerator(generator),
                    cancellation: cancellations[index].clone(),
                })
                .collect();
            let mut frames = [Vec::new(), Vec::new(), Vec::new()];
            let mut delivery_order = Vec::new();
            let results = engine
                .synthesize_prepared_batch_to(requests, config, |index, frame| {
                    frames[index].push(frame);
                    delivery_order.push(index);
                    if cancel_peer && index == 0 && frames[0].len() == 1 {
                        // The cohort already advanced both models, but this peer
                        // must receive no callback and join no later cohort.
                        cancellations[2].cancel();
                    }
                    Ok(())
                })
                .unwrap();

            assert_eq!(results.len(), 3);
            assert_eq!(results[1], Err(EngineError::Cancelled));
            assert!(frames[1].is_empty());
            assert!(actual[1].utterance.is_none());
            assert_eq!(actual[1].timings.frames, 0);
            assert_eq!(frames[0], expected_frames[0]);
            let first = results[0].as_ref().unwrap();
            assert_eq!(first.stop_reason, StopReason::FrameCapReached);
            assert_eq!(first.generated_frames, 2);
            assert_eq!(first.frame_limit, 2);
            assert!(first.code_frames.is_empty());
            assert_eq!(first.prepared_token_count, texts[0].token_ids.len());
            if cancel_peer {
                assert_eq!(results[2], Err(EngineError::Cancelled));
                assert!(frames[2].is_empty());
                assert_eq!(delivery_order, [0, 0]);
            } else {
                let peer = results[2].as_ref().unwrap();
                assert_eq!(peer.stop_reason, StopReason::FrameCapReached);
                assert_eq!(peer.generated_frames, 2);
                assert_eq!(peer.frame_limit, 2);
                assert!(peer.code_frames.is_empty());
                assert_eq!(peer.prepared_token_count, texts[2].token_ids.len());
                assert_eq!(frames[2], expected_frames[2]);
                assert_eq!(delivery_order, [0, 2, 0, 2]);
            }
            let shared_frames = if cancel_peer { 1 } else { 2 };
            let logits: Vec<_> = (0..RESIDUAL_VOCAB)
                .map(|token| (token % 17) as f32 * 0.01)
                .collect();
            for row in [0, 2] {
                assert_shared_batch_state(&actual[row], &expected[row], "public batch engine");
                assert_eq!(
                    actual[row].timings.batched_microdecoder_frames,
                    shared_frames
                );
                assert_eq!(actual[row].timings.batched_talker_frames, shared_frames);
                assert_eq!(
                    actual[row]
                        .sampler
                        .select_microdecoder(&logits, SamplingMode::Production),
                    expected[row]
                        .sampler
                        .select_microdecoder(&logits, SamplingMode::Production),
                    "the engine must preserve per-stream RNG across cancellation"
                );
            }
        }
    }

    #[test]
    fn prepared_prompt_language_must_match_every_explicit_request_without_prefill() {
        let weights = TinyWeights::new(0.0);
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let residual_feedback: Vec<&[f32]> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();
        let mut generator = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback,
            1,
            SamplingMode::CanonicalGreedy,
        );
        for configured in SynthesisLanguage::ALL {
            generator.header.language = configured;
            for requested in SynthesisLanguage::ALL {
                let result = generator.validate_request_language(requested);
                if requested == configured {
                    result.expect("matching prepared conditioning");
                } else {
                    let error = result.expect_err("mismatched conditioning must be explicit");
                    assert!(error.to_string().contains(requested.as_str()));
                    assert!(error.to_string().contains(configured.as_str()));
                    assert!(error.to_string().contains("rebuild the prompt header"));
                }
                assert_eq!(generator.cached_positions(), 0);
                assert!(generator.utterance.is_none());
            }
        }
    }

    #[test]
    fn prompt_geometry_counts_icl_prefix_without_starting_generation() {
        let weights = TinyWeights::new(0.0);
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let residual_feedback: Vec<&[f32]> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();
        let mut generator = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback,
            1,
            SamplingMode::CanonicalGreedy,
        );
        let text = prepared(&[10]);
        let geometry = generator
            .prompt_geometry(&text, UtteranceStart::Fresh)
            .expect("x-vector geometry");
        assert_eq!(geometry.prefill_positions, 6); // Tiny header H=5 plus first target/BOS.
        assert_eq!(geometry.kv_dtype, Some(ftts_core::admission::KvDtype::F32));
        assert!(!geometry.continuation_prefills_text);
        assert_eq!(generator.cached_positions(), 0);
        generator.prompt_mode = PromptMode::STREAMING_ICL;
        generator.reference = Some(ReferencePrompt {
            wrapped_ids: vec![151_644, 77_091, 198, 10, 151_645, 198],
            codec: vec![vec![0.25; HIDDEN]; 1_200],
        });
        let geometry = generator
            .prompt_geometry(&text, UtteranceStart::Fresh)
            .expect("ICL geometry");
        assert_eq!(geometry.prefill_positions, 1_206); // Header + BOS + all reference frames.
        assert!(
            generator
                .prompt_geometry(&text, UtteranceStart::Continuation)
                .is_err()
        );
        assert_eq!(
            generator.cached_positions(),
            0,
            "geometry must not run prefill"
        );
        assert!(generator.next_frame().is_err());
    }

    #[test]
    fn malformed_wrapper_surfaces_as_a_generation_error() {
        let weights = TinyWeights::new(0.0);
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let residual_feedback: Vec<&[f32]> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();
        let mut generator = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback,
            1,
            SamplingMode::CanonicalGreedy,
        );
        let bad = PreparedText::new(
            vec![1, 2, 3],
            NormalizationTrace {
                mode: NormalizationMode::Verbatim,
                unicode_version: "16.0".to_owned(),
                changes: Vec::new(),
            },
        );
        assert!(
            generator
                .begin_utterance(&bad, UtteranceStart::Fresh)
                .is_err()
        );
    }

    #[test]
    fn frames_have_sixteen_codes_and_the_kv_cache_grows_one_position_per_frame() {
        let weights = TinyWeights::new(0.0);
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let residual_feedback: Vec<&[f32]> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();
        let mut generator = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback,
            1,
            SamplingMode::CanonicalGreedy,
        );
        generator
            .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
            .expect("valid tiny prompt");
        // XVector streaming with a 2-token target: role (3) + summed header (2) + one target/BOS
        // position.
        let prefill_len = generator.cached_positions();
        assert_eq!(prefill_len, 6);

        let frame = match generator.next_frame().expect("frame generation succeeds") {
            FrameStep::Frame(frame) => frame,
            other => panic!("all-zero heads cannot reach EOS or stall, got {other:?}"),
        };
        assert_eq!(frame.codes.len(), CODE_GROUP_COUNT);
        assert!((frame.codes[0] as usize) < PRIMARY_CODE_VOCAB_SIZE);
        assert!(
            frame
                .codes
                .iter()
                .skip(1)
                .all(|&code| (code as usize) < RESIDUAL_VOCAB)
        );
        assert_eq!(generator.cached_positions(), prefill_len + 1);
    }

    #[test]
    fn eos_ends_the_utterance_after_min_new_tokens_and_none_is_sticky() {
        // A positive EOS head row makes EOS the argmax; the min-new-tokens processor masks it for
        // the first two frames, so exactly two frames are emitted.
        let weights = TinyWeights::new(1.0);
        let frames = drive(&weights, 1, SamplingMode::CanonicalGreedy, 10);
        assert_eq!(frames.len(), crate::sampler::TALKER_MIN_NEW_TOKENS);

        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let residual_feedback: Vec<&[f32]> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();
        let mut generator = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback,
            1,
            SamplingMode::CanonicalGreedy,
        );
        generator
            .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
            .expect("valid tiny prompt");
        while matches!(
            generator.next_frame().expect("frames succeed"),
            FrameStep::Frame(_)
        ) {}
        assert_eq!(
            generator
                .next_frame()
                .expect("finished utterance is stable"),
            FrameStep::Finished,
            "EOS must be sticky until the next begin_utterance"
        );
    }

    #[test]
    fn same_seed_and_artifact_produce_byte_identical_code_streams() {
        let weights = TinyWeights::new(1.0);
        let left = drive(&weights, 42, SamplingMode::Production, 6);
        let right = drive(&weights, 42, SamplingMode::Production, 6);
        assert!(!left.is_empty());
        assert_eq!(left, right);
    }

    #[test]
    fn frame_checkpoints_preserve_normal_output_and_invalidate_interrupted_utterances() {
        let weights = shared_batch_weights();
        let layers = vec![weights.micro_layer(); microdecoder_config().num_layers];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let route = shared_batch_route(&weights);
        let text = prepared(&[1, 2, 1, 3]);
        for quantized in [false, true] {
            for (mode, speculative) in [
                (SamplingMode::Production, false),
                (SamplingMode::CanonicalGreedy, true),
            ] {
                microdecoder::set_spec_mtp_override(Some(speculative));
                crate::af3::set_af3_monitor_override(Some(true));
                let make = || {
                    let mut generator = shared_batch_generator(
                        &weights, &layers, &residual, &heads, &route, 42, mode,
                    );
                    if !quantized {
                        generator.int8 = None;
                    }
                    generator
                        .begin_utterance(&text, UtteranceStart::Fresh)
                        .unwrap();
                    generator
                };
                let mut expected = make();
                let reference = expected.next_frame().unwrap();
                let mut checked = make();
                let calls = std::cell::Cell::new(0);
                assert_eq!(
                    checked
                        .next_frame_with_checkpoint(&|| {
                            calls.set(calls.get() + 1);
                            Ok(())
                        })
                        .unwrap(),
                    reference
                );
                assert_shared_batch_state(&checked, &expected, "checkpointed frame");
                let total = calls.get();
                assert!(total > TALKER_LAYER_COUNT + microdecoder::RESIDUAL_DEPTHS);
                // Before sampling, inside residual work, inside talker layers,
                // and after the completed frame but before returning it.
                for stop_at in [1, 5, total / 2, total - TALKER_LAYER_COUNT / 2, total] {
                    for error in [
                        EngineError::Cancelled,
                        EngineError::BudgetExceeded(ftts_core::EngineStage::Synthesis),
                    ] {
                        let mut generator = make();
                        let calls = std::cell::Cell::new(0);
                        let result = generator.next_frame_with_checkpoint(&|| {
                            calls.set(calls.get() + 1);
                            if calls.get() == stop_at {
                                Err(error.clone())
                            } else {
                                Ok(())
                            }
                        });
                        assert_eq!(result, Err(error));
                        assert_eq!(calls.get(), stop_at);
                        assert!(generator.utterance.is_none());
                        assert!(generator.kv.is_empty());
                        assert!(generator.microdecoder_codes.is_empty());
                        assert!(
                            generator.next_frame().is_err(),
                            "an interrupted frame must not resume"
                        );
                        // Fresh keeps the generator's current RNG stream. Match
                        // that state in a clean owner to test recovery of model state.
                        let mut fresh = make();
                        fresh.sampler = generator.sampler.clone();
                        generator
                            .begin_utterance(&text, UtteranceStart::Fresh)
                            .unwrap();
                        assert_shared_batch_state(&generator, &fresh, "restarted frame state");
                        for _ in 0..2 {
                            assert_eq!(
                                generator.next_frame_with_checkpoint(&|| Ok(())).unwrap(),
                                fresh.next_frame().unwrap()
                            );
                            assert_shared_batch_state(&generator, &fresh, "restarted frame output");
                        }
                    }
                }
            }
        }
        microdecoder::set_spec_mtp_override(None);
        crate::af3::set_af3_monitor_override(None);
    }

    #[test]
    fn speculative_greedy_mode_produces_identical_code_streams_to_sequential() {
        let weights = TinyWeights::new(1.0);
        // Baseline: sequential greedy execution
        microdecoder::set_spec_mtp_override(Some(false));
        let sequential_frames = drive(&weights, 1, SamplingMode::CanonicalGreedy, 10);
        assert!(!sequential_frames.is_empty());

        // Speculative: FrankenMTP v1 greedy execution
        microdecoder::set_spec_mtp_override(Some(true));
        let speculative_frames = drive(&weights, 1, SamplingMode::CanonicalGreedy, 10);
        microdecoder::set_spec_mtp_override(None);

        assert_eq!(
            sequential_frames, speculative_frames,
            "FrankenMTP greedy speculation must be token-identical to sequential greedy decode by construction"
        );
    }

    #[test]
    fn af3_e_process_monitor_fault_injection_demotes_to_sequential() {
        let mut weights = TinyWeights::new(0.0);
        for head in &mut weights.micro_heads {
            // Set row 42 of each head to 1.0 so argmax is token 42,
            // while the drafter's proposal (0) is rejected immediately at depth 0.
            head[42 * HIDDEN..42 * HIDDEN + HIDDEN].fill(1.0);
        }
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let residual_feedback: Vec<&[f32]> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();

        // Arm speculative decode
        microdecoder::set_spec_mtp_override(Some(true));
        let mut generator_inst = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback.clone(),
            1,
            SamplingMode::CanonicalGreedy,
        );

        // Configure monitor with aggressive alpha=0.05 (threshold=20.0)
        *generator_inst.mtp_monitor_mut() = FrankenMtpEProcessMonitor::new(
            crate::af3::FrankenMtpEProcessConfig::new(0.10, 2.0, 0.05),
        );

        generator_inst
            .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
            .expect("valid tiny prompt");
        generator_inst.set_mtp_drafter_fault_injected(true);

        let mut frames = Vec::new();
        for _ in 0..10 {
            match generator_inst.next_frame().expect("next_frame succeeds") {
                FrameStep::Frame(f) => frames.push(f),
                FrameStep::Finished => break,
                FrameStep::AwaitingText => panic!("unexpected awaiting text"),
            }
        }
        microdecoder::set_spec_mtp_override(None);

        // Monitor must be alarmed and demoted!
        assert!(
            generator_inst.mtp_monitor().is_demoted(),
            "AF-3 monitor must demote on repeated anomalies"
        );
        assert!(
            generator_inst.mtp_monitor().e_value() >= 20.0,
            "e-value must have crossed threshold 1/alpha"
        );

        // Ground truth comparison: verify that the emitted frames are still bit-identical to sequential!
        microdecoder::set_spec_mtp_override(Some(false));
        let mut seq_gen = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback,
            1,
            SamplingMode::CanonicalGreedy,
        );
        seq_gen
            .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
            .expect("valid tiny prompt");
        let mut seq_frames = Vec::new();
        for _ in 0..10 {
            match seq_gen.next_frame().expect("next_frame succeeds") {
                FrameStep::Frame(f) => seq_frames.push(f),
                FrameStep::Finished => break,
                FrameStep::AwaitingText => panic!("unexpected awaiting text"),
            }
        }
        microdecoder::set_spec_mtp_override(None);

        assert_eq!(
            frames, seq_frames,
            "AF-3 demotion must preserve exact sequential token identity"
        );
    }

    #[test]
    fn af3_deterministic_fallback_when_alpha_zero_matches_sequential_exactly() {
        let weights = TinyWeights::new(0.0);
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let residual_feedback: Vec<&[f32]> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();

        // Enable speculation globally, but configure AF-3 with alpha=0.0 (deterministic fallback)
        microdecoder::set_spec_mtp_override(Some(true));
        let mut generator_inst = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback,
            1,
            SamplingMode::CanonicalGreedy,
        );
        *generator_inst.mtp_monitor_mut() = FrankenMtpEProcessMonitor::new(
            crate::af3::FrankenMtpEProcessConfig::new(0.10, 2.0, 0.0),
        );
        assert!(
            generator_inst.mtp_monitor().is_demoted(),
            "alpha=0 must be demoted before any steps"
        );

        generator_inst
            .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
            .expect("valid tiny prompt");
        let mut fallback_frames = Vec::new();
        for _ in 0..10 {
            match generator_inst.next_frame().expect("next_frame succeeds") {
                FrameStep::Frame(f) => fallback_frames.push(f),
                FrameStep::Finished => break,
                FrameStep::AwaitingText => panic!("unexpected awaiting text"),
            }
        }
        microdecoder::set_spec_mtp_override(None);

        // Verify that alpha=0 produces bit-for-bit identical frames to sequential
        microdecoder::set_spec_mtp_override(Some(false));
        let seq_frames = drive(&weights, 1, SamplingMode::CanonicalGreedy, 10);
        microdecoder::set_spec_mtp_override(None);

        assert_eq!(
            fallback_frames, seq_frames,
            "AF-3 alpha=0 deterministic fallback must match sequential decode bit-for-bit"
        );
    }

    #[test]
    fn batched_qwen_generator_matches_singleton_exact_tokens() {
        use ftts_core::batching::{BatchSchedulerConfig, BatchingPolicy, ContinuousBatchScheduler};

        let weights = TinyWeights::new(0.0);
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let residual_feedback_a: Vec<&[f32]> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();
        let residual_feedback_b: Vec<&[f32]> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();

        // 1. Run Stream A solo
        let mut solo_gen_a = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback_a.clone(),
            1,
            SamplingMode::CanonicalGreedy,
        );
        let prompt_a = prepared(&[1, 2]);
        solo_gen_a
            .begin_utterance(&prompt_a, UtteranceStart::Fresh)
            .expect("valid prompt A");
        let mut solo_frames_a = Vec::new();
        for _ in 0..6 {
            match solo_gen_a.next_frame().expect("next frame") {
                FrameStep::Frame(f) => solo_frames_a.push(f),
                FrameStep::Finished => break,
                FrameStep::AwaitingText => panic!("unexpected stall"),
            }
        }

        // 2. Run Stream B solo
        let mut solo_gen_b = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback_b.clone(),
            2,
            SamplingMode::CanonicalGreedy,
        );
        let prompt_b = prepared(&[2, 3]);
        solo_gen_b
            .begin_utterance(&prompt_b, UtteranceStart::Fresh)
            .expect("valid prompt B");
        let mut solo_frames_b = Vec::new();
        for _ in 0..6 {
            match solo_gen_b.next_frame().expect("next frame") {
                FrameStep::Frame(f) => solo_frames_b.push(f),
                FrameStep::Finished => break,
                FrameStep::AwaitingText => panic!("unexpected stall"),
            }
        }

        // 3. Run both streams together under ContinuousBatchScheduler
        let batch_gen_a = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback_a,
            1,
            SamplingMode::CanonicalGreedy,
        );
        let batch_gen_b = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback_b,
            2,
            SamplingMode::CanonicalGreedy,
        );

        let config = BatchSchedulerConfig {
            policy: BatchingPolicy::Throughput {
                max_batch_size: 4,
                queue_delay: Duration::ZERO,
            },
            max_admitted_streams: 8,
            quantum_slice: Duration::from_micros(10),
        };
        let mut scheduler = ContinuousBatchScheduler::new(config);

        let id_a = scheduler
            .admit(batch_gen_a, &prompt_a, UtteranceStart::Fresh)
            .expect("admit stream A");
        let id_b = scheduler
            .admit(batch_gen_b, &prompt_b, UtteranceStart::Fresh)
            .expect("admit stream B");

        for _ in 0..6 {
            scheduler.step_quantum().expect("step quantum");
        }

        let batched_frames_a = scheduler.take_frames(id_a).expect("frames A");
        let batched_frames_b = scheduler.take_frames(id_b).expect("frames B");

        // Assert exact token-for-token equality between batched and singleton executions
        assert_eq!(
            batched_frames_a, solo_frames_a,
            "stream A in batch must match solo execution token-for-token"
        );
        assert_eq!(
            batched_frames_b, solo_frames_b,
            "stream B in batch must match solo execution token-for-token"
        );
    }

    #[test]
    fn speaker_independent_prefix_reuse_is_bit_exact_across_voice_rows() {
        // Keep attention context-sensitive so a wrong split/cache cannot pass through an
        // identity transformer. In this tiny header the second non-BOS codec row stands in for
        // the speaker, so role(3) + the one preceding codec row gives a four-position prefix.
        let mut weights = TinyWeights::new(1.0);
        weights.talker_q.fill(0.05);
        weights.talker_kv.fill(0.08);
        weights.talker_o.fill(0.025);
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let residual_feedback: Vec<&[f32]> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();

        let mut cache_builder = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback.clone(),
            42,
            SamplingMode::Production,
        );
        let projected = cache_builder
            .project_text_ids(&[1, 2])
            .expect("tiny target rows are gathered");
        let snapshot = cache_builder
            .begin_xvector_with_shared_prefix(&projected, UtteranceStart::Fresh, 4, None)
            .expect("first voice prepares the shared prefix")
            .expect("first voice returns a new snapshot");
        assert_eq!(snapshot.positions(), 4);

        let mut full_voice = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback.clone(),
            42,
            SamplingMode::Production,
        );
        let mut cached_voice = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback,
            42,
            SamplingMode::Production,
        );
        // The product generators clone one process-owned int8 Arc. Mirror that identity here;
        // QwenGenerator::new would otherwise build separate synthetic routes for this test.
        full_voice.int8 = cache_builder.int8.clone();
        cached_voice.int8 = cache_builder.int8.clone();
        full_voice.header.codec_prefill[1].fill(0.875);
        cached_voice.header.codec_prefill[1].fill(0.875);

        full_voice
            .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
            .expect("ordinary second voice prefill");
        assert!(
            cached_voice
                .begin_xvector_with_shared_prefix(
                    &projected,
                    UtteranceStart::Fresh,
                    4,
                    Some(&snapshot),
                )
                .expect("cached second voice prefill")
                .is_none(),
            "an existing snapshot must be reused rather than rebuilt"
        );

        assert_eq!(cached_voice.kv, full_voice.kv, "all cached K/V bytes");
        assert_eq!(
            cached_voice.utterance, full_voice.utterance,
            "parked hidden/logits and trailing text"
        );
        for frame_index in 0..4 {
            assert_eq!(
                cached_voice.next_frame().expect("cached frame"),
                full_voice.next_frame().expect("full frame"),
                "frame {frame_index} diverged after shared-prefix prefill"
            );
        }
    }

    #[test]
    fn begin_utterance_resets_state_for_a_fresh_utterance() {
        let weights = TinyWeights::new(0.0);
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let residual_feedback: Vec<&[f32]> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();
        let mut generator = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback,
            1,
            SamplingMode::CanonicalGreedy,
        );
        generator
            .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
            .expect("valid tiny prompt");
        assert!(
            matches!(
                generator.next_frame().expect("frame generation succeeds"),
                FrameStep::Frame(_)
            ),
            "frame emitted"
        );

        generator
            .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
            .expect("second utterance");
        assert_eq!(
            generator.cached_positions(),
            6,
            "a new utterance must not inherit the previous KV prefix"
        );
    }

    #[test]
    fn full_utterance_streamed_kv_matches_causally_replayed_prefill() {
        // The cached decode path must leave precisely the same talker state as rebuilding the
        // prompt plus every emitted-frame input in one causal prefill. This is deliberately a
        // real multi-frame utterance: EOS is masked for the first two generated frames, then ends
        // the run on the third sampling decision.
        let mut weights = TinyWeights::new(1.0);
        weights.talker_q.fill(0.05);
        weights.talker_kv.fill(0.1);
        // Keep attention observable: a zero output projection would still compare the cached
        // key/value buffers, but would not prove that later positions consume them.
        weights.talker_o.fill(0.025);
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let residual_feedback: Vec<&[f32]> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();
        let mut streamed = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback.clone(),
            1,
            SamplingMode::CanonicalGreedy,
        );
        let initial_prefill = vec![0.25; 3 * HIDDEN];
        let trailing = vec![vec![0.5; HIDDEN], vec![0.75; HIDDEN]];
        streamed
            .begin_with_prefill(&initial_prefill, 3, trailing.clone())
            .expect("valid test prefill");

        let mut frames = Vec::new();
        while let FrameStep::Frame(frame) = streamed
            .next_frame()
            .expect("streamed frame generation succeeds")
        {
            frames.push(frame);
        }
        assert_eq!(frames.len(), crate::sampler::TALKER_MIN_NEW_TOKENS);

        let mut replay_prefill = initial_prefill;
        for (frame_index, frame) in frames.iter().enumerate() {
            let mut rows = Vec::with_capacity(CODE_GROUP_COUNT);
            for (depth, &code) in frame.codes.iter().enumerate() {
                let table = if depth == 0 {
                    &weights.talker_codec_embedding
                } else {
                    &weights.residual_feedback[depth - 1]
                };
                rows.push(&table[code as usize * HIDDEN..(code as usize + 1) * HIDDEN]);
            }
            let mut input = vec![0.0; HIDDEN];
            talker::form_frame_input(
                &rows,
                trailing.get(frame_index).map(Vec::as_slice),
                &streamed.header.tts_pad,
                &mut input,
            );
            replay_prefill.extend_from_slice(&input);
        }

        let mut replayed = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback,
            1,
            SamplingMode::CanonicalGreedy,
        );
        replayed
            .begin_with_prefill(&replay_prefill, 3 + frames.len(), trailing)
            .expect("replayed prefill is valid");
        let replayed_utterance = replayed.utterance.as_mut().expect("replayed state");
        replayed_utterance.frames_emitted = frames.len();
        replayed_utterance.group_zero_history = frames.iter().map(|frame| frame.codes[0]).collect();

        assert_eq!(
            streamed.kv, replayed.kv,
            "cached single-position decode and causal replay must retain identical KV buffers"
        );
        // The streamed generator's loop ended BY taking the terminal EOS decision from its parked
        // logits, so its `finished` flag is already set while the freshly replayed state has not
        // decided yet. Comparing full states across that boundary would demand the impossible;
        // instead make the replayed side take the same decision, prove it is the same decision,
        // and only then require the two states to be identical in every field.
        assert!(
            replayed.next_frame().expect("replayed terminal decision") == FrameStep::Finished,
            "the replayed state must make the same EOS decision"
        );
        assert!(
            streamed
                .next_frame()
                .expect("streamed EOS must stay sticky")
                == FrameStep::Finished,
        );
        assert_eq!(
            streamed.utterance, replayed.utterance,
            "cached decode and causal replay must park the same next-frame state"
        );
        assert_eq!(
            streamed.kv, replayed.kv,
            "the aligned terminal decisions must not have touched the KV buffers"
        );
    }

    // ── frankentts-g6an: the continuation API ────────────────────────────────────────────

    /// Builds a generator over the tiny synthetic weights for continuation tests.
    fn continuation_generator<'w>(
        weights: &'w TinyWeights,
        micro_layers: &'w [LayerWeights<'w>],
        micro_residual: &'w [&'w [f32]],
        micro_heads: &'w [&'w [f32]],
    ) -> QwenGenerator<'w> {
        let residual_feedback: Vec<&'w [f32]> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();
        generator(
            weights,
            micro_layers,
            micro_residual,
            micro_heads,
            residual_feedback,
            7,
            SamplingMode::CanonicalGreedy,
        )
    }

    #[test]
    fn threshold_icl_continuation_matches_whole_prefill_decode_and_eos() {
        let mut weights = TinyWeights::new(-1.0);
        // Populate real KV and make the negative terminal text row select EOS.
        weights.talker_kv.fill(0.02);
        weights.talker_q.fill(0.01);
        weights.talker_o.fill(0.01);
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let make = || {
            let mut generator = continuation_generator(&weights, &layers, &residual, &heads);
            generator.prompt_mode = PromptMode::STREAMING_ICL;
            generator.tts_eos = vec![-1.0; HIDDEN];
            generator.reference = Some(ReferencePrompt {
                wrapped_ids: vec![151_644, 77_091, 198, 1, 151_645, 198],
                codec: vec![vec![0.125; HIDDEN]; 2],
            });
            generator
        };
        let mut whole = make();
        let mut live = make();
        let short = live
            .begin_utterance(&prepared(&[1]), UtteranceStart::Continuation)
            .unwrap_err();
        assert!(short.to_string().contains("2 initial target tokens"));
        assert_eq!(live.cached_positions(), 0);
        assert!(live.utterance.is_none());

        whole
            .begin_utterance(&prepared(&[1, 2, 3, 0]), UtteranceStart::Fresh)
            .unwrap();
        live.begin_utterance(&prepared(&[1, 2]), UtteranceStart::Continuation)
            .unwrap();
        assert_eq!(live.kv, whole.kv);
        assert_eq!(
            live.utterance.as_ref().unwrap().pending_logits,
            whole.utterance.as_ref().unwrap().pending_logits
        );
        assert_eq!(live.next_frame().unwrap(), FrameStep::AwaitingText);

        let free = live.utterance.as_ref().unwrap().icl_append_budget.unwrap();
        // Refuse the append at every checkpoint, including the projection and
        // final commit boundary. Each failure leaves the accepted ICL text and
        // frame trajectory intact; the same chunk can then be applied exactly once.
        let mut probe = make();
        probe
            .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Continuation)
            .unwrap();
        let chunk = prepared(&[3, 0]);
        let calls = std::cell::Cell::new(0);
        probe
            .append_text_with_checkpoint(&chunk, &|| {
                calls.set(calls.get() + 1);
                Ok(())
            })
            .unwrap();
        assert!(calls.get() > 2, "projection must check inside the append");
        for stop in 1..=calls.get() {
            let seen = std::cell::Cell::new(0);
            let result = live.append_text_with_checkpoint(&chunk, &|| {
                seen.set(seen.get() + 1);
                if seen.get() == stop {
                    Err(EngineError::Cancelled)
                } else {
                    Ok(())
                }
            });
            assert_eq!(result, Err(EngineError::Cancelled));
            assert_eq!(seen.get(), stop);
            assert_eq!(
                live.utterance.as_ref().unwrap().icl_append_budget,
                Some(free)
            );
            assert_eq!(live.next_frame().unwrap(), FrameStep::AwaitingText);
            assert_eq!(live.kv, whole.kv);
        }
        let oversize = prepared(&vec![3; free + 1]);
        assert!(live.appended_text_tokens(&oversize).is_err());
        assert!(live.append_text(&oversize).is_err());
        assert_eq!(
            live.utterance.as_ref().unwrap().icl_append_budget,
            Some(free)
        );
        for (offset, id) in [3, 0].into_iter().enumerate() {
            live.append_text(&prepared(&[id])).unwrap();
            let expected = whole.next_frame().unwrap();
            assert!(matches!(&expected, FrameStep::Frame(_)));
            assert_eq!(live.next_frame().unwrap(), expected);
            assert_eq!(
                live.utterance.as_ref().unwrap().icl_append_budget,
                Some(free - offset - 1)
            );
            assert_eq!(live.next_frame().unwrap(), FrameStep::AwaitingText);
            assert_eq!(live.kv, whole.kv);
        }
        live.finish_text().unwrap();
        assert!(live.finish_text().is_err());
        let terminal_input = whole.next_frame().unwrap();
        assert!(matches!(&terminal_input, FrameStep::Frame(_)));
        assert_eq!(live.next_frame().unwrap(), terminal_input);
        assert_eq!(live.kv, whole.kv);
        assert_eq!(live.next_frame().unwrap(), FrameStep::Finished);
        assert_eq!(whole.next_frame().unwrap(), FrameStep::Finished);
    }

    /// A fixed synthetic cold-row source over `(ids, rows)` pairs at embed width 4.
    struct FixedColdRows {
        ids: Vec<u32>,
        rows: Vec<f32>,
    }

    impl ColdTextRows for FixedColdRows {
        fn gather_rows(&self, ids: &[u32]) -> Result<(Vec<u32>, Vec<f32>), GenerationError> {
            let mut got_ids = Vec::new();
            let mut rows = Vec::new();
            for &id in ids {
                let Ok(slot) = self.ids.binary_search(&id) else {
                    return Err(GenerationError::new(format!("no cold row for id {id}")));
                };
                got_ids.push(id);
                rows.extend_from_slice(&self.rows[slot * 4..(slot + 1) * 4]);
            }
            Ok((got_ids, rows))
        }
    }

    /// `generator()` with a caller-supplied text table, gather set, and cold-row source —
    /// the cold-row gate needs the two runs to differ ONLY in where id coverage comes from.
    #[allow(clippy::too_many_arguments)] // test helper: explicit beats a params struct here
    fn generator_with_text<'w>(
        weights: &'w TinyWeights,
        micro_layers: &'w [LayerWeights<'w>],
        micro_residual: &'w [&'w [f32]],
        micro_heads: &'w [&'w [f32]],
        residual_feedback: Vec<&'w [f32]>,
        text_table: &'w [f32],
        text_gathered: &'w [u32],
        cold_rows: Option<&'w dyn ColdTextRows>,
    ) -> QwenGenerator<'w> {
        QwenGenerator::new(QwenGeneratorConfig {
            talker_config: talker_config(),
            talker_weights: TalkerWeights {
                layers: vec![weights.talker_layer(); TALKER_LAYER_COUNT],
                final_norm: &weights.norm,
                codec_head: &weights.codec_head,
            },
            text: TextEmbeddingWeights {
                table: text_table,
                gathered: text_gathered,
                embed_width: 4,
                fc1_weight: &weights.text_fc1,
                fc1_bias: &weights.text_fc1_bias,
                fc2_weight: &weights.text_fc2,
                fc2_bias: &weights.text_fc2_bias,
            },
            cold_rows,
            feedback: FeedbackTables {
                talker_codec: &weights.talker_codec_embedding,
                residual: crate::generate::FeedbackResidual::Widened(residual_feedback),
            },
            microdecoder_config: microdecoder_config(),
            microdecoder_weights: MicrodecoderWeights {
                layers: micro_layers,
                talker_codec_embedding: &weights.talker_codec_embedding,
                residual_embeddings: crate::microdecoder::ResidualEmbeddings::Widened(
                    micro_residual.to_vec(),
                ),
                heads: micro_heads,
                final_norm: &weights.norm,
            },
            prompt_mode: PromptMode {
                clone_mode: CloneMode::XVector,
                non_streaming_mode: false,
            },
            header: header(),
            tts_eos: vec![0.5; HIDDEN],
            reference: None,
            sampling_mode: SamplingMode::CanonicalGreedy,
            seed: 7,
        })
    }

    #[test]
    fn text_projection_preserves_mixed_gathered_and_appended_ids_across_blocks() {
        let weights = shared_batch_weights();
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let route = shared_batch_route(&weights);
        let mut generator = shared_batch_generator(
            &weights,
            &layers,
            &residual,
            &heads,
            &route,
            7,
            SamplingMode::Production,
        );
        generator.overlay_ids = vec![4];
        generator.overlay_rows = vec![0.44; generator.text.embed_width];
        let ids: Vec<u32> = (0..talker::TEXT_PROJECTION_BLOCK_ROWS * 2 + 3)
            .map(|i| (i % 5) as u32)
            .collect();
        let expected: Vec<_> = ids
            .iter()
            .map(|id| {
                generator
                    .project_text_ids(std::slice::from_ref(id))
                    .unwrap()
                    .pop()
                    .unwrap()
            })
            .collect();
        assert_eq!(generator.project_text_ids(&ids).unwrap(), expected);
        let mut invalid = ids;
        invalid.push(5);
        assert!(
            generator
                .project_text_ids(&invalid)
                .unwrap_err()
                .to_string()
                .contains("text token 5")
        );
    }

    #[test]
    fn owned_text_rows_match_borrowed_prefill_and_generation() {
        let weights = shared_batch_weights();
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let route = shared_batch_route(&weights);
        let text = prepared(&[1, 2, 3]);
        for sampling in [SamplingMode::CanonicalGreedy, SamplingMode::Production] {
            for icl in [false, true] {
                let make = || {
                    let mut generator = shared_batch_generator(
                        &weights, &layers, &residual, &heads, &route, 37, sampling,
                    );
                    if icl {
                        generator.prompt_mode = PromptMode::STREAMING_ICL;
                        generator.reference = Some(ReferencePrompt {
                            wrapped_ids: vec![151_644, 77_091, 198, 1, 151_645, 198],
                            codec: vec![vec![0.125; HIDDEN]; 2],
                        });
                    }
                    generator
                };
                let mut borrowed = make();
                let ids = vec![0, 1, 2, 3];
                let rows = weights.text_table.clone();
                let ids_pointer = ids.as_ptr();
                let rows_pointer = rows.as_ptr();
                let mut owned = make();
                owned.text.table = &[];
                owned.text.gathered = &[];
                let mut owned = owned.with_owned_text_rows(ids, rows).unwrap();
                assert_eq!(owned.overlay_ids.as_ptr(), ids_pointer);
                assert_eq!(owned.overlay_rows.as_ptr(), rows_pointer);
                assert!(owned.text.table.is_empty());
                assert!(owned.text.gathered.is_empty());
                borrowed
                    .begin_utterance(&text, UtteranceStart::Fresh)
                    .unwrap();
                owned.begin_utterance(&text, UtteranceStart::Fresh).unwrap();
                assert_shared_batch_state(&owned, &borrowed, "owned-row prefill");
                for _ in 0..6 {
                    let expected = borrowed.next_frame().unwrap();
                    let actual = owned.next_frame().unwrap();
                    assert_eq!(actual, expected, "{sampling:?}, ICL={icl}");
                    assert_shared_batch_state(&owned, &borrowed, "owned-row generation");
                    if matches!(actual, FrameStep::Finished) {
                        break;
                    }
                    assert!(matches!(actual, FrameStep::Frame(_)));
                }
            }
        }
    }

    #[test]
    fn owned_text_rows_refuse_malformed_or_already_bound_storage() {
        let weights = TinyWeights::new(0.0);
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let feedback: Vec<_> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();
        let empty = || {
            generator_with_text(
                &weights,
                &layers,
                &residual,
                &heads,
                feedback.clone(),
                &[],
                &[],
                None,
            )
        };
        for (ids, rows) in [
            (vec![2, 1], vec![0.0; 8]),
            (vec![1, 1], vec![0.0; 8]),
            (vec![1], vec![0.0; 3]),
            (vec![1], vec![0.0; 5]),
            (vec![], vec![0.0; 4]),
            (vec![1], vec![f32::NAN; 4]),
            (vec![1], vec![f32::INFINITY; 4]),
        ] {
            assert!(empty().with_owned_text_rows(ids, rows).is_err());
        }
        let mut overflow = empty();
        overflow.text.embed_width = usize::MAX;
        assert!(
            overflow
                .with_owned_text_rows(vec![1, 2], Vec::new())
                .is_err()
        );

        let mut borrowed = empty();
        borrowed.text.table = &weights.text_table;
        assert!(borrowed.with_owned_text_rows(vec![], vec![]).is_err());
        let mut borrowed_ids = empty();
        borrowed_ids.text.gathered = &[0, 1, 2, 3];
        assert!(borrowed_ids.with_owned_text_rows(vec![], vec![]).is_err());

        let owned = empty()
            .with_owned_text_rows(vec![0, 1, 2, 3], weights.text_table.clone())
            .unwrap();
        assert!(owned.with_owned_text_rows(vec![], vec![]).is_err());
        let mut begun = empty()
            .with_owned_text_rows(vec![0, 1, 2, 3], weights.text_table.clone())
            .unwrap();
        begun
            .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Fresh)
            .unwrap();
        // Even after releasing row storage, begun autoregressive state cannot
        // silently be rebound to another request's embeddings.
        begun.overlay_ids.clear();
        begun.overlay_rows.clear();
        assert!(begun.with_owned_text_rows(vec![], vec![]).is_err());
        assert!(empty().with_owned_text_rows(vec![], vec![]).is_ok());
    }

    #[test]
    fn cancellation_during_a_cold_read_stops_later_batches_before_acceptance() {
        struct ColdSource(std::cell::Cell<usize>);

        impl ColdTextRows for ColdSource {
            fn gather_rows(&self, ids: &[u32]) -> Result<(Vec<u32>, Vec<f32>), GenerationError> {
                self.0.set(self.0.get() + ids.len());
                Ok((ids.to_vec(), vec![0.125; 4 * ids.len()]))
            }
        }

        let weights = TinyWeights::new(1.0);
        let layers = vec![weights.micro_layer(); 2];
        let residual: Vec<_> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let heads: Vec<_> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let feedback = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();
        let source = ColdSource(std::cell::Cell::new(0));
        let mut live = generator_with_text(
            &weights,
            &layers,
            &residual,
            &heads,
            feedback,
            &weights.text_table,
            &[0, 1, 2, 3],
            Some(&source),
        );
        live.begin_utterance(&prepared(&[1]), UtteranceStart::Continuation)
            .unwrap();
        assert_eq!(live.next_frame().unwrap(), FrameStep::AwaitingText);
        let ids: Vec<u32> = (4..100).collect();
        let result = live.append_text_with_checkpoint(&prepared(&ids), &|| {
            if source.0.get() == 0 {
                Ok(())
            } else {
                Err(EngineError::Cancelled)
            }
        });
        assert_eq!(result, Err(EngineError::Cancelled));
        assert!((1..ids.len()).contains(&source.0.get()));
        assert_eq!(live.next_frame().unwrap(), FrameStep::AwaitingText);
        live.append_text(&prepared(&[4])).unwrap();
        assert!(matches!(live.next_frame().unwrap(), FrameStep::Frame(_)));
    }

    /// The cold-row gate (bead frankentts-edz0's re-gather seam): a continuation append
    /// reaching an id OUTSIDE the initial gather resolves through the ColdTextRows source
    /// and produces frames bit-identical to a whole-text run whose table simply included
    /// that id from the start. Also pins fail-closed behavior without a source.
    #[test]
    fn appends_outside_the_initial_gather_resolve_through_the_cold_row_source() {
        let weights = TinyWeights::new(1.0);
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let residual_feedback: Vec<&[f32]> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();

        // Row for id 4, absent from TinyWeights' table (ids 0..=3). Kept deliberately in
        // the same magnitude family as the base rows.
        let extended_table: Vec<f32> = weights
            .text_table
            .iter()
            .copied()
            .chain([0.16, 0.17, 0.18, 0.19])
            .collect();
        let extended_gathered: Vec<u32> = vec![0, 1, 2, 3, 4];

        let mut whole = generator_with_text(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback.clone(),
            &extended_table,
            &extended_gathered,
            None,
        );
        whole
            .begin_utterance(&prepared(&[1, 4, 2]), UtteranceStart::Fresh)
            .expect("whole-text begin");
        let mut whole_frames = Vec::new();
        for _ in 0..32 {
            match whole.next_frame().expect("whole frame") {
                FrameStep::Frame(frame) => whole_frames.push(frame),
                FrameStep::Finished => break,
                FrameStep::AwaitingText => panic!("whole run must not stall"),
            }
        }

        // The continuation's PRIMARY table never learns id 4; the source supplies it.
        let source = FixedColdRows {
            ids: vec![4],
            rows: vec![0.16, 0.17, 0.18, 0.19],
        };
        let mut cont = generator_with_text(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback.clone(),
            &weights.text_table,
            &[0, 1, 2, 3],
            Some(&source),
        );
        cont.begin_utterance(&prepared(&[1]), UtteranceStart::Continuation)
            .expect("continuation begin");
        let mut cont_frames = Vec::new();
        let mut fed = 0;
        for _ in 0..64 {
            match cont.next_frame().expect("continuation frame") {
                FrameStep::Frame(frame) => cont_frames.push(frame),
                FrameStep::Finished => break,
                FrameStep::AwaitingText => match fed {
                    0 => {
                        cont.append_text(&prepared(&[4])).expect("cold-id append");
                        fed = 1;
                    }
                    1 => {
                        cont.append_text(&prepared(&[2])).expect("warm-id append");
                        fed = 2;
                    }
                    _ => cont.finish_text().expect("finish"),
                },
            }
        }
        assert_eq!(
            cont_frames, whole_frames,
            "cold-row-resolved continuation diverged from the extended-table whole run"
        );

        // Fail-closed without a source: the same cold append is a clear error, and the
        // utterance survives to keep speaking its admitted text.
        let mut bare = generator_with_text(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback,
            &weights.text_table,
            &[0, 1, 2, 3],
            None,
        );
        bare.begin_utterance(&prepared(&[1]), UtteranceStart::Continuation)
            .expect("continuation begin");
        let error = bare
            .append_text(&prepared(&[4]))
            .expect_err("cold append without a source must fail closed");
        assert!(
            error.to_string().contains("cold-row"),
            "error names the missing capability: {error}"
        );
        assert!(
            matches!(
                bare.next_frame().expect("still runs"),
                FrameStep::AwaitingText
            ),
            "the utterance survives a refused append"
        );
    }

    /// The stall gate: a continuation that CATCHES UP (AwaitingText returned, repeatedly)
    /// and then resumes on appended text produces bit-identical frames to the whole-text
    /// run. Repeated stalled polls must be side-effect-free — no RNG draw, no KV growth,
    /// no position advance — or the resumed run would diverge. This is the generator-seam
    /// half of the standing chunked==whole invariant (bead frankentts-e0wr); the engine-
    /// level wait loop is proven separately in ftts-core.
    #[test]
    fn a_stalled_then_resumed_continuation_matches_the_whole_text_run() {
        let weights = TinyWeights::new(1.0);
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let residual_feedback: Vec<&[f32]> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();

        let mut whole = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback.clone(),
            7,
            SamplingMode::CanonicalGreedy,
        );
        whole
            .begin_utterance(&prepared(&[1, 2, 3]), UtteranceStart::Fresh)
            .expect("whole-text begin");

        // Continuation starts with ONLY the prefill token: zero trailing headroom, so the
        // very first frame catches up and must stall.
        let mut stalled = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback,
            7,
            SamplingMode::CanonicalGreedy,
        );
        stalled
            .begin_utterance(&prepared(&[1]), UtteranceStart::Continuation)
            .expect("continuation begin");

        let positions_before = stalled.cached_positions();
        for poll in 0..3 {
            assert_eq!(
                stalled.next_frame().expect("stalled poll succeeds"),
                FrameStep::AwaitingText,
                "poll {poll}: an exhausted open continuation must stall, not consume pad"
            );
        }
        assert_eq!(
            stalled.cached_positions(),
            positions_before,
            "stalled polls must not grow the KV cache"
        );

        stalled
            .append_text(&prepared(&[2, 3]))
            .expect("append resumes the stream");
        stalled.finish_text().expect("finish the text stream");

        let mut stalled_frames = Vec::new();
        for _ in 0..6 {
            match stalled.next_frame().expect("resumed frame") {
                FrameStep::Frame(frame) => stalled_frames.push(frame),
                FrameStep::Finished => break,
                FrameStep::AwaitingText => panic!("finished stream must not stall again"),
            }
        }
        let mut whole_frames = Vec::new();
        for _ in 0..stalled_frames.len() {
            match whole.next_frame().expect("whole frame") {
                FrameStep::Frame(frame) => whole_frames.push(frame),
                FrameStep::Finished => break,
                FrameStep::AwaitingText => panic!("whole-text utterance must never await text"),
            }
        }
        assert_eq!(
            stalled_frames, whole_frames,
            "a stalled-then-resumed run diverged from the never-stalled run"
        );
    }

    /// Shared driver for the parity gates: run a continuation with a scripted feed
    /// (`chunks[0]` starts the utterance; later chunks are appended on demand whenever
    /// the generator stalls), and assert its frames equal the whole-text run of the
    /// concatenation. Every stall point is exercised by construction when chunks are
    /// single tokens: each boundary waits in AwaitingText until fed.
    fn assert_drip_feed_matches_whole(chunks: &[&[u32]], label: &str) {
        let weights = TinyWeights::new(1.0);
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let residual_feedback: Vec<&[f32]> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();

        let whole_ids: Vec<u32> = chunks
            .iter()
            .flat_map(|chunk| chunk.iter().copied())
            .collect();
        let mut whole = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback.clone(),
            7,
            SamplingMode::CanonicalGreedy,
        );
        whole
            .begin_utterance(&prepared(&whole_ids), UtteranceStart::Fresh)
            .expect("whole-text begin");
        let mut whole_frames = Vec::new();
        for _ in 0..64 {
            match whole.next_frame().expect("whole frame") {
                FrameStep::Frame(frame) => whole_frames.push(frame),
                FrameStep::Finished => break,
                FrameStep::AwaitingText => panic!("{label}: whole-text run stalled"),
            }
        }

        let mut drip = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback,
            7,
            SamplingMode::CanonicalGreedy,
        );
        drip.begin_utterance(&prepared(chunks[0]), UtteranceStart::Continuation)
            .expect("continuation begin");
        let mut pending = chunks[1..].iter();
        let mut finished_text = false;
        let mut drip_frames = Vec::new();
        let mut stalls = 0_usize;
        for _ in 0..512 {
            match drip.next_frame().expect("drip frame") {
                FrameStep::Frame(frame) => drip_frames.push(frame),
                FrameStep::Finished => break,
                FrameStep::AwaitingText => {
                    stalls += 1;
                    match pending.next() {
                        Some(chunk) => drip.append_text(&prepared(chunk)).expect("append"),
                        None => {
                            assert!(!finished_text, "{label}: stalled after finish_text");
                            drip.finish_text().expect("finish");
                            finished_text = true;
                        }
                    }
                }
            }
        }
        assert_eq!(
            drip_frames, whole_frames,
            "{label}: drip-fed codes diverged from whole-text codes (stalls={stalls})"
        );
        // The stall-coverage claim holds only when the model consumed the whole feed:
        // an early EOS (legal for these synthetic weights) ends the run before later
        // boundaries exist, so requiring a stall per boundary there would be false.
        if finished_text {
            assert!(
                stalls >= chunks.len().saturating_sub(1),
                "{label}: expected a stall per boundary, saw {stalls}"
            );
        }
    }

    /// Gate: a stall at EVERY consecutive frame boundary (single-token drip) changes
    /// nothing — the strongest form of the stall metamorphic (bead frankentts-hsio).
    #[test]
    fn single_token_drip_feed_stalling_at_every_boundary_matches_whole_text() {
        assert_drip_feed_matches_whole(&[&[1], &[2], &[3], &[0]], "every-boundary drip");
    }

    /// Gate: EOS-equivalence timings (bead frankentts-hsio). finish_text before the
    /// first frame, and finish_text delivered from inside a stall, both reproduce the
    /// whole-text run exactly; mid-generation finish is covered by
    /// `chunked_appends_match_whole_text_bit_for_bit`.
    #[test]
    fn finish_text_timing_is_equivalence_preserving() {
        // (a) Finish before the first frame == Fresh run of the same text.
        assert_drip_feed_matches_whole(&[&[1]], "finish-before-first-frame");
        // (c) Finish from inside a stall: the driver above always finishes from a stall
        // when the feed runs dry, so a two-chunk case exercises append-then-stall-then-
        // finish; assert_drip_feed_matches_whole verified (a) with zero appends.
        assert_drip_feed_matches_whole(&[&[1], &[2]], "finish-during-stall");
    }

    /// Gate: seeded boundary fuzz (bead frankentts-hsio) — random token sequences split
    /// at random boundaries, every case must match its whole-text run bit for bit. LCG
    /// seeding so any failure names a reproducible case in its label.
    #[test]
    fn random_chunk_boundaries_always_match_the_whole_text_run() {
        let mut state: u64 = 0x00C0_FFEE_D00D_5EED;
        let mut next = move |bound: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % bound
        };
        for case in 0..24 {
            let token_count = 2 + next(6) as usize; // 2..=7 tokens
            // The synthetic table gathers exactly ids 0..=3 (see `gathered` above).
            let ids: Vec<u32> = (0..token_count).map(|_| next(4) as u32).collect();
            // Random split points: each boundary independently starts a new chunk.
            let mut chunks: Vec<Vec<u32>> = vec![vec![ids[0]]];
            for &id in &ids[1..] {
                if next(2) == 0 {
                    chunks.push(Vec::new());
                }
                chunks.last_mut().expect("nonempty").push(id);
            }
            let chunk_slices: Vec<&[u32]> = chunks.iter().map(Vec::as_slice).collect();
            assert_drip_feed_matches_whole(&chunk_slices, &format!("fuzz case {case} ids={ids:?}"));
        }
    }

    /// THE exactness gate: chunk-fed synthesis is bit-identical to whole-text synthesis when
    /// the token stream is identical and each append lands before the frame that would consume
    /// it. Positions, KV, and every code must agree — appending text changes the trailing-row
    /// supply and nothing else.
    #[test]
    fn chunked_appends_match_whole_text_bit_for_bit() {
        let weights = TinyWeights::new(1.0);
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let residual_feedback: Vec<&[f32]> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();

        // Whole text [1, 2, 3]: first row rides in prefill, trailing = [r2, r3, eos].
        let mut whole = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback.clone(),
            7,
            SamplingMode::CanonicalGreedy,
        );
        whole
            .begin_utterance(&prepared(&[1, 2, 3]), UtteranceStart::Fresh)
            .expect("whole-text begin");

        // Chunked: chunk 1 = [1, 2] (two trailing rows of headroom), then [3] arrives while
        // the second frame is the next consumer, then the stream finishes.
        let mut chunked = generator(
            &weights,
            &micro_layers,
            &micro_residual,
            &micro_heads,
            residual_feedback,
            7,
            SamplingMode::CanonicalGreedy,
        );
        chunked
            .begin_utterance(&prepared(&[1, 2]), UtteranceStart::Continuation)
            .expect("continuation begin");
        let mut chunked_frames = Vec::new();
        for frame_index in 0..6 {
            if frame_index == 1 {
                chunked
                    .append_text(&prepared(&[3]))
                    .expect("append before the consuming frame");
            }
            if frame_index == 2 {
                chunked.finish_text().expect("finish the text stream");
            }
            match chunked.next_frame().expect("chunked frame") {
                FrameStep::Frame(frame) => chunked_frames.push(frame),
                FrameStep::Finished => break,
                FrameStep::AwaitingText => panic!("chunked run stalled: append landed late"),
            }
        }

        let mut whole_frames = Vec::new();
        for _ in 0..chunked_frames.len() {
            match whole.next_frame().expect("whole frame") {
                FrameStep::Frame(frame) => whole_frames.push(frame),
                FrameStep::Finished => break,
                FrameStep::AwaitingText => panic!("whole-text utterance must never await text"),
            }
        }

        assert_eq!(
            chunked_frames, whole_frames,
            "chunk-fed codes diverged from whole-text codes"
        );
        // Position invariance: the append changed nothing about mRoPE numbering.
        assert_eq!(
            chunked.cached_positions(),
            whole.cached_positions(),
            "appended text must not shift talker positions"
        );
        assert_eq!(
            chunked.utterance.as_ref().expect("state").next_position,
            whole.utterance.as_ref().expect("state").next_position,
        );
    }

    #[test]
    fn continuation_admission_counts_target_tokens_without_assistant_wrappers() {
        let weights = TinyWeights::new(1.0);
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let mut generator =
            continuation_generator(&weights, &micro_layers, &micro_residual, &micro_heads);
        let empty = prepared(&[]);
        assert_eq!(empty.token_ids.len(), 8, "the wrapper is not spoken text");
        assert_eq!(generator.appended_text_tokens(&empty).unwrap(), 0);
        assert_eq!(
            generator
                .appended_text_tokens(&prepared(&[1, 2, 3]))
                .unwrap(),
            3
        );
        let mut malformed = empty.clone();
        malformed.token_ids[0] = 0;
        assert!(generator.appended_text_tokens(&malformed).is_err());
        malformed.token_ids.clear();
        assert!(generator.appended_text_tokens(&malformed).is_err());
        assert_eq!(generator.cached_positions(), 0, "counting must not prefill");

        generator
            .begin_utterance(&prepared(&[1]), UtteranceStart::Continuation)
            .expect("begin continuation");
        let before = generator
            .utterance
            .as_ref()
            .expect("state")
            .trailing_text_hidden
            .clone();
        let positions = generator.cached_positions();
        generator.append_text(&empty).expect("empty append");
        assert_eq!(
            generator
                .utterance
                .as_ref()
                .expect("state")
                .trailing_text_hidden,
            before,
            "a wrapper-only append supplies no rows and cannot resume speech"
        );
        assert_eq!(generator.cached_positions(), positions);
    }

    #[test]
    fn continuation_holds_the_terminal_until_finish_text() {
        let weights = TinyWeights::new(1.0);
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let mut cont_gen =
            continuation_generator(&weights, &micro_layers, &micro_residual, &micro_heads);
        cont_gen
            .begin_utterance(&prepared(&[1]), UtteranceStart::Continuation)
            .expect("continuation begin");
        let state = cont_gen.utterance.as_ref().expect("state exists");
        assert!(state.continuation && !state.text_finished);
        let eos = vec![0.5; HIDDEN];
        assert!(
            state
                .trailing_text_hidden
                .last()
                .is_none_or(|row| row != &eos),
            "the terminal EOS must be held out of the stream"
        );

        cont_gen
            .finish_text()
            .expect("finish releases the terminal");
        let state = cont_gen.utterance.as_ref().expect("state exists");
        assert!(state.text_finished);
        assert_eq!(
            state.trailing_text_hidden.last().expect("terminal present"),
            &eos,
            "finish_text must append exactly the configured tts_eos row"
        );
    }

    #[test]
    fn continuation_errors_are_clean_not_panics() {
        let weights = TinyWeights::new(1.0);
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let mut cont_gen =
            continuation_generator(&weights, &micro_layers, &micro_residual, &micro_heads);
        assert!(
            cont_gen.append_text(&prepared(&[1])).is_err(),
            "before begin"
        );
        assert!(cont_gen.finish_text().is_err(), "finish before begin");

        cont_gen
            .begin_utterance(&prepared(&[1]), UtteranceStart::Fresh)
            .expect("fresh begin");
        assert!(
            cont_gen.append_text(&prepared(&[2])).is_err(),
            "append on a fresh utterance is rejected"
        );
        assert!(
            cont_gen.finish_text().is_err(),
            "finish on a fresh utterance is rejected"
        );

        cont_gen
            .begin_utterance(&prepared(&[1]), UtteranceStart::Continuation)
            .expect("continuation begin");
        cont_gen.finish_text().expect("first finish");
        assert!(cont_gen.finish_text().is_err(), "double finish is rejected");
        assert!(
            cont_gen.append_text(&prepared(&[2])).is_err(),
            "append after finish"
        );
    }

    #[test]
    fn non_streaming_prompts_reject_continuations() {
        let weights = TinyWeights::new(1.0);
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let residual_feedback: Vec<&[f32]> = weights
            .residual_feedback
            .iter()
            .map(Vec::as_slice)
            .collect();
        let mut cont_gen = QwenGenerator::new(QwenGeneratorConfig {
            talker_config: talker_config(),
            talker_weights: TalkerWeights {
                layers: vec![weights.talker_layer(); TALKER_LAYER_COUNT],
                final_norm: &weights.norm,
                codec_head: &weights.codec_head,
            },
            text: TextEmbeddingWeights {
                table: &weights.text_table,
                gathered: &[0, 1, 2, 3],
                embed_width: 4,
                fc1_weight: &weights.text_fc1,
                fc1_bias: &weights.text_fc1_bias,
                fc2_weight: &weights.text_fc2,
                fc2_bias: &weights.text_fc2_bias,
            },
            cold_rows: None,
            feedback: FeedbackTables {
                talker_codec: &weights.talker_codec_embedding,
                residual: crate::generate::FeedbackResidual::Widened(residual_feedback),
            },
            microdecoder_config: microdecoder_config(),
            microdecoder_weights: MicrodecoderWeights {
                layers: &micro_layers,
                talker_codec_embedding: &weights.talker_codec_embedding,
                residual_embeddings: crate::microdecoder::ResidualEmbeddings::Widened(
                    micro_residual.to_vec(),
                ),
                heads: &micro_heads,
                final_norm: &weights.norm,
            },
            prompt_mode: PromptMode {
                clone_mode: CloneMode::XVector,
                non_streaming_mode: true,
            },
            header: header(),
            tts_eos: vec![0.5; HIDDEN],
            reference: None,
            sampling_mode: SamplingMode::CanonicalGreedy,
            seed: 7,
        });
        let error = cont_gen
            .begin_utterance(&prepared(&[1]), UtteranceStart::Continuation)
            .expect_err("non-streaming must reject continuations");
        assert!(
            error.to_string().contains("streaming prompt assembly"),
            "error should name the requirement: {error}"
        );
    }

    /// Cost receipt for the session's per-chunk append path (bead frankentts-g6an): the
    /// gather + projection must fit inside one 80 ms frame budget with room to spare. Measured
    /// on the tiny synthetic weights — the real-weights receipt lands with the session e2e;
    /// this one exists to catch a gross algorithmic regression (an accidental O(n²) copy).
    #[test]
    fn append_cost_fits_inside_one_frame_budget() {
        let weights = TinyWeights::new(1.0);
        let micro_layers = vec![weights.micro_layer(); 2];
        let micro_residual: Vec<&[f32]> = weights
            .micro_residual_embeddings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let micro_heads: Vec<&[f32]> = weights.micro_heads.iter().map(Vec::as_slice).collect();
        let mut cont_gen =
            continuation_generator(&weights, &micro_layers, &micro_residual, &micro_heads);
        cont_gen
            .begin_utterance(&prepared(&[1]), UtteranceStart::Continuation)
            .expect("begin");
        let chunk: Vec<u32> = std::iter::repeat_n(2_u32, 25).collect();
        let chunk = prepared(&chunk);
        let started = std::time::Instant::now();
        cont_gen.append_text(&chunk).expect("append succeeds");
        let elapsed = started.elapsed();
        println!(
            "append receipt (tiny synthetic weights, 25 tokens): {elapsed:?}; frame budget 80 ms"
        );
        assert!(
            elapsed < std::time::Duration::from_millis(80),
            "append cost {elapsed:?} exceeded the 80 ms frame budget"
        );
    }
}

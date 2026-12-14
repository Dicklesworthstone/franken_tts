//! Hydration of the pinned Qwen3-TTS checkpoint into the borrowed weight structs.
//!
//! Every other module in this crate takes `&[f32]` slices and knows nothing about files. This one
//! is the single place that reads a `.safetensors` checkpoint and produces owned buffers those
//! slices can point into, so `ftts say` and the conformance tests hydrate the *same* way instead
//! of each growing its own copy of two hundred tensor names.
//!
//! # Two checkpoints, not one
//!
//! The talker, microdecoder, and embeddings live in the main `model.safetensors`; the codec
//! decoder lives in `speech_tokenizer/model.safetensors`. They are loaded independently
//! ([`TalkerCheckpoint`], [`CodecCheckpoint`]) because the codec is useful on its own — decoding a
//! captured code stream to PCM needs no talker at all.
//!
//! # The cold text embedding is gathered, never widened whole
//!
//! `talker.model.text_embedding.weight` is `[151936, 2048]`: 622 MB of bf16, and 1.24 GB once
//! widened to `f32`. An utterance touches a few dozen rows of it. [`TextEmbeddingTable::gather`]
//! therefore materializes ONLY the requested rows, compactly, located by binary search on the
//! sorted gathered-id list. (An earlier revision allocated the full-vocab stride and relied on
//! lazy zero pages; wasm linear memory has no lazy pages, and the 1.24 GB commit was the
//! difference between the browser engine synthesizing and dying at the 4 GB ceiling.) Token ids
//! themselves are never remapped — the wrapper-id checks in [`crate::prompt`] see real ids; only
//! the storage is compact. This is the `ColdTextEmbedding` access class of the plan showing up as
//! a concrete allocation policy, not an optimization to schedule later.
//!
//! # The prompt header is derived, not invented
//!
//! [`TalkerCheckpoint::xvector_header`] builds the common prompt header from checkpoint tensors
//! and pinned token ids. Every one of its rows was solved against the ft7 oracle capture — see
//! `crates/ftts-conformance/tests/prompt_header_derivation.rs`, which reproduces the reference's
//! own `inputs_embeds` from these tensors and fails if any row drifts. Nothing here is a
//! plausible-looking zero vector.

use crate::codec::{
    CausalConvWeights, CausalTransposeConvWeights, CodecConfig, CodecConvNextWeights,
    CodecDecoderBlockWeights, CodecDecoderWeights, CodecError, CodecPreTransformerWeights,
    CodecResidualUnitWeights, CodecTransformerLayerWeights, CodecUpsampleStageWeights,
    MaterializedCodebook, SplitResidualVectorQuantizer, decode_codec_offline,
};
use crate::generate::{FeedbackTables, TextEmbeddingWeights};
use crate::microdecoder::{
    LayerWeights, MicrodecoderConfig, MicrodecoderWeights, RESIDUAL_DEPTHS, RESIDUAL_VOCAB,
    ResidualEmbeddings,
};
use crate::prompt::{HiddenState, PromptHeader, ROLE_PREFIX_IDS};
use crate::talker::PRIMARY_CODE_VOCAB_SIZE;
use crate::talker::{TalkerLayerWeights, TalkerWeights};
use ftts_artifacts::{
    fttsq::{MappedFttsq, StoredDtype},
    safetensors::SafetensorsFile,
};
use ftts_core::{EngineError, SynthesisLanguage};
use ftts_kernels::int8::QuantizedMatrix;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

/// Talker decoder layers in the pinned Base checkpoint.
pub const TALKER_LAYER_COUNT: usize = 28;

/// Code groups per frame: one primary plus fifteen residuals.
pub const CODE_GROUP_COUNT: usize = 16;

/// Width of the talker hidden state.
pub const TALKER_HIDDEN: usize = 1_024;

/// Width of one cold text-embedding row, before the text projection narrows it to the hidden size.
pub const TEXT_EMBED_WIDTH: usize = 2_048;

/// Rows in the cold text embedding table.
pub const TEXT_VOCAB: usize = 151_936;

/// `<|im_end|>` — closes the assistant wrapper.
pub const IM_END_TOKEN_ID: u32 = 151_645;

/// Newline, the third id of the role prefix and of the target suffix.
pub const NEWLINE_TOKEN_ID: u32 = 198;

/// The text-side TTS pad id, summed into every codec-only header position.
pub const TTS_PAD_TOKEN_ID: u32 = 151_671;

/// The text-side TTS BOS id, which marks the last header position.
pub const TTS_BOS_TOKEN_ID: u32 = 151_672;

/// The text-side TTS EOS id, which trails the target text.
pub const TTS_EOS_TOKEN_ID: u32 = 151_673;

/// Codec-side pad id (`talker_config.codec_pad_id`).
pub const CODEC_PAD_ID: usize = 2_148;

/// Codec-side BOS id (`talker_config.codec_bos_id`).
pub const CODEC_BOS_ID: usize = 2_149;

/// Codec-side think-block open id (`talker_config.codec_think_id`).
pub const CODEC_THINK_ID: usize = 2_154;

/// Codec-side automatic-language id (`talker_config.codec_nothink_id`).
pub const CODEC_NOTHINK_ID: usize = 2_155;

/// Codec-side think BOS id (`talker_config.codec_think_bos_id`).
pub const CODEC_THINK_BOS_ID: usize = 2_156;

/// Codec-side think EOS id (`talker_config.codec_think_eos_id`).
pub const CODEC_THINK_EOS_ID: usize = 2_157;

/// `talker_config.codec_language_id.english`.
pub const CODEC_LANGUAGE_ENGLISH_ID: usize = 2_050;

/// The language id from the pinned Base checkpoint config, or no id for automatic inference.
///
/// Every branch is covered by the synthetic structural captures generated by
/// `scripts/capture_prompt_language_headers.py` from the digest-verified pinned upstream
/// prompt builder. These captures establish token placement, not multilingual audio quality.
#[must_use]
pub const fn codec_language_id(language: SynthesisLanguage) -> Option<usize> {
    match language {
        SynthesisLanguage::Auto => None,
        SynthesisLanguage::Chinese => Some(2_055),
        SynthesisLanguage::English => Some(CODEC_LANGUAGE_ENGLISH_ID),
        SynthesisLanguage::German => Some(2_053),
        SynthesisLanguage::Italian => Some(2_070),
        SynthesisLanguage::Portuguese => Some(2_071),
        SynthesisLanguage::Spanish => Some(2_054),
        SynthesisLanguage::Japanese => Some(2_058),
        SynthesisLanguage::Korean => Some(2_064),
        SynthesisLanguage::French => Some(2_061),
        SynthesisLanguage::Russian => Some(2_069),
    }
}

/// Number of common prefill positions before either clone mode adds text or reference codes.
/// The header contains the role prefix, think-block tags, speaker, and codec pad. The
/// assembler holds codec BOS back for the next position.
#[must_use]
pub fn clone_header_positions(language: SynthesisLanguage) -> usize {
    ROLE_PREFIX_IDS.len() + codec_think_tags(language).count() + 2
}

fn codec_think_tags(language: SynthesisLanguage) -> impl Iterator<Item = usize> {
    let language_id = codec_language_id(language);
    [
        Some(if language_id.is_some() {
            CODEC_THINK_ID
        } else {
            CODEC_NOTHINK_ID
        }),
        Some(CODEC_THINK_BOS_ID),
        language_id,
        Some(CODEC_THINK_EOS_ID),
    ]
    .into_iter()
    .flatten()
}

/// The exact assistant wrapper the reference puts around target text.
///
/// [`crate::prompt::extract_prompt_text_ids`] slices `input_id[:, 3:-5]` back off, so these two
/// must stay in agreement: the wrapper written here is the wrapper stripped there.
const TARGET_SUFFIX_IDS: [u32; 5] = [
    IM_END_TOKEN_ID,
    NEWLINE_TOKEN_ID,
    ROLE_PREFIX_IDS[0],
    ROLE_PREFIX_IDS[1],
    ROLE_PREFIX_IDS[2],
];

/// A checkpoint that cannot be hydrated into a usable model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckpointError {
    /// The caller withdrew the load or its work budget expired. No partially
    /// hydrated checkpoint is published, and scoped workers stop before return.
    Interrupted(EngineError),
    /// The file could not be opened or mapped.
    Open { path: PathBuf, detail: String },
    /// A required tensor is absent from the checkpoint.
    MissingTensor { path: PathBuf, tensor: String },
    /// A tensor is present but not the shape this model requires.
    TensorShape {
        tensor: String,
        expected: usize,
        actual: usize,
    },
    /// A tensor has the right element count but the wrong declared axes.
    ///
    /// This is the silent-transpose defense: a `[in, out]` projection stored where `[out, in]`
    /// is required passes every element-count check and produces confident wrong audio. The
    /// declared shape metadata is the one place the orientation is visible before compute.
    TensorAxes {
        tensor: String,
        expected: String,
        actual: Vec<usize>,
    },
    /// A digest-verified canonical artifact carries a tensor representation this f32 engine
    /// cannot hydrate safely.
    ArtifactTensor {
        path: PathBuf,
        tensor: String,
        detail: String,
    },
    /// An ICL reference codec code is outside its group's vocabulary, or the code slice is
    /// not a whole number of 16-group frames.
    IclCodecCode {
        index: usize,
        code: usize,
        vocab: usize,
    },
    /// The ICL reference code stream is not a multiple of one frame (16 groups).
    IclCodecFrameLength { len: usize, group_count: usize },
    /// A speaker vector was supplied at the wrong width.
    SpeakerWidth { expected: usize, actual: usize },
    /// The codec refused to decode.
    Codec(CodecError),
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Interrupted(error) => write!(formatter, "checkpoint hydration stopped: {error}"),
            Self::Open { path, detail } => {
                write!(
                    formatter,
                    "cannot open checkpoint {}: {detail}",
                    path.display()
                )
            }
            Self::MissingTensor { path, tensor } => write!(
                formatter,
                "checkpoint {} has no tensor `{tensor}`; this is not a pinned Qwen3-TTS checkpoint",
                path.display()
            ),
            Self::TensorShape {
                tensor,
                expected,
                actual,
            } => write!(
                formatter,
                "tensor `{tensor}` holds {actual} elements, expected {expected}"
            ),
            Self::TensorAxes {
                tensor,
                expected,
                actual,
            } => write!(
                formatter,
                "tensor `{tensor}` declares shape {actual:?}, expected {expected}; \
                 a transposed or reshaped export cannot be hydrated"
            ),
            Self::ArtifactTensor {
                path,
                tensor,
                detail,
            } => write!(
                formatter,
                "canonical artifact {} cannot hydrate tensor `{tensor}`: {detail}",
                path.display()
            ),
            Self::IclCodecCode { index, code, vocab } => write!(
                formatter,
                "reference codec code[{index}] = {code} is outside this group's vocab of {vocab}"
            ),
            Self::IclCodecFrameLength { len, group_count } => write!(
                formatter,
                "reference codec stream length {len} is not a multiple of one frame \
                 ({group_count} groups)"
            ),
            Self::SpeakerWidth { expected, actual } => write!(
                formatter,
                "speaker embedding is {actual} floats wide, expected {expected}"
            ),
            Self::Codec(error) => write!(formatter, "codec decode failed: {error:?}"),
        }
    }
}

impl std::error::Error for CheckpointError {}

/// Preserve a late interruption even when the same operation also failed. The
/// callback may run on hydration workers and must not invoke UI callbacks.
fn hydrate_checked<T>(
    checkpoint: &(dyn Fn() -> Result<(), EngineError> + Sync),
    operation: impl FnOnce() -> Result<T, CheckpointError>,
) -> Result<T, CheckpointError> {
    checkpoint().map_err(CheckpointError::Interrupted)?;
    let result = operation();
    checkpoint().map_err(CheckpointError::Interrupted)?;
    result
}

/// Widen a whole tensor to owned `f32`.
pub(crate) fn widen(
    file: &SafetensorsFile,
    path: &Path,
    name: &str,
) -> Result<Vec<f32>, CheckpointError> {
    let view = file
        .view(name)
        .ok_or_else(|| CheckpointError::MissingTensor {
            path: path.to_path_buf(),
            tensor: name.to_owned(),
        })?;
    // One upfront probe instead of a per-element branch: `get_f32` only fails on byte-range
    // overflow, and the range is contiguous, so if the LAST element is readable every element
    // is. Silently hydrating unreadable elements as 0.0 (the old behavior) is exactly the kind
    // of quiet corruption `gather` already refuses loudly.
    if !view.is_empty() && view.get_f32(view.len() - 1).is_none() {
        return Err(CheckpointError::ArtifactTensor {
            path: path.to_path_buf(),
            tensor: name.to_owned(),
            detail: "declared element count exceeds the stored bytes".to_owned(),
        });
    }
    let mut out = vec![0.0f32; view.len()];
    for (index, slot) in out.iter_mut().enumerate() {
        let value = view.get_f32(index).unwrap_or(0.0);
        if !value.is_finite() {
            return Err(CheckpointError::ArtifactTensor {
                path: path.to_path_buf(),
                tensor: name.to_owned(),
                detail: format!("non-finite value at element {index}"),
            });
        }
        *slot = value;
    }
    Ok(out)
}

/// Expected declared axes for one hydrated tensor.
///
/// `Matrix { rows: None, .. }` pins only the input axis — used where the output axis is a
/// vocabulary whose size this crate does not own — which still catches every transpose,
/// because a transposed `[in, out]` store puts the wrong extent in the input position.
#[derive(Clone)]
pub(crate) enum ShapeSpec {
    Vector(usize),
    Matrix { rows: Option<usize>, cols: usize },
}

impl ShapeSpec {
    fn describe(&self) -> String {
        match self {
            Self::Vector(n) => format!("[{n}]"),
            Self::Matrix {
                rows: Some(r),
                cols,
            } => format!("[{r}, {cols}]"),
            Self::Matrix { rows: None, cols } => format!("[_, {cols}]"),
        }
    }

    fn check(&self, tensor: &str, shape: &[usize]) -> Result<(), CheckpointError> {
        let ok = match self {
            Self::Vector(n) => shape == [*n],
            Self::Matrix { rows, cols } => {
                shape.len() == 2
                    && shape[1] == *cols
                    && rows.is_none_or(|expected| shape[0] == expected)
            }
        };
        if ok {
            Ok(())
        } else {
            Err(CheckpointError::TensorAxes {
                tensor: tensor.to_owned(),
                expected: self.describe(),
                actual: shape.to_vec(),
            })
        }
    }
}

pub(crate) fn widen_exact(
    file: &SafetensorsFile,
    path: &Path,
    name: &str,
    expected: usize,
) -> Result<Vec<f32>, CheckpointError> {
    let values = widen(file, path, name)?;
    if values.len() != expected {
        return Err(CheckpointError::TensorShape {
            tensor: name.to_owned(),
            expected,
            actual: values.len(),
        });
    }
    Ok(values)
}

pub(crate) fn open(path: &Path) -> Result<SafetensorsFile, CheckpointError> {
    SafetensorsFile::open(path).map_err(|error| CheckpointError::Open {
        path: path.to_path_buf(),
        detail: format!("{error:?}"),
    })
}

fn artifact_tensor_error(path: &Path, tensor: &str, detail: impl Into<String>) -> CheckpointError {
    CheckpointError::ArtifactTensor {
        path: path.to_path_buf(),
        tensor: tensor.to_owned(),
        detail: detail.into(),
    }
}

fn artifact_element_count(
    artifact: &MappedFttsq,
    path: &Path,
    name: &str,
) -> Result<usize, CheckpointError> {
    let entry = artifact
        .reader()
        .tensor(name)
        .ok_or_else(|| CheckpointError::MissingTensor {
            path: path.to_path_buf(),
            tensor: name.to_owned(),
        })?;
    entry
        .elements()
        .and_then(|elements| usize::try_from(elements).ok())
        .ok_or_else(|| artifact_tensor_error(path, name, "logical element count exceeds usize"))
}

fn artifact_f32_chunks<'a>(
    artifact: &'a MappedFttsq,
    path: &Path,
    name: &str,
) -> Result<&'a [[u8; 4]], CheckpointError> {
    let entry = artifact
        .reader()
        .tensor(name)
        .ok_or_else(|| CheckpointError::MissingTensor {
            path: path.to_path_buf(),
            tensor: name.to_owned(),
        })?;
    if entry.dtype != StoredDtype::F32 {
        return Err(artifact_tensor_error(
            path,
            name,
            format!("expected f32 scales, found {}", entry.dtype),
        ));
    }
    let elements = artifact_element_count(artifact, path, name)?;
    let bytes = artifact
        .tensor_bytes(name)
        .map_err(|error| artifact_tensor_error(path, name, error.to_string()))?;
    if elements.checked_mul(4) != Some(bytes.len()) {
        return Err(artifact_tensor_error(
            path,
            name,
            "f32 payload length does not match its logical element count",
        ));
    }
    Ok(bytes.as_chunks::<4>().0)
}

fn artifact_f32_values(
    artifact: &MappedFttsq,
    path: &Path,
    name: &str,
) -> Result<Vec<f32>, CheckpointError> {
    let chunks = artifact_f32_chunks(artifact, path, name)?;
    let mut values = Vec::with_capacity(chunks.len());
    for (index, chunk) in chunks.iter().enumerate() {
        let value = f32::from_le_bytes(*chunk);
        if !value.is_finite() {
            return Err(artifact_tensor_error(
                path,
                name,
                format!("non-finite value at element {index}"),
            ));
        }
        values.push(value);
    }
    Ok(values)
}

/// Open a canonical `.fttsq` artifact with its integrity checks, as a [`CheckpointError`].
pub(crate) fn open_fttsq(path: &Path) -> Result<MappedFttsq, CheckpointError> {
    MappedFttsq::open(path).map_err(|error| CheckpointError::Open {
        path: path.to_path_buf(),
        detail: error.to_string(),
    })
}

/// Widen one canonical-artifact tensor for the f32 baseline engine.
///
/// Q8 matrices use the converter's exact row-major layout: signed payload bytes followed by an
/// f32 scale for every output channel. Keeping this reconstruction at the accessor boundary lets
/// the current f32 engine execute canonical artifacts without acquiring a second quantization
/// recipe or materializing the cold text embedding.
pub(crate) fn widen_fttsq(
    artifact: &MappedFttsq,
    path: &Path,
    name: &str,
) -> Result<Vec<f32>, CheckpointError> {
    let entry = artifact
        .reader()
        .tensor(name)
        .ok_or_else(|| CheckpointError::MissingTensor {
            path: path.to_path_buf(),
            tensor: name.to_owned(),
        })?;
    let dtype = entry.dtype;
    let shape = entry.shape.clone();
    let scales_name = entry.scales.clone();
    let elements = artifact_element_count(artifact, path, name)?;
    let bytes = artifact
        .tensor_bytes(name)
        .map_err(|error| artifact_tensor_error(path, name, error.to_string()))?;

    match dtype {
        StoredDtype::Bf16 => {
            if bytes.len() != elements.saturating_mul(2) {
                return Err(artifact_tensor_error(
                    path,
                    name,
                    "bf16 payload length does not match its logical element count",
                ));
            }
            let mut values = Vec::with_capacity(elements);
            for (index, chunk) in bytes.as_chunks::<2>().0.iter().enumerate() {
                let bits = u32::from(u16::from_le_bytes(*chunk)) << 16;
                let value = f32::from_bits(bits);
                if !value.is_finite() {
                    return Err(artifact_tensor_error(
                        path,
                        name,
                        format!("non-finite value at element {index}"),
                    ));
                }
                values.push(value);
            }
            Ok(values)
        }
        StoredDtype::F32 => artifact_f32_values(artifact, path, name),
        StoredDtype::Q8 => {
            let rows = shape
                .first()
                .copied()
                .and_then(|rows| usize::try_from(rows).ok())
                .filter(|rows| *rows > 0)
                .ok_or_else(|| {
                    artifact_tensor_error(path, name, "q8 tensor must have a non-empty row axis")
                })?;
            let width = elements
                .checked_div(rows)
                .filter(|width| *width > 0)
                .ok_or_else(|| {
                    artifact_tensor_error(
                        path,
                        name,
                        "q8 tensor shape has zero-width output channels",
                    )
                })?;
            if width.checked_mul(rows) != Some(elements) || bytes.len() != elements {
                return Err(artifact_tensor_error(
                    path,
                    name,
                    "q8 payload length does not match its logical matrix shape",
                ));
            }
            let scales_name = scales_name.ok_or_else(|| {
                artifact_tensor_error(path, name, "q8 tensor is missing its per-row scales")
            })?;
            let scales = artifact_f32_values(artifact, path, &scales_name)?;
            if scales.len() != rows {
                return Err(artifact_tensor_error(
                    path,
                    name,
                    format!(
                        "q8 tensor has {} output rows but {} scales",
                        rows,
                        scales.len()
                    ),
                ));
            }
            if let Some((index, scale)) = scales
                .iter()
                .copied()
                .enumerate()
                .find(|(_, scale)| !crate::generate::q8_scale_is_executable(*scale))
            {
                return Err(artifact_tensor_error(
                    path,
                    &scales_name,
                    format!("invalid Q8 scale {scale} at row {index}"),
                ));
            }
            let mut values = Vec::with_capacity(elements);
            for (index, value) in bytes.iter().enumerate() {
                values.push(f32::from(i8::from_ne_bytes([*value])) * scales[index / width]);
            }
            Ok(values)
        }
        StoredDtype::Q4 => Err(artifact_tensor_error(
            path,
            name,
            "q4 storage is not admitted by the f32 baseline loader",
        )),
    }
}

/// The eleven per-layer tensors shared by the talker and the microdecoder, in field order.
struct OwnedAttentionLayer {
    tensors: [Vec<f32>; 11],
}

/// The eleven per-layer tensor name suffixes, in [`OwnedAttentionLayer`] field order.
const ATTENTION_LAYER_SUFFIXES: [&str; 11] = [
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "self_attn.o_proj.weight",
    "post_attention_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
];

/// The seven projection suffixes whose f32 widening the armed int8 route never reads.
///
/// `forward_talker_q8` / the microdecoder q8 step consume [`ATTENTION_LAYER_SUFFIXES`] norms plus
/// the artifact's own Q8 tables; the f32 projections exist only for the f32 reference forward and
/// the requantize fallback. When neither can run (stack armed, artifact hydration enabled, and
/// the artifact verifiably carries the tensor as Q8), widening them is pure startup and memory
/// waste — ~2.5 GB of f32 nobody reads.
const HOT_PROJECTION_SUFFIXES: [&str; 7] = [
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
];

/// Which decode surfaces may skip widening at hydration.
///
/// `talker`/`micro` skip the seven per-layer hot projections of each stack. `micro_heads`
/// skips the microdecoder's fifteen per-depth scoring heads: they feed only the int8
/// coarse-score path, which reads the artifact's per-row Q8 bytes natively (bead
/// frankentts-x7bt), so a widened copy is pure startup cost when the artifact verifiably
/// carries all fifteen as Q8 — all-or-nothing, like a layer's projections.
///
/// All flags must reflect the CURRENT armed route for this process: an elided surface's
/// f32 slices are empty, and the f32 forward fails loudly (never silently) if a route
/// change routes it back through f32 arithmetic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HotElision {
    /// Skip the talker stack's seven per-layer projections.
    pub talker: bool,
    /// Skip the microdecoder stack's seven per-layer projections.
    pub micro: bool,
    /// Skip widening the microdecoder's fifteen per-depth heads.
    pub micro_heads: bool,
    /// Skip widening the microdecoder's fifteen per-depth residual embedding tables
    /// (positions 2..=15). They feed two consumers — the microdecoder step gather and
    /// the talker's every-frame feedback sum — and both dequantize rows on demand with
    /// bit-exact parity against the stored bytes, so a widened copy is pure resident
    /// cost (~31 MB) when the artifact verifiably carries all fifteen as Q8
    /// (bead frankentts-x7bt).
    pub residual_embeddings: bool,
}

/// Widens `names` concurrently, returning the tensors in the order the names were given.
///
/// Hydration writes gigabytes of freshly widened f32 and was measured wholly serial at ~0.4 GB/s
/// on one core; the tensors are independent, so a scoped worker pool with an atomic cursor turns
/// the load into a page-fault-and-memcpy race instead. Output order is positional and each
/// tensor's bytes are computed exactly as the serial loop computed them, so the result is
/// byte-identical to sequential hydration — the parallelism has no numeric surface. This is
/// startup-only work, deliberately outside the decode path's `KernelTeam` discipline.
///
/// The first error wins and is returned after every worker has stopped.
fn widen_many(
    names: &[(String, bool, ShapeSpec)],
    widen_tensor: &(dyn Fn(&str) -> Result<Vec<f32>, CheckpointError> + Sync),
) -> Result<Vec<Vec<f32>>, CheckpointError> {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // Interleaved A/B under a heavily loaded host measured uncapped hydration workers LOSING ~2x
    // to the serial walk (context-switch thrash against external load); a small fixed team keeps
    // the win on a quiet machine without fighting a busy one. FTTS_LOAD_THREADS overrides; 1 is
    // the serial walk.
    let workers = std::env::var("FTTS_LOAD_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map_or(1, std::num::NonZeroUsize::get)
                .div_euclid(2)
                .min(6)
        })
        .min(names.len())
        .max(1);
    if workers == 1 {
        return names
            .iter()
            .map(|(name, elided, _)| {
                if *elided {
                    Ok(Vec::new())
                } else {
                    widen_tensor(name)
                }
            })
            .collect();
    }

    let cursor = AtomicUsize::new(0);
    let slots: Mutex<Vec<Option<Vec<f32>>>> = Mutex::new((0..names.len()).map(|_| None).collect());
    let first_error: Mutex<Option<CheckpointError>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let index = cursor.fetch_add(1, Ordering::Relaxed);
                    if index >= names.len() || first_error.lock().expect("error slot").is_some() {
                        return;
                    }
                    let (name, elided, _) = &names[index];
                    let outcome = if *elided {
                        Ok(Vec::new())
                    } else {
                        widen_tensor(name)
                    };
                    match outcome {
                        Ok(tensor) => {
                            slots.lock().expect("tensor slots")[index] = Some(tensor);
                        }
                        Err(error) => {
                            first_error.lock().expect("error slot").get_or_insert(error);
                            return;
                        }
                    }
                }
            });
        }
    });
    if let Some(error) = first_error.into_inner().expect("error slot") {
        return Err(error);
    }
    Ok(slots
        .into_inner()
        .expect("tensor slots")
        .into_iter()
        .map(|slot| slot.expect("every tensor hydrated or an error was returned"))
        .collect())
}

impl OwnedAttentionLayer {
    /// Reassembles a layer from eleven already-widened tensors in
    /// [`ATTENTION_LAYER_SUFFIXES`] order.
    fn from_widened(tensors: impl Iterator<Item = Vec<f32>>) -> Self {
        let mut slots: [Vec<f32>; 11] = Default::default();
        let mut count = 0;
        for (slot, tensor) in slots.iter_mut().zip(tensors) {
            *slot = tensor;
            count += 1;
        }
        assert_eq!(count, 11, "a layer is exactly eleven tensors");
        Self { tensors: slots }
    }

    fn talker(&self) -> TalkerLayerWeights<'_> {
        let t = &self.tensors;
        TalkerLayerWeights {
            input_layernorm: &t[0],
            q_proj: &t[1],
            k_proj: &t[2],
            v_proj: &t[3],
            q_norm: &t[4],
            k_norm: &t[5],
            o_proj: &t[6],
            post_attention_layernorm: &t[7],
            gate_proj: &t[8],
            up_proj: &t[9],
            down_proj: &t[10],
        }
    }

    fn microdecoder(&self) -> LayerWeights<'_> {
        let t = &self.tensors;
        LayerWeights {
            input_norm: &t[0],
            q_proj: &t[1],
            k_proj: &t[2],
            v_proj: &t[3],
            q_norm: &t[4],
            k_norm: &t[5],
            o_proj: &t[6],
            post_attention_norm: &t[7],
            gate_proj: &t[8],
            up_proj: &t[9],
            down_proj: &t[10],
        }
    }
}

/// A full-width cold text embedding table with only the requested rows materialized.
///
/// See the module docs: the table must stay indexable by real token id, but an utterance reads a
/// few dozen of its 151,936 rows. Unrequested rows stay zero and their pages are never touched.
/// Reading an ungathered id would therefore yield a zero row — [`TextEmbeddingTable::gather`] is
/// given every id the utterance can reach, and [`TextEmbeddingTable::covers`] lets a caller assert
/// that rather than discover it as silence.
pub struct TextEmbeddingTable {
    rows: Vec<f32>,
    gathered: Vec<u32>,
}

enum TextEmbeddingSource {
    Safetensors,
    Fttsq {
        artifact: Arc<MappedFttsq>,
        // A validation result belongs to this mapping's immutable cold scale table.
        nonfinite_scale: OnceLock<Option<usize>>,
    },
    /// The artifact was deliberately released; cold rows must be supplied by the caller.
    ///
    /// Not an error state. It is the browser's steady state: once the fused int8 tables exist,
    /// nothing reads the artifact's hot bytes again, and holding ~0.69 GB of them for the life of
    /// the page is what put a phone over its limit. Gathering from here fails loudly rather than
    /// returning zeros, because a zero embedding row is a legitimate-looking vector downstream and
    /// would produce fluent wrong audio instead of an error.
    Released,
}

/// Validate IDs before allocating f32 rows, each of which is 8 KiB.
fn gather_ids(ids: &[u32]) -> Result<Vec<u32>, CheckpointError> {
    if let Some(&id) = ids.iter().find(|&&id| id as usize >= TEXT_VOCAB) {
        return Err(CheckpointError::TensorShape {
            tensor: "talker.model.text_embedding.weight".to_owned(),
            expected: TEXT_VOCAB,
            actual: (id as usize).saturating_add(1),
        });
    }
    let mut gathered = ids.to_vec();
    gathered.sort_unstable();
    gathered.dedup();
    Ok(gathered)
}

/// Borrow the mapped scale payload. A Q8 group-64 text table has 4,861,952
/// scales, but a token uses only 32. Check the full table once per mapping, then
/// decode little-endian floats only for the groups in each requested row.
struct ColdQ8Scales<'a> {
    chunks: &'a [[u8; 4]],
    groups_per_row: usize,
}

impl<'a> ColdQ8Scales<'a> {
    fn new(
        chunks: &'a [[u8; 4]],
        vocab: usize,
        width: usize,
        nonfinite_scale: &OnceLock<Option<usize>>,
        path: &Path,
        scales_name: &str,
    ) -> Result<Self, CheckpointError> {
        let groups_per_row = chunks.len() / vocab;
        if groups_per_row == 0
            || !chunks.len().is_multiple_of(vocab)
            || !width.is_multiple_of(groups_per_row)
        {
            return Err(artifact_tensor_error(
                path,
                scales_name,
                format!(
                    "q8 cold embedding has {vocab} rows of width {width} but {} scales (neither per-row nor an integral per-group form)",
                    chunks.len()
                ),
            ));
        }
        if let Some(index) = nonfinite_scale.get_or_init(|| {
            chunks
                .iter()
                .position(|bytes| !f32::from_le_bytes(*bytes).is_finite())
        }) {
            return Err(artifact_tensor_error(
                path,
                scales_name,
                format!("non-finite value at element {index}"),
            ));
        }
        Ok(Self {
            chunks,
            groups_per_row,
        })
    }

    fn widen_row(&self, row: usize, source: &[u8], output: &mut [f32]) {
        let width = source.len() / self.groups_per_row;
        let scales = &self.chunks[row * self.groups_per_row..(row + 1) * self.groups_per_row];
        for ((dest, values), bytes) in output
            .chunks_exact_mut(width)
            .zip(source.chunks_exact(width))
            .zip(scales)
        {
            let scale = f32::from_le_bytes(*bytes);
            for (slot, &value) in dest.iter_mut().zip(values) {
                *slot = f32::from(i8::from_ne_bytes([value])) * scale;
            }
        }
    }
}

impl TextEmbeddingTable {
    /// An empty sparse table, for generators that own each request's text rows.
    ///
    /// Its borrowed views can supply the projection weights without tying a live
    /// generator's lifetime to a request-local row allocation.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            rows: Vec::new(),
            gathered: Vec::new(),
        }
    }

    /// Transfer the ascending token ids and their compact row-major embeddings.
    /// Neither allocation is copied or widened again.
    #[must_use]
    pub fn into_parts(self) -> (Vec<u32>, Vec<f32>) {
        (self.gathered, self.rows)
    }

    /// Materialize exactly `ids` from the cold table.
    ///
    /// # Errors
    ///
    /// If the embedding tensor is missing or is not `[TEXT_VOCAB, TEXT_EMBED_WIDTH]`.
    pub fn gather(
        file: &SafetensorsFile,
        path: &Path,
        ids: &[u32],
    ) -> Result<Self, CheckpointError> {
        let name = "talker.model.text_embedding.weight";
        let view = file
            .view(name)
            .ok_or_else(|| CheckpointError::MissingTensor {
                path: path.to_path_buf(),
                tensor: name.to_owned(),
            })?;
        if view.len() != TEXT_VOCAB * TEXT_EMBED_WIDTH {
            return Err(CheckpointError::TensorShape {
                tensor: name.to_owned(),
                expected: TEXT_VOCAB * TEXT_EMBED_WIDTH,
                actual: view.len(),
            });
        }

        let gathered = gather_ids(ids)?;
        // Compact storage: one materialized row per gathered id, located by binary search on
        // `gathered`. A full-vocab-stride table would be 1.24 GB of address space per gather —
        // free-ish under lazy native pages, but a hard allocation on wasm linear memory, where
        // it measured as the difference between synthesizing and dying at the 4 GB ceiling.
        let mut rows = vec![0.0f32; gathered.len() * TEXT_EMBED_WIDTH];
        for (slot, id) in gathered.iter().enumerate() {
            let row = *id as usize;
            let start = slot * TEXT_EMBED_WIDTH;
            if !view.copy_row_f32(row, &mut rows[start..start + TEXT_EMBED_WIDTH]) {
                // A refused copy would leave the row zero, which reads downstream as a legitimate
                // embedding and produces confident wrong audio rather than an error.
                return Err(CheckpointError::TensorShape {
                    tensor: name.to_owned(),
                    expected: TEXT_EMBED_WIDTH,
                    actual: view.row_len(),
                });
            }
        }
        Ok(Self { rows, gathered })
    }

    /// Build the same table from rows the CALLER read, for hosts that do not hold the cold
    /// section at all.
    ///
    /// The browser stages only the artifact's hot prefix and leaves the 622 MB cold table in
    /// OPFS, then reads back the handful of 4 KB rows an utterance needs and hands them here.
    /// The result is indistinguishable from [`TextEmbeddingTable::gather`]: same widening, same
    /// compact layout, same binary-search addressing.
    ///
    /// `rows_bf16` must hold one row per DISTINCT id, ordered by ascending id — the same order
    /// this function derives from `ids` by sorting and deduplicating. That ordering is the whole
    /// contract between the two sides, so it is checked by length here and, more usefully, made
    /// unfalsifiable by having the caller obtain its ids from
    /// [`TalkerCheckpoint::utterance_text_ids`] rather than assembling its own set.
    ///
    /// # Errors
    ///
    /// If any id is outside the vocabulary, or `rows_bf16` is not exactly one bf16 row per
    /// distinct id. A short buffer is refused rather than zero-filled: a zero row is a legitimate
    /// embedding downstream and would yield confident wrong audio instead of an error.
    pub fn from_provided_rows(ids: &[u32], rows_bf16: &[u8]) -> Result<Self, CheckpointError> {
        let name = "talker.model.text_embedding.weight";
        let gathered = gather_ids(ids)?;

        let expected_bytes = gathered.len() * TEXT_EMBED_WIDTH * 2;
        if rows_bf16.len() != expected_bytes {
            return Err(CheckpointError::TensorShape {
                tensor: name.to_owned(),
                expected: expected_bytes,
                actual: rows_bf16.len(),
            });
        }

        // bf16 -> f32 is an exact widening: the formats share sign and exponent, so the value is
        // the bf16 bit pattern in the high half of the f32. This is the same conversion the
        // mapped path performs, which is why a provided row is bit-identical to a gathered one.
        let rows = rows_bf16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
            .collect();
        Ok(Self { rows, gathered })
    }

    /// Materialize caller-supplied Q8 cold rows using the mapped loader's widening.
    ///
    /// The buffer contains all distinct rows' signed-byte values in ascending token
    /// order, followed by their little-endian f32 group scales in the same order.
    /// The caller supplies the scale count per row from the artifact directory.
    ///
    /// # Errors
    ///
    /// Rejects invalid ids, scale geometry, payload lengths and non-finite scales.
    pub fn from_provided_q8_rows(
        ids: &[u32],
        packed: &[u8],
        groups_per_row: usize,
    ) -> Result<Self, CheckpointError> {
        let name = "talker.model.text_embedding.weight";
        let path = Path::new("provided text rows");
        let gathered = gather_ids(ids)?;
        if groups_per_row == 0 || !TEXT_EMBED_WIDTH.is_multiple_of(groups_per_row) {
            return Err(artifact_tensor_error(
                path,
                name,
                "invalid Q8 groups per row",
            ));
        }
        let value_bytes = gathered.len() * TEXT_EMBED_WIDTH;
        let expected = value_bytes + gathered.len() * groups_per_row * 4;
        if packed.len() != expected {
            return Err(CheckpointError::TensorShape {
                tensor: name.to_owned(),
                expected,
                actual: packed.len(),
            });
        }
        let mut rows = Vec::new();
        if !gathered.is_empty() {
            let (values, scales) = packed.split_at(value_bytes);
            let validated = ColdQ8Scales::new(
                scales.as_chunks::<4>().0,
                gathered.len(),
                TEXT_EMBED_WIDTH,
                &OnceLock::new(),
                path,
                name,
            )?;
            rows.resize(value_bytes, 0.0);
            for (slot, (source, dest)) in values
                .as_chunks::<TEXT_EMBED_WIDTH>()
                .0
                .iter()
                .zip(rows.as_chunks_mut::<TEXT_EMBED_WIDTH>().0.iter_mut())
                .enumerate()
            {
                validated.widen_row(slot, source, dest);
            }
        }
        Ok(Self { rows, gathered })
    }

    fn gather_fttsq(
        artifact: &MappedFttsq,
        nonfinite_scale: &OnceLock<Option<usize>>,
        path: &Path,
        ids: &[u32],
    ) -> Result<Self, CheckpointError> {
        let name = "talker.model.text_embedding.weight";
        let gathered = gather_ids(ids)?;
        let entry =
            artifact
                .reader()
                .tensor(name)
                .ok_or_else(|| CheckpointError::MissingTensor {
                    path: path.to_path_buf(),
                    tensor: name.to_owned(),
                })?;
        let expected_shape = [TEXT_VOCAB as u64, TEXT_EMBED_WIDTH as u64];
        if entry.shape.as_slice() != expected_shape {
            return Err(artifact_tensor_error(
                path,
                name,
                format!(
                    "expected cold embedding shape {expected_shape:?}, found {:?}",
                    entry.shape
                ),
            ));
        }
        let dtype = entry.dtype;
        let scales_name = entry.scales.clone();
        let bytes = artifact
            .tensor_bytes(name)
            .map_err(|error| artifact_tensor_error(path, name, error.to_string()))?;
        let bytes_per_row = match dtype {
            StoredDtype::Bf16 => TEXT_EMBED_WIDTH * 2,
            StoredDtype::F32 => TEXT_EMBED_WIDTH * 4,
            StoredDtype::Q8 => TEXT_EMBED_WIDTH,
            StoredDtype::Q4 => {
                return Err(artifact_tensor_error(
                    path,
                    name,
                    "q4 cold embeddings are not admitted by the f32 baseline loader",
                ));
            }
        };
        if bytes.len() != TEXT_VOCAB * bytes_per_row {
            return Err(artifact_tensor_error(
                path,
                name,
                "cold embedding payload length does not match its declared shape",
            ));
        }
        // Per-row scales (one per row) and grouped scales (one per fixed-width group of a row,
        // the converter's Q8PerGroup64 form) are both admitted; which one arrived is derived
        // from the scale count, and anything that divides into neither is refused by name.
        let q8_scales = if dtype == StoredDtype::Q8 {
            let scales_name = scales_name.ok_or_else(|| {
                artifact_tensor_error(path, name, "q8 cold embedding is missing its scales")
            })?;
            Some(ColdQ8Scales::new(
                artifact_f32_chunks(artifact, path, &scales_name)?,
                TEXT_VOCAB,
                TEXT_EMBED_WIDTH,
                nonfinite_scale,
                path,
                &scales_name,
            )?)
        } else {
            None
        };

        // Compact storage, exactly as the safetensors gather: one row per gathered id.
        let mut rows = vec![0.0f32; gathered.len() * TEXT_EMBED_WIDTH];
        for (slot, id) in gathered.iter().enumerate() {
            let row = *id as usize;
            let source = &bytes[row * bytes_per_row..(row + 1) * bytes_per_row];
            let destination = &mut rows[slot * TEXT_EMBED_WIDTH..(slot + 1) * TEXT_EMBED_WIDTH];
            match dtype {
                StoredDtype::Bf16 => {
                    for (slot, bytes) in destination.iter_mut().zip(source.as_chunks::<2>().0) {
                        let bits = u32::from(u16::from_le_bytes(*bytes)) << 16;
                        *slot = f32::from_bits(bits);
                    }
                }
                StoredDtype::F32 => {
                    for (slot, bytes) in destination.iter_mut().zip(source.as_chunks::<4>().0) {
                        *slot = f32::from_le_bytes(*bytes);
                    }
                }
                StoredDtype::Q8 => {
                    let scales = q8_scales.as_ref().expect("validated Q8 scale table");
                    scales.widen_row(row, source, destination);
                }
                StoredDtype::Q4 => unreachable!("q4 cold embeddings returned above"),
            }
        }
        Ok(Self { rows, gathered })
    }

    /// Whether every id in `ids` was materialized.
    #[must_use]
    pub fn covers(&self, ids: &[u32]) -> bool {
        ids.iter().all(|id| self.gathered.binary_search(id).is_ok())
    }

    /// The ids that were materialized, ascending.
    #[must_use]
    pub fn gathered_ids(&self) -> &[u32] {
        &self.gathered
    }

    /// The compact rows, one per gathered id in ascending-id order. Index through
    /// [`TextEmbeddingTable::row`] or the sorted [`TextEmbeddingTable::gathered_ids`], never by
    /// raw token id.
    #[must_use]
    pub fn compact_rows(&self) -> &[f32] {
        &self.rows
    }

    /// One gathered id's embedding row, or `None` when the id was never materialized —
    /// distinguishable, unlike the old full-stride table where an ungathered id read as a
    /// silent zero row.
    #[must_use]
    pub fn row(&self, id: u32) -> Option<&[f32]> {
        let slot = self.gathered.binary_search(&id).ok()?;
        Some(&self.rows[slot * TEXT_EMBED_WIDTH..(slot + 1) * TEXT_EMBED_WIDTH])
    }
}

/// Speaker-independent x-vector prompt rows prepared once for a comparison batch.
///
/// The template deliberately keeps the speaker slot private. Callers can only obtain a
/// complete [`PromptHeader`] by supplying a correctly sized speaker vector, which prevents a
/// zero-filled template from accidentally reaching synthesis as a fabricated voice.
#[derive(Clone, Debug)]
pub struct XVectorPromptTemplate {
    header: PromptHeader,
    // Explicit languages have four leading codec tags; Auto has only three.
    speaker_codec_index: usize,
}

impl XVectorPromptTemplate {
    /// Materializes one prompt header by replacing the template's private speaker slot.
    ///
    /// # Errors
    ///
    /// If `speaker` is not [`TALKER_HIDDEN`] floats wide.
    pub fn with_speaker(&self, speaker: &[f32]) -> Result<PromptHeader, CheckpointError> {
        if speaker.len() != TALKER_HIDDEN {
            return Err(CheckpointError::SpeakerWidth {
                expected: TALKER_HIDDEN,
                actual: speaker.len(),
            });
        }
        let mut header = self.header.clone();
        debug_assert!(
            header.codec_prefill.len() > self.speaker_codec_index,
            "x-vector template must retain its speaker slot"
        );
        header.codec_prefill[self.speaker_codec_index].copy_from_slice(speaker);
        Ok(header)
    }

    /// Number of leading assembled prompt positions that are causally speaker-independent.
    ///
    /// This ends immediately before the speaker x-vector. The speaker position itself must
    /// never enter a cross-voice cache even though it is independent of the target text.
    #[must_use]
    pub const fn speaker_independent_prefix_len(&self) -> usize {
        ROLE_PREFIX_IDS.len() + self.speaker_codec_index
    }
}

/// The talker, microdecoder, feedback tables, and text projection from `model.safetensors`.
pub struct TalkerCheckpoint {
    path: PathBuf,
    text_embedding_source: TextEmbeddingSource,
    talker_layers: Vec<OwnedAttentionLayer>,
    talker_final_norm: Vec<f32>,
    codec_head: Vec<f32>,
    codec_embedding: Vec<f32>,
    residual_embeddings: Vec<Vec<f32>>,
    micro_layers: Vec<OwnedAttentionLayer>,
    micro_final_norm: Vec<f32>,
    micro_heads: Vec<Vec<f32>>,
    /// The fifteen per-depth heads read artifact-natively when [`HotElision::micro_heads`]
    /// elided their widened forms. `None` on every other path: safetensors loads, default
    /// hydration, and `FTTS_ARTIFACT_Q8=0` forensics all keep widened heads instead.
    micro_heads_q8: Option<Vec<QuantizedMatrix>>,
    /// The fifteen per-depth residual embedding tables read artifact-natively when
    /// [`HotElision::residual_embeddings`] elided their widened forms — same contract
    /// as [`Self::micro_heads_q8`], same None-on-other-paths rule.
    residual_embeddings_q8: Option<Vec<QuantizedMatrix>>,
    fc1_weight: Vec<f32>,
    fc1_bias: Vec<f32>,
    fc2_weight: Vec<f32>,
    fc2_bias: Vec<f32>,
}

impl TalkerCheckpoint {
    /// The artifact-native per-depth Q8 heads, present exactly when widening was elided.
    #[must_use]
    pub fn micro_heads_q8(&self) -> Option<&[QuantizedMatrix]> {
        self.micro_heads_q8.as_deref()
    }

    /// The artifact-native per-depth Q8 residual embedding tables, present exactly when
    /// widening was elided. Consumers dequantize rows on demand — bit-exact against the
    /// stored bytes the widened form carried.
    #[must_use]
    pub fn residual_embeddings_q8(&self) -> Option<&[QuantizedMatrix]> {
        self.residual_embeddings_q8.as_deref()
    }
}

impl TalkerCheckpoint {
    /// Hydrate everything except the cold text embedding, which is gathered separately.
    ///
    /// # Errors
    ///
    /// If the file cannot be opened or a required tensor is missing or misshapen.
    pub fn load(path: &Path) -> Result<Self, CheckpointError> {
        Self::load_with_checkpoint(path, &|| Ok(()))
    }

    /// Hydrate raw weights with cooperative cancellation before and after each
    /// tensor. A running tensor conversion is allowed to finish; no subsequent
    /// conversion starts after a checkpoint refuses the load.
    pub fn load_with_checkpoint(
        path: &Path,
        checkpoint: &(dyn Fn() -> Result<(), EngineError> + Sync),
    ) -> Result<Self, CheckpointError> {
        hydrate_checked(checkpoint, || {
            let file = open(path)?;
            Self::load_with(
                path,
                TextEmbeddingSource::Safetensors,
                |name| hydrate_checked(checkpoint, || widen(&file, path, name)),
                |_| false,
                |name| file.view(name).map(|view| view.shape().to_vec()),
            )
        })
    }

    /// Hydrate the talker and residual-code microdecoder from a canonical `.fttsq` artifact.
    ///
    /// The digest-verified mapping remains alive for sparse cold-embedding gathers. Every hot
    /// Q8 matrix is reconstructed through the converter's per-output-channel scales for the f32
    /// baseline; the native int8 kernels can replace that reconstruction once their parity gate is
    /// green without changing the artifact contract.
    pub fn load_fttsq(path: &Path) -> Result<Self, CheckpointError> {
        Self::load_fttsq_elided(path, HotElision::default())
    }

    /// [`TalkerCheckpoint::load_fttsq`], skipping the f32 widening of hot projections the caller
    /// certifies the armed int8 route will hydrate artifact-natively instead.
    ///
    /// A projection is elided only when its stack's flag is set AND the artifact verifiably
    /// carries it as Q8 with scales — the exact precondition under which the generator's
    /// artifact-native hydration succeeds and the requantize fallback never runs. Elided
    /// projections hydrate as empty slices; any misrouted f32 use fails that path's shape
    /// assertions immediately rather than computing on garbage.
    ///
    /// # Errors
    ///
    /// As [`TalkerCheckpoint::load_fttsq`].
    pub fn load_fttsq_elided(path: &Path, elision: HotElision) -> Result<Self, CheckpointError> {
        let artifact =
            Arc::new(
                MappedFttsq::open(path).map_err(|error| CheckpointError::Open {
                    path: path.to_path_buf(),
                    detail: error.to_string(),
                })?,
            );
        Self::load_fttsq_mapped(artifact, path, elision)
    }

    /// [`TalkerCheckpoint::load_fttsq_elided`] over an already-verified mapping.
    ///
    /// This is the no-filesystem entry point (wasm hands over a digest-verified in-memory
    /// artifact); `label` stands in for the path in error messages.
    ///
    /// # Errors
    ///
    /// As [`TalkerCheckpoint::load_fttsq`].
    pub fn load_fttsq_mapped(
        artifact: Arc<MappedFttsq>,
        label: &Path,
        elision: HotElision,
    ) -> Result<Self, CheckpointError> {
        Self::load_fttsq_mapped_with_checkpoint(artifact, label, elision, &|| Ok(()))
    }

    /// Hydrate a verified mapping with the same cooperative tensor boundaries
    /// as [`Self::load_with_checkpoint`]. The mapping remains owned until every
    /// worker has stopped, including on cancellation or an expired deadline.
    pub fn load_fttsq_mapped_with_checkpoint(
        artifact: Arc<MappedFttsq>,
        label: &Path,
        elision: HotElision,
        checkpoint: &(dyn Fn() -> Result<(), EngineError> + Sync),
    ) -> Result<Self, CheckpointError> {
        hydrate_checked(checkpoint, || {
            Self::load_fttsq_mapped_inner(artifact, label, elision, checkpoint)
        })
    }

    fn load_fttsq_mapped_inner(
        artifact: Arc<MappedFttsq>,
        label: &Path,
        elision: HotElision,
        checkpoint: &(dyn Fn() -> Result<(), EngineError> + Sync),
    ) -> Result<Self, CheckpointError> {
        let path = label;
        let source = TextEmbeddingSource::Fttsq {
            artifact: Arc::clone(&artifact),
            nonfinite_scale: OnceLock::new(),
        };
        let q8_present = {
            let artifact = Arc::clone(&artifact);
            move |name: &str| crate::generate::q8_artifact_matrix_shape(&artifact, name).is_some()
        };
        // Heads are all-or-nothing across the fifteen depths, and this ONE verdict must
        // gate BOTH the elide closure and the post-load Q8 read below: gating the read on
        // the flag alone made a bf16-heads artifact (the currently shipped one) fail every
        // load with "q8 head vanished" — the closure had correctly refused to elide, and
        // the read then demanded Q8 bytes that were never there.
        let heads_all_q8 = elision.micro_heads
            && (0..RESIDUAL_DEPTHS)
                .all(|head| q8_present(&format!("talker.code_predictor.lm_head.{head}.weight")));
        // Same all-or-nothing verdict for the per-depth residual embedding tables: one
        // shared gate for the closure and the post-load Q8 read, so a bf16-tables
        // artifact never trips "q8 embedding vanished" (the heads lesson, above).
        let embeddings_all_q8 = elision.residual_embeddings
            && (0..CODE_GROUP_COUNT - 1).all(|table| {
                q8_present(&format!(
                    "talker.code_predictor.model.codec_embedding.{table}.weight"
                ))
            });
        let elide = {
            let q8_present = q8_present.clone();
            move |name: &str| {
                if name.starts_with("talker.code_predictor.lm_head.") {
                    return heads_all_q8;
                }
                if name.starts_with("talker.code_predictor.model.codec_embedding.") {
                    return embeddings_all_q8;
                }
                let stack_elided = if name.starts_with("talker.code_predictor.model.layers.") {
                    elision.micro
                } else if name.starts_with("talker.model.layers.") {
                    elision.talker
                } else {
                    false
                };
                if !stack_elided {
                    return false;
                }
                // The generator's artifact-native hydration is per LAYER: one missing projection
                // sends the whole layer to the requantize fallback, which reads the f32 copies.
                // Elision must therefore be per layer too — a tensor is skipped only when every
                // hot projection of its layer is verifiably Q8 in the artifact, never just itself.
                let Some(suffix) = HOT_PROJECTION_SUFFIXES
                    .iter()
                    .find(|suffix| name.ends_with(*suffix))
                else {
                    return false;
                };
                let layer_prefix = &name[..name.len() - suffix.len()];
                HOT_PROJECTION_SUFFIXES
                    .iter()
                    .all(|suffix| q8_present(&format!("{layer_prefix}{suffix}")))
            }
        };
        let shape_artifact = Arc::clone(&artifact);
        let mut loaded = Self::load_with(
            path,
            source,
            |name| hydrate_checked(checkpoint, || widen_fttsq(&artifact, path, name)),
            elide,
            move |name| {
                shape_artifact.reader().tensor(name).map(|entry| {
                    entry
                        .shape
                        .iter()
                        .map(|&extent| usize::try_from(extent).unwrap_or(usize::MAX))
                        .collect()
                })
            },
        )?;
        if heads_all_q8 {
            // The shared verdict above guarantees all fifteen heads are verifiably Q8, so
            // these reads cannot miss; a failure here is an artifact that changed under
            // us, not a mixed form, and it fails the load rather than degrading.
            let heads_q8 = (0..RESIDUAL_DEPTHS)
                .map(|head| {
                    checkpoint().map_err(CheckpointError::Interrupted)?;
                    let name = format!("talker.code_predictor.lm_head.{head}.weight");
                    crate::generate::q8_from_artifact(
                        &artifact,
                        &name,
                        RESIDUAL_VOCAB,
                        TALKER_HIDDEN,
                    )
                    .ok_or_else(|| {
                        artifact_tensor_error(
                            path,
                            &name,
                            "q8 head vanished between elision check and read",
                        )
                    })
                })
                .collect::<Result<Vec<_>, CheckpointError>>()?;
            loaded.micro_heads_q8 = Some(heads_q8);
        }
        if embeddings_all_q8 {
            // Same shared-verdict guarantee as the heads read above: the closure only
            // elided the tables because all fifteen verified as Q8, so a miss here is an
            // artifact that changed under us and fails the load.
            let embeddings_q8 = (0..CODE_GROUP_COUNT - 1)
                .map(|table| {
                    checkpoint().map_err(CheckpointError::Interrupted)?;
                    let name =
                        format!("talker.code_predictor.model.codec_embedding.{table}.weight");
                    crate::generate::q8_from_artifact(
                        &artifact,
                        &name,
                        RESIDUAL_VOCAB,
                        TALKER_HIDDEN,
                    )
                    .ok_or_else(|| {
                        artifact_tensor_error(
                            path,
                            &name,
                            "q8 embedding vanished between elision check and read",
                        )
                    })
                })
                .collect::<Result<Vec<_>, CheckpointError>>()?;
            loaded.residual_embeddings_q8 = Some(embeddings_q8);
        }
        Ok(loaded)
    }

    fn load_with(
        path: &Path,
        text_embedding_source: TextEmbeddingSource,
        widen_tensor: impl Fn(&str) -> Result<Vec<f32>, CheckpointError> + Sync,
        elide_tensor: impl Fn(&str) -> bool,
        tensor_shape: impl Fn(&str) -> Option<Vec<usize>>,
    ) -> Result<Self, CheckpointError> {
        let hidden = TALKER_HIDDEN;
        let micro_config = MicrodecoderConfig::default();
        let micro_layer_count = micro_config.num_layers;
        let talker_config = crate::talker::TalkerConfig::default();

        // Declared-axis expectations for one attention layer, in ATTENTION_LAYER_SUFFIXES
        // order. This is the silent-transpose defense: q/o and gate-up/down are rectangular,
        // so a `[in, out]` export has the same element count and passes every runtime length
        // assert while multiplying garbage.
        let layer_specs = |hidden: usize, q: usize, kv: usize, head: usize, inter: usize| {
            [
                ShapeSpec::Vector(hidden), // input_layernorm
                ShapeSpec::Matrix {
                    rows: Some(q),
                    cols: hidden,
                }, // q_proj
                ShapeSpec::Matrix {
                    rows: Some(kv),
                    cols: hidden,
                }, // k_proj
                ShapeSpec::Matrix {
                    rows: Some(kv),
                    cols: hidden,
                }, // v_proj
                ShapeSpec::Vector(head),   // q_norm
                ShapeSpec::Vector(head),   // k_norm
                ShapeSpec::Matrix {
                    rows: Some(hidden),
                    cols: q,
                }, // o_proj
                ShapeSpec::Vector(hidden), // post_attention_layernorm
                ShapeSpec::Matrix {
                    rows: Some(inter),
                    cols: hidden,
                }, // gate_proj
                ShapeSpec::Matrix {
                    rows: Some(inter),
                    cols: hidden,
                }, // up_proj
                ShapeSpec::Matrix {
                    rows: Some(hidden),
                    cols: inter,
                }, // down_proj
            ]
        };
        let talker_specs = layer_specs(
            talker_config.hidden_size,
            talker_config.num_attention_heads * talker_config.head_dim,
            talker_config.num_key_value_heads * talker_config.head_dim,
            talker_config.head_dim,
            talker_config.intermediate_size,
        );
        let micro_specs = layer_specs(
            micro_config.hidden_size,
            micro_config.num_q_heads * micro_config.head_dim,
            micro_config.num_kv_heads * micro_config.head_dim,
            micro_config.head_dim,
            micro_config.intermediate_size,
        );

        // One flat, canonically ordered name list, hydrated in one concurrent pass; the struct is
        // then assembled by walking the results in the same order. Field-order changes here must
        // keep the two walks in lockstep -- the assertions at each seam catch a drift.
        let mut names: Vec<(String, bool, ShapeSpec)> = Vec::new();
        let mut push = |name: String, spec: ShapeSpec| {
            let elided = elide_tensor(&name);
            names.push((name, elided, spec));
        };
        for layer in 0..TALKER_LAYER_COUNT {
            for (suffix, spec) in ATTENTION_LAYER_SUFFIXES.iter().zip(&talker_specs) {
                push(
                    format!("talker.model.layers.{layer}.{suffix}"),
                    spec.clone(),
                );
            }
        }
        for layer in 0..micro_layer_count {
            for (suffix, spec) in ATTENTION_LAYER_SUFFIXES.iter().zip(&micro_specs) {
                push(
                    format!("talker.code_predictor.model.layers.{layer}.{suffix}"),
                    spec.clone(),
                );
            }
        }
        for table in 0..CODE_GROUP_COUNT - 1 {
            push(
                format!("talker.code_predictor.model.codec_embedding.{table}.weight"),
                ShapeSpec::Matrix {
                    rows: None,
                    cols: hidden,
                },
            );
        }
        for head in 0..RESIDUAL_DEPTHS {
            push(
                format!("talker.code_predictor.lm_head.{head}.weight"),
                ShapeSpec::Matrix {
                    rows: None,
                    cols: hidden,
                },
            );
        }
        for (single, spec) in [
            ("talker.model.norm.weight", ShapeSpec::Vector(hidden)),
            (
                "talker.codec_head.weight",
                ShapeSpec::Matrix {
                    rows: None,
                    cols: hidden,
                },
            ),
            (
                "talker.model.codec_embedding.weight",
                ShapeSpec::Matrix {
                    rows: None,
                    cols: hidden,
                },
            ),
            (
                "talker.code_predictor.model.norm.weight",
                ShapeSpec::Vector(hidden),
            ),
            (
                "talker.text_projection.linear_fc1.weight",
                ShapeSpec::Matrix {
                    rows: Some(TEXT_EMBED_WIDTH),
                    cols: TEXT_EMBED_WIDTH,
                },
            ),
            (
                "talker.text_projection.linear_fc1.bias",
                ShapeSpec::Vector(TEXT_EMBED_WIDTH),
            ),
            (
                "talker.text_projection.linear_fc2.weight",
                ShapeSpec::Matrix {
                    rows: Some(hidden),
                    cols: TEXT_EMBED_WIDTH,
                },
            ),
            (
                "talker.text_projection.linear_fc2.bias",
                ShapeSpec::Vector(hidden),
            ),
        ] {
            push(single.to_owned(), spec);
        }
        // NLL releases `push`'s borrow of `names` here; the closure needs no explicit drop.

        // Axis validation happens BEFORE the (expensive, concurrent) widening pass: a
        // transposed export should refuse in milliseconds, not after gigabytes of hydration.
        // A source that exposes no shape metadata for a tensor skips the check and falls back
        // to the element-count asserts downstream.
        for (name, elided, spec) in &names {
            if *elided {
                continue;
            }
            if let Some(shape) = tensor_shape(name) {
                spec.check(name, &shape)?;
            }
        }

        let mut widened = widen_many(&names, &widen_tensor)?.into_iter();

        let talker_layers: Vec<OwnedAttentionLayer> = (0..TALKER_LAYER_COUNT)
            .map(|_| OwnedAttentionLayer::from_widened(widened.by_ref().take(11)))
            .collect();
        let micro_layers: Vec<OwnedAttentionLayer> = (0..micro_layer_count)
            .map(|_| OwnedAttentionLayer::from_widened(widened.by_ref().take(11)))
            .collect();
        let residual_embeddings: Vec<Vec<f32>> =
            widened.by_ref().take(CODE_GROUP_COUNT - 1).collect();
        let micro_heads: Vec<Vec<f32>> = widened.by_ref().take(RESIDUAL_DEPTHS).collect();
        assert_eq!(
            residual_embeddings.len(),
            CODE_GROUP_COUNT - 1,
            "hydration walk drifted at the residual tables"
        );
        assert_eq!(
            micro_heads.len(),
            RESIDUAL_DEPTHS,
            "hydration walk drifted at the heads"
        );

        let mut single =
            |name: &str, expected: Option<usize>| -> Result<Vec<f32>, CheckpointError> {
                let values = widened
                    .next()
                    .expect("hydration walk covers every singleton tensor");
                if let Some(expected) = expected
                    && values.len() != expected
                {
                    return Err(CheckpointError::TensorShape {
                        tensor: name.to_owned(),
                        expected,
                        actual: values.len(),
                    });
                }
                Ok(values)
            };

        Ok(Self {
            path: path.to_path_buf(),
            text_embedding_source,
            talker_layers,
            talker_final_norm: single("talker.model.norm.weight", Some(hidden))?,
            codec_head: single("talker.codec_head.weight", None)?,
            codec_embedding: single("talker.model.codec_embedding.weight", None)?,
            residual_embeddings,
            micro_layers,
            micro_final_norm: single("talker.code_predictor.model.norm.weight", Some(hidden))?,
            micro_heads,
            fc1_weight: single(
                "talker.text_projection.linear_fc1.weight",
                Some(TEXT_EMBED_WIDTH * TEXT_EMBED_WIDTH),
            )?,
            fc1_bias: single(
                "talker.text_projection.linear_fc1.bias",
                Some(TEXT_EMBED_WIDTH),
            )?,
            fc2_weight: single(
                "talker.text_projection.linear_fc2.weight",
                Some(hidden * TEXT_EMBED_WIDTH),
            )?,
            fc2_bias: single("talker.text_projection.linear_fc2.bias", Some(hidden))?,
            micro_heads_q8: None,
            residual_embeddings_q8: None,
        })
    }

    /// The path this checkpoint was read from.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The digest-verified canonical artifact this checkpoint hydrated from, when it did.
    ///
    /// Opening a mapping re-verifies the whole artifact's digests (~1.3 GB of hashing), so
    /// consumers that need the mapping — artifact-native int8 hydration, cold-embedding gathers —
    /// must share this one rather than open a second.
    #[must_use]
    pub fn artifact(&self) -> Option<&Arc<MappedFttsq>> {
        match &self.text_embedding_source {
            TextEmbeddingSource::Safetensors | TextEmbeddingSource::Released => None,
            TextEmbeddingSource::Fttsq { artifact, .. } => Some(artifact),
        }
    }

    /// Release the artifact this checkpoint was hydrated from.
    ///
    /// Only safe once every reader of the artifact's bytes has taken what it needs — in practice,
    /// once the fused int8 tables are built ([`crate::generate::prepare_int8_route`]) and the cold
    /// text embedding is being supplied externally ([`TextEmbeddingTable::from_provided_rows`]).
    /// The widened f32 tensors this checkpoint owns were copied at hydration and are unaffected.
    ///
    /// Returns whether the artifact allocation actually went away. It does not when another
    /// `Arc` handle is still outstanding, and that distinction is worth reporting rather than
    /// assuming: a silent failure here looks exactly like the memory saving working, right up
    /// until the device runs out anyway.
    pub fn release_artifact(&mut self) -> bool {
        let previous = std::mem::replace(
            &mut self.text_embedding_source,
            TextEmbeddingSource::Released,
        );
        match previous {
            TextEmbeddingSource::Fttsq { artifact, .. } => {
                // One handle in hand means one handle total, so dropping it frees the payload.
                let sole_owner = Arc::strong_count(&artifact) == 1;
                drop(artifact);
                sole_owner
            }
            TextEmbeddingSource::Safetensors => {
                self.text_embedding_source = TextEmbeddingSource::Safetensors;
                false
            }
            TextEmbeddingSource::Released => false,
        }
    }

    /// Gather the cold text-embedding rows an utterance needs.
    ///
    /// Pass every id the prompt can reach: the wrapped target ids plus the three TTS specials.
    /// [`Self::utterance_text_ids`] assembles that set.
    ///
    /// # Errors
    ///
    /// If the embedding tensor is missing or misshapen.
    pub fn gather_text_rows(&self, ids: &[u32]) -> Result<TextEmbeddingTable, CheckpointError> {
        match &self.text_embedding_source {
            TextEmbeddingSource::Safetensors => {
                let file = open(&self.path)?;
                TextEmbeddingTable::gather(&file, &self.path, ids)
            }
            TextEmbeddingSource::Fttsq {
                artifact,
                nonfinite_scale,
            } => TextEmbeddingTable::gather_fttsq(artifact, nonfinite_scale, &self.path, ids),
            // Refused, not zero-filled: the caller that released the artifact took on the job of
            // supplying rows, and silently returning an empty table here would surface as fluent
            // wrong audio rather than as the contract violation it is.
            TextEmbeddingSource::Released => Err(CheckpointError::MissingTensor {
                path: self.path.clone(),
                tensor: "talker.model.text_embedding.weight (artifact released; supply rows via \
                         TextEmbeddingTable::from_provided_rows)"
                    .to_owned(),
            }),
        }
    }

    /// Every text id one utterance can reach: the wrapped target plus the TTS specials.
    #[must_use]
    pub fn utterance_text_ids(wrapped_target: &[u32]) -> Vec<u32> {
        let mut ids = wrapped_target.to_vec();
        ids.extend([TTS_PAD_TOKEN_ID, TTS_BOS_TOKEN_ID, TTS_EOS_TOKEN_ID]);
        ids.extend(ROLE_PREFIX_IDS);
        ids
    }

    /// [`Self::utterance_text_ids`] plus an ICL reference transcript's INNER token ids
    /// (the `[3..-2]` slice of its wrapped encoding): the reference text is projected
    /// through the same text path as the target, so its rows must be in the compact
    /// gather or the first prompt build fails on an ungathered id.
    #[must_use]
    pub fn utterance_text_ids_with_reference(
        wrapped_target: &[u32],
        reference_inner_ids: &[u32],
    ) -> Vec<u32> {
        let mut ids = Self::utterance_text_ids(wrapped_target);
        ids.extend_from_slice(reference_inner_ids);
        ids
    }

    /// Wrap raw tokenizer output in the official assistant wrapper.
    ///
    /// The reference tokenizes `<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`;
    /// [`crate::prompt::extract_prompt_text_ids`] slices exactly this wrapper back off, so the two
    /// are one contract expressed twice.
    #[must_use]
    pub fn wrap_target_ids(text_ids: &[u32]) -> Vec<u32> {
        let mut wrapped = Vec::with_capacity(text_ids.len() + 8);
        wrapped.extend(ROLE_PREFIX_IDS);
        wrapped.extend_from_slice(text_ids);
        wrapped.extend(TARGET_SUFFIX_IDS);
        wrapped
    }

    /// Borrowed talker layers, in checkpoint order.
    #[must_use]
    pub fn talker_layer_weights(&self) -> Vec<TalkerLayerWeights<'_>> {
        self.talker_layers
            .iter()
            .map(OwnedAttentionLayer::talker)
            .collect()
    }

    /// Borrowed talker weights over `layers` (from [`Self::talker_layer_weights`]).
    #[must_use]
    pub fn talker_weights<'a>(&'a self, layers: &[TalkerLayerWeights<'a>]) -> TalkerWeights<'a> {
        TalkerWeights {
            layers: layers.to_vec(),
            final_norm: &self.talker_final_norm,
            codec_head: &self.codec_head,
        }
    }

    /// Borrowed microdecoder layers, in checkpoint order.
    #[must_use]
    pub fn microdecoder_layer_weights(&self) -> Vec<LayerWeights<'_>> {
        self.micro_layers
            .iter()
            .map(OwnedAttentionLayer::microdecoder)
            .collect()
    }

    /// The fifteen per-depth residual embedding tables.
    #[must_use]
    pub fn residual_embedding_slices(&self) -> Vec<&[f32]> {
        self.residual_embeddings.iter().map(Vec::as_slice).collect()
    }

    /// Per-frame reference-code embeddings for the ICL codec stream (bead frankentts-6hdc).
    ///
    /// OQ-10 §2, quoting the pinned source `M:1983-1998`: each 80 ms frame is ONE vector —
    /// group 0 embedded by the talker's 3,072-way table, groups 1..15 by the code predictor's
    /// fifteen per-depth 2,048-way tables, summed. The same operation as decode-time feedback,
    /// which is why one helper serves both.
    ///
    /// # Errors
    ///
    /// [`CheckpointError::IclCodecFrameLength`] / [`CheckpointError::IclCodecCode`]:
    /// a partial frame or any out-of-vocab code is refused, never clamped.
    pub fn icl_reference_codec_frames(
        &self,
        codes: &[u16],
    ) -> Result<Vec<HiddenState>, CheckpointError> {
        sum_icl_reference_codec_frames(
            &self.codec_embedding,
            self.residual_embedding_source(),
            codes,
            TALKER_HIDDEN,
        )
    }

    /// The fifteen per-depth 2,048-way heads.
    #[must_use]
    pub fn microdecoder_head_slices(&self) -> Vec<&[f32]> {
        self.micro_heads.iter().map(Vec::as_slice).collect()
    }

    /// The per-depth embedding tables in whichever form hydration left them.
    ///
    /// Quantized when artifact-native Q8 was kept (bead frankentts-x7bt); widened f32
    /// otherwise. The full fifteen-table set — consumers trim.
    #[must_use]
    pub fn residual_embedding_source(&self) -> ResidualEmbeddings<'_> {
        match self.residual_embeddings_q8.as_deref() {
            Some(q8) => ResidualEmbeddings::Quantized(q8),
            None => ResidualEmbeddings::Widened(self.residual_embedding_slices()),
        }
    }

    /// Borrowed microdecoder weights.
    ///
    /// `layers` is [`Self::microdecoder_layer_weights`] and `heads` is
    /// [`Self::microdecoder_head_slices`]. The microdecoder's internal embedding tables for
    /// depths 2..=15 are the first fourteen of `residual`, which is the full fifteen-table
    /// [`Self::residual_embedding_source`] set.
    #[must_use]
    pub fn microdecoder_weights<'a>(
        &'a self,
        layers: &'a [LayerWeights<'a>],
        residual: ResidualEmbeddings<'a>,
        heads: &'a [&'a [f32]],
    ) -> MicrodecoderWeights<'a> {
        let residual_embeddings = match residual {
            ResidualEmbeddings::Quantized(q8) => {
                ResidualEmbeddings::Quantized(&q8[..CODE_GROUP_COUNT - 2])
            }
            ResidualEmbeddings::Widened(tables) => {
                ResidualEmbeddings::Widened(tables[..CODE_GROUP_COUNT - 2].to_vec())
            }
        };
        MicrodecoderWeights {
            layers,
            talker_codec_embedding: &self.codec_embedding,
            residual_embeddings,
            heads,
            final_norm: &self.micro_final_norm,
        }
    }

    /// The sixteen talker-input feedback tables, artifact-native Q8 when hydration
    /// elided the widened residual forms.
    #[must_use]
    pub fn feedback_tables(&self) -> FeedbackTables<'_> {
        FeedbackTables {
            talker_codec: &self.codec_embedding,
            residual: match self.residual_embeddings_q8.as_deref() {
                Some(q8) => crate::generate::FeedbackResidual::Quantized(q8),
                None => crate::generate::FeedbackResidual::Widened(
                    self.residual_embeddings.iter().map(Vec::as_slice).collect(),
                ),
            },
        }
    }

    /// The text embedding + projection path, over a gathered table.
    #[must_use]
    pub fn text_weights<'a>(&'a self, table: &'a TextEmbeddingTable) -> TextEmbeddingWeights<'a> {
        TextEmbeddingWeights {
            table: table.compact_rows(),
            gathered: table.gathered_ids(),
            embed_width: TEXT_EMBED_WIDTH,
            fc1_weight: &self.fc1_weight,
            fc1_bias: &self.fc1_bias,
            fc2_weight: &self.fc2_weight,
            fc2_bias: &self.fc2_bias,
        }
    }

    /// Text ids through the cold embedding and the biased SiLU text projection.
    ///
    /// The generator runs this same path internally for the target text; it is exposed here so a
    /// caller assembling a prompt by hand — the header derivation test, chiefly — projects text the
    /// one way rather than growing a second implementation that can drift.
    #[must_use]
    pub fn project_text_ids(&self, table: &TextEmbeddingTable, ids: &[u32]) -> Vec<HiddenState> {
        let mut embedded = Vec::with_capacity(ids.len() * TEXT_EMBED_WIDTH);
        for id in ids {
            embedded.extend_from_slice(
                table
                    .row(*id)
                    .expect("projected ids must be in the gathered text table"),
            );
        }
        let mut projected = vec![0.0; ids.len() * TALKER_HIDDEN];
        if !ids.is_empty() {
            crate::talker::project_text_rows(
                &embedded,
                ids.len(),
                TEXT_EMBED_WIDTH,
                self.fc1_bias.len(),
                TALKER_HIDDEN,
                &self.fc1_weight,
                &self.fc1_bias,
                &self.fc2_weight,
                &self.fc2_bias,
                &mut projected,
            );
        }
        projected
            .chunks(TALKER_HIDDEN)
            .map(<[f32]>::to_vec)
            .collect()
    }

    /// Projects one id through the SAME single-source implementation the batched
    /// text path uses ([`crate::talker::project_text_rows`]) — historically this
    /// was a private inline copy whose iterator-sum reduction and libm SiLU
    /// diverged ULP-wise from that path per target, poisoning every
    /// header/prompt row while the batched path tested clean (frankentts-uuac /
    /// DISC-006 seam-B). Unifying removes the fork outright.
    ///
    /// Panics only where the previous version did: the id must be present in
    /// the gathered set.
    fn project_text_id(&self, table: &TextEmbeddingTable, id: u32) -> HiddenState {
        let embed = table
            .row(id)
            .expect("projected ids must be in the gathered set (utterance_text_ids covers them)");
        let mut out = vec![0.0f32; TALKER_HIDDEN];
        crate::talker::project_text_rows(
            embed,
            1,
            TEXT_EMBED_WIDTH,
            self.fc1_bias.len(),
            TALKER_HIDDEN,
            &self.fc1_weight,
            &self.fc1_bias,
            &self.fc2_weight,
            &self.fc2_bias,
            &mut out,
        );
        out
    }

    /// One codec id's talker-input embedding row.
    fn codec_row(&self, id: usize) -> HiddenState {
        self.codec_embedding[id * TALKER_HIDDEN..(id + 1) * TALKER_HIDDEN].to_vec()
    }

    /// Build the x-vector common prompt header.
    ///
    /// Explicit languages use `[think, think_bos, language, think_eos]`; automatic inference
    /// uses `[nothink, think_bos, think_eos]`. Both continue with
    /// `[speaker, codec_pad, codec_bos]`, after the three text-role rows.
    /// The English composition is verified against the ft7 captured `inputs_embeds`; the
    /// other language branches have source-derived structural captures. `speaker` is the
    /// 1,024-wide x-vector from `speaker_encoder.fc`; a fabricated default would produce
    /// confident nonsense.
    ///
    /// # Errors
    ///
    /// If `speaker` is not [`TALKER_HIDDEN`] floats wide.
    pub fn xvector_header(
        &self,
        table: &TextEmbeddingTable,
        speaker: &[f32],
        language: SynthesisLanguage,
    ) -> Result<PromptHeader, CheckpointError> {
        self.xvector_header_template(table, language)
            .with_speaker(speaker)
    }

    /// Builds every x-vector header row that is common to all speakers in a comparison.
    ///
    /// The returned template cannot be synthesized directly: its placeholder speaker slot is
    /// private and [`XVectorPromptTemplate::with_speaker`] validates and fills it. Preparing this
    /// once avoids repeatedly projecting the role/BOS/PAD text rows and copying the same codec
    /// rows for every Voice Lab entry.
    #[must_use]
    pub fn xvector_header_template(
        &self,
        table: &TextEmbeddingTable,
        language: SynthesisLanguage,
    ) -> XVectorPromptTemplate {
        let mut codec_prefill: Vec<_> = codec_think_tags(language)
            .map(|id| self.codec_row(id))
            .collect();
        let speaker_codec_index = codec_prefill.len();
        codec_prefill.extend([
            vec![0.0; TALKER_HIDDEN],
            self.codec_row(CODEC_PAD_ID),
            self.codec_row(CODEC_BOS_ID),
        ]);
        XVectorPromptTemplate {
            header: PromptHeader {
                language,
                role: ROLE_PREFIX_IDS
                    .iter()
                    .map(|id| self.project_text_id(table, *id))
                    .collect(),
                codec_prefill,
                tts_bos: self.project_text_id(table, TTS_BOS_TOKEN_ID),
                tts_pad: self.project_text_id(table, TTS_PAD_TOKEN_ID),
            },
            speaker_codec_index,
        }
    }

    /// Build the ICL-mode common prompt header, including the enrolled speaker.
    ///
    /// At the pinned source revision, `M:2101-2104` selects the speaker embedding for BOTH
    /// x-vector and ICL cloning. `M:2142-2186` then builds the same language-dependent
    /// header as [`Self::xvector_header`], including the shorter automatic-language branch
    /// (OQ-10 §1). The assembler holds the final BOS back exactly once for the ICL codec
    /// stream; dropping it here would instead misidentify PAD as BOS and shorten the header.
    ///
    /// # Errors
    ///
    /// If `speaker` is not [`TALKER_HIDDEN`] floats wide.
    pub fn icl_header(
        &self,
        table: &TextEmbeddingTable,
        speaker: &[f32],
        language: SynthesisLanguage,
    ) -> Result<PromptHeader, CheckpointError> {
        self.xvector_header(table, speaker, language)
    }
    /// Cold rows for continuation appends: the same gather the utterance setup uses,
    /// exposed through the generator's [`crate::generate::ColdTextRows`] seam so text
    /// appended mid-utterance can reach ids outside the initial gather.
    fn gather_cold_rows(
        &self,
        ids: &[u32],
    ) -> Result<(Vec<u32>, Vec<f32>), ftts_core::GenerationError> {
        let table = self.gather_text_rows(ids).map_err(|error| {
            ftts_core::GenerationError::new(format!("cold-row gather failed: {error}"))
        })?;
        Ok((table.gathered_ids().to_vec(), table.compact_rows().to_vec()))
    }

    /// The `tts_eos` hidden state that trails the target text.
    #[must_use]
    pub fn tts_eos(&self, table: &TextEmbeddingTable) -> HiddenState {
        self.project_text_id(table, TTS_EOS_TOKEN_ID)
    }
}

impl crate::generate::ColdTextRows for TalkerCheckpoint {
    fn gather_rows(&self, ids: &[u32]) -> Result<(Vec<u32>, Vec<f32>), ftts_core::GenerationError> {
        self.gather_cold_rows(ids)
    }
}

/// Owned weight + bias pair for one convolution.
/// Where the codec's tensors come from, so they need not all be resident as file bytes first.
///
/// The codec decoder is ~0.457 GB of f32, and building it from a staged safetensors meant holding
/// the source AND the checkpoint at once — 0.92 GB spent to end up with 0.457 GB. On a native host
/// that source is a mapped file and costs nothing. In wasm every staged byte is resident and
/// linear memory only grows, so the doubling was a measured third of a gigabyte of the browser's
/// peak, permanently.
///
/// `take_widened` is a MOVE where the store owns its data: it hands the buffer over and keeps
/// nothing, so the checkpoint holds the only copy that ever existed.
///
/// `&self` rather than `&mut self` because the native loader hydrates pieces on scoped threads;
/// interior mutability keeps that parallel walk intact.
pub trait TensorStore: Sync {
    /// Yield one tensor's f32 values, by move where the store owns them.
    ///
    /// # Errors
    ///
    /// When the tensor is absent — including when it was already taken, which for a moving store
    /// is the same observable failure and equally a caller bug.
    fn take_widened(&self, path: &Path, name: &str) -> Result<Vec<f32>, CheckpointError>;
}

struct CheckedTensorStore<'a> {
    inner: &'a dyn TensorStore,
    checkpoint: &'a (dyn Fn() -> Result<(), EngineError> + Sync),
}

impl TensorStore for CheckedTensorStore<'_> {
    fn take_widened(&self, path: &Path, name: &str) -> Result<Vec<f32>, CheckpointError> {
        hydrate_checked(self.checkpoint, || self.inner.take_widened(path, name))
    }
}

/// A store over a parsed safetensors file: every take widens a fresh copy, exactly as before.
pub struct FileStore<'a>(pub &'a SafetensorsFile);

impl TensorStore for FileStore<'_> {
    fn take_widened(&self, path: &Path, name: &str) -> Result<Vec<f32>, CheckpointError> {
        widen(self.0, path, name)
    }
}

/// Codec tensors in a digest-verified canonical artifact, under their original
/// `encoder.*` / `decoder.*` names. The pinned speech tokenizer is entirely F32;
/// lowering its precision needs a separate codec parity gate, so loading must
/// not silently accept a quantized replacement.
pub(crate) struct CodecArtifactStore<'a>(pub(crate) &'a MappedFttsq);

impl TensorStore for CodecArtifactStore<'_> {
    fn take_widened(&self, path: &Path, name: &str) -> Result<Vec<f32>, CheckpointError> {
        let entry = self
            .0
            .reader()
            .tensor(name)
            .ok_or_else(|| CheckpointError::MissingTensor {
                path: path.to_path_buf(),
                tensor: name.to_owned(),
            })?;
        if entry.dtype != StoredDtype::F32 {
            return Err(artifact_tensor_error(
                path,
                name,
                "the pinned codec requires verbatim F32 tensors; codec quantization is not supported",
            ));
        }
        widen_fttsq(self.0, path, name)
    }
}

/// The complete pinned decoder inventory, including the two input projections that
/// canonical conversion preserves even though decoding only uses output projections.
/// This validates staged ownership before any tensor is consumed by hydration.
fn codec_decoder_shapes() -> std::collections::BTreeMap<String, Vec<usize>> {
    type Shapes = std::collections::BTreeMap<String, Vec<usize>>;
    fn shape(shapes: &mut Shapes, name: &str, dimensions: &[usize]) {
        shapes.insert(format!("decoder.{name}"), dimensions.to_vec());
    }
    fn conv(shapes: &mut Shapes, name: &str, outputs: usize, inputs: usize, kernel: Option<usize>) {
        let mut dimensions = vec![outputs, inputs];
        dimensions.extend(kernel);
        shape(shapes, &format!("{name}.weight"), &dimensions);
        shape(shapes, &format!("{name}.bias"), &[outputs]);
    }
    let mut shapes = Shapes::new();
    conv(&mut shapes, "decoder.0.conv", 1_536, 1_024, Some(7));
    for (index, kernel) in [16, 10, 8, 6].into_iter().enumerate() {
        let inputs = 1_536 >> index;
        let outputs = inputs / 2;
        let prefix = format!("decoder.{}.block", index + 1);
        for name in ["alpha", "beta"] {
            shape(&mut shapes, &format!("{prefix}.0.{name}"), &[inputs]);
        }
        shape(
            &mut shapes,
            &format!("{prefix}.1.conv.weight"),
            &[inputs, outputs, kernel],
        );
        shape(&mut shapes, &format!("{prefix}.1.conv.bias"), &[outputs]);
        for unit in 2..=4 {
            for act in ["act1", "act2"] {
                for name in ["alpha", "beta"] {
                    shape(
                        &mut shapes,
                        &format!("{prefix}.{unit}.{act}.{name}"),
                        &[outputs],
                    );
                }
            }
            conv(
                &mut shapes,
                &format!("{prefix}.{unit}.conv1.conv"),
                outputs,
                outputs,
                Some(7),
            );
            conv(
                &mut shapes,
                &format!("{prefix}.{unit}.conv2.conv"),
                outputs,
                outputs,
                Some(1),
            );
        }
    }
    shape(&mut shapes, "decoder.5.alpha", &[96]);
    shape(&mut shapes, "decoder.5.beta", &[96]);
    conv(&mut shapes, "decoder.6.conv", 1, 96, Some(7));
    conv(&mut shapes, "pre_conv.conv", 1_024, 512, Some(3));
    conv(&mut shapes, "pre_transformer.input_proj", 512, 1_024, None);
    conv(&mut shapes, "pre_transformer.output_proj", 1_024, 512, None);
    shape(&mut shapes, "pre_transformer.norm.weight", &[512]);
    for layer in 0..8 {
        let prefix = format!("pre_transformer.layers.{layer}");
        for name in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "mlp_layer_scale.scale",
            "self_attn_layer_scale.scale",
        ] {
            shape(&mut shapes, &format!("{prefix}.{name}"), &[512]);
        }
        for name in ["k_proj", "q_proj", "v_proj"] {
            shape(
                &mut shapes,
                &format!("{prefix}.self_attn.{name}.weight"),
                &[1_024, 512],
            );
        }
        shape(
            &mut shapes,
            &format!("{prefix}.self_attn.o_proj.weight"),
            &[512, 1_024],
        );
        shape(
            &mut shapes,
            &format!("{prefix}.mlp.down_proj.weight"),
            &[512, 1_024],
        );
        for name in ["gate_proj", "up_proj"] {
            shape(
                &mut shapes,
                &format!("{prefix}.mlp.{name}.weight"),
                &[1_024, 512],
            );
        }
    }
    for (part, layers) in [("rvq_first", 1), ("rvq_rest", 15)] {
        let prefix = format!("quantizer.{part}");
        shape(
            &mut shapes,
            &format!("{prefix}.input_proj.weight"),
            &[256, 512, 1],
        );
        shape(
            &mut shapes,
            &format!("{prefix}.output_proj.weight"),
            &[512, 256, 1],
        );
        for layer in 0..layers {
            shape(
                &mut shapes,
                &format!("{prefix}.vq.layers.{layer}._codebook.cluster_usage"),
                &[2_048],
            );
            shape(
                &mut shapes,
                &format!("{prefix}.vq.layers.{layer}._codebook.embedding_sum"),
                &[2_048, 256],
            );
        }
    }
    for stage in 0..2 {
        let prefix = format!("upsample.{stage}");
        conv(
            &mut shapes,
            &format!("{prefix}.0.conv"),
            1_024,
            1_024,
            Some(2),
        );
        conv(
            &mut shapes,
            &format!("{prefix}.1.dwconv.conv"),
            1_024,
            1,
            Some(7),
        );
        for name in ["gamma", "norm.bias", "norm.weight"] {
            shape(&mut shapes, &format!("{prefix}.1.{name}"), &[1_024]);
        }
        conv(
            &mut shapes,
            &format!("{prefix}.1.pwconv1"),
            4_096,
            1_024,
            None,
        );
        conv(
            &mut shapes,
            &format!("{prefix}.1.pwconv2"),
            1_024,
            4_096,
            None,
        );
    }
    shapes
}

fn validate_codec_decoder_lengths<'a>(
    tensors: impl IntoIterator<Item = (&'a str, usize)>,
) -> Result<(), CheckpointError> {
    let mut missing = codec_decoder_shapes();
    for (name, actual) in tensors {
        let shape = missing.remove(name).ok_or_else(|| {
            artifact_tensor_error(
                Path::new("staged://codec"),
                name,
                "unexpected decoder tensor",
            )
        })?;
        let expected = shape.iter().product();
        if actual != expected {
            return Err(CheckpointError::TensorShape {
                tensor: name.to_owned(),
                expected,
                actual,
            });
        }
    }
    if let Some((name, _)) = missing.into_iter().next() {
        return Err(CheckpointError::MissingTensor {
            path: PathBuf::from("staged://codec"),
            tensor: name,
        });
    }
    Ok(())
}

/// Tensors the caller widened already, handed over one at a time.
///
/// The browser fills this as it streams the codec: each tensor is widened on arrival and its
/// incoming bytes released immediately, so the high-water mark is the finished set plus one
/// tensor, rather than the finished set plus the whole file.
pub struct WidenedTensors {
    tensors: std::sync::Mutex<std::collections::HashMap<String, Vec<f32>>>,
}

impl Default for WidenedTensors {
    fn default() -> Self {
        Self::new()
    }
}

impl WidenedTensors {
    #[must_use]
    pub fn new() -> Self {
        Self {
            tensors: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    /// Widen one tensor's little-endian f32 bytes and keep it under `name`.
    ///
    /// # Errors
    ///
    /// When the byte count is not a whole number of f32, a value is non-finite, or the
    /// same tensor is pushed twice. A rejected push does not change the stored tensors.
    pub fn insert_f32_le(&self, name: &str, bytes: &[u8]) -> Result<(), CheckpointError> {
        if !bytes.len().is_multiple_of(4) {
            return Err(CheckpointError::TensorShape {
                tensor: name.to_owned(),
                expected: bytes.len() / 4 * 4,
                actual: bytes.len(),
            });
        }
        let values = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .map(|(index, chunk)| {
                let value = f32::from_le_bytes(*chunk);
                if !value.is_finite() {
                    return Err(artifact_tensor_error(
                        Path::new("staged://codec"),
                        name,
                        format!("non-finite value at element {index}"),
                    ));
                }
                Ok(value)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut tensors = self.tensors.lock().expect("widened tensor map poisoned");
        match tensors.entry(name.to_owned()) {
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(values);
            }
            std::collections::hash_map::Entry::Occupied(_) => {
                return Err(artifact_tensor_error(
                    Path::new("staged://codec"),
                    name,
                    "tensor was already staged",
                ));
            }
        }
        Ok(())
    }

    /// How many tensors are held, for the caller's own completeness check.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tensors
            .lock()
            .expect("widened tensor map poisoned")
            .len()
    }

    /// Whether nothing has been inserted yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Check the complete pinned decoder inventory before hydration takes any ownership.
    ///
    /// # Errors
    ///
    /// When a required tensor is missing, an unexpected tensor is present, or a payload
    /// has the wrong element count. Finiteness was already checked at insertion.
    pub fn validate_codec_decoder(&self) -> Result<(), CheckpointError> {
        let tensors = self.tensors.lock().expect("widened tensor map poisoned");
        validate_codec_decoder_lengths(
            tensors
                .iter()
                .map(|(name, values)| (name.as_str(), values.len())),
        )
    }
}

impl TensorStore for WidenedTensors {
    fn take_widened(&self, path: &Path, name: &str) -> Result<Vec<f32>, CheckpointError> {
        self.tensors
            .lock()
            .expect("widened tensor map poisoned")
            .remove(name)
            .ok_or_else(|| CheckpointError::MissingTensor {
                path: path.to_path_buf(),
                tensor: name.to_owned(),
            })
    }
}

/// Preserves the `widen(file, path, name)` call shape the codec loaders were written against.
fn take(store: &dyn TensorStore, path: &Path, name: &str) -> Result<Vec<f32>, CheckpointError> {
    store.take_widened(path, name)
}

struct OwnedConv {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl OwnedConv {
    fn load(store: &dyn TensorStore, path: &Path, prefix: &str) -> Result<Self, CheckpointError> {
        Ok(Self {
            weight: take(store, path, &format!("{prefix}.weight"))?,
            bias: take(store, path, &format!("{prefix}.bias"))?,
        })
    }
}

struct OwnedCodecLayer {
    input_layernorm: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    self_attn_layer_scale: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    gate_proj: Vec<f32>,
    up_proj: Vec<f32>,
    down_proj: Vec<f32>,
    mlp_layer_scale: Vec<f32>,
}

impl OwnedCodecLayer {
    fn load(store: &dyn TensorStore, path: &Path, index: usize) -> Result<Self, CheckpointError> {
        let prefix = format!("decoder.pre_transformer.layers.{index}");
        Ok(Self {
            input_layernorm: take(store, path, &format!("{prefix}.input_layernorm.weight"))?,
            q_proj: take(store, path, &format!("{prefix}.self_attn.q_proj.weight"))?,
            k_proj: take(store, path, &format!("{prefix}.self_attn.k_proj.weight"))?,
            v_proj: take(store, path, &format!("{prefix}.self_attn.v_proj.weight"))?,
            o_proj: take(store, path, &format!("{prefix}.self_attn.o_proj.weight"))?,
            self_attn_layer_scale: take(
                store,
                path,
                &format!("{prefix}.self_attn_layer_scale.scale"),
            )?,
            post_attention_layernorm: take(
                store,
                path,
                &format!("{prefix}.post_attention_layernorm.weight"),
            )?,
            gate_proj: take(store, path, &format!("{prefix}.mlp.gate_proj.weight"))?,
            up_proj: take(store, path, &format!("{prefix}.mlp.up_proj.weight"))?,
            down_proj: take(store, path, &format!("{prefix}.mlp.down_proj.weight"))?,
            mlp_layer_scale: take(store, path, &format!("{prefix}.mlp_layer_scale.scale"))?,
        })
    }

    fn borrow(&self) -> CodecTransformerLayerWeights<'_> {
        CodecTransformerLayerWeights {
            input_layernorm: &self.input_layernorm,
            q_proj: &self.q_proj,
            k_proj: &self.k_proj,
            v_proj: &self.v_proj,
            o_proj: &self.o_proj,
            self_attn_layer_scale: &self.self_attn_layer_scale,
            post_attention_layernorm: &self.post_attention_layernorm,
            gate_proj: &self.gate_proj,
            up_proj: &self.up_proj,
            down_proj: &self.down_proj,
            mlp_layer_scale: &self.mlp_layer_scale,
        }
    }
}

struct OwnedResidualUnit {
    first_alpha: Vec<f32>,
    first_beta: Vec<f32>,
    first_conv: OwnedConv,
    second_alpha: Vec<f32>,
    second_beta: Vec<f32>,
    second_conv: OwnedConv,
}

impl OwnedResidualUnit {
    fn load(
        store: &dyn TensorStore,
        path: &Path,
        block: usize,
        unit: usize,
    ) -> Result<Self, CheckpointError> {
        let prefix = format!("decoder.decoder.{block}.block.{unit}");
        Ok(Self {
            first_alpha: take(store, path, &format!("{prefix}.act1.alpha"))?,
            first_beta: take(store, path, &format!("{prefix}.act1.beta"))?,
            first_conv: OwnedConv::load(store, path, &format!("{prefix}.conv1.conv"))?,
            second_alpha: take(store, path, &format!("{prefix}.act2.alpha"))?,
            second_beta: take(store, path, &format!("{prefix}.act2.beta"))?,
            second_conv: OwnedConv::load(store, path, &format!("{prefix}.conv2.conv"))?,
        })
    }

    fn borrow(&self, channels: usize, dilation: usize) -> CodecResidualUnitWeights<'_> {
        CodecResidualUnitWeights {
            first_alpha_log: &self.first_alpha,
            first_beta_log: &self.first_beta,
            first_conv: CausalConvWeights {
                weight: &self.first_conv.weight,
                bias: &self.first_conv.bias,
                input_channels: channels,
                output_channels: channels,
                kernel: 7,
                dilation,
            },
            second_alpha_log: &self.second_alpha,
            second_beta_log: &self.second_beta,
            second_conv: CausalConvWeights {
                weight: &self.second_conv.weight,
                bias: &self.second_conv.bias,
                input_channels: channels,
                output_channels: channels,
                kernel: 1,
                dilation: 1,
            },
        }
    }
}

struct OwnedBlock {
    alpha: Vec<f32>,
    beta: Vec<f32>,
    transposed: OwnedConv,
    units: [OwnedResidualUnit; 3],
    input_channels: usize,
    output_channels: usize,
    kernel: usize,
    stride: usize,
}

impl OwnedBlock {
    fn load(
        store: &dyn TensorStore,
        path: &Path,
        block: usize,
        input_channels: usize,
        output_channels: usize,
        kernel: usize,
        stride: usize,
    ) -> Result<Self, CheckpointError> {
        let prefix = format!("decoder.decoder.{block}");
        Ok(Self {
            alpha: take(store, path, &format!("{prefix}.block.0.alpha"))?,
            beta: take(store, path, &format!("{prefix}.block.0.beta"))?,
            transposed: OwnedConv::load(store, path, &format!("{prefix}.block.1.conv"))?,
            units: [
                OwnedResidualUnit::load(store, path, block, 2)?,
                OwnedResidualUnit::load(store, path, block, 3)?,
                OwnedResidualUnit::load(store, path, block, 4)?,
            ],
            input_channels,
            output_channels,
            kernel,
            stride,
        })
    }

    fn borrow(&self) -> CodecDecoderBlockWeights<'_> {
        CodecDecoderBlockWeights {
            alpha_log: &self.alpha,
            beta_log: &self.beta,
            transposed: CausalTransposeConvWeights {
                weight: &self.transposed.weight,
                bias: &self.transposed.bias,
                input_channels: self.input_channels,
                output_channels: self.output_channels,
                kernel: self.kernel,
                stride: self.stride,
            },
            residual_units: [
                self.units[0].borrow(self.output_channels, 1),
                self.units[1].borrow(self.output_channels, 3),
                self.units[2].borrow(self.output_channels, 9),
            ],
        }
    }
}

struct OwnedUpsampleStage {
    transposed: OwnedConv,
    dwconv: OwnedConv,
    norm_weight: Vec<f32>,
    norm_bias: Vec<f32>,
    pwconv1: OwnedConv,
    pwconv2: OwnedConv,
    gamma: Vec<f32>,
}

impl OwnedUpsampleStage {
    fn load(store: &dyn TensorStore, path: &Path, stage: usize) -> Result<Self, CheckpointError> {
        let prefix = format!("decoder.upsample.{stage}");
        Ok(Self {
            transposed: OwnedConv::load(store, path, &format!("{prefix}.0.conv"))?,
            dwconv: OwnedConv::load(store, path, &format!("{prefix}.1.dwconv.conv"))?,
            norm_weight: take(store, path, &format!("{prefix}.1.norm.weight"))?,
            norm_bias: take(store, path, &format!("{prefix}.1.norm.bias"))?,
            pwconv1: OwnedConv::load(store, path, &format!("{prefix}.1.pwconv1"))?,
            pwconv2: OwnedConv::load(store, path, &format!("{prefix}.1.pwconv2"))?,
            gamma: take(store, path, &format!("{prefix}.1.gamma"))?,
        })
    }

    fn borrow_transposed(&self) -> CausalTransposeConvWeights<'_> {
        CausalTransposeConvWeights {
            weight: &self.transposed.weight,
            bias: &self.transposed.bias,
            input_channels: 1_024,
            output_channels: 1_024,
            kernel: 2,
            stride: 2,
        }
    }

    fn borrow_convnext(&self) -> CodecConvNextWeights<'_> {
        CodecConvNextWeights {
            depthwise_weight: &self.dwconv.weight,
            depthwise_bias: &self.dwconv.bias,
            norm_weight: &self.norm_weight,
            norm_bias: &self.norm_bias,
            pwconv1: &self.pwconv1.weight,
            pwconv1_bias: &self.pwconv1.bias,
            pwconv2: &self.pwconv2.weight,
            pwconv2_bias: &self.pwconv2.bias,
            gamma: &self.gamma,
        }
    }
}

/// The codec decoder from `speech_tokenizer/model.safetensors`.
pub struct CodecCheckpoint {
    config: CodecConfig,
    execution_weights: crate::codec::CodecExecutionWeights,
    first_codebook: MaterializedCodebook,
    rest_codebooks: Vec<MaterializedCodebook>,
    first_output_proj: Vec<f32>,
    rest_output_proj: Vec<f32>,
    pre_conv: OwnedConv,
    input_proj: OwnedConv,
    layers: Vec<OwnedCodecLayer>,
    final_norm: Vec<f32>,
    output_proj: OwnedConv,
    upsample: [OwnedUpsampleStage; 2],
    decoder_input: OwnedConv,
    blocks: [OwnedBlock; 4],
    final_alpha: Vec<f32>,
    final_beta: Vec<f32>,
    final_conv: OwnedConv,
}

impl Drop for CodecCheckpoint {
    fn drop(&mut self) {
        // `codec` memoizes quantized weights by allocation address for speed. Retiring the owner
        // is the one point where that address may become eligible for allocator reuse, so fence
        // the cache before any of this checkpoint's weight vectors are released.
        crate::codec::clear_codec_int8_memo();
    }
}

impl CodecCheckpoint {
    /// Hydrate from a parsed safetensors file, as native hosts do.
    ///
    /// # Errors
    ///
    /// As [`CodecCheckpoint::load_from_store`].
    pub fn load_from_file(file: &SafetensorsFile, label: &Path) -> Result<Self, CheckpointError> {
        Self::load_from_store(&FileStore(file), label)
    }

    /// Hydrate from tensors the caller widened and hands over one at a time.
    ///
    /// Hydrate the codec decoder.
    ///
    /// # Errors
    ///
    /// If the store cannot be opened, a tensor is missing, or a codebook refuses to materialize.
    pub fn load(path: &Path) -> Result<Self, CheckpointError> {
        Self::load_with_checkpoint(path, &|| Ok(()))
    }

    /// Hydrate raw codec weights, checking cancellation/deadlines around each
    /// tensor. All scoped hydration workers finish before this call returns.
    pub fn load_with_checkpoint(
        path: &Path,
        checkpoint: &(dyn Fn() -> Result<(), EngineError> + Sync),
    ) -> Result<Self, CheckpointError> {
        hydrate_checked(checkpoint, || {
            let store = open(path)?;
            Self::load_from_store_with_checkpoint(&FileStore(&store), path, checkpoint)
        })
    }

    /// Hydrate the decoder from a canonical codec artifact or an artifact that
    /// also contains the talker and enrollment encoders. Codec tensor names and
    /// F32 values are the original speech-tokenizer checkpoint's, unchanged.
    ///
    /// # Errors
    ///
    /// If the artifact fails integrity checks, a required tensor is missing,
    /// or a codec tensor is not finite F32.
    pub fn load_fttsq(path: &Path) -> Result<Self, CheckpointError> {
        let artifact = open_fttsq(path)?;
        Self::load_fttsq_mapped(&artifact, path)
    }

    /// [`CodecCheckpoint::load_fttsq`] from a mapping the caller already verified.
    /// Reuses the same mapping as the talker without reopening or rehashing it.
    /// Only decoder tensors are hydrated; enrollment weights stay untouched.
    ///
    /// # Errors
    ///
    /// As [`CodecCheckpoint::load_fttsq`], excluding file-integrity checks already
    /// performed when the mapping was opened.
    pub fn load_fttsq_mapped(
        artifact: &MappedFttsq,
        label: &Path,
    ) -> Result<Self, CheckpointError> {
        Self::load_from_store(&CodecArtifactStore(artifact), label)
    }

    /// Hydrate the same verified codec bytes with cooperative tensor boundaries.
    pub fn load_fttsq_mapped_with_checkpoint(
        artifact: &MappedFttsq,
        label: &Path,
        checkpoint: &(dyn Fn() -> Result<(), EngineError> + Sync),
    ) -> Result<Self, CheckpointError> {
        Self::load_from_store_with_checkpoint(&CodecArtifactStore(artifact), label, checkpoint)
    }

    /// Interruptible hydration from a caller-owned store. Checks also surround
    /// completion so a late cancellation never publishes a usable checkpoint.
    pub fn load_from_store_with_checkpoint(
        store: &dyn TensorStore,
        label: &Path,
        checkpoint: &(dyn Fn() -> Result<(), EngineError> + Sync),
    ) -> Result<Self, CheckpointError> {
        hydrate_checked(checkpoint, || {
            Self::load_from_store(
                &CheckedTensorStore {
                    inner: store,
                    checkpoint,
                },
                label,
            )
        })
    }

    /// [`CodecCheckpoint::load`] over an already-parsed checkpoint, for callers with no
    /// filesystem (wasm); `label` stands in for the path in error messages.
    ///
    /// # Errors
    ///
    /// As [`CodecCheckpoint::load`].
    pub fn load_from_store(store: &dyn TensorStore, label: &Path) -> Result<Self, CheckpointError> {
        let path = label;
        let config = CodecConfig::default();
        let materialize = |prefix: &str| -> Result<MaterializedCodebook, CheckpointError> {
            let sum = take(store, path, &format!("{prefix}.embedding_sum"))?;
            let usage = take(store, path, &format!("{prefix}.cluster_usage"))?;
            MaterializedCodebook::from_unnormalized(
                &sum,
                &usage,
                config.codebook_size,
                config.codebook_dim,
            )
            .map_err(CheckpointError::Codec)
        };

        // The pieces are independent, so the heavyweight groups hydrate on scoped threads while
        // the main thread takes the small convs and singles. Each piece's bytes are computed
        // exactly as the serial walk computed them; only wall time changes. wasm32 has no
        // threads, so it takes the same walk serially — same bytes, one lane.
        #[cfg(target_arch = "wasm32")]
        let (codebooks, layers, blocks, upsample) = {
            let codebooks = (|| -> Result<_, CheckpointError> {
                let first = materialize("decoder.quantizer.rvq_first.vq.layers.0._codebook")?;
                let rest = (0..CODE_GROUP_COUNT - 1)
                    .map(|layer| {
                        materialize(&format!(
                            "decoder.quantizer.rvq_rest.vq.layers.{layer}._codebook"
                        ))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok((first, rest))
            })();
            let layers = (0..8)
                .map(|index| OwnedCodecLayer::load(store, path, index))
                .collect::<Result<Vec<_>, _>>();
            let blocks = [
                OwnedBlock::load(store, path, 1, 1_536, 768, 16, 8),
                OwnedBlock::load(store, path, 2, 768, 384, 10, 5),
                OwnedBlock::load(store, path, 3, 384, 192, 8, 4),
                OwnedBlock::load(store, path, 4, 192, 96, 6, 3),
            ];
            let upsample = (|| -> Result<_, CheckpointError> {
                Ok([
                    OwnedUpsampleStage::load(store, path, 0)?,
                    OwnedUpsampleStage::load(store, path, 1)?,
                ])
            })();
            (codebooks, layers, blocks, upsample)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let (codebooks, layers, blocks, upsample) = std::thread::scope(|scope| {
            let codebooks = scope.spawn(|| -> Result<_, CheckpointError> {
                let first = materialize("decoder.quantizer.rvq_first.vq.layers.0._codebook")?;
                let rest = (0..CODE_GROUP_COUNT - 1)
                    .map(|layer| {
                        materialize(&format!(
                            "decoder.quantizer.rvq_rest.vq.layers.{layer}._codebook"
                        ))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok((first, rest))
            });
            let layers = scope.spawn(|| {
                (0..8)
                    .map(|index| OwnedCodecLayer::load(store, path, index))
                    .collect::<Result<Vec<_>, _>>()
            });
            let block_handles = [
                scope.spawn(|| OwnedBlock::load(store, path, 1, 1_536, 768, 16, 8)),
                scope.spawn(|| OwnedBlock::load(store, path, 2, 768, 384, 10, 5)),
                scope.spawn(|| OwnedBlock::load(store, path, 3, 384, 192, 8, 4)),
                scope.spawn(|| OwnedBlock::load(store, path, 4, 192, 96, 6, 3)),
            ];
            let upsample = scope.spawn(|| -> Result<_, CheckpointError> {
                Ok([
                    OwnedUpsampleStage::load(store, path, 0)?,
                    OwnedUpsampleStage::load(store, path, 1)?,
                ])
            });
            let mut blocks = block_handles
                .into_iter()
                .map(|handle| handle.join().expect("codec block loader panicked"));
            (
                codebooks.join().expect("codebook loader panicked"),
                layers.join().expect("codec layer loader panicked"),
                [
                    blocks.next().expect("four blocks"),
                    blocks.next().expect("four blocks"),
                    blocks.next().expect("four blocks"),
                    blocks.next().expect("four blocks"),
                ],
                upsample.join().expect("upsample loader panicked"),
            )
        });
        let (first_codebook, rest_codebooks) = codebooks?;
        let [block1, block2, block3, block4] = blocks;

        Ok(Self {
            config,
            execution_weights: crate::codec::CodecExecutionWeights::default(),
            first_codebook,
            rest_codebooks,
            first_output_proj: take(
                store,
                path,
                "decoder.quantizer.rvq_first.output_proj.weight",
            )?,
            rest_output_proj: take(store, path, "decoder.quantizer.rvq_rest.output_proj.weight")?,
            pre_conv: OwnedConv::load(store, path, "decoder.pre_conv.conv")?,
            input_proj: OwnedConv::load(store, path, "decoder.pre_transformer.input_proj")?,
            layers: layers?,
            final_norm: take(store, path, "decoder.pre_transformer.norm.weight")?,
            output_proj: OwnedConv::load(store, path, "decoder.pre_transformer.output_proj")?,
            upsample: upsample?,
            decoder_input: OwnedConv::load(store, path, "decoder.decoder.0.conv")?,
            blocks: [block1?, block2?, block3?, block4?],
            final_alpha: take(store, path, "decoder.decoder.5.alpha")?,
            final_beta: take(store, path, "decoder.decoder.5.beta")?,
            final_conv: OwnedConv::load(store, path, "decoder.decoder.6.conv")?,
        })
    }

    fn quantizer(&self) -> SplitResidualVectorQuantizer<'_> {
        SplitResidualVectorQuantizer {
            first_codebook: &self.first_codebook,
            rest_codebooks: &self.rest_codebooks,
            first_output_proj: &self.first_output_proj,
            rest_output_proj: &self.rest_output_proj,
        }
    }

    fn conv(conv: &OwnedConv, input: usize, output: usize, kernel: usize) -> CausalConvWeights<'_> {
        CausalConvWeights {
            weight: &conv.weight,
            bias: &conv.bias,
            input_channels: input,
            output_channels: output,
            kernel,
            dilation: 1,
        }
    }

    fn decoder_weights<'a>(
        &'a self,
        layers: &'a [CodecTransformerLayerWeights<'a>],
    ) -> CodecDecoderWeights<'a> {
        CodecDecoderWeights {
            pre_conv: Self::conv(&self.pre_conv, 512, 1_024, 3),
            pre_transformer: CodecPreTransformerWeights {
                input_proj: &self.input_proj.weight,
                input_proj_bias: &self.input_proj.bias,
                layers,
                final_norm: &self.final_norm,
                output_proj: &self.output_proj.weight,
                output_proj_bias: &self.output_proj.bias,
            },
            latent_upsample: [
                CodecUpsampleStageWeights {
                    transposed: self.upsample[0].borrow_transposed(),
                    convnext: self.upsample[0].borrow_convnext(),
                },
                CodecUpsampleStageWeights {
                    transposed: self.upsample[1].borrow_transposed(),
                    convnext: self.upsample[1].borrow_convnext(),
                },
            ],
            decoder_input: Self::conv(&self.decoder_input, 1_024, 1_536, 7),
            decoder_blocks: [
                self.blocks[0].borrow(),
                self.blocks[1].borrow(),
                self.blocks[2].borrow(),
                self.blocks[3].borrow(),
            ],
            final_alpha_log: &self.final_alpha,
            final_beta_log: &self.final_beta,
            final_conv: Self::conv(&self.final_conv, 96, 1, 7),
        }
    }

    /// A fresh streaming decoder state for frame-by-frame decode.
    ///
    /// Streamed output is bit-identical to [`Self::decode`] of the same code stream under every
    /// packet schedule — the standing streaming==offline gate — which is what lets a caller
    /// overlap codec decode with generation. Immutable transposed-convolution layouts are
    /// initialized lazily and shared with every other stream of this checkpoint. Once initialized,
    /// they remain cached until the checkpoint and its stream states are dropped, including
    /// between utterances; this trades idle residency for warm reuse and avoids per-stream copies.
    #[must_use]
    pub fn stream_state(&self) -> crate::codec::CodecStreamingState {
        let layers: Vec<CodecTransformerLayerWeights<'_>> =
            self.layers.iter().map(OwnedCodecLayer::borrow).collect();
        let weights = self.decoder_weights(&layers);
        let mut state = crate::codec::CodecStreamingState::new(self.config, &weights);
        state.bind_execution_weights(&self.execution_weights);
        state
    }

    /// Primes a streaming state with an ICL reference's codec codes, discarding their waveform.
    ///
    /// See [`crate::codec::CodecStreamingState::prime_reference`] for the §5.3 contract: on this
    /// decoder the official proportional waveform cut is exactly the samples discarded here, so
    /// generated frames pushed afterwards ARE the official ICL waveform. Returns the discarded
    /// sample count (`frames * 1920`). The primed state is `Clone` — snapshot it per voice to
    /// keep the reference decode out of TTFA.
    ///
    /// # Errors
    ///
    /// If the reference's code layout is malformed.
    pub fn stream_prime_reference(
        &self,
        state: &mut crate::codec::CodecStreamingState,
        codes: &[i32],
        frames: usize,
    ) -> Result<usize, CheckpointError> {
        let layers: Vec<CodecTransformerLayerWeights<'_>> =
            self.layers.iter().map(OwnedCodecLayer::borrow).collect();
        let weights = self.decoder_weights(&layers);
        state.bind_execution_weights(&self.execution_weights);
        state
            .prime_reference(self.quantizer(), &weights, codes, frames)
            .map_err(CheckpointError::Codec)
    }

    /// Prime an ICL reference with bounded scratch and a checkpoint at each frame boundary.
    ///
    /// A completed prime is identical to [`Self::stream_prime_reference`]. An interrupted prime
    /// returns `Break(())` with the state cleared, so its partial reference cannot be cached.
    /// See [`crate::codec::CodecStreamingState::prime_reference_interruptible`].
    ///
    /// # Errors
    ///
    /// If the reference's code layout is malformed.
    pub fn stream_prime_reference_interruptible(
        &self,
        state: &mut crate::codec::CodecStreamingState,
        codes: &[i32],
        frames: usize,
        checkpoint: impl FnMut() -> std::ops::ControlFlow<()>,
    ) -> Result<std::ops::ControlFlow<(), usize>, CheckpointError> {
        let layers: Vec<CodecTransformerLayerWeights<'_>> =
            self.layers.iter().map(OwnedCodecLayer::borrow).collect();
        let weights = self.decoder_weights(&layers);
        state.bind_execution_weights(&self.execution_weights);
        state
            .prime_reference_interruptible(self.quantizer(), &weights, codes, frames, checkpoint)
            .map_err(CheckpointError::Codec)
    }

    /// Prime one reference frame, allowing a host to yield between decoder calls.
    ///
    /// `frames_remaining` includes this frame. Drive every reference frame before generating
    /// speech, or clear/drop the state when interrupted. Early frames skip waveform work using
    /// the same history bound as [`Self::stream_prime_reference_interruptible`]. `discarded`
    /// reuses a single frame's PCM allocation and is empty on return.
    ///
    /// # Errors
    ///
    /// On invalid frame geometry or codes; the partial state is cleared on any error.
    pub fn stream_prime_reference_frame(
        &self,
        state: &mut crate::codec::CodecStreamingState,
        codes: &[i32],
        frames_remaining: usize,
        discarded: &mut Vec<f32>,
    ) -> Result<(), CheckpointError> {
        let layers: Vec<CodecTransformerLayerWeights<'_>> =
            self.layers.iter().map(OwnedCodecLayer::borrow).collect();
        let weights = self.decoder_weights(&layers);
        state.bind_execution_weights(&self.execution_weights);
        state
            .prime_reference_frame(
                self.quantizer(),
                &weights,
                codes,
                frames_remaining,
                discarded,
            )
            .map_err(CheckpointError::Codec)
    }

    /// Decodes one nonempty packet of `frames` code rows, appending finalized PCM to `output`.
    ///
    /// # Errors
    ///
    /// If the packet's code layout is malformed.
    pub fn stream_push(
        &self,
        state: &mut crate::codec::CodecStreamingState,
        codes: &[i32],
        frames: usize,
        output: &mut Vec<f32>,
    ) -> Result<(), CheckpointError> {
        let layers: Vec<CodecTransformerLayerWeights<'_>> =
            self.layers.iter().map(OwnedCodecLayer::borrow).collect();
        let weights = self.decoder_weights(&layers);
        state.bind_execution_weights(&self.execution_weights);
        state
            .push(self.quantizer(), &weights, codes, frames, output)
            .map_err(CheckpointError::Codec)
    }

    /// Decode one packet without changing its tensor shapes, checking for cancellation
    /// between transformer frames and waveform stages. On interruption or error no
    /// partial PCM or causal history remains. An in-flight kernel runs to completion.
    pub fn stream_push_with_checkpoint(
        &self,
        state: &mut crate::codec::CodecStreamingState,
        codes: &[i32],
        frames: usize,
        output: &mut Vec<f32>,
        checkpoint: &dyn Fn() -> Result<(), ftts_core::EngineError>,
    ) -> Result<(), ftts_core::EngineError> {
        let layers: Vec<CodecTransformerLayerWeights<'_>> =
            self.layers.iter().map(OwnedCodecLayer::borrow).collect();
        let weights = self.decoder_weights(&layers);
        state.bind_execution_weights(&self.execution_weights);
        state.push_checked(
            self.quantizer(),
            &weights,
            codes,
            frames,
            output,
            checkpoint,
        )
    }

    /// Additional per-row scratch retained by shared codec execution, beyond the caller's code
    /// and PCM buffers. This allocation-free bound covers two activation buffers at the largest
    /// configured waveform expansion. Weights, causal histories and operator-local temporaries
    /// remain separate. Overflow returns `u64::MAX` for admission to refuse.
    #[must_use]
    pub fn batch_packet_scratch_bytes(&self, packet_frames: usize) -> u64 {
        // Layer contents do not change activation geometry; avoid constructing borrowed layer
        // views while admission is estimating memory.
        let weights = self.decoder_weights(&[]);
        crate::codec::codec_batch_buffer_elements(self.config, &weights, packet_frames)
            .and_then(|elements| elements.checked_mul(2 * size_of::<f32>()))
            .and_then(|bytes| u64::try_from(bytes).ok())
            .unwrap_or(u64::MAX)
    }

    /// Decode ready packets together, visiting each existing codec stage across streams before
    /// advancing to the next. Packet sizes and causal histories may differ. Every kernel keeps
    /// its original single-packet dimensions and arithmetic, and each row has its own outcome.
    ///
    /// Checkpoints run between stages and transformer steps. A failed or interrupted row loses
    /// its unpublished PCM and causal state without stopping its peers. Diagnostic taps select
    /// serial execution to keep their unlabelled traces readable.
    ///
    /// # Panics
    ///
    /// If `outcomes` does not have exactly one entry for each packet.
    pub fn stream_push_batch<E: From<CodecError>>(
        &self,
        packets: &mut [crate::codec::CodecBatchPacket<'_, E>],
        outcomes: &mut [Result<(), E>],
    ) {
        let layers: Vec<CodecTransformerLayerWeights<'_>> =
            self.layers.iter().map(OwnedCodecLayer::borrow).collect();
        let weights = self.decoder_weights(&layers);
        for packet in packets.iter_mut() {
            packet.state.bind_execution_weights(&self.execution_weights);
        }
        crate::codec::push_codec_batch_checked(
            self.config,
            self.quantizer(),
            &weights,
            packets,
            outcomes,
        );
    }

    /// Decode `frames` frame-major 16-code groups to mono 24 kHz `f32` PCM.
    ///
    /// # Errors
    ///
    /// If the codec rejects the codes (wrong length, out-of-range id).
    pub fn decode(&self, codes: &[i32], frames: usize) -> Result<Vec<f32>, CheckpointError> {
        let layers: Vec<CodecTransformerLayerWeights<'_>> =
            self.layers.iter().map(OwnedCodecLayer::borrow).collect();
        let weights = self.decoder_weights(&layers);
        decode_codec_offline(self.config, self.quantizer(), &weights, codes, frames)
            .map_err(CheckpointError::Codec)
    }
}

/// Per-frame ICL reference-code embeddings: group 0 through the talker's 3,072-way table,
/// groups 1..15 through the code predictor's per-depth tables, summed per OQ-10 §2
/// (`M:1983-1998`). Free on purpose so tests can drive it with tiny tables.
///
/// # Errors
///
/// [`CheckpointError::IclCodecFrameLength`] for a partial frame;
/// [`CheckpointError::IclCodecCode`] for out-of-vocab codes.
pub fn icl_reference_codec_frames(
    talker_codec: &[f32],
    residual_tables: &[&[f32]],
    codes: &[u16],
    hidden: usize,
) -> Result<Vec<HiddenState>, CheckpointError> {
    sum_icl_reference_codec_frames(
        talker_codec,
        ResidualEmbeddings::Widened(residual_tables.to_vec()),
        codes,
        hidden,
    )
}

fn sum_icl_reference_codec_frames(
    talker_codec: &[f32],
    residual_tables: ResidualEmbeddings<'_>,
    codes: &[u16],
    hidden: usize,
) -> Result<Vec<HiddenState>, CheckpointError> {
    if !codes.len().is_multiple_of(CODE_GROUP_COUNT) {
        return Err(CheckpointError::IclCodecFrameLength {
            len: codes.len(),
            group_count: CODE_GROUP_COUNT,
        });
    }
    if !talker_codec.len().is_multiple_of(PRIMARY_CODE_VOCAB_SIZE)
        || talker_codec.len() / PRIMARY_CODE_VOCAB_SIZE != hidden
    {
        return Err(CheckpointError::TensorShape {
            tensor: "talker_codec_embedding".to_owned(),
            expected: PRIMARY_CODE_VOCAB_SIZE * hidden,
            actual: talker_codec.len(),
        });
    }
    if residual_tables.len() != CODE_GROUP_COUNT - 1 {
        return Err(CheckpointError::TensorShape {
            tensor: "residual embedding tables".to_owned(),
            expected: (CODE_GROUP_COUNT - 1) * RESIDUAL_VOCAB * hidden,
            actual: match &residual_tables {
                ResidualEmbeddings::Widened(tables) => tables.iter().map(|t| t.len()).sum(),
                ResidualEmbeddings::Quantized(tables) => tables.iter().map(|t| t.data.len()).sum(),
            },
        });
    }
    // Dequantize a selected row into one reusable buffer. These same fifteen tables
    // occupy 120 MiB if widened in full at the production width.
    let mut q8_row = Vec::new();
    let mut frames = Vec::with_capacity(codes.len() / CODE_GROUP_COUNT);
    for frame in codes.as_chunks::<CODE_GROUP_COUNT>().0 {
        let c0 = usize::from(frame[0]);
        if c0 >= PRIMARY_CODE_VOCAB_SIZE {
            return Err(CheckpointError::IclCodecCode {
                index: 0,
                code: c0,
                vocab: PRIMARY_CODE_VOCAB_SIZE,
            });
        }
        let mut acc = talker_codec[c0 * hidden..(c0 + 1) * hidden].to_vec();
        for (group, &code) in frame[1..].iter().enumerate() {
            let code = usize::from(code);
            if code >= RESIDUAL_VOCAB {
                return Err(CheckpointError::IclCodecCode {
                    index: group + 1,
                    code,
                    vocab: RESIDUAL_VOCAB,
                });
            }
            let row = match &residual_tables {
                ResidualEmbeddings::Widened(tables) => {
                    let table = tables[group];
                    if table.len() != RESIDUAL_VOCAB * hidden {
                        return Err(CheckpointError::TensorShape {
                            tensor: format!("residual_embedding[{group}]"),
                            expected: RESIDUAL_VOCAB * hidden,
                            actual: table.len(),
                        });
                    }
                    &table[code * hidden..(code + 1) * hidden]
                }
                ResidualEmbeddings::Quantized(tables) => {
                    let table = &tables[group];
                    if (table.n, table.k) != (RESIDUAL_VOCAB, hidden) {
                        return Err(CheckpointError::TensorAxes {
                            tensor: format!("residual_embedding[{group}]"),
                            expected: format!("[{RESIDUAL_VOCAB}, {hidden}]"),
                            actual: vec![table.n, table.k],
                        });
                    }
                    if table.data.len() != RESIDUAL_VOCAB * hidden {
                        return Err(CheckpointError::TensorShape {
                            tensor: format!("residual_embedding[{group}]"),
                            expected: RESIDUAL_VOCAB * hidden,
                            actual: table.data.len(),
                        });
                    }
                    if table.scales.len() != RESIDUAL_VOCAB {
                        return Err(CheckpointError::TensorShape {
                            tensor: format!("residual_embedding[{group}].scales"),
                            expected: RESIDUAL_VOCAB,
                            actual: table.scales.len(),
                        });
                    }
                    q8_row.resize(hidden, 0.0);
                    crate::microdecoder::residual_embedding_row_into(
                        table,
                        code,
                        hidden,
                        &mut q8_row,
                    );
                    q8_row.as_slice()
                }
            };
            for (value, addend) in acc.iter_mut().zip(row) {
                *value += *addend;
            }
        }
        frames.push(acc);
    }
    Ok(frames)
}
#[cfg(test)]
mod tests {
    #[test]
    fn cancelled_checkpoint_load_does_not_open_any_source() {
        let missing = std::path::Path::new("/nonexistent/cancelled-model.safetensors");
        let check = || Err(ftts_core::EngineError::Cancelled);
        assert!(matches!(
            super::TalkerCheckpoint::load_with_checkpoint(missing, &check),
            Err(super::CheckpointError::Interrupted(
                ftts_core::EngineError::Cancelled
            ))
        ));
        assert!(matches!(
            super::CodecCheckpoint::load_with_checkpoint(missing, &check),
            Err(super::CheckpointError::Interrupted(
                ftts_core::EngineError::Cancelled
            ))
        ));
    }

    #[test]
    fn codec_store_preserves_deadline_and_never_consumes_denied_tensors() {
        struct ForbiddenStore;
        impl super::TensorStore for ForbiddenStore {
            fn take_widened(
                &self,
                _: &std::path::Path,
                _: &str,
            ) -> Result<Vec<f32>, super::CheckpointError> {
                panic!("a denied load must not consume caller-owned tensors")
            }
        }
        let error = ftts_core::EngineError::BudgetExceeded(ftts_core::EngineStage::Synthesis);
        assert!(matches!(
            super::CodecCheckpoint::load_from_store_with_checkpoint(
                &ForbiddenStore,
                std::path::Path::new("caller-owned"),
                &|| Err(error.clone()),
            ),
            Err(super::CheckpointError::Interrupted(actual)) if actual == error
        ));
    }

    #[test]
    fn tensor_cancellation_rejects_late_success_and_error() {
        for fail in [false, true] {
            let cancellation = ftts_core::CancellationToken::new();
            let result = super::hydrate_checked(&|| cancellation.checkpoint(), || {
                cancellation.cancel();
                if fail {
                    Err(super::CheckpointError::MissingTensor {
                        path: "fixture".into(),
                        tensor: "weight".into(),
                    })
                } else {
                    Ok(vec![1.0_f32, 2.0])
                }
            });
            assert_eq!(
                result,
                Err(super::CheckpointError::Interrupted(
                    ftts_core::EngineError::Cancelled
                ))
            );
        }
    }

    #[test]
    fn cancelled_parallel_hydration_quiesces_before_return() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let cancellation = ftts_core::CancellationToken::new();
        let active = AtomicUsize::new(0);
        let names = (0..32)
            .map(|i| (format!("weight.{i}"), false, super::ShapeSpec::Vector(2)))
            .collect::<Vec<_>>();
        let result = super::widen_many(&names, &|_| {
            super::hydrate_checked(&|| cancellation.checkpoint(), || {
                active.fetch_add(1, Ordering::SeqCst);
                cancellation.cancel();
                std::thread::yield_now();
                active.fetch_sub(1, Ordering::SeqCst);
                Ok(vec![1.0, 2.0])
            })
        });
        assert_eq!(
            result,
            Err(super::CheckpointError::Interrupted(
                ftts_core::EngineError::Cancelled
            ))
        );
        assert_eq!(
            active.load(Ordering::SeqCst),
            0,
            "loader workers must settle before mapping ownership can be released"
        );
    }

    use super::*;
    use ftts_artifacts::fttsq::{AccessClass, FttsqWriter, TensorEntry};
    use std::io::Write as _;

    #[test]
    fn staged_codec_layout_matches_the_complete_pinned_inventory() {
        let inventory: serde_json::Value =
            serde_json::from_str(include_str!("../../ftts-cli/pinned/TENSOR_INVENTORY.json"))
                .unwrap();
        let expected: std::collections::BTreeMap<_, _> = inventory["tensors"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|tensor| {
                tensor["source"] == "speech_tokenizer/model.safetensors"
                    && tensor["name"].as_str().unwrap().starts_with("decoder.")
            })
            .map(|tensor| {
                assert_eq!(tensor["dtype"], "F32");
                (
                    tensor["name"].as_str().unwrap().to_owned(),
                    tensor["shape"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|dimension| dimension.as_u64().unwrap() as usize)
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let actual = codec_decoder_shapes();
        assert_eq!(actual, expected);
        assert_eq!(actual.len(), 271);
        assert_eq!(
            actual
                .values()
                .map(|shape| shape.iter().product::<usize>() * 4)
                .sum::<usize>(),
            457_292_548
        );
    }

    #[test]
    fn staged_codec_inventory_refuses_missing_extra_and_wrong_length_before_consumption() {
        let lengths: Vec<_> = codec_decoder_shapes()
            .into_iter()
            .map(|(name, shape)| (name, shape.iter().product::<usize>()))
            .collect();
        let validate = |lengths: &[(String, usize)]| {
            validate_codec_decoder_lengths(
                lengths
                    .iter()
                    .map(|(name, length)| (name.as_str(), *length)),
            )
        };
        validate(&lengths).unwrap();
        assert!(validate(&lengths[1..]).is_err());
        let mut wrong = lengths.clone();
        wrong[0].1 -= 1;
        assert!(validate(&wrong).is_err());
        let mut extra = lengths.clone();
        extra.push(("decoder.unknown".to_owned(), 1));
        assert!(validate(&extra).is_err());
        let store = WidenedTensors::new();
        store
            .insert_f32_le("decoder.decoder.6.conv.bias", &1.0_f32.to_le_bytes())
            .unwrap();
        assert!(store.validate_codec_decoder().is_err());
        assert_eq!(
            store.len(),
            1,
            "failed validation must not consume staged weights"
        );
    }

    #[test]
    fn staged_codec_f32_preserves_bits_and_moves_each_tensor_once() {
        let bits = [0, 0x8000_0000, 1, 0x0080_0000, 0x3f80_0001, 0xc050_0000];
        let bytes: Vec<_> = bits
            .iter()
            .flat_map(|bits: &u32| bits.to_le_bytes())
            .collect();
        let store = WidenedTensors::new();
        store.insert_f32_le("decoder.fixture", &bytes).unwrap();
        assert!(store.insert_f32_le("decoder.fixture", &bytes).is_err());
        assert_eq!(store.len(), 1, "duplicate pushes cannot replace a tensor");
        let values = store
            .take_widened(Path::new("fixture"), "decoder.fixture")
            .unwrap();
        assert_eq!(
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            bits
        );
        assert!(
            store.is_empty(),
            "checkpoint takes ownership, without a retained copy"
        );
        assert!(
            store
                .take_widened(Path::new("fixture"), "decoder.fixture")
                .is_err()
        );
    }

    #[test]
    fn staged_codec_refuses_nonfinite_and_partial_f32_without_mutating_store() {
        let store = WidenedTensors::new();
        for bits in [
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
            0x7fc0_0001,
        ] {
            let mut bytes = 1.0_f32.to_le_bytes().to_vec();
            bytes.extend_from_slice(&bits.to_le_bytes());
            let error = store.insert_f32_le("decoder.bad", &bytes).unwrap_err();
            assert!(error.to_string().contains("non-finite value at element 1"));
            assert!(store.is_empty());
        }
        assert!(store.insert_f32_le("decoder.short", &[0, 0, 0]).is_err());
        assert!(store.is_empty());
    }

    fn codec_fixture(
        name: &str,
        dtype: StoredDtype,
        shape: Vec<u64>,
        payload: Vec<u8>,
    ) -> (PathBuf, MappedFttsq) {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "ftts-codec-canonical-{}-{nonce}.fttsq",
            std::process::id()
        ));
        let class = if name.starts_with("encoder.") {
            AccessClass::EnrollmentCodecEncoder
        } else {
            AccessClass::HotCodecDecoder
        };
        let length = payload.len() as u64;
        FttsqWriter::new("qwen3-tts-codec-fixture", "c".repeat(64))
            .license_notice("Apache-2.0; synthetic test weights")
            .section("codec", class, payload)
            .tensor(TensorEntry {
                name: name.to_owned(),
                section: "codec".to_owned(),
                dtype,
                shape,
                offset: 0,
                length,
                scales: None,
            })
            // The codec loader must work in mixed artifacts without touching
            // unrelated talker sections, even when those use another precision.
            .section("talker", AccessClass::HotRecurrentTalker, vec![0, 0])
            .tensor(TensorEntry {
                name: "talker.fixture.weight".to_owned(),
                section: "talker".to_owned(),
                dtype: StoredDtype::Bf16,
                shape: vec![1],
                offset: 0,
                length: 2,
                scales: None,
            })
            .write_to_path(&path)
            .unwrap();
        let artifact = MappedFttsq::open(&path).unwrap();
        (path, artifact)
    }

    #[test]
    fn canonical_codec_store_preserves_all_f32_bits_from_raw_checkpoint() {
        // Include negative zero, subnormal and non-BF16-representable values so
        // an accidental BF16 intermediate or numerical conversion is visible.
        let values = [
            -0.0_f32,
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            f32::from_bits(1.0_f32.to_bits() + 1),
            -3.25,
            8193.125,
        ];
        let payload: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        for name in ["encoder.fixture.weight", "decoder.fixture.weight"] {
            let (path, artifact) =
                codec_fixture(name, StoredDtype::F32, vec![2, 3], payload.clone());
            let header = serde_json::to_vec(&serde_json::json!({
                name: {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, payload.len()]}
            }))
            .unwrap();
            let mut raw = (header.len() as u64).to_le_bytes().to_vec();
            raw.extend_from_slice(&header);
            raw.extend_from_slice(&payload);
            let raw_path = path.with_extension("safetensors");
            let mut raw_file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&raw_path)
                .unwrap();
            raw_file.write_all(&raw).unwrap();
            drop(raw_file);
            let file = SafetensorsFile::open(&raw_path).unwrap();
            let raw_values = FileStore(&file).take_widened(&path, name).unwrap();
            let canonical_values = CodecArtifactStore(&artifact)
                .take_widened(&path, name)
                .unwrap();
            let bits = |values: &[f32]| {
                values
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&raw_values), bits(&values));
            assert_eq!(bits(&canonical_values), bits(&raw_values));
            assert!(matches!(
                CodecArtifactStore(&artifact).take_widened(&path, "decoder.absent"),
                Err(CheckpointError::MissingTensor { .. })
            ));
        }
    }

    #[test]
    fn canonical_codec_refuses_precision_changes_and_nonfinite_values() {
        let name = "encoder.encoder.layers.0.conv.weight";
        let (path, artifact) = codec_fixture(
            name,
            StoredDtype::Bf16,
            vec![1],
            0x3f80_u16.to_le_bytes().to_vec(),
        );
        let error = CodecArtifactStore(&artifact)
            .take_widened(&path, name)
            .unwrap_err();
        assert!(error.to_string().contains("verbatim F32"));
        assert!(matches!(
            crate::speech_encoder::SpeechEncoder::load_fttsq_mapped(&artifact, &path),
            Err(CheckpointError::ArtifactTensor { .. })
        ));

        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (path, artifact) = codec_fixture(
                name,
                StoredDtype::F32,
                vec![1],
                value.to_le_bytes().to_vec(),
            );
            let error = CodecArtifactStore(&artifact)
                .take_widened(&path, name)
                .unwrap_err();
            assert!(error.to_string().contains("non-finite value"));
        }
    }

    #[test]
    fn canonical_speech_encoder_checks_shapes_after_loading_the_original_names() {
        let name = "encoder.encoder.layers.0.conv.weight";
        let (path, artifact) = codec_fixture(
            name,
            StoredDtype::F32,
            vec![1],
            1.0_f32.to_le_bytes().to_vec(),
        );
        for error in [
            crate::speech_encoder::SpeechEncoder::load_fttsq_mapped(&artifact, &path)
                .err()
                .expect("wrong stem shape"),
            crate::speech_encoder::SpeechEncoder::load_fttsq(&path)
                .err()
                .expect("wrong stem shape through file loader"),
        ] {
            assert!(matches!(error, CheckpointError::TensorShape {
                tensor, expected: 448, actual: 1,
            } if tensor == name));
        }
        assert!(matches!(
            CodecCheckpoint::load_fttsq_mapped(&artifact, &path),
            Err(CheckpointError::MissingTensor { tensor, .. }) if tensor.starts_with("decoder.")
        ));
    }

    #[test]
    #[ignore = "requires FTTS_CODEC_RAW and FTTS_CODEC_ARTIFACT with the pinned learned weights"]
    fn canonical_codec_matches_raw_learned_reference_codes_and_pcm() {
        let raw = PathBuf::from(std::env::var_os("FTTS_CODEC_RAW").expect("FTTS_CODEC_RAW"));
        let canonical =
            PathBuf::from(std::env::var_os("FTTS_CODEC_ARTIFACT").expect("FTTS_CODEC_ARTIFACT"));
        // Cross a frame boundary to exercise ceil-to-frame padding and more than
        // one decoder step. No external reference recording or consent is needed.
        let pcm: Vec<_> = (0..1_921)
            .map(|index| ((index * 71 % 997) as f32 / 997.0 - 0.5) * 0.2)
            .collect();
        eprintln!("codec parity: loading raw speech encoder");
        let raw_codes = {
            let encoder = crate::speech_encoder::SpeechEncoder::load(&raw).unwrap();
            encoder.encode_24khz_pcm(&pcm).unwrap()
        };
        assert_eq!(raw_codes.len(), 2 * CODE_GROUP_COUNT);
        eprintln!("codec parity: loading canonical speech encoder");
        let canonical_codes = {
            let encoder = crate::speech_encoder::SpeechEncoder::load_fttsq(&canonical).unwrap();
            encoder.encode_24khz_pcm(&pcm).unwrap()
        };
        assert_eq!(canonical_codes, raw_codes, "all learned reference code ids");
        let codes: Vec<_> = raw_codes.into_iter().map(|code| code as i32).collect();
        eprintln!("codec parity: loading raw decoder");
        let raw_pcm = {
            let decoder = CodecCheckpoint::load(&raw).unwrap();
            decoder.decode(&codes, 2).unwrap()
        };
        assert_eq!(raw_pcm.len(), 2 * 1_920);
        assert!(raw_pcm.iter().all(|sample| sample.is_finite()));
        eprintln!("codec parity: loading canonical decoder");
        let canonical_pcm = {
            let decoder = CodecCheckpoint::load_fttsq(&canonical).unwrap();
            decoder.decode(&codes, 2).unwrap()
        };
        let bits = |pcm: &[f32]| {
            pcm.iter()
                .map(|sample| sample.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&canonical_pcm), bits(&raw_pcm), "all decoded PCM bits");
        eprintln!(
            "codec parity: {} learned ids and {} PCM samples are bit-identical",
            codes.len(),
            raw_pcm.len()
        );
    }

    #[test]
    fn gathered_icl_reference_matches_whole_table_widening_for_repeated_codes_and_roundoff() {
        let hidden = 4;
        let primary = vec![1.0; PRIMARY_CODE_VOCAB_SIZE * hidden];
        let mut tables: Vec<_> = (0..CODE_GROUP_COUNT - 1)
            .map(|g| QuantizedMatrix {
                n: RESIDUAL_VOCAB,
                k: hidden,
                data: (0..RESIDUAL_VOCAB * hidden)
                    .map(|i| (((i + g * 19) % 251) as i16 - 125) as i8)
                    .collect(),
                scales: (0..RESIDUAL_VOCAB)
                    .map(|i| ((i + 1) as f32 / 101.0) * (g + 1) as f32)
                    .collect(),
            })
            .collect();
        // 1 + large - large differs from 1 + (large - large). Preserve depth order.
        for (index, value) in [(0, 1), (1, -1)] {
            tables[index].data[0] = value;
            tables[index].scales[0] = 33_554_432.0;
        }
        let mut codes = vec![0_u16; CODE_GROUP_COUNT];
        for table in &mut tables[2..CODE_GROUP_COUNT - 1] {
            table.data[0] = 0;
        }
        let mut mixed = [2047_u16; CODE_GROUP_COUNT];
        mixed[0] = (PRIMARY_CODE_VOCAB_SIZE - 1) as u16;
        mixed[4] = 37;
        codes.extend(mixed);
        codes.extend(mixed);
        let widened: Vec<Vec<f32>> = tables
            .iter()
            .map(|matrix| {
                matrix
                    .data
                    .chunks_exact(hidden)
                    .zip(&matrix.scales)
                    .flat_map(|(row, scale)| row.iter().map(move |value| f32::from(*value) * scale))
                    .collect()
            })
            .collect();
        let expected = icl_reference_codec_frames(
            &primary,
            &widened.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            &codes,
            hidden,
        )
        .unwrap();
        let (frames, allocations) = ftts_kernels::test_alloc::CountingAlloc::with_counting(|| {
            sum_icl_reference_codec_frames(
                &primary,
                ResidualEmbeddings::Quantized(&tables),
                &codes,
                hidden,
            )
            .unwrap()
        });
        assert_eq!(
            allocations,
            frames.len() + 2,
            "one result per frame, the outer vector, and one shared dequantized row"
        );
        assert_eq!(frames.len(), 3);
        assert_eq!(frames[0][0].to_bits(), 0_f32.to_bits());
        assert_eq!(frames[1], frames[2]);
        for (frame, reference) in frames.iter().zip(expected) {
            assert!(
                frame
                    .iter()
                    .zip(reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }

    #[test]
    fn gathered_icl_reference_checks_frame_codes_and_q8_table_bounds() {
        let primary = vec![0.0; PRIMARY_CODE_VOCAB_SIZE];
        let mut tables = vec![
            QuantizedMatrix {
                n: RESIDUAL_VOCAB,
                k: 1,
                data: vec![1; RESIDUAL_VOCAB],
                scales: vec![0.25; RESIDUAL_VOCAB],
            };
            CODE_GROUP_COUNT - 1
        ];
        let sum = |tables: &[QuantizedMatrix], codes: &[u16]| {
            sum_icl_reference_codec_frames(
                &primary,
                ResidualEmbeddings::Quantized(tables),
                codes,
                1,
            )
        };
        let (empty, allocations) =
            ftts_kernels::test_alloc::CountingAlloc::with_counting(|| sum(&tables, &[]).unwrap());
        assert!(empty.is_empty());
        assert_eq!(allocations, 0);
        let mut codes = [0_u16; CODE_GROUP_COUNT];
        assert!(matches!(
            sum(&tables, &codes[1..]),
            Err(CheckpointError::IclCodecFrameLength { .. })
        ));
        codes[0] = PRIMARY_CODE_VOCAB_SIZE as u16;
        assert!(matches!(
            sum(&tables, &codes),
            Err(CheckpointError::IclCodecCode { index: 0, .. })
        ));
        codes[0] = 0;
        codes[8] = RESIDUAL_VOCAB as u16;
        assert!(matches!(
            sum(&tables, &codes),
            Err(CheckpointError::IclCodecCode { index: 8, .. })
        ));
        codes[8] = 0;
        assert!(matches!(
            sum(&tables[1..], &codes),
            Err(CheckpointError::TensorShape { .. })
        ));
        tables[1].k = 2;
        assert!(matches!(
            sum(&tables, &codes),
            Err(CheckpointError::TensorAxes { .. })
        ));
        tables[1].k = 1;
        tables[1].scales.pop();
        assert!(matches!(
            sum(&tables, &codes),
            Err(CheckpointError::TensorShape { .. })
        ));
        tables[1].scales.push(0.25);
        tables[1].data.pop();
        assert!(matches!(
            sum(&tables, &codes),
            Err(CheckpointError::TensorShape { .. })
        ));
    }

    /// A synthetic artifact shaped like the real one: a hot section, then a cold bf16 table LAST.
    ///
    /// Deliberately narrow in rows and full-width in columns. Row width has to be
    /// `TEXT_EMBED_WIDTH` because that is the stride both readers assume, but the row COUNT is
    /// free — a real-vocabulary table would be 622 MB, which is exactly the thing under test and
    /// not something to allocate to test it.
    fn artifact_with_cold_table(rows: usize) -> (Vec<u8>, Vec<u8>, u64) {
        let cold: Vec<u8> = (0..rows * TEXT_EMBED_WIDTH)
            .flat_map(|i| {
                // Distinct, non-zero, and different in both bytes, so a stride error or a
                // byte-order slip cannot coincidentally still compare equal.
                u16::try_from((i * 7 + 1) % 30_000)
                    .unwrap_or(1)
                    .to_le_bytes()
            })
            .collect();
        let hot = vec![1_u8, 2, 3, 4, 5, 6, 7, 8];
        let artifact = FttsqWriter::new("cold-elision-test", "b".repeat(64))
            .license_notice("Apache-2.0")
            .section("hot", AccessClass::HotRecurrentTalker, hot)
            .section("cold", AccessClass::ColdTextEmbedding, cold.clone())
            .tensor(TensorEntry {
                name: "talker.model.text_embedding.weight".to_owned(),
                section: "cold".to_owned(),
                dtype: StoredDtype::Bf16,
                shape: vec![rows as u64, TEXT_EMBED_WIDTH as u64],
                offset: 0,
                length: (rows * TEXT_EMBED_WIDTH * 2) as u64,
                scales: None,
            })
            .finish()
            .expect("a valid artifact");
        let cold_offset = {
            let reader =
                ftts_artifacts::fttsq::FttsqReader::parse_directory(&artifact).expect("directory");
            reader
                .prefix_len_omitting(&[AccessClass::ColdTextEmbedding])
                .expect("the cold section is last, so a hot prefix exists")
        };
        (artifact, cold, cold_offset)
    }

    #[test]
    fn a_hot_prefix_verifies_what_it_holds_and_names_what_it_does_not() {
        let (artifact, cold, cold_offset) = artifact_with_cold_table(4);
        assert_eq!(
            cold_offset as usize,
            artifact.len() - cold.len(),
            "the cold section must be the file's tail, or truncating it would drop hot bytes too"
        );

        let reader =
            ftts_artifacts::fttsq::FttsqReader::parse_directory(&artifact).expect("directory");
        assert_eq!(
            reader
                .absent_sections_in_prefix(cold_offset)
                .expect("a clean cut classifies"),
            ["cold"]
        );
        // Every retained section verifies in full against its own digest, exactly as it would in
        // a whole-file load — a prefix weakens coverage, never the strength of what it covers.
        reader
            .verify_digests_of_present(&artifact[..cold_offset as usize])
            .expect("the hot section's digest still holds in the prefix");
        // While the whole-file check must NOT pass, or truncation would go unnoticed.
        assert!(
            reader
                .verify_digests(&artifact[..cold_offset as usize])
                .is_err(),
            "the full digest pass must still notice the missing section"
        );
    }

    #[test]
    fn a_prefix_that_splits_a_section_is_refused_rather_than_half_trusted() {
        let (artifact, _cold, cold_offset) = artifact_with_cold_table(4);
        let reader =
            ftts_artifacts::fttsq::FttsqReader::parse_directory(&artifact).expect("directory");
        // One byte into the cold section: verifiable as neither present nor absent.
        assert!(
            reader.absent_sections_in_prefix(cold_offset + 1).is_err(),
            "a partial section cannot be digest-checked, so it must not load"
        );
        // And a cut inside the HOT section is equally refused.
        assert!(
            reader.absent_sections_in_prefix(cold_offset - 1).is_err(),
            "truncating a retained section must not be mistaken for eliding it"
        );
    }

    #[test]
    fn the_hot_prefix_length_is_derived_from_the_layout_not_assumed() {
        let (artifact, cold, cold_offset) = artifact_with_cold_table(4);
        assert_eq!(cold_offset as usize, artifact.len() - cold.len());

        // A layout with a retained section AFTER the cold one has no hot prefix at all, and must
        // say so rather than silently truncating the retained section away.
        let awkward = FttsqWriter::new("cold-not-last", "c".repeat(64))
            .license_notice("Apache-2.0")
            .section("cold", AccessClass::ColdTextEmbedding, vec![0_u8; 16])
            .section("hot", AccessClass::HotRecurrentTalker, vec![1_u8; 16])
            .finish()
            .expect("a valid artifact");
        let reader =
            ftts_artifacts::fttsq::FttsqReader::parse_directory(&awkward).expect("directory");
        assert!(
            reader
                .prefix_len_omitting(&[AccessClass::ColdTextEmbedding])
                .is_none(),
            "eliding a section that is not last would drop a retained one"
        );
    }

    #[test]
    fn sparse_text_table_transfers_allocations_without_rewriting_rows() {
        let empty = TextEmbeddingTable::empty();
        assert!(empty.covers(&[]));
        assert!(!empty.covers(&[0]));
        assert!(empty.row(0).is_none());
        assert_eq!(empty.into_parts(), (Vec::new(), Vec::new()));

        let bit_patterns = [0_u16, 0x8000, 0x3f80, 0xbf80];
        let provided: Vec<_> = (0..2 * TEXT_EMBED_WIDTH)
            .flat_map(|index| bit_patterns[index % bit_patterns.len()].to_le_bytes())
            .collect();
        let table = TextEmbeddingTable::from_provided_rows(&[9, 4], &provided).unwrap();
        let ids_pointer = table.gathered_ids().as_ptr();
        let rows_pointer = table.compact_rows().as_ptr();
        let (ids, rows) = table.into_parts();
        assert_eq!(ids, [4, 9]);
        assert_eq!(ids.as_ptr(), ids_pointer);
        assert_eq!(rows.as_ptr(), rows_pointer);
        for (index, value) in rows.iter().enumerate() {
            assert_eq!(
                value.to_bits(),
                u32::from(bit_patterns[index % bit_patterns.len()]) << 16,
                "moving a row must preserve even the sign bit of zero"
            );
        }
    }

    #[test]
    fn provided_rows_reconstruct_exactly_what_the_mapped_table_would_have_gathered() {
        let (_artifact, cold, _) = artifact_with_cold_table(4);

        // Ids are deliberately unsorted, duplicated, and far apart, because the wire contract is
        // "ascending distinct" and the caller is not asked to know that. Rows are supplied in the
        // order the ids sort into, which is what `text_row_ids` hands the browser.
        let ids = [900_u32, 12, 900, 4, 77];
        let mut distinct = ids.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct, [4, 12, 77, 900]);

        let row_bytes = TEXT_EMBED_WIDTH * 2;
        let provided: Vec<u8> = (0..distinct.len())
            .flat_map(|slot| cold[slot * row_bytes..(slot + 1) * row_bytes].to_vec())
            .collect();
        let table =
            TextEmbeddingTable::from_provided_rows(&ids, &provided).expect("well-formed rows");

        assert_eq!(table.gathered_ids(), distinct.as_slice());
        for (slot, id) in distinct.iter().enumerate() {
            let row = table.row(*id).expect("every supplied id resolves");
            let expected: Vec<f32> = cold[slot * row_bytes..(slot + 1) * row_bytes]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| f32::from_bits(u32::from(u16::from_le_bytes(*p)) << 16))
                .collect();
            assert_eq!(
                row.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "row for id {id} must widen bit-for-bit"
            );
        }
    }

    #[test]
    fn supplied_q8_rows_preserve_signed_values_and_distinct_group_scales() {
        for groups in [1, TEXT_EMBED_WIDTH / 64] {
            let ids = [11, 3, 11];
            let values: Vec<u8> = (0..2 * TEXT_EMBED_WIDTH).map(|i| (i % 256) as u8).collect();
            let scales: Vec<_> = (0..2 * groups).map(|i| (i + 1) as f32 / 16.0).collect();
            let mut packed = values.clone();
            packed.extend(scales.iter().flat_map(|scale| scale.to_le_bytes()));
            let table = TextEmbeddingTable::from_provided_q8_rows(&ids, &packed, groups).unwrap();
            assert_eq!(table.gathered_ids(), &[3, 11]);
            for (i, &sample) in table.compact_rows().iter().enumerate() {
                let expected = f32::from(i8::from_ne_bytes([values[i]]))
                    * scales[i / (TEXT_EMBED_WIDTH / groups)];
                assert_eq!(sample.to_bits(), expected.to_bits());
            }
            assert!(TextEmbeddingTable::from_provided_q8_rows(&ids, &packed[1..], groups).is_err());
            packed[values.len()..values.len() + 4].copy_from_slice(&f32::NAN.to_le_bytes());
            assert!(TextEmbeddingTable::from_provided_q8_rows(&ids, &packed, groups).is_err());
        }
        assert!(TextEmbeddingTable::from_provided_q8_rows(&[], &[], 1).is_ok());
        assert!(TextEmbeddingTable::from_provided_q8_rows(&[], &[], 3).is_err());
        assert!(TextEmbeddingTable::from_provided_q8_rows(&[TEXT_VOCAB as u32], &[], 1).is_err());
    }

    #[test]
    fn provided_rows_refuse_a_buffer_that_does_not_match_the_ids() {
        let width = TEXT_EMBED_WIDTH * 2;
        let two_rows = vec![0_u8; width * 2];
        // Three distinct ids, two rows: silently zero-filling the third would be a legitimate-
        // looking embedding and confident wrong audio.
        assert!(TextEmbeddingTable::from_provided_rows(&[1, 2, 3], &two_rows).is_err());
        // Exactly right is accepted, so the check above is about the mismatch and not the shape.
        assert!(TextEmbeddingTable::from_provided_rows(&[1, 2], &two_rows).is_ok());
        // An out-of-vocabulary id is refused before any indexing happens.
        assert!(
            TextEmbeddingTable::from_provided_rows(&[1, TEXT_VOCAB as u32], &two_rows).is_err()
        );
    }

    #[test]
    fn runtime_and_converter_q8_quantizers_are_byte_identical_by_construction() {
        // The doctrine's by-construction guarantee: `.fttsq` artifact bytes and runtime W8A8
        // quantization must come from the same arithmetic. The two crates cannot share the
        // function (ftts-artifacts depends on ftts-kernels), so this test pins the restatement.
        let mut state = 0x0dd0_beef_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            ((state >> 33) as f32 / (1u64 << 29) as f32) - 2.0
        };
        for len in [1_usize, 17, 1024, 3072] {
            let row: Vec<f32> = (0..len).map(|_| next()).collect();
            let mut kernel_bytes = vec![0_i8; len];
            let kernel_scale = ftts_kernels::int8::quantize_row_q8(&row, &mut kernel_bytes);
            let mut converter_bytes = vec![0_i8; len];
            let converter_scale =
                ftts_artifacts::converter::quantize_output_channel_q8(&row, &mut converter_bytes)
                    .expect("finite row");
            assert_eq!(
                kernel_scale.to_bits(),
                converter_scale.to_bits(),
                "len {len}"
            );
            assert_eq!(kernel_bytes, converter_bytes, "len {len}");
        }
        // The all-zero row special case must also agree.
        let zeros = [0.0_f32; 8];
        let mut kernel_bytes = [1_i8; 8];
        let mut converter_bytes = [2_i8; 8];
        let kernel_scale = ftts_kernels::int8::quantize_row_q8(&zeros, &mut kernel_bytes);
        let converter_scale =
            ftts_artifacts::converter::quantize_output_channel_q8(&zeros, &mut converter_bytes)
                .expect("finite row");
        assert_eq!(kernel_scale.to_bits(), converter_scale.to_bits());
        assert_eq!(kernel_bytes, converter_bytes);
    }

    #[test]
    fn the_wrapper_written_here_is_the_wrapper_prompt_strips() {
        // `extract_prompt_text_ids` slices `[3..len-5]`; if the two disagree, the target text is
        // silently truncated or padded with wrapper ids and the model speaks garbage.
        let text = [9707u32, 13];
        let wrapped = TalkerCheckpoint::wrap_target_ids(&text);
        assert_eq!(wrapped.len(), text.len() + 8);
        let extracted = crate::prompt::extract_prompt_text_ids(&wrapped, None)
            .expect("the wrapper we wrote must be the wrapper prompt accepts");
        assert_eq!(extracted.target, text);
    }

    #[test]
    fn the_gathered_id_set_covers_every_position_the_prompt_can_reach() {
        let wrapped = TalkerCheckpoint::wrap_target_ids(&[9707, 13]);
        let ids = TalkerCheckpoint::utterance_text_ids(&wrapped);
        for id in wrapped {
            assert!(ids.contains(&id), "wrapped id {id} must be gathered");
        }
        for special in [TTS_PAD_TOKEN_ID, TTS_BOS_TOKEN_ID, TTS_EOS_TOKEN_ID] {
            assert!(ids.contains(&special), "special {special} must be gathered");
        }
    }

    #[test]
    fn a_transposed_projection_is_refused_by_its_declared_axes() {
        // The q_proj geometry: [2048, 1024]. Its transpose has the identical element count,
        // which is exactly why element-count checks alone shipped this hole.
        let q_proj = ShapeSpec::Matrix {
            rows: Some(2048),
            cols: 1024,
        };
        assert!(q_proj.check("q", &[2048, 1024]).is_ok());
        let error = q_proj
            .check("q", &[1024, 2048])
            .expect_err("a transposed store must refuse");
        assert!(error.to_string().contains("transposed"), "{error}");

        // Vocabulary-open matrices (unknown row count) still catch the transpose through the
        // input axis.
        let head = ShapeSpec::Matrix {
            rows: None,
            cols: 1024,
        };
        assert!(head.check("head", &[2048, 1024]).is_ok());
        assert!(head.check("head", &[1024, 2048]).is_err());

        // Norm weights must be genuinely 1-D; a [1, n] reshape is refused.
        let norm = ShapeSpec::Vector(1024);
        assert!(norm.check("norm", &[1024]).is_ok());
        assert!(norm.check("norm", &[1, 1024]).is_err());
    }

    #[test]
    fn a_speaker_vector_of_the_wrong_width_is_refused() {
        // A short or long x-vector is an enrollment bug; broadcasting or truncating it would make
        // the prompt subtly wrong in a way only listening could catch.
        let error = CheckpointError::SpeakerWidth {
            expected: TALKER_HIDDEN,
            actual: 512,
        };
        assert!(error.to_string().contains("512"));
        assert!(error.to_string().contains("1024"));
    }

    #[test]
    fn icl_header_preserves_the_enrolled_speaker_and_consumes_codec_bos_once() {
        use crate::prompt::{CloneMode, PromptAssemblyInput, PromptMode, assemble_prompt};

        // Exercise the real checkpoint header builder without a model: distinguish every
        // codec id and text row, while a one-neuron text projection keeps the fixture small.
        let mut fc1_weight = vec![0.0; TEXT_EMBED_WIDTH];
        fc1_weight[0] = 1.0;
        let checkpoint = TalkerCheckpoint {
            path: PathBuf::new(),
            text_embedding_source: TextEmbeddingSource::Released,
            talker_layers: Vec::new(),
            talker_final_norm: Vec::new(),
            codec_head: Vec::new(),
            codec_embedding: (0..=CODEC_THINK_EOS_ID)
                .flat_map(|id| std::iter::repeat_n(id as f32, TALKER_HIDDEN))
                .collect(),
            residual_embeddings: Vec::new(),
            micro_layers: Vec::new(),
            micro_final_norm: Vec::new(),
            micro_heads: Vec::new(),
            micro_heads_q8: None,
            residual_embeddings_q8: None,
            fc1_weight,
            fc1_bias: vec![0.0],
            fc2_weight: vec![1.0; TALKER_HIDDEN],
            fc2_bias: vec![0.0; TALKER_HIDDEN],
        };
        let mut gathered = ROLE_PREFIX_IDS.to_vec();
        gathered.extend([TTS_BOS_TOKEN_ID, TTS_PAD_TOKEN_ID]);
        gathered.sort_unstable();
        gathered.dedup();
        let mut rows = vec![0.0; gathered.len() * TEXT_EMBED_WIDTH];
        for (index, row) in rows.chunks_mut(TEXT_EMBED_WIDTH).enumerate() {
            row[0] = (index + 1) as f32;
        }
        let table = TextEmbeddingTable { rows, gathered };
        let speaker = vec![0.75; TALKER_HIDDEN];
        let header = checkpoint
            .icl_header(&table, &speaker, SynthesisLanguage::English)
            .expect("ICL carries the enrolled x-vector");

        // Pinned M:2101-2104 and M:2166-2186: speaker is selected for ICL too, and
        // PAD and BOS are BOTH present before the assembler splits off only BOS.
        let codec_ids = [
            CODEC_THINK_ID,
            CODEC_THINK_BOS_ID,
            CODEC_LANGUAGE_ENGLISH_ID,
            CODEC_THINK_EOS_ID,
        ];
        assert_eq!(header.codec_prefill.len(), 7);
        for (row, id) in header.codec_prefill.iter().zip(codec_ids) {
            assert_eq!(row, &vec![id as f32; TALKER_HIDDEN]);
        }
        assert_eq!(header.codec_prefill[4], speaker);
        assert_eq!(
            header.codec_prefill[5],
            vec![CODEC_PAD_ID as f32; TALKER_HIDDEN]
        );
        assert_eq!(
            header.codec_prefill[6],
            vec![CODEC_BOS_ID as f32; TALKER_HIDDEN]
        );
        assert!(matches!(
            checkpoint.icl_header(&table, &speaker[..512], SynthesisLanguage::English),
            Err(CheckpointError::SpeakerWidth {
                expected: TALKER_HIDDEN,
                actual: 512
            })
        ));

        let sum =
            |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(a, b)| a + b).collect() };
        for non_streaming_mode in [false, true] {
            let output = assemble_prompt(PromptAssemblyInput {
                mode: PromptMode {
                    clone_mode: CloneMode::Icl,
                    non_streaming_mode,
                },
                header: header.clone(),
                target_text: vec![vec![20.0; TALKER_HIDDEN]],
                reference_text: Some(vec![vec![10.0; TALKER_HIDDEN]]),
                reference_codec: Some(vec![vec![30.0; TALKER_HIDDEN], vec![31.0; TALKER_HIDDEN]]),
                tts_eos: vec![40.0; TALKER_HIDDEN],
                hold_tts_eos: false,
            })
            .expect("valid ICL assembly");
            // H = role 3 + codec header 6. Speaker stays at 7; PAD+TTS_BOS at 8.
            assert_eq!(output.prefill[7], sum(&header.tts_pad, &speaker));
            assert_eq!(
                output.prefill[8],
                sum(&header.tts_bos, &header.codec_prefill[5])
            );
            if non_streaming_mode {
                assert_eq!(output.prefill.len(), 15); // H + ref/text/eos 3 + BOS/codes 3.
                assert_eq!(
                    output.prefill[9],
                    vec![10.0 + CODEC_PAD_ID as f32; TALKER_HIDDEN]
                );
                assert_eq!(
                    output.prefill[12],
                    sum(&header.codec_prefill[6], &header.tts_pad)
                );
            } else {
                assert_eq!(output.prefill.len(), 12); // H + exactly one BOS + two code frames.
                assert_eq!(
                    output.prefill[9],
                    vec![10.0 + CODEC_BOS_ID as f32; TALKER_HIDDEN]
                );
                assert_eq!(output.prefill[10], vec![50.0; TALKER_HIDDEN]);
            }
        }
    }

    #[test]
    fn all_language_headers_match_pinned_source_structural_captures() {
        use crate::prompt::{
            CloneMode, PromptAssemblyInput, PromptMode, assemble_prompt, prefill_positions,
        };

        // These fixtures run the pinned Python header block with synthetic uniform rows.
        // The Rust side uses the actual checkpoint projection/header/assembly code. This
        // is structural parity, not a claim of full-model numerics or listening quality.
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../tests/fixtures/prompt_language_headers.json"
        ))
        .expect("valid structural capture");
        assert_eq!(
            fixture["capture_kind"],
            "pinned-source-structural-synthetic-rows"
        );
        assert_eq!(
            fixture["source_sha256"],
            "25c42656bcf810f06ef6bc1839bd7083f3c8cfedac3a147c4060b4262b1c96a0"
        );
        assert_eq!(
            fixture["config_sha256"],
            "2e714c787c8edb98b05432685cddb634add2de4d4e645f653d68251ef72ba011"
        );
        assert_eq!(fixture["hidden"].as_u64(), Some(TALKER_HIDDEN as u64));
        let text_row = fixture["text_row"].as_f64().expect("text row marker") as f32;
        let speaker_row = fixture["speaker_row"].as_f64().expect("speaker row marker") as f32;
        let checkpoint = TalkerCheckpoint {
            path: PathBuf::new(),
            text_embedding_source: TextEmbeddingSource::Released,
            talker_layers: Vec::new(),
            talker_final_norm: Vec::new(),
            codec_head: Vec::new(),
            codec_embedding: (0..=CODEC_THINK_EOS_ID)
                .flat_map(|id| std::iter::repeat_n(id as f32, TALKER_HIDDEN))
                .collect(),
            residual_embeddings: Vec::new(),
            micro_layers: Vec::new(),
            micro_final_norm: Vec::new(),
            micro_heads: Vec::new(),
            micro_heads_q8: None,
            residual_embeddings_q8: None,
            fc1_weight: vec![0.0; TEXT_EMBED_WIDTH],
            fc1_bias: vec![0.0],
            fc2_weight: vec![0.0; TALKER_HIDDEN],
            fc2_bias: vec![text_row; TALKER_HIDDEN],
        };
        let mut gathered = ROLE_PREFIX_IDS.to_vec();
        gathered.extend([TTS_BOS_TOKEN_ID, TTS_PAD_TOKEN_ID]);
        gathered.sort_unstable();
        gathered.dedup();
        let table = TextEmbeddingTable {
            rows: vec![0.0; gathered.len() * TEXT_EMBED_WIDTH],
            gathered,
        };
        let speaker = vec![speaker_row; TALKER_HIDDEN];
        let captured_rows = |value: &serde_json::Value| -> Vec<HiddenState> {
            value
                .as_array()
                .expect("captured row markers")
                .iter()
                .map(|marker| {
                    vec![marker.as_f64().expect("numeric row marker") as f32; TALKER_HIDDEN]
                })
                .collect()
        };

        let cases = fixture["cases"].as_array().expect("language cases");
        assert_eq!(cases.len(), SynthesisLanguage::ALL.len());
        let mut seen = std::collections::BTreeSet::new();
        for case in cases {
            let language: SynthesisLanguage = case["language"]
                .as_str()
                .expect("language name")
                .parse()
                .expect("supported capture language");
            assert!(seen.insert(language.as_str()), "duplicate language capture");
            let expected_id = case["language_id"]
                .as_u64()
                .map(|id| usize::try_from(id).expect("language id fits"));
            assert_eq!(codec_language_id(language), expected_id, "{language}");
            let expected_codec = captured_rows(&case["codec_prefill_rows"]);
            let expected_header = captured_rows(&case["common_header_rows"]);
            let speaker_index =
                usize::try_from(case["speaker_codec_index"].as_u64().expect("speaker index"))
                    .expect("speaker index fits");
            let prefix_len = usize::try_from(
                case["speaker_independent_prefix_len"]
                    .as_u64()
                    .expect("prefix length"),
            )
            .expect("prefix length fits");

            let template = checkpoint.xvector_header_template(&table, language);
            assert_eq!(template.speaker_independent_prefix_len(), prefix_len);
            let header = template.with_speaker(&speaker).expect("valid speaker");
            assert_eq!(header.language, language);
            assert_eq!(header.codec_prefill, expected_codec, "{language}");
            assert_eq!(header.codec_prefill[speaker_index], speaker);
            assert_eq!(
                clone_header_positions(language),
                header.role.len() + header.codec_prefill.len() - 1,
                "{language}"
            );
            assert!(template.with_speaker(&speaker[..512]).is_err());

            // Changing voices replaces exactly the dynamic speaker slot. In Auto this is
            // index 3, not 4; replacing index 4 would overwrite PAD and cache the first voice.
            let other_speaker = vec![-0.25; TALKER_HIDDEN];
            let other = template
                .with_speaker(&other_speaker)
                .expect("second speaker");
            assert_eq!(other.language, language);
            for (index, row) in other.codec_prefill.iter().enumerate() {
                assert_eq!(
                    row,
                    if index == speaker_index {
                        &other_speaker
                    } else {
                        &header.codec_prefill[index]
                    },
                    "{language} row {index}"
                );
            }

            for clone_mode in [CloneMode::XVector, CloneMode::Icl] {
                for non_streaming_mode in [false, true] {
                    let header = match clone_mode {
                        CloneMode::XVector => checkpoint.xvector_header(&table, &speaker, language),
                        CloneMode::Icl => checkpoint.icl_header(&table, &speaker, language),
                    }
                    .expect("valid header");
                    assert_eq!(header.language, language);
                    assert_eq!(header.codec_prefill, expected_codec, "{language}");
                    let mode = PromptMode {
                        clone_mode,
                        non_streaming_mode,
                    };
                    let is_icl = clone_mode == CloneMode::Icl;
                    let positions = prefill_positions(
                        mode,
                        &header,
                        1,
                        is_icl.then_some(1),
                        is_icl.then_some(2),
                        false,
                    )
                    .expect("valid geometry");
                    let output = assemble_prompt(PromptAssemblyInput {
                        mode,
                        header,
                        target_text: vec![vec![20.0; TALKER_HIDDEN]],
                        reference_text: is_icl.then(|| vec![vec![10.0; TALKER_HIDDEN]]),
                        reference_codec: is_icl
                            .then(|| vec![vec![30.0; TALKER_HIDDEN], vec![31.0; TALKER_HIDDEN]]),
                        tts_eos: vec![40.0; TALKER_HIDDEN],
                        hold_tts_eos: false,
                    })
                    .expect("valid prompt");
                    assert_eq!(output.prefill.len(), positions, "{language} {mode:?}");
                    assert_eq!(
                        output.prefill[..expected_header.len()],
                        expected_header,
                        "{language} {mode:?}"
                    );
                    assert_eq!(
                        output.prefill[prefix_len],
                        vec![speaker_row + text_row; TALKER_HIDDEN],
                        "cross-voice prefix must end before the speaker: {language}"
                    );
                }
            }
        }
        for language in SynthesisLanguage::ALL {
            assert!(
                seen.contains(language.as_str()),
                "missing {language} capture"
            );
        }
    }

    #[test]
    fn cold_scales_decode_only_the_selected_rows_after_validation() {
        let path = Path::new("cold.fttsq");
        let source = [255, 2, 3, 252];
        for (scales, expected) in [
            (vec![0.125_f32, 2.0], [-2.0, 4.0, 6.0, -8.0]),
            (vec![0.125_f32, 0.25, 0.5, 2.0], [-0.5, 1.0, 6.0, -8.0]),
        ] {
            let bytes = scales.into_iter().map(f32::to_le_bytes).collect::<Vec<_>>();
            let checked = OnceLock::new();
            for _ in 0..2 {
                let view = ColdQ8Scales::new(&bytes, 2, 4, &checked, path, "scales").unwrap();
                assert_eq!(view.chunks.as_ptr(), bytes.as_ptr());
                let mut widened = [0.0; 4];
                view.widen_row(1, &source, &mut widened);
                assert_eq!(widened, expected);
            }
            assert_eq!(checked.get(), Some(&None));
        }

        let mut bytes = [1.0_f32.to_le_bytes(); 4];
        bytes[3] = f32::NAN.to_le_bytes();
        let checked = OnceLock::new();
        for _ in 0..2 {
            assert!(ColdQ8Scales::new(&bytes, 2, 4, &checked, path, "scales").is_err());
            assert_eq!(checked.get(), Some(&Some(3)));
        }
        assert!(ColdQ8Scales::new(&bytes[..3], 2, 4, &OnceLock::new(), path, "scales").is_err());
        assert!(gather_ids(&[0, u32::MAX]).is_err());
        assert_eq!(gather_ids(&[2, 0, 2]).unwrap(), [0, 2]);
    }

    #[test]
    fn q8_artifact_tensor_widens_with_its_per_output_channel_scales() {
        let values = [
            i8::to_ne_bytes(-2)[0],
            i8::to_ne_bytes(1)[0],
            i8::to_ne_bytes(127)[0],
            i8::to_ne_bytes(3)[0],
            i8::to_ne_bytes(-4)[0],
            i8::to_ne_bytes(0)[0],
        ];
        let mut payload = values.to_vec();
        payload.extend_from_slice(&0.25_f32.to_le_bytes());
        payload.extend_from_slice(&0.5_f32.to_le_bytes());
        let tensor = "test.q8.weight";
        let scales = "test.q8.weight.scales";
        let artifact = FttsqWriter::new("test-model", "a".repeat(64))
            .license_notice("Apache-2.0")
            .section(
                "tensor:test.q8.weight",
                AccessClass::HotRecurrentTalker,
                payload,
            )
            .tensor(TensorEntry {
                name: tensor.to_owned(),
                section: "tensor:test.q8.weight".to_owned(),
                dtype: StoredDtype::Q8,
                shape: vec![2, 3],
                offset: 0,
                length: 6,
                scales: Some(scales.to_owned()),
            })
            .tensor(TensorEntry {
                name: scales.to_owned(),
                section: "tensor:test.q8.weight".to_owned(),
                dtype: StoredDtype::F32,
                shape: vec![2],
                offset: 6,
                length: 8,
                scales: None,
            })
            .finish()
            .expect("a valid q8 artifact");

        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "ftts-checkpoint-q8-{}-{nonce}.fttsq",
            std::process::id()
        ));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .expect("a fresh test artifact path");
        file.write_all(&artifact).expect("write test artifact");
        file.sync_all().expect("sync test artifact");
        drop(file);

        let artifact = MappedFttsq::open(&path).expect("mapped artifact verifies");
        assert_eq!(
            crate::generate::q8_artifact_matrix_shape(&artifact, tensor),
            Some((2, 3))
        );
        let executable = crate::generate::q8_from_artifact(&artifact, tensor, 2, 3)
            .expect("valid Q8 matrix is executable");
        assert_eq!(executable.data.len(), 6);
        assert_eq!(executable.scales, [0.25, 0.5]);
        assert_eq!(
            widen_fttsq(&artifact, &path, tensor).expect("q8 tensor widens"),
            vec![-0.5, 0.25, 31.75, 1.5, -2.0, 0.0]
        );
    }

    #[test]
    fn q8_artifact_refuses_nonfinite_scales_before_elision() {
        let tensor = "test.q8.weight";
        let scales = "test.q8.weight.scales";
        let mut payload = vec![1_u8, 2, 3, 4, 5, 6];
        payload.extend_from_slice(&0.25_f32.to_le_bytes());
        payload.extend_from_slice(&f32::NAN.to_le_bytes());
        let artifact = FttsqWriter::new("test-model", "d".repeat(64))
            .license_notice("Apache-2.0")
            .section(
                "tensor:test.q8.weight",
                AccessClass::HotRecurrentTalker,
                payload,
            )
            .tensor(TensorEntry {
                name: tensor.to_owned(),
                section: "tensor:test.q8.weight".to_owned(),
                dtype: StoredDtype::Q8,
                shape: vec![2, 3],
                offset: 0,
                length: 6,
                scales: Some(scales.to_owned()),
            })
            .tensor(TensorEntry {
                name: scales.to_owned(),
                section: "tensor:test.q8.weight".to_owned(),
                dtype: StoredDtype::F32,
                shape: vec![2],
                offset: 6,
                length: 8,
                scales: None,
            })
            .finish()
            .expect("integrity-valid artifact with semantically invalid scale");

        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "ftts-checkpoint-q8-nan-{}-{nonce}.fttsq",
            std::process::id()
        ));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .expect("a fresh test artifact path");
        file.write_all(&artifact).expect("write test artifact");
        file.sync_all().expect("sync test artifact");
        drop(file);

        let artifact = MappedFttsq::open(&path).expect("digests alone still verify");
        assert_eq!(
            crate::generate::q8_artifact_matrix_shape(&artifact, tensor),
            None
        );
        assert!(crate::generate::q8_from_artifact(&artifact, tensor, 2, 3).is_none());
        let error = widen_fttsq(&artifact, &path, tensor)
            .expect_err("the f32 fallback must reject the same NaN scale");
        assert!(error.to_string().contains("non-finite"), "{error}");
    }
}

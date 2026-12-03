//! Exact Base voice-clone prompt assembly.
//!
//! This module owns the four Qwen3-TTS Base prompt geometries.  It deliberately receives vectors
//! that have already passed through their respective embedding/projection paths: the model loader
//! owns weights, while this seam owns the token-position and addition contract.  The latter is L0
//! and must stay independent of weight hydration.

use ftts_core::SynthesisLanguage;
use std::fmt;

/// Width-one hidden state used at the talker input boundary.
pub type HiddenState = Vec<f32>;

/// Whether a voice clone uses reference codec tokens (ICL) or x-vector conditioning only.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CloneMode {
    /// Reference codec frames and transcript condition the talker.
    Icl,
    /// A speaker vector conditions the common header; no reference codec frames are used.
    XVector,
}

/// The four observable Base prompt variants.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PromptMode {
    pub clone_mode: CloneMode,
    /// `false` is the official `generate_voice_clone` default: streaming prompt assembly.
    pub non_streaming_mode: bool,
}

impl PromptMode {
    /// The Base voice-cloning default from `generate_voice_clone` (`non_streaming_mode=False`).
    pub const STREAMING_ICL: Self = Self {
        clone_mode: CloneMode::Icl,
        non_streaming_mode: false,
    };

    pub const fn streaming(self) -> bool {
        !self.non_streaming_mode
    }
}

/// The wrapper delimiters which make the upstream slice indices meaningful.
pub const ROLE_PREFIX_IDS: [u32; 3] = [151_644, 77_091, 198];
const TARGET_SUFFIX_IDS: [u32; 5] = [151_645, 198, 151_644, 77_091, 198];
const REFERENCE_SUFFIX_IDS: [u32; 2] = [151_645, 198];

/// Token ids after removing the exact official assistant wrappers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PromptTextIds {
    pub target: Vec<u32>,
    pub reference: Option<Vec<u32>>,
}

/// Extracts `input_id[:, 3:-5]` and, when present, `ref_ids[:, 3:-2]`.
///
/// OQ-10 originally marked this asymmetric slicing as an inference.  The oracle-fixture L0 test
/// confirms the wrappers before this function is used; keep that test named after Trap 3 rather
/// than folding the rule into an untraceable convenience slice.
/// The official reference-transcript wrapper (`I:` `_build_ref_text`, OQ-10 §0.1):
/// `<|im_start|>assistant\n{text}<|im_end|>\n`. Encoding this string with the pinned tokenizer
/// and slicing `[3..-2]` yields exactly the inner transcript ids — verified against the oracle
/// for ASCII, CJK, digits, empty text, embedded newlines, and emoji (7/7 classes), because the
/// wrapper boundary is added-token splitting, regex-independent.
///
/// Downstream, [`extract_prompt_text_ids`] consumes the FULL wrapped encoding via
/// `ReferencePrompt.wrapped_ids` and slices `ref_ids[:, 3:-2]` itself; do not pre-slice.
#[must_use]
pub fn wrap_reference_transcript(text: &str) -> String {
    format!("<|im_start|>assistant\n{text}<|im_end|>\n")
}

pub fn extract_prompt_text_ids(
    target_wrapped: &[u32],
    reference_wrapped: Option<&[u32]>,
) -> Result<PromptTextIds, PromptError> {
    Ok(PromptTextIds {
        target: target_text_ids(target_wrapped)?.to_vec(),
        reference: reference_wrapped
            .map(|ids| reference_text_ids(ids).map(<[u32]>::to_vec))
            .transpose()?,
    })
}

pub(crate) fn target_text_ids(wrapped: &[u32]) -> Result<&[u32], PromptError> {
    extract_wrapped(wrapped, &TARGET_SUFFIX_IDS, "target")
}

/// Validates the same wrappers as [`extract_prompt_text_ids`] without copying token buffers.
pub fn prompt_text_lengths(
    target_wrapped: &[u32],
    reference_wrapped: Option<&[u32]>,
) -> Result<(usize, Option<usize>), PromptError> {
    Ok((
        target_text_ids(target_wrapped)?.len(),
        reference_wrapped
            .map(|ids| reference_text_ids(ids).map(<[u32]>::len))
            .transpose()?,
    ))
}

/// The common header's already-computed components.
///
/// `codec_prefill` is `[think tags..., optional speaker, codec_pad, codec_bos]`.  Its final
/// codec-BOS vector is held back from the header; ICL builds its own codec stream with it, while
/// x-vector consumes it in the first target-text position.  This avoids Trap 1's duplicate BOS.
#[derive(Clone, Debug)]
pub struct PromptHeader {
    /// Target language represented by the codec-prefill tags, including explicit Auto.
    /// Generators use this to refuse requests whose language disagrees with the prompt.
    pub language: SynthesisLanguage,
    pub role: Vec<HiddenState>,
    pub codec_prefill: Vec<HiddenState>,
    pub tts_bos: HiddenState,
    pub tts_pad: HiddenState,
}

/// Embeddings needed to assemble one unbatched Base prompt.
#[derive(Clone, Debug)]
pub struct PromptAssemblyInput {
    pub mode: PromptMode,
    pub header: PromptHeader,
    /// `input_id[:, 3:-5]`, already embedded and projected through the text path.
    pub target_text: Vec<HiddenState>,
    /// `ref_ids[:, 3:-2]`, required only in ICL mode.
    pub reference_text: Option<Vec<HiddenState>>,
    /// Per-frame sum of the sixteen reference-code embeddings, required only in ICL mode.
    pub reference_codec: Option<Vec<HiddenState>>,
    pub tts_eos: HiddenState,
    /// Continuation mode (bead frankentts-g6an): hold the terminal `tts_eos` OUT of the
    /// assembled stream so codec EOS stays unreachable until [`PromptAssembly`] consumers
    /// explicitly release it. Streaming ICL needs enough real text to cover its codec prefix.
    pub hold_tts_eos: bool,
}

/// A fully assembled talker prefill and its subsequent one-hidden-per-frame text stream.
#[derive(Clone, Debug, PartialEq)]
pub struct PromptAssembly {
    pub prefill: Vec<HiddenState>,
    pub trailing_text_hidden: Vec<HiddenState>,
    /// Maximal causal prefix whose KV is independent of the target text (OQ-10 §5).
    pub target_independent_prefix_len: usize,
}

/// Prompt-building failures are explicit rather than silently truncating or broadcasting vectors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PromptError {
    InvalidWrapper {
        kind: &'static str,
    },
    InvalidHeader,
    MissingIclReferenceText,
    MissingIclReferenceCodec,
    /// `hold_tts_eos` was requested for a prompt shape that cannot stream continuations
    /// (a non-streaming assembly whose text is fully embedded in prefill).
    UnsupportedContinuation,
    /// More initial target tokens are needed before streaming ICL can commit its prefill.
    IncompleteIclContinuation {
        available: usize,
        required: usize,
    },
    /// The prompt geometry cannot be represented without wrapping its position count.
    PositionOverflow,
    /// The ICL transcript, target and terminal text row cannot fit in the model context.
    IclTextExceedsContext {
        positions: usize,
    },
    WidthMismatch {
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for PromptError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWrapper { kind } => write!(formatter, "invalid {kind} assistant wrapper"),
            Self::InvalidHeader => formatter
                .write_str("prompt header requires three role states and non-empty codec pad/BOS"),
            Self::MissingIclReferenceText => {
                formatter.write_str("ICL prompt lacks reference transcript states")
            }
            Self::MissingIclReferenceCodec => {
                formatter.write_str("ICL prompt lacks reference codec states")
            }
            Self::UnsupportedContinuation => {
                write!(formatter, "continuations require streaming prompt assembly")
            }
            Self::IncompleteIclContinuation {
                available,
                required,
            } => write!(
                formatter,
                "streaming ICL needs {required} initial target tokens to fill its codec prefix; received {available}"
            ),
            Self::PositionOverflow => formatter.write_str("prompt position count overflowed"),
            Self::IclTextExceedsContext { positions } => write!(
                formatter,
                "ICL transcript and target text need {positions} positions including header and EOS; the model context is {}",
                ftts_core::admission::MAX_CONTEXT_TOKENS
            ),
            Self::WidthMismatch { expected, actual } => write!(
                formatter,
                "hidden-state width {actual} differs from {expected}"
            ),
        }
    }
}

impl std::error::Error for PromptError {}

/// Counts the exact prefill positions for each assembly branch, without allocating embeddings.
///
/// Reference codec frames and the common header consume KV even when the target is short.
/// Streaming target text is added at generated positions; it is not an additional prefill.
pub fn prefill_positions(
    mode: PromptMode,
    header: &PromptHeader,
    target_text_tokens: usize,
    reference_text_tokens: Option<usize>,
    reference_codec_frames: Option<usize>,
    hold_tts_eos: bool,
) -> Result<usize, PromptError> {
    if header.role.len() != ROLE_PREFIX_IDS.len() || header.codec_prefill.len() < 2 {
        return Err(PromptError::InvalidHeader);
    }
    let header_positions = header
        .role
        .len()
        .checked_add(header.codec_prefill.len() - 1)
        .ok_or(PromptError::PositionOverflow)?;
    prefill_positions_for_header(
        mode,
        header_positions,
        target_text_tokens,
        reference_text_tokens,
        reference_codec_frames,
        hold_tts_eos,
    )
}

/// Minimum *unwrapped target* tokens needed before a still-open streaming ICL
/// prompt can commit its KV. The reference codec stream begins with codec BOS.
/// Missing text under these positions would be filled by EOS/pad on a fresh
/// utterance and cannot be replaced by a later append.
pub fn icl_continuation_min_target_tokens(
    reference_text_tokens: usize,
    reference_codec_frames: usize,
) -> Result<usize, PromptError> {
    Ok(reference_codec_frames
        .checked_add(1)
        .ok_or(PromptError::PositionOverflow)?
        .saturating_sub(reference_text_tokens))
}

/// Maximum cumulative unwrapped target tokens for streaming ICL, reserving the
/// common header, reference transcript and eventual terminal text EOS row.
pub fn icl_max_target_tokens(
    header_positions: usize,
    reference_text_tokens: usize,
) -> Result<usize, PromptError> {
    let fixed = icl_text_positions(header_positions, reference_text_tokens, 0)?;
    Ok(ftts_core::admission::MAX_CONTEXT_TOKENS as usize - fixed)
}

fn icl_text_positions(
    header: usize,
    reference: usize,
    target: usize,
) -> Result<usize, PromptError> {
    let positions = header
        .checked_add(reference)
        .and_then(|n| n.checked_add(target))
        .and_then(|n| n.checked_add(1))
        .ok_or(PromptError::PositionOverflow)?;
    if positions > ftts_core::admission::MAX_CONTEXT_TOKENS as usize {
        return Err(PromptError::IclTextExceedsContext { positions });
    }
    Ok(positions)
}

/// Counts positions from the common header length before gathering any checkpoint rows.
pub fn prefill_positions_for_header(
    mode: PromptMode,
    header_positions: usize,
    target_text_tokens: usize,
    reference_text_tokens: Option<usize>,
    reference_codec_frames: Option<usize>,
    hold_tts_eos: bool,
) -> Result<usize, PromptError> {
    if hold_tts_eos && !mode.streaming() {
        return Err(PromptError::UnsupportedContinuation);
    }
    let terms = match (mode.clone_mode, mode.non_streaming_mode) {
        (CloneMode::XVector, false) => [
            header_positions,
            usize::from(target_text_tokens > 0),
            0,
            0,
            0,
        ],
        (CloneMode::XVector, true) => [header_positions, target_text_tokens, 2, 0, 0],
        (CloneMode::Icl, non_streaming) => {
            let reference_text_tokens =
                reference_text_tokens.ok_or(PromptError::MissingIclReferenceText)?;
            let reference_codec_frames =
                reference_codec_frames.ok_or(PromptError::MissingIclReferenceCodec)?;
            if non_streaming {
                [
                    header_positions,
                    reference_text_tokens,
                    target_text_tokens,
                    reference_codec_frames,
                    2,
                ]
            } else {
                // These rows are projected even when a short reference-code prefix puts
                // most of them in trailing text rather than the initial KV cache.
                icl_text_positions(header_positions, reference_text_tokens, target_text_tokens)?;
                if hold_tts_eos {
                    let required = icl_continuation_min_target_tokens(
                        reference_text_tokens,
                        reference_codec_frames,
                    )?;
                    if target_text_tokens < required {
                        return Err(PromptError::IncompleteIclContinuation {
                            available: target_text_tokens,
                            required,
                        });
                    }
                }
                [header_positions, reference_codec_frames, 1, 0, 0]
            }
        }
    };
    terms.into_iter().try_fold(0_usize, |sum, term| {
        sum.checked_add(term).ok_or(PromptError::PositionOverflow)
    })
}

/// Assembles one Base voice-clone prompt exactly as the pinned `generate` branches do.
///
/// The shape contracts are deliberately encoded in the branches themselves:
pub fn assemble_prompt(input: PromptAssemblyInput) -> Result<PromptAssembly, PromptError> {
    validate_input(&input)?;
    let PromptAssemblyInput {
        mode,
        header,
        target_text,
        reference_text,
        reference_codec,
        tts_eos,
        hold_tts_eos,
    } = input;
    let width = header.tts_pad.len();
    let mut prefill = header.role.clone();
    let Some((codec_bos, codec_header)) = header.codec_prefill.split_last() else {
        return Err(PromptError::InvalidHeader);
    };
    let Some(codec_pad) = codec_header.last() else {
        return Err(PromptError::InvalidHeader);
    };
    let codec_bos = codec_bos.clone();
    let codec_pad = codec_pad.clone();

    // M:2177-2186.  Role positions remain text-only; only header positions are summed.
    for (index, codec_state) in codec_header.iter().enumerate() {
        let text_state = if index + 1 == codec_header.len() {
            &header.tts_bos
        } else {
            &header.tts_pad
        };
        prefill.push(add(text_state, codec_state, width));
    }
    let header_len = prefill.len();

    match mode.clone_mode {
        CloneMode::Icl => assemble_icl(
            &mut prefill,
            header_len,
            target_text,
            reference_text.ok_or(PromptError::MissingIclReferenceText)?,
            reference_codec.ok_or(PromptError::MissingIclReferenceCodec)?,
            codec_pad,
            codec_bos,
            header.tts_pad,
            tts_eos,
            mode.non_streaming_mode,
            width,
            hold_tts_eos,
        ),
        CloneMode::XVector => Ok(assemble_xvector(
            prefill,
            header_len,
            target_text,
            codec_pad,
            codec_bos,
            header.tts_pad,
            tts_eos,
            mode.non_streaming_mode,
            width,
            hold_tts_eos,
        )),
    }
}

// One positional per prompt ingredient mirrors the pinned upstream call shape; a params
// struct would obscure the branch-by-branch shape contracts this module exists to encode.
#[allow(clippy::too_many_arguments)]
fn assemble_icl(
    prefill: &mut Vec<HiddenState>,
    header_len: usize,
    target_text: Vec<HiddenState>,
    reference_text: Vec<HiddenState>,
    reference_codec: Vec<HiddenState>,
    codec_pad: HiddenState,
    codec_bos: HiddenState,
    tts_pad: HiddenState,
    tts_eos: HiddenState,
    non_streaming: bool,
    width: usize,
    hold_tts_eos: bool,
) -> Result<PromptAssembly, PromptError> {
    debug_assert!(!hold_tts_eos || !non_streaming);
    // M:1978-1998: text is ref ++ target ++ eos; codec is bos ++ reference frames.
    let reference_text_len = reference_text.len();
    let mut text_stream = reference_text;
    text_stream.extend(target_text);
    if !hold_tts_eos {
        text_stream.push(tts_eos);
    }
    let mut codec_stream = vec![codec_bos];
    codec_stream.extend(reference_codec);
    let prefix_len = header_len + reference_text_len;

    if non_streaming {
        for state in text_stream {
            prefill.push(add(&state, &codec_pad, width));
        }
        for state in codec_stream {
            prefill.push(add(&state, &tts_pad, width));
        }
        return Ok(PromptAssembly {
            prefill: std::mem::take(prefill),
            trailing_text_hidden: vec![tts_pad],
            target_independent_prefix_len: prefix_len,
        });
    }

    let codec_len = codec_stream.len();
    let text_len = text_stream.len();
    for (index, codec_state) in codec_stream.iter().enumerate() {
        let text = text_stream.get(index).unwrap_or(&tts_pad);
        prefill.push(add(text, codec_state, width));
    }
    let trailing_text_hidden = if hold_tts_eos || text_len > codec_len {
        text_stream.split_off(codec_len)
    } else {
        vec![tts_pad]
    };
    Ok(PromptAssembly {
        prefill: std::mem::take(prefill),
        trailing_text_hidden,
        target_independent_prefix_len: prefix_len.min(header_len + codec_len),
    })
}

#[allow(clippy::too_many_arguments)]
fn assemble_xvector(
    mut prefill: Vec<HiddenState>,
    header_len: usize,
    mut target_text: Vec<HiddenState>,
    codec_pad: HiddenState,
    codec_bos: HiddenState,
    tts_pad: HiddenState,
    tts_eos: HiddenState,
    non_streaming: bool,
    width: usize,
    hold_tts_eos: bool,
) -> PromptAssembly {
    debug_assert!(
        !(hold_tts_eos && non_streaming),
        "validated upstream; see validate_input"
    );
    if non_streaming {
        for state in target_text {
            prefill.push(add(&state, &codec_pad, width));
        }
        prefill.push(add(&tts_eos, &codec_pad, width));
        prefill.push(add(&tts_pad, &codec_bos, width));
        return PromptAssembly {
            prefill,
            trailing_text_hidden: vec![tts_pad],
            target_independent_prefix_len: header_len,
        };
    }

    if target_text.is_empty() {
        return PromptAssembly {
            prefill,
            // Continuation holds the terminal back entirely: an empty stream means every
            // generated frame falls through to `tts_pad` until text or EOS arrives.
            trailing_text_hidden: if hold_tts_eos {
                Vec::new()
            } else {
                vec![tts_eos]
            },
            target_independent_prefix_len: header_len,
        };
    }
    let first = target_text.remove(0);
    prefill.push(add(&first, &codec_bos, width));
    if !hold_tts_eos {
        target_text.push(tts_eos);
    }
    PromptAssembly {
        prefill,
        trailing_text_hidden: target_text,
        target_independent_prefix_len: header_len,
    }
}

fn validate_input(input: &PromptAssemblyInput) -> Result<(), PromptError> {
    prefill_positions(
        input.mode,
        &input.header,
        input.target_text.len(),
        input.reference_text.as_ref().map(Vec::len),
        input.reference_codec.as_ref().map(Vec::len),
        input.hold_tts_eos,
    )?;
    let width = input.header.tts_pad.len();
    if width == 0 {
        return Err(PromptError::InvalidHeader);
    }
    for state in input
        .header
        .role
        .iter()
        .chain(input.header.codec_prefill.iter())
        .chain([&input.header.tts_bos, &input.header.tts_pad, &input.tts_eos])
        .chain(input.target_text.iter())
        .chain(input.reference_text.iter().flatten())
        .chain(input.reference_codec.iter().flatten())
    {
        if state.len() != width {
            return Err(PromptError::WidthMismatch {
                expected: width,
                actual: state.len(),
            });
        }
    }
    Ok(())
}

/// The transcript ids that must be gathered from the cold text table for an ICL prompt.
pub fn reference_text_ids(wrapped: &[u32]) -> Result<&[u32], PromptError> {
    extract_wrapped(wrapped, &REFERENCE_SUFFIX_IDS, "reference")
}

fn extract_wrapped<'a>(
    ids: &'a [u32],
    suffix: &[u32],
    kind: &'static str,
) -> Result<&'a [u32], PromptError> {
    if ids.len() < ROLE_PREFIX_IDS.len() + suffix.len()
        || !ids.starts_with(&ROLE_PREFIX_IDS)
        || !ids.ends_with(suffix)
    {
        return Err(PromptError::InvalidWrapper { kind });
    }
    let body_end = ids.len() - suffix.len();
    ids.get(ROLE_PREFIX_IDS.len()..body_end)
        .ok_or(PromptError::InvalidWrapper { kind })
}

fn add(left: &[f32], right: &[f32], width: usize) -> HiddenState {
    debug_assert_eq!(left.len(), width);
    debug_assert_eq!(right.len(), width);
    left.iter().zip(right).map(|(a, b)| a + b).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(value: f32) -> HiddenState {
        vec![value, value + 0.25]
    }

    fn input(mode: PromptMode) -> PromptAssemblyInput {
        PromptAssemblyInput {
            mode,
            hold_tts_eos: false,
            header: PromptHeader {
                language: SynthesisLanguage::English,
                role: vec![v(10.0), v(11.0), v(12.0)],
                // 4 language tags + speaker + codec pad + codec BOS: H = 3 + (7 - 1) = 9.
                codec_prefill: vec![
                    v(20.0),
                    v(21.0),
                    v(22.0),
                    v(23.0),
                    v(24.0),
                    v(25.0),
                    v(26.0),
                ],
                tts_bos: v(100.0),
                tts_pad: v(200.0),
            },
            target_text: vec![v(300.0), v(301.0), v(302.0)],
            reference_text: Some(vec![v(400.0), v(401.0)]),
            reference_codec: Some(vec![v(500.0), v(501.0), v(502.0), v(503.0)]),
            tts_eos: v(600.0),
        }
    }

    #[test]
    fn all_four_template_shape_formulas_and_prefixes_are_exact() {
        let cases = [
            (
                PromptMode {
                    clone_mode: CloneMode::Icl,
                    non_streaming_mode: false,
                },
                14,
                1,
                11,
            ),
            (
                PromptMode {
                    clone_mode: CloneMode::Icl,
                    non_streaming_mode: true,
                },
                20,
                1,
                11,
            ),
            (
                PromptMode {
                    clone_mode: CloneMode::XVector,
                    non_streaming_mode: false,
                },
                10,
                3,
                9,
            ),
            (
                PromptMode {
                    clone_mode: CloneMode::XVector,
                    non_streaming_mode: true,
                },
                14,
                1,
                9,
            ),
        ];
        for (mode, prompt_len, trailing_len, prefix_len) in cases {
            let fixture = input(mode);
            let positions = prefill_positions(
                mode,
                &fixture.header,
                fixture.target_text.len(),
                fixture.reference_text.as_ref().map(Vec::len),
                fixture.reference_codec.as_ref().map(Vec::len),
                fixture.hold_tts_eos,
            )
            .expect("valid geometry");
            let output = assemble_prompt(fixture).expect("valid shape fixture");
            assert_eq!(output.prefill.len(), prompt_len, "{mode:?}");
            assert_eq!(
                positions,
                output.prefill.len(),
                "allocation-free geometry must match assembly: {mode:?}"
            );
            assert_eq!(output.trailing_text_hidden.len(), trailing_len, "{mode:?}");
            assert_eq!(output.target_independent_prefix_len, prefix_len, "{mode:?}");
        }
    }

    #[test]
    fn streaming_icl_bounds_the_text_stream_even_with_one_codec_frame() {
        let limit = ftts_core::admission::MAX_CONTEXT_TOKENS as usize;
        let count = |reference, target| {
            prefill_positions_for_header(
                PromptMode::STREAMING_ICL,
                9,
                target,
                Some(reference),
                Some(1),
                false,
            )
        };
        assert_eq!(count(limit - 11, 1), Ok(11));
        assert_eq!(
            count(limit - 10, 1),
            Err(PromptError::IclTextExceedsContext {
                positions: limit + 1,
            })
        );
        assert_eq!(count(usize::MAX, 1), Err(PromptError::PositionOverflow));
    }

    #[test]
    fn prompt_geometry_handles_empty_continuations_and_rejects_overflow() {
        let mut fixture = input(PromptMode {
            clone_mode: CloneMode::XVector,
            non_streaming_mode: false,
        });
        fixture.target_text.clear();
        fixture.hold_tts_eos = true;
        assert_eq!(
            prefill_positions(fixture.mode, &fixture.header, 0, None, None, true),
            Ok(9)
        );
        assert_eq!(
            assemble_prompt(fixture.clone())
                .expect("empty continuation")
                .prefill
                .len(),
            9
        );
        assert_eq!(
            prefill_positions(
                PromptMode::STREAMING_ICL,
                &fixture.header,
                1,
                Some(1),
                Some(usize::MAX),
                false
            ),
            Err(PromptError::PositionOverflow)
        );
        assert_eq!(
            prefill_positions(
                PromptMode::STREAMING_ICL,
                &fixture.header,
                1,
                Some(1),
                Some(1),
                true
            ),
            Ok(11)
        );
        let target = [
            151_644, 77_091, 198, 7, 8, 151_645, 198, 151_644, 77_091, 198,
        ];
        let reference = [151_644, 77_091, 198, 9, 151_645, 198];
        assert_eq!(
            prompt_text_lengths(&target, Some(&reference)),
            Ok((2, Some(1)))
        );
        assert!(prompt_text_lengths(&target, Some(&target)).is_err());
    }

    #[test]
    fn open_icl_prefill_is_immutable_at_threshold_and_preserves_reference_overhang() {
        for (reference, codec_frames, initial, minimum) in [
            (2, 4, 3, 3), // exact: 2 + 3 = BOS + four frames
            (2, 4, 4, 3), // one target row already trails
            (6, 2, 0, 0), // excess reference rows trail before any future target
            (0, 0, 1, 1), // even an empty codec reference contributes its BOS
        ] {
            assert_eq!(
                icl_continuation_min_target_tokens(reference, codec_frames),
                Ok(minimum)
            );
            let mut partial = input(PromptMode::STREAMING_ICL);
            partial.reference_text = Some((0..reference).map(|i| v(10.0 + i as f32)).collect());
            partial.reference_codec = Some((0..codec_frames).map(|i| v(20.0 + i as f32)).collect());
            partial.target_text = (0..initial).map(|i| v(30.0 + i as f32)).collect();
            partial.hold_tts_eos = true;
            let mut complete = partial.clone();
            let more = v(100.0);
            complete.target_text.push(more.clone());
            complete.hold_tts_eos = false;
            let eos = complete.tts_eos.clone();
            let open = assemble_prompt(partial).unwrap();
            let whole = assemble_prompt(complete).unwrap();
            assert_eq!(open.prefill, whole.prefill);
            assert_eq!(
                open.target_independent_prefix_len,
                whole.target_independent_prefix_len
            );
            let mut trailing = open.trailing_text_hidden;
            trailing.extend([more, eos]);
            assert_eq!(trailing, whole.trailing_text_hidden);
        }
        assert_eq!(
            icl_continuation_min_target_tokens(0, usize::MAX),
            Err(PromptError::PositionOverflow)
        );
        let mut short = input(PromptMode::STREAMING_ICL);
        short.hold_tts_eos = true;
        short.target_text.pop();
        assert_eq!(
            assemble_prompt(short),
            Err(PromptError::IncompleteIclContinuation {
                available: 2,
                required: 3
            })
        );
    }

    #[test]
    fn streaming_icl_sums_elementwise_and_only_trails_uncovered_text() {
        let output = assemble_prompt(input(PromptMode::STREAMING_ICL)).expect("valid ICL prompt");
        // Header ends at 9.  First ICL position is ref[0] + codec_bos, retaining source addition order.
        assert_eq!(output.prefill[9], add(&v(400.0), &v(26.0), 2));
        // Text stream has 6 elements; codec stream has 5, so just EOS trails.
        assert_eq!(output.trailing_text_hidden, vec![v(600.0)]);
    }

    #[test]
    fn xvector_streaming_default_consumes_bos_once() {
        let mode = PromptMode {
            clone_mode: CloneMode::XVector,
            non_streaming_mode: false,
        };
        let output = assemble_prompt(input(mode)).expect("valid x-vector prompt");
        assert_eq!(
            output.prefill.len(),
            10,
            "header plus exactly one target/BOS position"
        );
        assert_eq!(output.prefill[9], add(&v(300.0), &v(26.0), 2));
        assert_eq!(
            output.trailing_text_hidden,
            vec![v(301.0), v(302.0), v(600.0)]
        );
    }

    #[test]
    fn empty_target_follows_zero_length_streaming_behavior_without_inventing_a_token() {
        let mode = PromptMode {
            clone_mode: CloneMode::XVector,
            non_streaming_mode: false,
        };
        let mut fixture = input(mode);
        fixture.target_text.clear();
        let output = assemble_prompt(fixture).expect("empty target remains representable");
        assert_eq!(output.prefill.len(), 9);
        assert_eq!(output.trailing_text_hidden, vec![v(600.0)]);
    }

    #[test]
    fn trap_3_asymmetric_wrapper_slices_remain_named_and_checked() {
        let target = [
            151_644, 77_091, 198, 7, 8, 151_645, 198, 151_644, 77_091, 198,
        ];
        let reference = [151_644, 77_091, 198, 9, 10, 151_645, 198];
        let ids = extract_prompt_text_ids(&target, Some(&reference)).expect("valid wrappers");
        assert_eq!(ids.target, [7, 8]);
        assert_eq!(ids.reference, Some(vec![9, 10]));
    }

    #[test]
    fn malformed_wrapper_is_not_silently_sliced() {
        assert!(matches!(
            extract_prompt_text_ids(&[151_644, 77_091, 198], None),
            Err(PromptError::InvalidWrapper { kind: "target" })
        ));
    }

    #[test]
    fn zero_width_prompt_states_are_an_invalid_header() {
        let mode = PromptMode {
            clone_mode: CloneMode::XVector,
            non_streaming_mode: false,
        };
        let mut fixture = input(mode);
        fixture.header.role.iter_mut().for_each(Vec::clear);
        fixture.header.codec_prefill.iter_mut().for_each(Vec::clear);
        fixture.header.tts_bos.clear();
        fixture.header.tts_pad.clear();
        fixture.target_text.iter_mut().for_each(Vec::clear);
        fixture.tts_eos.clear();

        assert_eq!(assemble_prompt(fixture), Err(PromptError::InvalidHeader));
    }
}

#[test]
fn wrapped_reference_transcript_has_the_measured_shape() {
    let wrapped = wrap_reference_transcript("This is the reference recording.");
    assert_eq!(
        wrapped,
        "<|im_start|>assistant\nThis is the reference recording.<|im_end|>\n"
    );
}

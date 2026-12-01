//! Preparing the recurrent Qwen microdecoder for the existing row-major Q8 kernels.
//!
//! A body entry is one executable projection (Q|K|V and gate|up are already fused).
//! Head matrices serve the coarse integer score. The checkpoint still supplies all
//! high-precision refinement, norms, embeddings, and per-utterance state.

use std::path::Path;

use ftts_artifacts::fttspack::{MicrodecoderHotPack, PackError, PackedTensor, TileLayout};
use ftts_artifacts::fttsq::{MappedFttsq, StoredDtype};
use ftts_kernels::int8::QuantizedMatrix;

use crate::checkpoint::widen_fttsq;
use crate::generate::{micro_layers_from_artifact, q8_from_artifact, q8_scale_is_executable};
use crate::microdecoder::{MicroLayerQuant, MicrodecoderConfig, RESIDUAL_DEPTHS, RESIDUAL_VOCAB};

/// Executable tables validated for the production Qwen3-TTS-12Hz-0.6B microdecoder.
/// Binding moves the byte/scale vectors out of the cache without copying or requantizing.
#[derive(Debug)]
pub struct PreparedMicrodecoder {
    pub(crate) layers: Vec<MicroLayerQuant>,
    pub(crate) heads: Vec<QuantizedMatrix>,
}

const BODY_PROJECTIONS: [&str; 4] = [
    "self_attn.qkv",
    "self_attn.o_proj",
    "mlp.gate_up",
    "mlp.down_proj",
];

fn body_name(layer: usize, projection: &str) -> String {
    format!("talker.code_predictor.model.layers.{layer}.{projection}.weight")
}

fn head_name(depth: usize) -> String {
    format!("talker.code_predictor.lm_head.{depth}.weight")
}

fn packed(name: String, matrix: QuantizedMatrix) -> PackedTensor {
    PackedTensor {
        name,
        rows: matrix.n,
        cols: matrix.k,
        layout: TileLayout::RowMajor,
        scales: matrix.scales,
        data: matrix.data,
    }
}

fn payload_bytes(body: &[PackedTensor], heads: &[PackedTensor]) -> usize {
    body.iter()
        .chain(heads)
        .map(|tensor| tensor.data.len() + tensor.scales.len() * size_of::<f32>())
        .sum()
}

fn head_from_artifact(
    artifact: &MappedFttsq,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<QuantizedMatrix, PackError> {
    // Match prepare_int8_route: retain authoritative Q8 bytes when available.
    if let Some(matrix) = q8_from_artifact(artifact, name, rows, cols) {
        return Ok(matrix);
    }
    // Shipped artifacts can keep BF16 heads for refinement. Build the same coarse
    // table as the uncached generator, without changing the checkpoint's refine path.
    let entry = artifact.reader().tensor(name).ok_or_else(|| {
        PackError::CorruptHeader(format!("missing canonical microdecoder head {name}"))
    })?;
    if !matches!(entry.dtype, StoredDtype::Bf16 | StoredDtype::F32)
        || entry.shape.as_slice() != [rows as u64, cols as u64]
    {
        return Err(PackError::CorruptHeader(format!(
            "unsupported microdecoder head geometry or storage: {name}"
        )));
    }
    let weight = widen_fttsq(artifact, Path::new("canonical .fttsq"), name)
        .map_err(|error| PackError::CorruptHeader(error.to_string()))?;
    Ok(QuantizedMatrix::quantize(&weight, rows, cols))
}

/// Build a machine cache from the verified canonical weights. Only fully Q8 bodies
/// can take this route; callers can always hydrate other recipes through the checkpoint.
///
/// # Errors
///
/// Returns an error for missing or non-executable tensors.
pub fn build_microdecoder_hot_pack(
    artifact: &MappedFttsq,
) -> Result<MicrodecoderHotPack, PackError> {
    build(
        artifact,
        &MicrodecoderConfig::default(),
        RESIDUAL_DEPTHS,
        RESIDUAL_VOCAB,
    )
}

fn build(
    artifact: &MappedFttsq,
    config: &MicrodecoderConfig,
    depths: usize,
    vocab: usize,
) -> Result<MicrodecoderHotPack, PackError> {
    let layers =
        micro_layers_from_artifact(artifact, config, config.num_layers).ok_or_else(|| {
            PackError::CorruptHeader(
                "microdecoder body requires canonical Q8 projections with executable scales".into(),
            )
        })?;
    let mut body_layers = Vec::with_capacity(layers.len() * BODY_PROJECTIONS.len());
    for (index, layer) in layers.into_iter().enumerate() {
        let matrices = [layer.qkv, layer.o_proj, layer.gate_up, layer.down_proj];
        for (projection, matrix) in BODY_PROJECTIONS.into_iter().zip(matrices) {
            body_layers.push(packed(body_name(index, projection), matrix));
        }
    }
    let mut per_depth_heads = Vec::with_capacity(depths);
    for depth in 0..depths {
        let name = head_name(depth);
        let matrix = head_from_artifact(artifact, &name, vocab, config.hidden_size)?;
        per_depth_heads.push(packed(name, matrix));
    }
    let footprint_bytes = payload_bytes(&body_layers, &per_depth_heads);
    Ok(MicrodecoderHotPack {
        body_layers,
        per_depth_heads,
        per_depth_embeddings: Vec::new(),
        footprint_bytes,
    })
}

/// Validate the logical slot, physical geometry and scale domain of every matrix
/// before transferring the pack to the generator. The caller verifies the model/cache key.
///
/// # Errors
///
/// Missing, extra, reordered, misshapen or incorrectly laid-out matrices are rejected.
pub fn bind_microdecoder_hot_pack(
    pack: MicrodecoderHotPack,
) -> Result<PreparedMicrodecoder, PackError> {
    bind(
        pack,
        &MicrodecoderConfig::default(),
        RESIDUAL_DEPTHS,
        RESIDUAL_VOCAB,
    )
}

fn take_matrix(
    tensors: &mut impl Iterator<Item = PackedTensor>,
    name: String,
    rows: usize,
    cols: usize,
) -> Result<QuantizedMatrix, PackError> {
    let tensor = tensors
        .next()
        .ok_or_else(|| PackError::CorruptHeader(format!("missing {name}")))?;
    if tensor.name != name
        || tensor.layout != TileLayout::RowMajor
        || (tensor.rows, tensor.cols) != (rows, cols)
        || tensor.data.len() != rows * cols
        || tensor.scales.len() != rows
        || !tensor.scales.iter().copied().all(q8_scale_is_executable)
    {
        return Err(PackError::CorruptHeader(format!(
            "invalid executable matrix for {name}"
        )));
    }
    Ok(QuantizedMatrix {
        data: tensor.data,
        scales: tensor.scales,
        n: rows,
        k: cols,
    })
}

fn bind(
    pack: MicrodecoderHotPack,
    config: &MicrodecoderConfig,
    depths: usize,
    vocab: usize,
) -> Result<PreparedMicrodecoder, PackError> {
    if pack.body_layers.len() != config.num_layers * BODY_PROJECTIONS.len()
        || pack.per_depth_heads.len() != depths
        || !pack.per_depth_embeddings.is_empty()
    {
        return Err(PackError::CorruptHeader(
            "unexpected matrix count in microdecoder hot pack".into(),
        ));
    }
    let hidden = config.hidden_size;
    let q = config.q_width();
    let qkv = q + 2 * config.kv_width();
    let intermediate = config.intermediate_size;
    if pack.footprint_bytes != payload_bytes(&pack.body_layers, &pack.per_depth_heads) {
        return Err(PackError::CorruptHeader(
            "wrong executable microdecoder footprint".into(),
        ));
    }
    let mut body = pack.body_layers.into_iter();
    let mut layers = Vec::with_capacity(config.num_layers);
    for index in 0..config.num_layers {
        let mut take =
            |slot, n, k| take_matrix(&mut body, body_name(index, BODY_PROJECTIONS[slot]), n, k);
        layers.push(MicroLayerQuant {
            qkv: take(0, qkv, hidden)?,
            o_proj: take(1, hidden, q)?,
            gate_up: take(2, 2 * intermediate, hidden)?,
            down_proj: take(3, hidden, intermediate)?,
        });
    }
    let mut head_tensors = pack.per_depth_heads.into_iter();
    let heads = (0..depths)
        .map(|depth| take_matrix(&mut head_tensors, head_name(depth), vocab, hidden))
        .collect::<Result<_, _>>()?;
    Ok(PreparedMicrodecoder { layers, heads })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ftts_artifacts::fttsq::{AccessClass, FttsqWriter, TensorEntry};
    use ftts_kernels::int8::{Int8Tier, KernelPlanV0, QuantLinearMode, quant_linear};

    const DEPTHS: usize = 3;
    const VOCAB: usize = 7;

    fn geometry() -> MicrodecoderConfig {
        MicrodecoderConfig {
            hidden_size: 4,
            num_layers: 2,
            num_q_heads: 2,
            num_kv_heads: 1,
            head_dim: 2,
            intermediate_size: 6,
            ..MicrodecoderConfig::default()
        }
    }

    fn add_matrix(
        writer: FttsqWriter,
        name: String,
        rows: usize,
        cols: usize,
        dtype: StoredDtype,
        seed: usize,
    ) -> FttsqWriter {
        let section = format!("tensor:{name}");
        let mut bytes = Vec::new();
        for i in 0..rows * cols {
            let value = ((i * 17 + seed * 23) % 241) as i32 - 120;
            match dtype {
                StoredDtype::Q8 => bytes.push(value as i8 as u8),
                StoredDtype::Bf16 => {
                    bytes.extend_from_slice(&((value as f32).to_bits() >> 16).to_le_bytes()[..2])
                }
                StoredDtype::F32 => bytes.extend_from_slice(&(value as f32).to_le_bytes()),
                _ => unreachable!(),
            }
        }
        let weight_len = bytes.len() as u64;
        let scales = (dtype == StoredDtype::Q8).then(|| format!("{name}.scales"));
        let mut writer = writer.tensor(TensorEntry {
            name,
            section: section.clone(),
            dtype,
            shape: vec![rows as u64, cols as u64],
            offset: 0,
            length: weight_len,
            scales: scales.clone(),
        });
        if let Some(name) = scales {
            for row in 0..rows {
                bytes.extend_from_slice(&((row + seed + 1) as f32 / 128.0).to_le_bytes());
            }
            writer = writer.tensor(TensorEntry {
                name,
                section: section.clone(),
                dtype: StoredDtype::F32,
                shape: vec![rows as u64],
                offset: weight_len,
                length: (rows * 4) as u64,
                scales: None,
            });
        }
        writer.section(section, AccessClass::HotRecurrentMicrodecoder, bytes)
    }

    fn artifact(depths: usize, vocab: usize) -> MappedFttsq {
        let config = geometry();
        let mut writer = FttsqWriter::new("test", "a".repeat(64)).license_notice("Apache-2.0");
        for index in 0..config.num_layers {
            for (seed, (proj, rows, cols)) in [
                ("self_attn.q_proj", 4, 4),
                ("self_attn.k_proj", 2, 4),
                ("self_attn.v_proj", 2, 4),
                ("self_attn.o_proj", 4, 4),
                ("mlp.gate_proj", 6, 4),
                ("mlp.up_proj", 6, 4),
                ("mlp.down_proj", 4, 6),
            ]
            .into_iter()
            .enumerate()
            {
                writer = add_matrix(
                    writer,
                    body_name(index, proj),
                    rows,
                    cols,
                    StoredDtype::Q8,
                    7 * index + seed,
                );
            }
        }
        for (depth, dtype) in [StoredDtype::Bf16, StoredDtype::Q8, StoredDtype::F32]
            .into_iter()
            .cycle()
            .take(depths)
            .enumerate()
        {
            writer = add_matrix(
                writer,
                head_name(depth),
                vocab,
                config.hidden_size,
                dtype,
                depth,
            );
        }
        use std::io::Write as _;
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "ftts-hot-pack-{}-{nonce}-{}.fttsq",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut file = std::fs::File::create_new(&path).unwrap();
        file.write_all(&writer.finish().unwrap()).unwrap();
        drop(file);
        MappedFttsq::open(path).unwrap()
    }

    fn assert_executes_identically(actual: &QuantizedMatrix, expected: &QuantizedMatrix) {
        assert_eq!((actual.n, actual.k), (expected.n, expected.k));
        assert_eq!(actual.data, expected.data);
        assert_eq!(actual.scales, expected.scales);
        for mode in [
            QuantLinearMode::W8A8(KernelPlanV0::pinned(Int8Tier::Scalar)),
            QuantLinearMode::W8A16,
        ] {
            let input: Vec<_> = (0..actual.k).map(|i| i as f32 / 3.0 - 0.7).collect();
            let mut a = vec![0.0; actual.n];
            let mut b = vec![0.0; actual.n];
            quant_linear(mode, &input, actual, None, 1, &mut a);
            quant_linear(mode, &input, expected, None, 1, &mut b);
            assert_eq!(a, b);
        }
    }

    #[test]
    fn fused_body_and_mixed_precision_heads_bind_without_copying_and_match_the_uncached_route() {
        let artifact = artifact(DEPTHS, VOCAB);
        let config = geometry();
        let pack = build(&artifact, &config, DEPTHS, VOCAB).unwrap();
        let qkv_bytes = pack.body_layers[0].data.as_ptr();
        let last_head_scales = pack.per_depth_heads[DEPTHS - 1].scales.as_ptr();
        let prepared = bind(pack, &config, DEPTHS, VOCAB).unwrap();
        assert_eq!(prepared.layers[0].qkv.data.as_ptr(), qkv_bytes);
        assert_eq!(prepared.heads[DEPTHS - 1].scales.as_ptr(), last_head_scales);
        let expected = micro_layers_from_artifact(&artifact, &config, config.num_layers).unwrap();
        for (actual, expected) in prepared.layers.iter().zip(&expected) {
            for (a, b) in [
                (&actual.qkv, &expected.qkv),
                (&actual.o_proj, &expected.o_proj),
                (&actual.gate_up, &expected.gate_up),
                (&actual.down_proj, &expected.down_proj),
            ] {
                assert_executes_identically(a, b);
            }
        }
        for (depth, actual) in prepared.heads.iter().enumerate() {
            let name = head_name(depth);
            let expected = q8_from_artifact(&artifact, &name, VOCAB, config.hidden_size)
                .unwrap_or_else(|| {
                    let values = widen_fttsq(&artifact, Path::new("test"), &name).unwrap();
                    QuantizedMatrix::quantize(&values, VOCAB, config.hidden_size)
                });
            assert_executes_identically(actual, &expected);
        }
    }

    #[test]
    fn cached_and_uncached_tables_produce_identical_logits_through_all_fifteen_depths() {
        use crate::microdecoder::{
            LayerWeights, MicroQuantRoute, MicrodecoderWeights, ResidualCodeScratch,
            ResidualEmbeddings, RopeTable, TALKER_CODEC_VOCAB, argmax,
        };
        let artifact = artifact(RESIDUAL_DEPTHS, RESIDUAL_VOCAB);
        let config = geometry();
        let pack = build(&artifact, &config, RESIDUAL_DEPTHS, RESIDUAL_VOCAB).unwrap();
        let cached = bind(pack, &config, RESIDUAL_DEPTHS, RESIDUAL_VOCAB).unwrap();

        let canonical = micro_layers_from_artifact(&artifact, &config, config.num_layers).unwrap();
        let widened: Vec<_> = (0..RESIDUAL_DEPTHS)
            .map(|d| widen_fttsq(&artifact, Path::new("test"), &head_name(d)).unwrap())
            .collect();
        let expected_heads: Vec<_> = widened
            .iter()
            .enumerate()
            .map(|(depth, head)| {
                q8_from_artifact(
                    &artifact,
                    &head_name(depth),
                    RESIDUAL_VOCAB,
                    config.hidden_size,
                )
                .unwrap_or_else(|| {
                    QuantizedMatrix::quantize(head, RESIDUAL_VOCAB, config.hidden_size)
                })
            })
            .collect();
        // A real Q8 body elides all widened projections; the remaining checkpoint norms,
        // embedding tables, and widened head refinements are shared between runs.
        let norms = vec![1.0; config.hidden_size];
        let layers = vec![
            LayerWeights {
                input_norm: &norms,
                q_norm: &norms[..config.head_dim],
                k_norm: &norms[..config.head_dim],
                post_attention_norm: &norms,
                q_proj: &[],
                k_proj: &[],
                v_proj: &[],
                o_proj: &[],
                gate_proj: &[],
                up_proj: &[],
                down_proj: &[],
            };
            config.num_layers
        ];
        let embeddings: Vec<_> = (0..TALKER_CODEC_VOCAB * config.hidden_size)
            .map(|i| (i % 17) as f32 / 7.0 - 1.0)
            .collect();
        let residual_table = &embeddings[..RESIDUAL_VOCAB * config.hidden_size];
        let head_views: Vec<_> = widened.iter().map(Vec::as_slice).collect();
        let weights = MicrodecoderWeights {
            layers: &layers,
            talker_codec_embedding: &embeddings,
            residual_embeddings: ResidualEmbeddings::Widened(vec![
                residual_table;
                RESIDUAL_DEPTHS - 1
            ]),
            heads: &head_views,
            final_norm: &norms,
        };
        let rope = RopeTable::new(&config);
        let run = |layers: &[MicroLayerQuant], heads: &[QuantizedMatrix], mode| {
            let mut scratch = ResidualCodeScratch::new(&config);
            let route = MicroQuantRoute {
                layers,
                heads: Some(heads),
                mode,
            };
            let mut logits = Vec::new();
            let mut codes = Vec::new();
            scratch.decode_frame_into(
                &config,
                &rope,
                &weights,
                Some(&route),
                &[0.25, -0.5, 0.125, 1.0],
                17,
                |row| {
                    logits.extend(row.iter().map(|x| x.to_bits()));
                    argmax(row)
                },
                &mut codes,
            );
            (logits, codes)
        };
        for mode in [
            QuantLinearMode::W8A8(KernelPlanV0::pinned(Int8Tier::Scalar)),
            QuantLinearMode::W8A16,
        ] {
            let (expected_logits, expected_codes) = run(&canonical, &expected_heads, mode);
            let (logits, codes) = run(&cached.layers, &cached.heads, mode);
            assert_eq!(logits.len(), RESIDUAL_DEPTHS * RESIDUAL_VOCAB);
            assert_eq!(codes.len(), RESIDUAL_DEPTHS);
            assert_eq!(codes, expected_codes);
            assert_eq!(logits, expected_logits);
        }
    }

    #[test]
    fn incompatible_cache_cannot_replace_the_canonical_tables() {
        let artifact = artifact(DEPTHS, VOCAB);
        let config = geometry();
        let valid = build(&artifact, &config, DEPTHS, VOCAB).unwrap();
        // A cache from a different model geometry also cannot enter the public,
        // pinned Qwen route merely because its own declared byte lengths agree.
        assert!(bind_microdecoder_hot_pack(valid.clone()).is_err());
        assert!(build_microdecoder_hot_pack(&artifact).is_err());
        let corruptions: &[fn(&mut MicrodecoderHotPack)] = &[
            |p| {
                p.body_layers.pop();
            },
            |p| p.per_depth_heads.swap(0, 1),
            |p| {
                p.per_depth_embeddings.push(p.per_depth_heads[0].clone());
            },
            |p| p.footprint_bytes += 1,
            |p| p.body_layers[0].layout = TileLayout::Tile4x16Sdot,
            |p| p.per_depth_heads[0].cols += 1,
            |p| {
                p.body_layers[0].data.pop();
                p.footprint_bytes -= 1;
            },
            |p| {
                p.body_layers[0].scales.pop();
                p.footprint_bytes -= 4;
            },
            |p| p.per_depth_heads[0].scales[0] = f32::NAN,
            |p| p.per_depth_heads[0].scales[0] = 0.0,
            |p| p.per_depth_heads[0].scales[0] = f32::MAX,
        ];
        for (index, corrupt) in corruptions.iter().enumerate() {
            let mut invalid = valid.clone();
            corrupt(&mut invalid);
            assert!(
                bind(invalid, &config, DEPTHS, VOCAB).is_err(),
                "corruption {index}"
            );
        }
    }
}

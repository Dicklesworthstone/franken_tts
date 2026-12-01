//! Exact, pinned codec conversion for standalone or combined canonical artifacts.

use std::path::{Path, PathBuf};

use ftts_artifacts::census::{ExpectedTensor, WeightsManifest};
use ftts_artifacts::converter::{StreamingConversionPlan, TensorConversion};
use ftts_artifacts::fttsq::AccessClass;
use ftts_artifacts::safetensors::Dtype;
use serde_json::{Value, json};

use crate::{FttsError, PINNED_MODEL_CONFIG, PINNED_MODEL_REVISION, PINNED_TENSOR_INVENTORY};

pub(crate) const SOURCE: &str = "speech_tokenizer/model.safetensors";
pub(crate) const SHA256: &str = "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258";
const TENSOR_COUNT: usize = 496;

pub(crate) fn resolve_source(source: &Path) -> Result<PathBuf, FttsError> {
    let source = if source.is_dir() {
        let nested = source.join(SOURCE);
        if nested.is_file() {
            nested
        } else {
            source.join("model.safetensors")
        }
    } else {
        source.to_path_buf()
    };
    if !source.is_file() {
        return Err(FttsError::Input(format!(
            "codec source {} does not exist; pass the pinned speech_tokenizer/model.safetensors or its directory",
            source.display()
        )));
    }
    Ok(source)
}

pub(crate) fn provenance() -> Value {
    json!({
        "repository": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "revision": PINNED_MODEL_REVISION,
        "file": SOURCE,
        "sha256": SHA256,
        "tensor_count": TENSOR_COUNT,
        "storage": "verbatim F32; no codec quantization",
    })
}

/// Both directions of the codec remain exact F32, including every acoustic codebook.
pub(crate) fn manifest_and_policies() -> Result<(WeightsManifest, Vec<TensorConversion>), FttsError>
{
    let inventory: Value = serde_json::from_str(PINNED_TENSOR_INVENTORY)
        .map_err(|error| FttsError::Generic(format!("invalid pinned tensor inventory: {error}")))?;
    if inventory.get("source_pin").and_then(Value::as_str)
        != Some(&format!(
            "Qwen/Qwen3-TTS-12Hz-0.6B-Base@{PINNED_MODEL_REVISION}"
        ))
    {
        return Err(FttsError::Generic(
            "codec inventory has the wrong source revision".to_owned(),
        ));
    }
    let records = inventory
        .get("tensors")
        .and_then(Value::as_array)
        .ok_or_else(|| FttsError::Generic("codec inventory lacks tensors[]".to_owned()))?;
    let mut expected = Vec::new();
    let mut policies = Vec::new();
    for record in records {
        if record.get("source").and_then(Value::as_str) != Some(SOURCE) {
            continue;
        }
        let name = crate::required_inventory_string(record, "name")?;
        if crate::required_inventory_string(record, "dtype")? != "F32" {
            return Err(FttsError::Generic(format!(
                "codec tensor {name} is not pinned F32"
            )));
        }
        let shape = record
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| FttsError::Generic(format!("codec tensor {name} lacks shape[]")))?
            .iter()
            .map(|dimension| {
                dimension
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        FttsError::Generic(format!("codec tensor {name} has invalid shape"))
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let class = if name.starts_with("decoder.") {
            AccessClass::HotCodecDecoder
        } else if name.starts_with("encoder.") {
            AccessClass::EnrollmentCodecEncoder
        } else {
            return Err(FttsError::Generic(format!(
                "codec tensor {name} has no reviewed access class"
            )));
        };
        expected.push(ExpectedTensor::new(name, shape, Dtype::F32));
        policies.push(TensorConversion::verbatim(name, name, class));
    }
    if expected.len() != TENSOR_COUNT {
        return Err(FttsError::Generic(format!(
            "codec inventory has {} tensors, expected {TENSOR_COUNT}",
            expected.len()
        )));
    }
    Ok((
        WeightsManifest::from_expectations("pinned Qwen3 speech codec", expected),
        policies,
    ))
}

pub(crate) fn standalone_plan() -> Result<(WeightsManifest, StreamingConversionPlan), FttsError> {
    let (manifest, policies) = manifest_and_policies()?;
    let config = serde_json::from_str(PINNED_MODEL_CONFIG)
        .map_err(|error| FttsError::Generic(format!("invalid pinned model config: {error}")))?;
    let mut plan = StreamingConversionPlan::new("qwen3-tts-12hz-0.6b-base", SHA256)
        .license_notice(crate::pinned_license_notice())
        .model_config(config)
        .quantization_manifest(json!({
            "source": provenance(),
            "q8_tensor_count": 0,
            "verbatim_tensor_count": TENSOR_COUNT,
            "verbatim_scope": "all codec encoder and decoder tensors, including codebooks",
        }));
    for policy in policies {
        plan = plan.tensor(policy);
    }
    Ok((manifest, plan))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_exposes_complete_bundle_and_standalone_codec_conversion() {
        use clap::Parser;
        for arguments in [
            vec![
                "ftts",
                "convert",
                "model.safetensors",
                "--codec",
                "speech_tokenizer",
                "-o",
                "combined.fttsq",
            ],
            vec![
                "ftts",
                "convert",
                "speech_tokenizer",
                "--codec-only",
                "-o",
                "codec.fttsq",
            ],
        ] {
            assert!(crate::Cli::try_parse_from(arguments).is_ok());
        }
        for flag in ["--embed-q8", "--micro-q8"] {
            assert!(
                crate::Cli::try_parse_from([
                    "ftts",
                    "convert",
                    "speech_tokenizer",
                    "--codec-only",
                    flag,
                    "-o",
                    "codec.fttsq",
                ])
                .is_err()
            );
        }
        assert!(
            crate::Cli::try_parse_from([
                "ftts",
                "convert",
                "model.safetensors",
                "--codec-only",
                "--codec",
                "speech_tokenizer",
                "-o",
                "codec.fttsq",
            ])
            .is_err()
        );
    }

    #[test]
    fn codec_recipe_covers_the_complete_pinned_inventory_without_quantization() {
        let (manifest, policies) = manifest_and_policies().unwrap();
        assert_eq!(manifest.len(), TENSOR_COUNT);
        assert_eq!(policies.len(), TENSOR_COUNT);
        let inventory: Value = serde_json::from_str(PINNED_TENSOR_INVENTORY).unwrap();
        let records = inventory["tensors"].as_array().unwrap();
        for record in records.iter().filter(|r| r["source"] == SOURCE) {
            let name = record["name"].as_str().unwrap();
            let class = if name.starts_with("decoder.") {
                AccessClass::HotCodecDecoder
            } else {
                AccessClass::EnrollmentCodecEncoder
            };
            assert!(policies.contains(&TensorConversion::verbatim(name, name, class)));
        }
        assert!(standalone_plan().is_ok());
        let manifest: Value = serde_json::from_str(crate::PINNED_MODEL_MANIFEST).unwrap();
        let codec = manifest["files"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["dest"] == SOURCE)
            .unwrap();
        assert_eq!(codec["sha256"], SHA256);
    }
}

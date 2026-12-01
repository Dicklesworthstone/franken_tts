//! Install and load the native residual-code microdecoder's regenerable execution cache.

use crate::error::FttsError;
use ftts_artifacts::fttspack::{FttsPack, PackKey, PersistedKernelPlan};
use ftts_artifacts::fttsq::MappedFttsq;
use ftts_artifacts::sha256::hex_digest;
use ftts_kernels::int8::{Int8Tier, autotuned_plan, quant_mode_from_environment};
use ftts_model_qwen::hot_pack::{
    PreparedMicrodecoder, bind_microdecoder_hot_pack, build_microdecoder_hot_pack,
};
use std::path::{Path, PathBuf};

fn cache_dir() -> Option<PathBuf> {
    let nonempty = |key| std::env::var_os(key).filter(|value| !value.is_empty());
    #[cfg(windows)]
    let root = nonempty("LOCALAPPDATA").map(PathBuf::from);
    #[cfg(not(windows))]
    let root = nonempty("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| nonempty("HOME").map(|home| PathBuf::from(home).join(".cache")));
    root.map(|root| root.join("franken_tts/micro-packs"))
}

#[cfg(target_os = "linux")]
fn cpu_model() -> Option<String> {
    use std::io::Read as _;
    let mut info = String::new();
    std::fs::File::open("/proc/cpuinfo")
        .ok()?
        .take(16384)
        .read_to_string(&mut info)
        .ok()?;
    let first = info.split("\n\n").next()?;
    let get = |key: &str| {
        first
            .lines()
            .filter_map(|line| line.split_once(':'))
            .find(|(name, _)| name.trim() == key)
            .map(|(_, value)| value.trim())
            .filter(|value| !value.is_empty())
    };
    if let (Some(vendor), Some(model)) = (get("vendor_id"), get("model name")) {
        Some(format!("{vendor} {model}"))
    } else {
        Some(format!(
            "{} {} {}",
            get("CPU implementer")?,
            get("CPU part")?,
            get("CPU revision")?
        ))
    }
}

#[cfg(target_os = "macos")]
fn cpu_model() -> Option<String> {
    let result = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()?;
    let model = std::str::from_utf8(&result.stdout).ok()?.trim();
    (result.status.success() && !model.is_empty()).then(|| model.to_owned())
}

#[cfg(windows)]
fn cpu_model() -> Option<String> {
    std::env::var("PROCESSOR_IDENTIFIER")
        .ok()
        .filter(|model| !model.trim().is_empty())
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn cpu_model() -> Option<String> {
    None
}

fn key_and_plan(artifact: &MappedFttsq, cpu: String) -> (PackKey, PersistedKernelPlan) {
    let winners = autotuned_plan();
    let plan = PersistedKernelPlan {
        decode_gemv_winner: winners.decode_gemv.as_str().to_owned(),
        batch_gemm_winner: winners.batch_gemm.as_str().to_owned(),
        per_op_winners: Default::default(),
    };
    let key = PackKey {
        model_content_hash: artifact.mapped_sha256(),
        kernel_abi_version: 1,
        cpu_vendor_model: format!("{}-{}:{cpu}", std::env::consts::ARCH, std::env::consts::OS),
        isa_features: Int8Tier::available()
            .into_iter()
            .map(|tier| tier.as_str().to_owned())
            .collect(),
        op_shape_plan: "qwen3-tts-12hz-0.6b:micro-fused-body-and-coarse-heads".to_owned(),
        packing_version: 1,
        quant_execution_mode: quant_mode_from_environment().as_str().to_owned(),
        autotune_result_hash: hex_digest(
            format!(
                "decode={}\nbatch={}",
                plan.decode_gemv_winner, plan.batch_gemm_winner
            )
            .as_bytes(),
        ),
    };
    (key, plan)
}

fn pack_path(dir: &Path, key: &PackKey) -> PathBuf {
    dir.join(format!("{}.fttspack", key.compute_cache_key()))
}

// The directory is only a quick negative lookup. The full mapped SHA-256 in the
// cache key still distinguishes conversions and detects replacement of the model.
fn source_dir(root: &Path, artifact: &MappedFttsq) -> PathBuf {
    root.join(hex_digest(artifact.reader().source_sha256().as_bytes()))
}

/// Explicit preparation keeps first-time serialization off the first-audio path.
pub(crate) fn install(source: &Path) -> Result<serde_json::Value, FttsError> {
    let dir = cache_dir()
        .ok_or_else(|| FttsError::Input("cannot locate the user cache directory".to_owned()))?;
    let cpu = cpu_model().ok_or_else(|| {
        FttsError::Input(
            "cannot identify this CPU for a machine-specific execution pack".to_owned(),
        )
    })?;
    let artifact =
        MappedFttsq::open(source).map_err(|error| FttsError::ArtifactFormat(error.to_string()))?;
    let (key, plan) = key_and_plan(&artifact, cpu);
    let path = pack_path(&source_dir(&dir, &artifact), &key);
    let hot = build_microdecoder_hot_pack(&artifact)
        .map_err(|error| FttsError::ArtifactFormat(error.to_string()))?;
    let footprint = hot.footprint_bytes;
    let body = hot.body_layers.len();
    let heads = hot.per_depth_heads.len();
    let pack = FttsPack {
        key,
        plan,
        microdecoder_hot_pack: hot,
        talker_tensors: Vec::new(),
    };
    pack.write_to_file(&path)
        .map_err(|error| FttsError::Generic(error.to_string()))?;
    Ok(serde_json::json!({
        "schema_version": 1, "pack": path.display().to_string(), "model_sha256": pack.key.model_content_hash,
        "body_matrices": body, "coarse_heads": heads, "weight_and_scale_bytes": footprint,
    }))
}

/// A machine with no installed pack takes the normal route without a second model hash.
pub(crate) fn load(artifact: &MappedFttsq) -> Option<PreparedMicrodecoder> {
    if std::env::var_os("FTTS_MICRO_PACK").is_some_and(|value| value == "0")
        || !ftts_model_qwen::generate::hot_elision_from_environment().micro
    {
        return None;
    }
    let dir = source_dir(&cache_dir()?, artifact);
    if !dir.is_dir() {
        return None;
    }
    let (key, plan) = key_and_plan(artifact, cpu_model()?);
    let path = pack_path(&dir, &key);
    if !path.is_file() {
        return None;
    }
    let pack = FttsPack::read_from_file_checked(&path, &key).ok()?;
    if pack.plan != plan || !pack.talker_tensors.is_empty() {
        return None;
    }
    bind_microdecoder_hot_pack(pack.microdecoder_hot_pack).ok()
}

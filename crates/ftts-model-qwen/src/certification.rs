//! Sustained synthesis, first-audio latency, and contention certification harness
//! (`Dicklesworthstone/franken_tts#17` / FrankenOS §27.1 AGT.13, UIX.11).
//!
//! Provides:
//! - A certification-scale pinned `.fttsq` Qwen3-TTS model fixture (`hidden = 256`,
//!   `intermediate = 2048`, 28 talker layers, 2 microdecoder layers, real 16-group RVQ +
//!   pre-transformer + 2×2×8×5×4×3 = 1,920 samples/frame @ 24 kHz streaming codec) whose weight
//!   matrices genuinely exceed both `ftts_kernels` `TEAM_WORK_THRESHOLD_BYTES` (512 KiB Q8) and
//!   `GEMV_FLOOR` (64 KiB F32), dispatching real parallel SIMD partitions through caller-owned
//!   [`ftts_kernels::host::HostWorkerPool`]s under explicit [`ftts_kernels::compute::WorkerGrant`]s.
//! - End-to-end stage instrumentation covering queue wait, cold vs warm model load, prompt
//!   prefill, token generation, streaming codec decode, consumer backpressure wait, playback
//!   underruns, first-audio latency distribution (`p50`/`p95`/`max`), process RSS/HWM, and the
//!   explicit RTF convention (`wall_time_s / audio_duration_s`, `< 1.0` = faster than real time).
//! - Matched side-by-side comparison of the default optimized W8A8 int8 route vs the independent
//!   f32 reference route, before-vs-after slow-consumer backpressure isolation, idle-vs-contended
//!   execution across varied worker grants (`1`, `2`, `4`), and mid-batch cancellation.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ftts_artifacts::fttsq::{AccessClass, FttsqWriter, MappedFttsq, StoredDtype, TensorEntry};
use ftts_artifacts::sha256::hex_digest;
use ftts_core::admission::AdmissionPolicy;
use ftts_core::audio::{SAMPLE_RATE_HZ, SAMPLES_PER_FRAME};
use ftts_core::batching::{BatchSchedulerConfig, BatchingPolicy, StreamId};
use ftts_core::{
    CancellationToken, CodecDecoder, EngineConfig, EngineError, GenerationError,
    LivePcmDeliveryOutcome, LivePcmRequest, LivePcmStreamTelemetry, NormalizationOptions,
    PreparedText, SynthesisLanguage, SynthesisRequest, TextPreparer, TtsEngine, UtteranceStart,
};
use ftts_kernels::compute::{WorkExecutor, WorkerAccounting, WorkerGrant};
use ftts_kernels::host::{HostWorkerConfig, HostWorkerPool};
use ftts_kernels::int8::Int8Tier;
use ftts_kernels::team;
use serde_json::json;

use crate::checkpoint::TalkerCheckpoint;
use crate::codec::{
    CODEBOOK_SIZE, CODEC_GROUPS, CausalConvWeights, CausalTransposeConvWeights, CodecConfig,
    CodecConvNextWeights, CodecDecoderBlockWeights, CodecDecoderWeights, CodecError,
    CodecPreTransformerWeights, CodecResidualUnitWeights, CodecStreamingState,
    CodecTransformerLayerWeights, CodecUpsampleStageWeights, MaterializedCodebook,
    SplitResidualVectorQuantizer,
};
use crate::driver::{
    DriverError, METADATA_TOKENIZER_SECTION, PinnedDigest, deterministic_speaker_xvector,
    pcm_f32_sha256,
};
use crate::generate::{
    FeedbackResidual, FeedbackTables, Int8Route, QwenGenerator, QwenGeneratorConfig,
    TextEmbeddingWeights, prepare_int8_route_explicit,
};
use crate::microdecoder::{
    LayerWeights as MicroLayerWeights, MicrodecoderConfig, MicrodecoderWeights, RESIDUAL_DEPTHS,
    RESIDUAL_VOCAB, ResidualEmbeddings,
};
use crate::prompt::{CloneMode, HiddenState, PromptHeader, PromptMode};
use crate::sampler::SamplingMode;
use crate::talker::{
    PRIMARY_CODE_VOCAB_SIZE, TALKER_LAYER_COUNT, TalkerConfig, TalkerLayerWeights, TalkerWeights,
};
use crate::tokenizer::{QwenTokenizer, TokenizerFiles, TokenizerRegex};

/// Model family identifier for the certification-scale pinned `.fttsq` artifact.
pub const PINNED_CERT_MODEL_FAMILY: &str = "qwen3-tts-12hz-cert-audit17";

/// Explicit real-time-factor definition reported in every receipt.
pub const RTF_CONVENTION: &str = "wall_time_s / audio_duration_s (< 1.0 is faster than real time)";

// Geometry sized so real Q8 fused gate_up (4096x256 = 1 MiB) and down_proj (256x2048 = 512 KiB)
// and microdecoder heads (2048x256 = 512 KiB) cross `TEAM_WORK_THRESHOLD_BYTES` (512 KiB) and
// F32 projections cross `GEMV_FLOOR` (64 KiB), triggering genuine HostWorkerPool parallel
// dispatches while keeping the pinned `.fttsq` fixture compact (~16 MiB).
const CERT_HIDDEN: usize = 256;
const CERT_Q_HEADS: usize = 4;
const CERT_KV_HEADS: usize = 2;
const CERT_HEAD_DIM: usize = 64;
const CERT_INTERMEDIATE: usize = 2048;
const CERT_MICRO_LAYERS: usize = 2;
const CERT_MICRO_INTERMEDIATE: usize = 512;
const CERT_TEXT_EMBED_WIDTH: usize = 32;
const CERT_TEXT_VOCAB: usize = 512;
const CERT_SPEAKER_DIM: usize = 1024;
const CERT_CODEC_QUANT_DIM: usize = 16;
const CERT_CODEC_LATENT_DIM: usize = 16;
const CERT_CODEC_PT_HIDDEN: usize = 16;
const CERT_CODEC_PT_INTERMEDIATE: usize = 16;
const CERT_CODEC_WINDOW: usize = 16;

/// Execution compute route selected for certification runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeRoute {
    /// Default optimized W8A8 int8 route dispatched to the host's best hardware [`Int8Tier`].
    OptimizedInt8Default,
    /// Independent f32 scalar-accumulation reference route (`int8 = None`).
    F32Reference,
}

impl ComputeRoute {
    /// Stable machine-readable route label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OptimizedInt8Default => "optimized_int8_default",
            Self::F32Reference => "f32_reference",
        }
    }
}

/// Best hardware int8 SIMD tier available on the current CPU.
#[must_use]
pub fn dispatched_int8_tier() -> Int8Tier {
    Int8Tier::available()
        .last()
        .copied()
        .unwrap_or(Int8Tier::Scalar)
}

/// Backpressure handling strategy compared in before-vs-after continuous-batching runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackpressureMode {
    /// Legacy blocking `LivePcmSession::step()`: a slow consumer sleeps inside `consume_pcm`,
    /// blocking the entire cohort and stalling healthy peer streams.
    BlockingLegacy,
    /// Fixed `LivePcmSession::step_with_backpressure()`: a slow consumer returns
    /// `Backpressured` until ready, pausing ONLY its own generator with bounded 1-packet state
    /// while healthy peers run unobstructed.
    NonBlockingIsolated,
}

impl BackpressureMode {
    /// Stable machine-readable label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BlockingLegacy => "blocking_legacy",
            Self::NonBlockingIsolated => "non_blocking_isolated",
        }
    }
}

/// Snapshot of process resident and peak high-water-mark memory from `/proc/self/status` on Linux.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcessMemorySnapshot {
    pub vm_rss_bytes: Option<u64>,
    pub vm_hwm_bytes: Option<u64>,
}

/// Reads current process `VmRSS` and peak `VmHWM` from `/proc/self/status` safely (zero `unsafe`).
#[must_use]
pub fn read_process_memory() -> ProcessMemorySnapshot {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return ProcessMemorySnapshot::default();
    };
    let parse_kib = |prefix: &str| -> Option<u64> {
        status.lines().find_map(|line| {
            let rest = line.strip_prefix(prefix)?;
            let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
            kib.checked_mul(1024)
        })
    };
    ProcessMemorySnapshot {
        vm_rss_bytes: parse_kib("VmRSS:"),
        vm_hwm_bytes: parse_kib("VmHWM:"),
    }
}

/// Real CPU contention generator whose background threads are deterministically joined on drop
/// (zero orphan threads).
pub struct CpuContentionLoad {
    stop: Arc<AtomicBool>,
    workers: Vec<JoinHandle<u64>>,
    requested_threads: usize,
}

impl CpuContentionLoad {
    /// Spawns `threads` real CPU-bound contender threads running deterministic arithmetic loops.
    ///
    /// Passing `0` spawns zero threads (idle baseline).
    #[must_use]
    pub fn start(threads: usize) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let mut workers = Vec::with_capacity(threads);
        for index in 0..threads {
            let stop_flag = Arc::clone(&stop);
            let handle = std::thread::Builder::new()
                .name(format!("ftts-cert-contend-{index}"))
                .spawn(move || {
                    let mut acc: u64 = 0x9E37_79B9_7F4A_7C15_u64.wrapping_add(index as u64);
                    while !stop_flag.load(Ordering::Relaxed) {
                        for _ in 0..1024 {
                            acc = acc
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1_442_695_040_888_963_407);
                            acc ^= acc >> 17;
                        }
                        std::hint::black_box(acc);
                    }
                    acc
                })
                .expect("spawn CPU contention thread");
            workers.push(handle);
        }
        Self {
            stop,
            workers,
            requested_threads: threads,
        }
    }

    /// Number of contender threads started.
    #[must_use]
    pub const fn thread_count(&self) -> usize {
        self.requested_threads
    }

    /// Signals all contender threads to exit and joins every handle, returning the joined count.
    pub fn stop_and_join(mut self) -> usize {
        self.join_all()
    }

    fn join_all(&mut self) -> usize {
        self.stop.store(true, Ordering::Release);
        let mut joined = 0_usize;
        for handle in self.workers.drain(..) {
            let _ = handle.join();
            joined += 1;
        }
        joined
    }
}

impl Drop for CpuContentionLoad {
    fn drop(&mut self) {
        let _ = self.join_all();
    }
}

/// Summary distribution (p50, p95, max) in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LatencyDistributionMs {
    pub count: usize,
    pub min_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
    pub mean_ms: f64,
}

impl LatencyDistributionMs {
    /// Computes distribution summary from a slice of millisecond samples.
    #[must_use]
    pub fn from_samples(samples: &[f64]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        let percentile = |p: f64| -> f64 {
            let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
            sorted[idx.min(sorted.len() - 1)]
        };
        let sum: f64 = sorted.iter().sum();
        Self {
            count: sorted.len(),
            min_ms: sorted[0],
            p50_ms: percentile(0.50),
            p95_ms: percentile(0.95),
            max_ms: *sorted.last().expect("non-empty"),
            mean_ms: sum / (sorted.len() as f64),
        }
    }
}

/// PCM comparison between an independent reference waveform and a candidate waveform.
#[derive(Clone, Debug, PartialEq)]
pub struct PcmQualityComparison {
    pub reference_samples: usize,
    pub candidate_samples: usize,
    pub same_length: bool,
    pub all_finite: bool,
    pub bit_identical: bool,
    pub max_abs_diff: f32,
    pub rms_diff: f64,
    pub snr_db: Option<f64>,
    pub reference_sha256: String,
    pub candidate_sha256: String,
}

/// Compares `candidate` against an independent `reference` mono 24 kHz f32 waveform.
#[must_use]
pub fn compare_pcm_quality(reference: &[f32], candidate: &[f32]) -> PcmQualityComparison {
    let same_length = reference.len() == candidate.len();
    let all_finite =
        reference.iter().all(|s| s.is_finite()) && candidate.iter().all(|s| s.is_finite());
    let bit_identical = same_length
        && reference
            .iter()
            .zip(candidate)
            .all(|(a, b)| a.to_bits() == b.to_bits());
    let mut max_abs_diff = 0.0_f32;
    let mut err_sq_sum = 0.0_f64;
    let mut ref_sq_sum = 0.0_f64;
    let compare_len = reference.len().min(candidate.len());
    for (&r, &c) in reference[..compare_len]
        .iter()
        .zip(&candidate[..compare_len])
    {
        let diff = (r - c).abs();
        if diff > max_abs_diff {
            max_abs_diff = diff;
        }
        let d64 = f64::from(r) - f64::from(c);
        err_sq_sum += d64 * d64;
        ref_sq_sum += f64::from(r) * f64::from(r);
    }
    let rms_diff = if compare_len > 0 {
        (err_sq_sum / (compare_len as f64)).sqrt()
    } else {
        0.0
    };
    let snr_db = if ref_sq_sum > 0.0 && err_sq_sum > 0.0 {
        Some(10.0 * (ref_sq_sum / err_sq_sum).log10())
    } else if ref_sq_sum > 0.0 && err_sq_sum == 0.0 && same_length {
        Some(f64::INFINITY)
    } else {
        None
    };
    PcmQualityComparison {
        reference_samples: reference.len(),
        candidate_samples: candidate.len(),
        same_length,
        all_finite,
        bit_identical,
        max_abs_diff,
        rms_diff,
        snr_db,
        reference_sha256: pcm_f32_sha256(reference),
        candidate_sha256: pcm_f32_sha256(candidate),
    }
}

/// Complete specification of one stream inside a concurrent continuous-batch run.
#[derive(Clone, Debug)]
pub struct ConcurrentStreamSpec {
    pub label: String,
    pub text: String,
    pub voice_seed: u64,
    pub max_frames: u64,
    pub packet_frames: usize,
    pub initial_packet_frames: Option<usize>,
    /// Optional simulated slow-consumer drain period per delivered packet.
    /// In `BlockingLegacy` mode, the callback sleeps for this period (blocking peers);
    /// in `NonBlockingIsolated` mode, the callback returns `Backpressured` until this interval
    /// elapses after the previous packet acceptance (pausing only this stream).
    pub slow_consumer_interval: Option<Duration>,
    /// Optional packet count after which this stream's cancellation token fires mid-batch.
    pub cancel_after_packets: Option<u64>,
}

/// Per-stream outcome and stage telemetry recorded by [`run_concurrent_paragraphs`].
#[derive(Clone, Debug)]
pub struct ConcurrentStreamOutcome {
    pub label: String,
    pub stream_id: StreamId,
    pub completed_ok: bool,
    pub cancelled: bool,
    pub error_message: Option<String>,
    pub packet_count: u64,
    pub sample_count: u64,
    pub expected_samples_if_complete: usize,
    pub pcm_sha256: String,
    pub pcm: Vec<f32>,
    pub telemetry: LivePcmStreamTelemetry,
    pub is_slow_consumer: bool,
    pub planned_cancel: bool,
}

/// Full report for a single-utterance or multi-stream concurrent synthesis certification run.
#[derive(Clone, Debug)]
pub struct ConcurrentRunReport {
    pub route: ComputeRoute,
    pub int8_tier: Int8Tier,
    pub backpressure_mode: BackpressureMode,
    pub worker_grant: usize,
    pub contender_threads: usize,
    pub model_load_time: Duration,
    pub total_batch_wall_time: Duration,
    pub total_audio_duration: Duration,
    pub aggregate_rtf: Option<f64>,
    pub first_audio_distribution_ms: LatencyDistributionMs,
    pub healthy_peer_underruns: u64,
    pub total_underruns: u64,
    pub max_peer_stall_ms: f64,
    pub worker_accounting: WorkerAccounting,
    pub orphan_workers: usize,
    pub worker_budget_respected: bool,
    pub memory: ProcessMemorySnapshot,
    pub model_artifact_bytes: u64,
    pub streams: Vec<ConcurrentStreamOutcome>,
}

/// Hydrated certification-scale Qwen3-TTS model loaded from a pinned `.fttsq` artifact.
pub struct LoadedCertModel {
    artifact_bytes: u64,
    digest: PinnedDigest,
    route: ComputeRoute,
    int8_tier: Int8Tier,
    tokenizer: QwenTokenizer,
    talker_config: TalkerConfig,
    micro_config: MicrodecoderConfig,
    codec_config: CodecConfig,
    norm: Vec<f32>,
    talker_q: Vec<f32>,
    talker_kv: Vec<f32>,
    head_norm: Vec<f32>,
    talker_o: Vec<f32>,
    talker_mlp: Vec<f32>,
    talker_down: Vec<f32>,
    codec_head: Vec<f32>,
    speaker_proj: Vec<f32>,
    micro_q: Vec<f32>,
    micro_kv: Vec<f32>,
    micro_o: Vec<f32>,
    micro_mlp: Vec<f32>,
    micro_down: Vec<f32>,
    talker_codec_embedding: Vec<f32>,
    residual_feedback: Vec<f32>,
    micro_residual_embedding: Vec<f32>,
    micro_head: Vec<f32>,
    text_table: Vec<f32>,
    text_gathered: Vec<u32>,
    text_fc1: Vec<f32>,
    text_fc1_bias: Vec<f32>,
    text_fc2: Vec<f32>,
    text_fc2_bias: Vec<f32>,
    // Codec weights
    codec_first_cb: MaterializedCodebook,
    codec_rest_cbs: Vec<MaterializedCodebook>,
    codec_first_out_proj: Vec<f32>,
    codec_rest_out_proj: Vec<f32>,
    codec_pre_conv_w: Vec<f32>,
    codec_pre_conv_b: Vec<f32>,
    codec_pt_in_proj: Vec<f32>,
    codec_pt_in_bias: Vec<f32>,
    codec_pt_out_proj: Vec<f32>,
    codec_pt_out_bias: Vec<f32>,
    codec_pt_final_norm: Vec<f32>,
    codec_pt_layer_norm: Vec<f32>,
    codec_pt_layer_proj: Vec<f32>,
    codec_pt_layer_scale: Vec<f32>,
    codec_pt_layer_mlp: Vec<f32>,
    codec_up_t_w: Vec<f32>,
    codec_up_t_b: Vec<f32>,
    codec_up_dw_w: Vec<f32>,
    codec_up_dw_b: Vec<f32>,
    codec_up_norm_w: Vec<f32>,
    codec_up_norm_b: Vec<f32>,
    codec_up_pw1_w: Vec<f32>,
    codec_up_pw1_b: Vec<f32>,
    codec_up_pw2_w: Vec<f32>,
    codec_up_pw2_b: Vec<f32>,
    codec_up_gamma: Vec<f32>,
    codec_dec_in_w: Vec<f32>,
    codec_dec_in_b: Vec<f32>,
    codec_res_alpha: Vec<f32>,
    codec_res_beta: Vec<f32>,
    codec_res_c1_w: Vec<f32>,
    codec_res_c1_b: Vec<f32>,
    codec_res_c2_w: Vec<f32>,
    codec_res_c2_b: Vec<f32>,
    codec_blk8_w: Vec<f32>,
    codec_blk5_w: Vec<f32>,
    codec_blk4_w: Vec<f32>,
    codec_blk3_w: Vec<f32>,
    codec_fin_w: Vec<f32>,
    codec_fin_b: Vec<f32>,
    prepared_int8: Option<Arc<Int8Route>>,
}

impl LoadedCertModel {
    /// Cold-loads a pinned `.fttsq` certification model: opens read-only, verifies the pinned
    /// whole-file SHA-256 and every section digest, hydrates all tensors, and (for
    /// [`ComputeRoute::OptimizedInt8Default`]) quantizes the W8A8 int8 route tables.
    ///
    /// Returns both the loaded model and the measured cold-load wall duration.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError`] on digest mismatch, cancellation, or malformed `.fttsq` payload.
    pub fn load_cold(
        path: &Path,
        expected_digest: &PinnedDigest,
        route: ComputeRoute,
        cancellation: &CancellationToken,
    ) -> Result<(Self, Duration), DriverError> {
        let start = Instant::now();
        let checkpoint = || -> Result<(), DriverError> {
            if cancellation.is_cancelled() {
                return Err(DriverError::Cancelled);
            }
            Ok(())
        };
        let mapped = MappedFttsq::open_pinned_with_checkpoint(
            path,
            expected_digest.as_str(),
            false,
            &checkpoint,
        )?;
        if mapped.reader().model_family() != PINNED_CERT_MODEL_FAMILY {
            return Err(DriverError::HydrationError(format!(
                "expected model family `{PINNED_CERT_MODEL_FAMILY}`, got `{}`",
                mapped.reader().model_family()
            )));
        }
        let artifact_bytes = u64::try_from(mapped.len()).unwrap_or(u64::MAX);
        let meta_bytes = mapped
            .section_bytes(METADATA_TOKENIZER_SECTION)
            .map_err(|e| DriverError::HydrationError(format!("missing tokenizer metadata: {e}")))?;
        let parsed: serde_json::Value = serde_json::from_slice(meta_bytes)
            .map_err(|e| DriverError::HydrationError(format!("invalid tokenizer JSON: {e}")))?;
        let tokenizer = QwenTokenizer::from_files(
            TokenizerFiles {
                vocab_json: parsed["vocab_json"]
                    .as_str()
                    .ok_or_else(|| DriverError::HydrationError("missing vocab_json".to_owned()))?,
                merges_txt: parsed["merges_txt"]
                    .as_str()
                    .ok_or_else(|| DriverError::HydrationError("missing merges_txt".to_owned()))?,
                tokenizer_config_json: parsed["tokenizer_config_json"].as_str().ok_or_else(
                    || DriverError::HydrationError("missing tokenizer_config_json".to_owned()),
                )?,
            },
            TokenizerRegex::Official,
        )
        .map_err(|e| DriverError::HydrationError(format!("cannot build tokenizer: {e}")))?;

        let load_f32 = |name: &str| -> Result<Vec<f32>, DriverError> {
            checkpoint()?;
            let bytes = mapped.tensor_bytes(name).map_err(|e| {
                DriverError::HydrationError(format!("missing tensor `{name}`: {e}"))
            })?;
            if bytes.len() % 4 != 0 {
                return Err(DriverError::HydrationError(format!(
                    "tensor `{name}` byte length {} not divisible by 4",
                    bytes.len()
                )));
            }
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&chunk| f32::from_le_bytes(chunk))
                .collect())
        };

        let talker_config = TalkerConfig {
            hidden_size: CERT_HIDDEN,
            intermediate_size: CERT_INTERMEDIATE,
            num_attention_heads: CERT_Q_HEADS,
            num_key_value_heads: CERT_KV_HEADS,
            head_dim: CERT_HEAD_DIM,
            rms_norm_eps: 1e-6,
            qk_norm_eps: 1e-6,
        };
        let micro_config = MicrodecoderConfig {
            hidden_size: CERT_HIDDEN,
            num_layers: CERT_MICRO_LAYERS,
            num_q_heads: CERT_Q_HEADS,
            num_kv_heads: CERT_KV_HEADS,
            head_dim: CERT_HEAD_DIM,
            intermediate_size: CERT_MICRO_INTERMEDIATE,
            rope_theta: 1.0e6,
            rms_eps: 1e-6,
        };
        let codec_config = CodecConfig {
            groups: CODEC_GROUPS,
            codebook_size: CODEBOOK_SIZE,
            codebook_dim: CERT_CODEC_QUANT_DIM,
            codec_latent_dim: CERT_CODEC_LATENT_DIM,
            transformer_latent_dim: CERT_CODEC_LATENT_DIM,
            transformer_hidden_dim: CERT_CODEC_PT_HIDDEN,
            attention_heads: 1,
            attention_head_dim: CERT_CODEC_PT_HIDDEN,
            transformer_intermediate_dim: CERT_CODEC_PT_INTERMEDIATE,
            sliding_window: CERT_CODEC_WINDOW,
            rms_norm_eps: 1e-5,
        };

        let first_cb_raw = load_f32("cert.codec.cb0")?;
        let rest_cb_raw = load_f32("cert.codec.cb_rest")?;
        let cb_usage = vec![1.0_f32; CODEBOOK_SIZE];
        let first_cb = MaterializedCodebook::from_unnormalized(
            &first_cb_raw,
            &cb_usage,
            CODEBOOK_SIZE,
            CERT_CODEC_QUANT_DIM,
        )
        .map_err(|e| DriverError::HydrationError(format!("first codebook invalid: {e:?}")))?;
        let rest_cb = MaterializedCodebook::from_unnormalized(
            &rest_cb_raw,
            &cb_usage,
            CODEBOOK_SIZE,
            CERT_CODEC_QUANT_DIM,
        )
        .map_err(|e| DriverError::HydrationError(format!("rest codebook invalid: {e:?}")))?;
        let codec_rest_cbs = vec![rest_cb; CODEC_GROUPS - 1];

        let mut model = Self {
            artifact_bytes,
            digest: expected_digest.clone(),
            route,
            int8_tier: dispatched_int8_tier(),
            tokenizer,
            talker_config,
            micro_config,
            codec_config,
            norm: load_f32("cert.talker.norm")?,
            talker_q: load_f32("cert.talker.q")?,
            talker_kv: load_f32("cert.talker.kv")?,
            head_norm: load_f32("cert.talker.head_norm")?,
            talker_o: load_f32("cert.talker.o")?,
            talker_mlp: load_f32("cert.talker.mlp")?,
            talker_down: load_f32("cert.talker.down")?,
            codec_head: load_f32("cert.talker.codec_head")?,
            speaker_proj: load_f32("cert.talker.speaker_proj")?,
            micro_q: load_f32("cert.micro.q")?,
            micro_kv: load_f32("cert.micro.kv")?,
            micro_o: load_f32("cert.micro.o")?,
            micro_mlp: load_f32("cert.micro.mlp")?,
            micro_down: load_f32("cert.micro.down")?,
            talker_codec_embedding: load_f32("cert.feedback.primary")?,
            residual_feedback: load_f32("cert.feedback.residual")?,
            micro_residual_embedding: load_f32("cert.micro.residual_emb")?,
            micro_head: load_f32("cert.micro.head")?,
            text_table: load_f32("cert.text.table")?,
            text_gathered: (0..CERT_TEXT_VOCAB as u32).collect(),
            text_fc1: load_f32("cert.text.fc1")?,
            text_fc1_bias: load_f32("cert.text.fc1_bias")?,
            text_fc2: load_f32("cert.text.fc2")?,
            text_fc2_bias: load_f32("cert.text.fc2_bias")?,
            codec_first_cb: first_cb,
            codec_rest_cbs,
            codec_first_out_proj: load_f32("cert.codec.first_out_proj")?,
            codec_rest_out_proj: load_f32("cert.codec.rest_out_proj")?,
            codec_pre_conv_w: load_f32("cert.codec.pre_conv_w")?,
            codec_pre_conv_b: load_f32("cert.codec.pre_conv_b")?,
            codec_pt_in_proj: load_f32("cert.codec.pt_in_proj")?,
            codec_pt_in_bias: load_f32("cert.codec.pt_in_bias")?,
            codec_pt_out_proj: load_f32("cert.codec.pt_out_proj")?,
            codec_pt_out_bias: load_f32("cert.codec.pt_out_bias")?,
            codec_pt_final_norm: load_f32("cert.codec.pt_final_norm")?,
            codec_pt_layer_norm: load_f32("cert.codec.pt_layer_norm")?,
            codec_pt_layer_proj: load_f32("cert.codec.pt_layer_proj")?,
            codec_pt_layer_scale: load_f32("cert.codec.pt_layer_scale")?,
            codec_pt_layer_mlp: load_f32("cert.codec.pt_layer_mlp")?,
            codec_up_t_w: load_f32("cert.codec.up_t_w")?,
            codec_up_t_b: load_f32("cert.codec.up_t_b")?,
            codec_up_dw_w: load_f32("cert.codec.up_dw_w")?,
            codec_up_dw_b: load_f32("cert.codec.up_dw_b")?,
            codec_up_norm_w: load_f32("cert.codec.up_norm_w")?,
            codec_up_norm_b: load_f32("cert.codec.up_norm_b")?,
            codec_up_pw1_w: load_f32("cert.codec.up_pw1_w")?,
            codec_up_pw1_b: load_f32("cert.codec.up_pw1_b")?,
            codec_up_pw2_w: load_f32("cert.codec.up_pw2_w")?,
            codec_up_pw2_b: load_f32("cert.codec.up_pw2_b")?,
            codec_up_gamma: load_f32("cert.codec.up_gamma")?,
            codec_dec_in_w: load_f32("cert.codec.dec_in_w")?,
            codec_dec_in_b: load_f32("cert.codec.dec_in_b")?,
            codec_res_alpha: load_f32("cert.codec.res_alpha")?,
            codec_res_beta: load_f32("cert.codec.res_beta")?,
            codec_res_c1_w: load_f32("cert.codec.res_c1_w")?,
            codec_res_c1_b: load_f32("cert.codec.res_c1_b")?,
            codec_res_c2_w: load_f32("cert.codec.res_c2_w")?,
            codec_res_c2_b: load_f32("cert.codec.res_c2_b")?,
            codec_blk8_w: load_f32("cert.codec.blk8_w")?,
            codec_blk5_w: load_f32("cert.codec.blk5_w")?,
            codec_blk4_w: load_f32("cert.codec.blk4_w")?,
            codec_blk3_w: load_f32("cert.codec.blk3_w")?,
            codec_fin_w: load_f32("cert.codec.fin_w")?,
            codec_fin_b: load_f32("cert.codec.fin_b")?,
            prepared_int8: None,
        };

        if matches!(route, ComputeRoute::OptimizedInt8Default) {
            let talker_weights = model.talker_weights();
            let micro_layers = model.micro_layer_weights();
            let micro_heads = model.micro_head_slices();
            let micro_weights = model.micro_weights(&micro_layers, &micro_heads);
            let int8_route = prepare_int8_route_explicit(
                &model.talker_config,
                &talker_weights,
                &model.micro_config,
                &micro_weights,
                model.int8_tier,
            );
            model.prepared_int8 = Some(Arc::new(int8_route));
        }
        checkpoint()?;
        Ok((model, start.elapsed()))
    }

    /// Artifact byte length on disk.
    #[must_use]
    pub const fn artifact_bytes(&self) -> u64 {
        self.artifact_bytes
    }

    /// Pinned artifact digest.
    #[must_use]
    pub const fn digest(&self) -> &PinnedDigest {
        &self.digest
    }

    /// Selected compute route.
    #[must_use]
    pub const fn route(&self) -> ComputeRoute {
        self.route
    }

    /// Dispatched hardware int8 SIMD tier.
    #[must_use]
    pub const fn int8_tier(&self) -> Int8Tier {
        self.int8_tier
    }

    fn talker_weights(&self) -> TalkerWeights<'_> {
        let layers = (0..TALKER_LAYER_COUNT)
            .map(|_| TalkerLayerWeights {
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
            })
            .collect();
        TalkerWeights {
            layers,
            final_norm: &self.norm,
            codec_head: &self.codec_head,
        }
    }

    fn micro_layer_weights(&self) -> Vec<MicroLayerWeights<'_>> {
        (0..CERT_MICRO_LAYERS)
            .map(|_| MicroLayerWeights {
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
            })
            .collect()
    }

    fn micro_head_slices(&self) -> Vec<&[f32]> {
        (0..RESIDUAL_DEPTHS)
            .map(|_| self.micro_head.as_slice())
            .collect()
    }

    fn micro_weights<'a>(
        &'a self,
        layers: &'a [MicroLayerWeights<'a>],
        heads: &'a [&'a [f32]],
    ) -> MicrodecoderWeights<'a> {
        let residual_embeddings: Vec<&[f32]> = (0..(RESIDUAL_DEPTHS - 1))
            .map(|_| self.micro_residual_embedding.as_slice())
            .collect();
        MicrodecoderWeights {
            layers,
            talker_codec_embedding: &self.talker_codec_embedding,
            residual_embeddings: ResidualEmbeddings::Widened(residual_embeddings),
            heads,
            final_norm: &self.norm,
        }
    }

    fn feedback_tables(&self) -> FeedbackTables<'_> {
        FeedbackTables {
            talker_codec: &self.talker_codec_embedding,
            residual: FeedbackResidual::Widened(
                (0..RESIDUAL_DEPTHS)
                    .map(|_| self.residual_feedback.as_slice())
                    .collect(),
            ),
        }
    }

    fn text_weights(&self) -> TextEmbeddingWeights<'_> {
        TextEmbeddingWeights {
            table: &self.text_table,
            gathered: &self.text_gathered,
            embed_width: CERT_TEXT_EMBED_WIDTH,
            fc1_weight: &self.text_fc1,
            fc1_bias: &self.text_fc1_bias,
            fc2_weight: &self.text_fc2,
            fc2_bias: &self.text_fc2_bias,
        }
    }

    fn project_speaker(&self, xvector: &[f32]) -> HiddenState {
        let mut out = vec![0.0_f32; CERT_HIDDEN];
        for (row, slot) in out.iter_mut().enumerate() {
            let base = row * CERT_SPEAKER_DIM;
            let mut sum = 0.0_f32;
            for (col, &x) in xvector.iter().enumerate() {
                sum += self.speaker_proj[base + col] * x;
            }
            *slot = sum * 0.02;
        }
        out
    }

    fn prepare_text(&self, text: &str) -> Result<PreparedText, DriverError> {
        let req = SynthesisRequest::new(text);
        let raw = self
            .tokenizer
            .prepare(&req.text, &NormalizationOptions::default())
            .map_err(|e| DriverError::Engine(format!("text preparation failed: {e}")))?;
        let wrapped = TalkerCheckpoint::wrap_target_ids(&raw.token_ids);
        Ok(PreparedText::new(wrapped, raw.normalization_trace))
    }

    fn codec_pt_layers(&self) -> Vec<CodecTransformerLayerWeights<'_>> {
        vec![CodecTransformerLayerWeights {
            input_layernorm: &self.codec_pt_layer_norm,
            q_proj: &self.codec_pt_layer_proj,
            k_proj: &self.codec_pt_layer_proj,
            v_proj: &self.codec_pt_layer_proj,
            o_proj: &self.codec_pt_layer_proj,
            self_attn_layer_scale: &self.codec_pt_layer_scale,
            post_attention_layernorm: &self.codec_pt_layer_norm,
            gate_proj: &self.codec_pt_layer_mlp,
            up_proj: &self.codec_pt_layer_mlp,
            down_proj: &self.codec_pt_layer_mlp,
            mlp_layer_scale: &self.codec_pt_layer_scale,
        }]
    }

    fn codec_quantizer(&self) -> SplitResidualVectorQuantizer<'_> {
        SplitResidualVectorQuantizer {
            first_codebook: &self.codec_first_cb,
            rest_codebooks: &self.codec_rest_cbs,
            first_output_proj: &self.codec_first_out_proj,
            rest_output_proj: &self.codec_rest_out_proj,
        }
    }

    fn codec_weights<'a>(
        &'a self,
        pt_layers: &'a [CodecTransformerLayerWeights<'a>],
    ) -> CodecDecoderWeights<'a> {
        let pre_conv = CausalConvWeights {
            weight: &self.codec_pre_conv_w,
            bias: &self.codec_pre_conv_b,
            input_channels: CERT_CODEC_LATENT_DIM,
            output_channels: CERT_CODEC_LATENT_DIM,
            kernel: 3,
            dilation: 1,
        };
        let pre_transformer = CodecPreTransformerWeights {
            input_proj: &self.codec_pt_in_proj,
            input_proj_bias: &self.codec_pt_in_bias,
            layers: pt_layers,
            final_norm: &self.codec_pt_final_norm,
            output_proj: &self.codec_pt_out_proj,
            output_proj_bias: &self.codec_pt_out_bias,
        };
        let latent_stage = CodecUpsampleStageWeights {
            transposed: CausalTransposeConvWeights {
                weight: &self.codec_up_t_w,
                bias: &self.codec_up_t_b,
                input_channels: CERT_CODEC_LATENT_DIM,
                output_channels: CERT_CODEC_LATENT_DIM,
                kernel: 2,
                stride: 2,
            },
            convnext: CodecConvNextWeights {
                depthwise_weight: &self.codec_up_dw_w,
                depthwise_bias: &self.codec_up_dw_b,
                norm_weight: &self.codec_up_norm_w,
                norm_bias: &self.codec_up_norm_b,
                pwconv1: &self.codec_up_pw1_w,
                pwconv1_bias: &self.codec_up_pw1_b,
                pwconv2: &self.codec_up_pw2_w,
                pwconv2_bias: &self.codec_up_pw2_b,
                gamma: &self.codec_up_gamma,
            },
        };
        let latent_upsample = [latent_stage, latent_stage];
        let decoder_input = CausalConvWeights {
            weight: &self.codec_dec_in_w,
            bias: &self.codec_dec_in_b,
            input_channels: CERT_CODEC_LATENT_DIM,
            output_channels: 1,
            kernel: 7,
            dilation: 1,
        };
        let residual_unit = |dilation| CodecResidualUnitWeights {
            first_alpha_log: &self.codec_res_alpha,
            first_beta_log: &self.codec_res_beta,
            first_conv: CausalConvWeights {
                weight: &self.codec_res_c1_w,
                bias: &self.codec_res_c1_b,
                input_channels: 1,
                output_channels: 1,
                kernel: 7,
                dilation,
            },
            second_alpha_log: &self.codec_res_alpha,
            second_beta_log: &self.codec_res_beta,
            second_conv: CausalConvWeights {
                weight: &self.codec_res_c2_w,
                bias: &self.codec_res_c2_b,
                input_channels: 1,
                output_channels: 1,
                kernel: 1,
                dilation: 1,
            },
        };
        let residual_units = [residual_unit(1), residual_unit(3), residual_unit(9)];
        let decoder_blocks = [
            CodecDecoderBlockWeights {
                alpha_log: &self.codec_res_alpha,
                beta_log: &self.codec_res_beta,
                transposed: CausalTransposeConvWeights {
                    weight: &self.codec_blk8_w,
                    bias: &self.codec_res_c1_b,
                    input_channels: 1,
                    output_channels: 1,
                    kernel: 16,
                    stride: 8,
                },
                residual_units,
            },
            CodecDecoderBlockWeights {
                alpha_log: &self.codec_res_alpha,
                beta_log: &self.codec_res_beta,
                transposed: CausalTransposeConvWeights {
                    weight: &self.codec_blk5_w,
                    bias: &self.codec_res_c1_b,
                    input_channels: 1,
                    output_channels: 1,
                    kernel: 10,
                    stride: 5,
                },
                residual_units,
            },
            CodecDecoderBlockWeights {
                alpha_log: &self.codec_res_alpha,
                beta_log: &self.codec_res_beta,
                transposed: CausalTransposeConvWeights {
                    weight: &self.codec_blk4_w,
                    bias: &self.codec_res_c1_b,
                    input_channels: 1,
                    output_channels: 1,
                    kernel: 8,
                    stride: 4,
                },
                residual_units,
            },
            CodecDecoderBlockWeights {
                alpha_log: &self.codec_res_alpha,
                beta_log: &self.codec_res_beta,
                transposed: CausalTransposeConvWeights {
                    weight: &self.codec_blk3_w,
                    bias: &self.codec_res_c1_b,
                    input_channels: 1,
                    output_channels: 1,
                    kernel: 6,
                    stride: 3,
                },
                residual_units,
            },
        ];
        CodecDecoderWeights {
            pre_conv,
            pre_transformer,
            latent_upsample,
            decoder_input,
            decoder_blocks,
            final_alpha_log: &self.codec_res_alpha,
            final_beta_log: &self.codec_res_beta,
            final_conv: CausalConvWeights {
                weight: &self.codec_fin_w,
                bias: &self.codec_fin_b,
                input_channels: 1,
                output_channels: 1,
                kernel: 7,
                dilation: 1,
            },
        }
    }
}

struct CertCodecStreamingDecoder<'a> {
    model: &'a LoadedCertModel,
    pt_layers: &'a [CodecTransformerLayerWeights<'a>],
    state: Option<CodecStreamingState>,
    codes_i32: Vec<i32>,
}

impl<'a> CertCodecStreamingDecoder<'a> {
    fn new(model: &'a LoadedCertModel, pt_layers: &'a [CodecTransformerLayerWeights<'a>]) -> Self {
        Self {
            model,
            pt_layers,
            state: None,
            codes_i32: Vec::new(),
        }
    }
}

enum CertCodecErr {
    Engine(EngineError),
    Codec(CodecError),
}

impl From<CodecError> for CertCodecErr {
    fn from(error: CodecError) -> Self {
        Self::Codec(error)
    }
}

impl CodecDecoder for CertCodecStreamingDecoder<'_> {
    fn codes_per_frame(&self) -> usize {
        CODEC_GROUPS
    }

    fn begin_utterance(
        &mut self,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.end_utterance();
        checkpoint()?;
        let weights = self.model.codec_weights(self.pt_layers);
        self.state = Some(CodecStreamingState::new(self.model.codec_config, &weights));
        checkpoint()
    }

    fn decode_packet(
        &mut self,
        codes: &[u32],
        frames: usize,
        output: &mut Vec<f32>,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        checkpoint()?;
        let Some(state) = self.state.as_mut() else {
            return Err(EngineError::Generation(GenerationError::new(
                "cert codec decoder used before begin_utterance",
            )));
        };
        self.codes_i32.clear();
        self.codes_i32.reserve(codes.len());
        for &code in codes {
            self.codes_i32.push(code as i32);
        }
        let weights = self.model.codec_weights(self.pt_layers);
        let quantizer = self.model.codec_quantizer();
        match state.push_checked(
            quantizer,
            &weights,
            &self.codes_i32,
            frames,
            output,
            || -> Result<(), CertCodecErr> { checkpoint().map_err(CertCodecErr::Engine) },
        ) {
            Ok(()) => {
                if output.len() != frames * SAMPLES_PER_FRAME {
                    output.clear();
                    self.end_utterance();
                    return Err(EngineError::Generation(GenerationError::new(
                        "cert codec produced unexpected sample count",
                    )));
                }
                checkpoint()
            }
            Err(CertCodecErr::Engine(err)) => {
                output.clear();
                self.end_utterance();
                Err(err)
            }
            Err(CertCodecErr::Codec(err)) => {
                output.clear();
                self.end_utterance();
                Err(EngineError::Generation(GenerationError::new(format!(
                    "cert codec decode error: {err:?}"
                ))))
            }
        }
    }

    fn end_utterance(&mut self) {
        self.state = None;
        self.codes_i32.clear();
    }
}

/// Runs one or more concurrent streams through [`ftts_core::LivePcmSession`] under a caller-owned
/// bounded [`HostWorkerPool`] + [`WorkerGrant`], optional real CPU contention, and selectable
/// backpressure mode.
///
/// The worker pool is shut down and joined before returning so `orphan_workers == 0` is strictly
/// verifiable from the returned [`WorkerAccounting`].
///
/// # Errors
///
/// Returns [`DriverError`] on invalid worker grant, engine admission failure, or configuration
/// error.
pub fn run_concurrent_paragraphs(
    model: &LoadedCertModel,
    specs: &[ConcurrentStreamSpec],
    worker_grant: usize,
    contender_threads: usize,
    backpressure_mode: BackpressureMode,
    model_load_time: Duration,
) -> Result<ConcurrentRunReport, DriverError> {
    let grant = WorkerGrant::new(worker_grant)
        .map_err(|e| DriverError::InvalidConfiguration(format!("invalid worker grant: {e}")))?;
    if specs.is_empty() {
        return Err(DriverError::InvalidConfiguration(
            "specs must contain at least one stream".to_owned(),
        ));
    }

    let pool = HostWorkerPool::with_config(
        worker_grant,
        HostWorkerConfig {
            apply_qos: false,
            spin_window: Duration::ZERO,
            stack_size_bytes: 8 * 1024 * 1024,
            name_prefix: format!("ftts-cert-w{worker_grant}"),
        },
    )
    .map_err(|e| DriverError::InvalidConfiguration(format!("cannot create worker pool: {e}")))?;

    let contention = CpuContentionLoad::start(contender_threads);
    let max_frames = specs.iter().map(|s| s.max_frames).max().unwrap_or(1);

    let engine = TtsEngine::new(EngineConfig {
        stream_queue_capacity: 8,
        synthesis_stage_budget: Duration::from_secs(120),
        synthesis_frame_budget: Duration::from_secs(30),
        enroll_stage_budget: Duration::from_secs(30),
        admission: AdmissionPolicy {
            budget_bytes: 2 * 1024 * 1024 * 1024,
            max_new_tokens: max_frames,
            heuristic_eos_backstop: false,
            kv_dtype: ftts_core::admission::KvDtype::F32,
            ring_buffer_bytes: 0,
            weights_resident_bytes: model.artifact_bytes,
        },
        text_stall_timeout: Duration::from_secs(60),
    })
    .map_err(|e| DriverError::Engine(e.to_string()))?;

    let micro_layers = model.micro_layer_weights();
    let micro_heads = model.micro_head_slices();
    let pt_layers = model.codec_pt_layers();

    let batch_start = Instant::now();
    let mut stream_meta: BTreeMap<StreamId, usize> = BTreeMap::new();
    let mut stream_cancels: BTreeMap<StreamId, CancellationToken> = BTreeMap::new();
    let mut stream_pcm: BTreeMap<StreamId, Vec<f32>> = BTreeMap::new();
    let mut stream_packets_accepted: BTreeMap<StreamId, u64> = BTreeMap::new();
    let mut slow_next_ready: BTreeMap<StreamId, Instant> = BTreeMap::new();
    let mut outcomes_by_idx: Vec<Option<ConcurrentStreamOutcome>> = vec![None; specs.len()];

    let run_result: Result<(), DriverError> = team::with_scoped_executor(&pool, grant, || {
        let mut session = engine
            .live_pcm_session(BatchSchedulerConfig {
                policy: BatchingPolicy::Throughput {
                    max_batch_size: specs.len(),
                    queue_delay: Duration::ZERO,
                },
                max_admitted_streams: specs.len(),
                quantum_slice: Duration::from_micros(250),
            })
            .map_err(|e| DriverError::Engine(e.to_string()))?;

        let enqueued_at = Instant::now();
        for (idx, spec) in specs.iter().enumerate() {
            let prepared = model.prepare_text(&spec.text)?;
            let xvector = deterministic_speaker_xvector(spec.voice_seed);
            let speaker = model.project_speaker(&xvector);
            let header = PromptHeader {
                language: SynthesisLanguage::English,
                role: vec![
                    vec![0.15; CERT_HIDDEN],
                    vec![0.10; CERT_HIDDEN],
                    vec![0.05; CERT_HIDDEN],
                ],
                codec_prefill: vec![vec![0.20; CERT_HIDDEN], speaker, vec![0.10; CERT_HIDDEN]],
                tts_bos: vec![0.25; CERT_HIDDEN],
                tts_pad: vec![0.05; CERT_HIDDEN],
            };
            let gen_cfg = QwenGeneratorConfig {
                talker_config: model.talker_config,
                talker_weights: model.talker_weights(),
                text: model.text_weights(),
                cold_rows: None,
                feedback: model.feedback_tables(),
                microdecoder_config: model.micro_config,
                microdecoder_weights: model.micro_weights(&micro_layers, &micro_heads),
                prompt_mode: PromptMode {
                    clone_mode: CloneMode::XVector,
                    non_streaming_mode: false,
                },
                header,
                tts_eos: vec![0.30; CERT_HIDDEN],
                reference: None,
                sampling_mode: SamplingMode::CanonicalGreedy,
                seed: 42 + (idx as u64),
            };
            let generator = QwenGenerator::new_with_prepared_int8(
                gen_cfg,
                model.prepared_int8.as_ref().map(Arc::clone),
            );
            let decoder = CertCodecStreamingDecoder::new(model, &pt_layers);
            let cancel = CancellationToken::new();
            let id = session
                .admit_scheduled(
                    LivePcmRequest {
                        prepared,
                        generator,
                        decoder,
                        cancellation: cancel.clone(),
                        packet_frames: spec.packet_frames,
                        start_mode: UtteranceStart::Fresh,
                    },
                    enqueued_at,
                    spec.initial_packet_frames,
                )
                .map_err(|e| DriverError::Engine(e.to_string()))?;
            stream_meta.insert(id, idx);
            stream_cancels.insert(id, cancel);
            stream_pcm.insert(id, Vec::new());
            stream_packets_accepted.insert(id, 0);
        }

        while !session.is_empty() {
            let mut stepped_any_delivery = false;
            let completed = session
                .step_with_backpressure(|id, pcm, _frames| {
                    let idx = stream_meta[&id];
                    let spec = &specs[idx];
                    if let Some(interval) = spec.slow_consumer_interval {
                        match backpressure_mode {
                            BackpressureMode::BlockingLegacy => {
                                // Legacy blocking consumer stalls the shared cohort thread.
                                std::thread::sleep(interval);
                            }
                            BackpressureMode::NonBlockingIsolated => {
                                let now = Instant::now();
                                if let Some(&ready_at) = slow_next_ready.get(&id)
                                    && now < ready_at
                                {
                                    return Ok(LivePcmDeliveryOutcome::Backpressured);
                                }
                                slow_next_ready.insert(id, now + interval);
                            }
                        }
                    }
                    stepped_any_delivery = true;
                    stream_pcm
                        .get_mut(&id)
                        .expect("stream pcm")
                        .extend_from_slice(pcm);
                    let count_slot = stream_packets_accepted.get_mut(&id).expect("pkt count");
                    *count_slot += 1;
                    if let Some(cancel_at) = spec.cancel_after_packets
                        && *count_slot >= cancel_at
                    {
                        stream_cancels[&id].cancel();
                    }
                    Ok(LivePcmDeliveryOutcome::Accepted)
                })
                .map_err(|e| DriverError::Engine(e.to_string()))?;

            for item in completed {
                let id = item.completion.stream_id;
                let idx = stream_meta[&id];
                let spec = &specs[idx];
                let pcm = stream_pcm.remove(&id).unwrap_or_default();
                let pcm_hash = pcm_f32_sha256(&pcm);
                let (completed_ok, cancelled, error_message) = match &item.completion.result {
                    Ok(_) => (true, false, None),
                    Err(EngineError::Cancelled) => (false, true, Some("cancelled".to_owned())),
                    Err(err) => (false, false, Some(err.to_string())),
                };
                outcomes_by_idx[idx] = Some(ConcurrentStreamOutcome {
                    label: spec.label.clone(),
                    stream_id: id,
                    completed_ok,
                    cancelled,
                    error_message,
                    packet_count: item.completion.packet_count,
                    sample_count: item.completion.sample_count,
                    expected_samples_if_complete: (spec.max_frames as usize) * SAMPLES_PER_FRAME,
                    pcm_sha256: pcm_hash,
                    pcm,
                    telemetry: item.telemetry,
                    is_slow_consumer: spec.slow_consumer_interval.is_some(),
                    planned_cancel: spec.cancel_after_packets.is_some(),
                });
            }

            // If ONLY backpressured slow consumers remain active, sleep briefly until the
            // earliest consumer drain slot opens so we do not busy-spin CPU while waiting.
            if !session.is_empty()
                && !stepped_any_delivery
                && session.backpressured_stream_count() == session.stream_count()
            {
                let now = Instant::now();
                if let Some(wait) = slow_next_ready
                    .iter()
                    .filter(|(id, _)| session.stream_status(**id).is_some())
                    .filter_map(|(_, &ready_at)| ready_at.checked_duration_since(now))
                    .min()
                {
                    std::thread::sleep(wait.min(Duration::from_millis(5)));
                }
            }
        }
        Ok(())
    });

    let total_batch_wall_time = batch_start.elapsed();
    let _joined_contenders = contention.stop_and_join();
    pool.shutdown();
    let worker_accounting = pool.accounting();
    run_result?;

    let streams: Vec<ConcurrentStreamOutcome> = outcomes_by_idx
        .into_iter()
        .map(|slot| slot.expect("every admitted stream retired"))
        .collect();

    let ttfa_samples: Vec<f64> = streams
        .iter()
        .filter_map(|s| {
            s.telemetry
                .first_audio_latency
                .map(|d| (d + model_load_time).as_secs_f64() * 1000.0)
        })
        .collect();
    let first_audio_distribution_ms = LatencyDistributionMs::from_samples(&ttfa_samples);
    let total_samples: u64 = streams.iter().map(|s| s.sample_count).sum();
    let total_audio_duration =
        Duration::from_secs_f64(total_samples as f64 / f64::from(SAMPLE_RATE_HZ));
    let total_wall_with_load = total_batch_wall_time + model_load_time;
    let aggregate_rtf = if total_audio_duration.as_secs_f64() > 0.0 {
        Some(total_wall_with_load.as_secs_f64() / total_audio_duration.as_secs_f64())
    } else {
        None
    };
    let healthy_peer_underruns: u64 = streams
        .iter()
        .filter(|s| !s.is_slow_consumer)
        .map(|s| s.telemetry.underrun_count)
        .sum();
    let total_underruns: u64 = streams.iter().map(|s| s.telemetry.underrun_count).sum();
    let max_peer_stall_ms = streams
        .iter()
        .filter(|s| !s.is_slow_consumer)
        .map(|s| s.telemetry.max_underrun_stall.as_secs_f64() * 1000.0)
        .fold(0.0_f64, f64::max);
    let orphan_workers = worker_accounting
        .spawned_workers
        .saturating_sub(worker_accounting.joined_workers);
    let worker_budget_respected = worker_accounting.peak_active_workers <= worker_grant
        && worker_accounting.active_workers == 0
        && orphan_workers == 0;

    Ok(ConcurrentRunReport {
        route: model.route,
        int8_tier: model.int8_tier,
        backpressure_mode,
        worker_grant,
        contender_threads,
        model_load_time,
        total_batch_wall_time: total_wall_with_load,
        total_audio_duration,
        aggregate_rtf,
        first_audio_distribution_ms,
        healthy_peer_underruns,
        total_underruns,
        max_peer_stall_ms,
        worker_accounting,
        orphan_workers,
        worker_budget_respected,
        memory: read_process_memory(),
        model_artifact_bytes: model.artifact_bytes,
        streams,
    })
}

/// Writes a self-contained deterministic certification-scale `.fttsq` model artifact to `path`
/// and returns its verified `(PinnedDigest, byte_len)`.
///
/// # Errors
///
/// Returns [`DriverError`] on filesystem or serialization failure.
pub fn write_pinned_cert_model_fixture(
    path: &Path,
    seed: u64,
) -> Result<(PinnedDigest, u64), DriverError> {
    let mut state = seed ^ 0xA170_C317_2026_u64;
    let mut gen_vec = |len: usize, scale: f32| -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            out.push((u * 2.0 - 1.0) * scale);
        }
        out
    };

    let source_sha256 = hex_digest(&format!("cert-qwen-audit17-seed-{seed}").into_bytes());
    let mut writer = FttsqWriter::new(PINNED_CERT_MODEL_FAMILY, source_sha256)
        .license_notice(
            "Apache-2.0 synthetic Qwen3-TTS certification fixture for FrankenOS audit #17",
        )
        .model_config(json!({
            "architecture": PINNED_CERT_MODEL_FAMILY,
            "talker_layers": TALKER_LAYER_COUNT,
            "hidden_size": CERT_HIDDEN,
            "intermediate_size": CERT_INTERMEDIATE,
            "codec_groups": CODEC_GROUPS,
            "sample_rate_hz": SAMPLE_RATE_HZ,
        }));
    let mut hot_payload = Vec::<u8>::new();
    let mut hot_tensors = Vec::<TensorEntry>::new();
    let push_tensor = |payload: &mut Vec<u8>,
                       tensors: &mut Vec<TensorEntry>,
                       name: &str,
                       shape: Vec<usize>,
                       values: &[f32]| {
        let offset = payload.len() as u64;
        for &v in values {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let length = (values.len() * 4) as u64;
        tensors.push(TensorEntry {
            name: name.to_owned(),
            section: "hot_cert_weights".to_owned(),
            offset,
            length,
            dtype: StoredDtype::F32,
            shape: shape.into_iter().map(|d| d as u64).collect(),
            scales: None,
        });
    };

    let q_width = CERT_Q_HEADS * CERT_HEAD_DIM;
    let kv_width = CERT_KV_HEADS * CERT_HEAD_DIM;

    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.talker.norm",
        vec![CERT_HIDDEN],
        &[1.0_f32; CERT_HIDDEN],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.talker.q",
        vec![q_width, CERT_HIDDEN],
        &gen_vec(q_width * CERT_HIDDEN, 0.04),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.talker.kv",
        vec![kv_width, CERT_HIDDEN],
        &gen_vec(kv_width * CERT_HIDDEN, 0.04),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.talker.head_norm",
        vec![CERT_HEAD_DIM],
        &[1.0_f32; CERT_HEAD_DIM],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.talker.o",
        vec![CERT_HIDDEN, q_width],
        &gen_vec(CERT_HIDDEN * q_width, 0.04),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.talker.mlp",
        vec![CERT_INTERMEDIATE, CERT_HIDDEN],
        &gen_vec(CERT_INTERMEDIATE * CERT_HIDDEN, 0.03),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.talker.down",
        vec![CERT_HIDDEN, CERT_INTERMEDIATE],
        &gen_vec(CERT_HIDDEN * CERT_INTERMEDIATE, 0.03),
    );

    // Zero special/EOS rows (2048..3072) so their logit is identically 0.0 while the max over
    // 2,048 zero-mean speech rows (0..2048) is strictly positive for any non-zero hidden state,
    // ensuring utterances deterministically reach `max_frames` across all seeds and voices.
    let mut codec_head = gen_vec(PRIMARY_CODE_VOCAB_SIZE * CERT_HIDDEN, 0.05);
    for row in CODEBOOK_SIZE..PRIMARY_CODE_VOCAB_SIZE {
        for col in 0..CERT_HIDDEN {
            codec_head[row * CERT_HIDDEN + col] = 0.0;
        }
    }
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.talker.codec_head",
        vec![PRIMARY_CODE_VOCAB_SIZE, CERT_HIDDEN],
        &codec_head,
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.talker.speaker_proj",
        vec![CERT_HIDDEN, CERT_SPEAKER_DIM],
        &gen_vec(CERT_HIDDEN * CERT_SPEAKER_DIM, 0.05),
    );

    // Microdecoder tensors
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.micro.q",
        vec![q_width, CERT_HIDDEN],
        &gen_vec(q_width * CERT_HIDDEN, 0.04),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.micro.kv",
        vec![kv_width, CERT_HIDDEN],
        &gen_vec(kv_width * CERT_HIDDEN, 0.04),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.micro.o",
        vec![CERT_HIDDEN, q_width],
        &gen_vec(CERT_HIDDEN * q_width, 0.04),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.micro.mlp",
        vec![CERT_MICRO_INTERMEDIATE, CERT_HIDDEN],
        &gen_vec(CERT_MICRO_INTERMEDIATE * CERT_HIDDEN, 0.04),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.micro.down",
        vec![CERT_HIDDEN, CERT_MICRO_INTERMEDIATE],
        &gen_vec(CERT_HIDDEN * CERT_MICRO_INTERMEDIATE, 0.04),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.feedback.primary",
        vec![PRIMARY_CODE_VOCAB_SIZE, CERT_HIDDEN],
        &gen_vec(PRIMARY_CODE_VOCAB_SIZE * CERT_HIDDEN, 0.03),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.feedback.residual",
        vec![RESIDUAL_VOCAB, CERT_HIDDEN],
        &gen_vec(RESIDUAL_VOCAB * CERT_HIDDEN, 0.03),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.micro.residual_emb",
        vec![RESIDUAL_VOCAB, CERT_HIDDEN],
        &gen_vec(RESIDUAL_VOCAB * CERT_HIDDEN, 0.03),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.micro.head",
        vec![RESIDUAL_VOCAB, CERT_HIDDEN],
        &gen_vec(RESIDUAL_VOCAB * CERT_HIDDEN, 0.04),
    );

    // Text embedding & projection
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.text.table",
        vec![CERT_TEXT_VOCAB, CERT_TEXT_EMBED_WIDTH],
        &gen_vec(CERT_TEXT_VOCAB * CERT_TEXT_EMBED_WIDTH, 0.08),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.text.fc1",
        vec![CERT_HIDDEN, CERT_TEXT_EMBED_WIDTH],
        &gen_vec(CERT_HIDDEN * CERT_TEXT_EMBED_WIDTH, 0.06),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.text.fc1_bias",
        vec![CERT_HIDDEN],
        &[0.0_f32; CERT_HIDDEN],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.text.fc2",
        vec![CERT_HIDDEN, CERT_HIDDEN],
        &gen_vec(CERT_HIDDEN * CERT_HIDDEN, 0.05),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.text.fc2_bias",
        vec![CERT_HIDDEN],
        &[0.0_f32; CERT_HIDDEN],
    );

    // Streaming codec weights (full 24 kHz 1,920 samples/frame topology)
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.cb0",
        vec![CODEBOOK_SIZE, CERT_CODEC_QUANT_DIM],
        &gen_vec(CODEBOOK_SIZE * CERT_CODEC_QUANT_DIM, 0.15),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.cb_rest",
        vec![CODEBOOK_SIZE, CERT_CODEC_QUANT_DIM],
        &gen_vec(CODEBOOK_SIZE * CERT_CODEC_QUANT_DIM, 0.10),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.first_out_proj",
        vec![CERT_CODEC_LATENT_DIM, CERT_CODEC_QUANT_DIM],
        &gen_vec(CERT_CODEC_LATENT_DIM * CERT_CODEC_QUANT_DIM, 0.12),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.rest_out_proj",
        vec![CERT_CODEC_LATENT_DIM, CERT_CODEC_QUANT_DIM],
        &gen_vec(CERT_CODEC_LATENT_DIM * CERT_CODEC_QUANT_DIM, 0.12),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.pre_conv_w",
        vec![CERT_CODEC_LATENT_DIM, CERT_CODEC_LATENT_DIM, 3],
        &gen_vec(CERT_CODEC_LATENT_DIM * CERT_CODEC_LATENT_DIM * 3, 0.08),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.pre_conv_b",
        vec![CERT_CODEC_LATENT_DIM],
        &[0.0_f32; CERT_CODEC_LATENT_DIM],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.pt_in_proj",
        vec![CERT_CODEC_PT_HIDDEN, CERT_CODEC_LATENT_DIM],
        &gen_vec(CERT_CODEC_PT_HIDDEN * CERT_CODEC_LATENT_DIM, 0.10),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.pt_in_bias",
        vec![CERT_CODEC_PT_HIDDEN],
        &[0.0_f32; CERT_CODEC_PT_HIDDEN],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.pt_out_proj",
        vec![CERT_CODEC_LATENT_DIM, CERT_CODEC_PT_HIDDEN],
        &gen_vec(CERT_CODEC_LATENT_DIM * CERT_CODEC_PT_HIDDEN, 0.10),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.pt_out_bias",
        vec![CERT_CODEC_LATENT_DIM],
        &[0.0_f32; CERT_CODEC_LATENT_DIM],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.pt_final_norm",
        vec![CERT_CODEC_PT_HIDDEN],
        &[1.0_f32; CERT_CODEC_PT_HIDDEN],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.pt_layer_norm",
        vec![CERT_CODEC_PT_HIDDEN],
        &[1.0_f32; CERT_CODEC_PT_HIDDEN],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.pt_layer_proj",
        vec![CERT_CODEC_PT_HIDDEN, CERT_CODEC_PT_HIDDEN],
        &gen_vec(CERT_CODEC_PT_HIDDEN * CERT_CODEC_PT_HIDDEN, 0.10),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.pt_layer_scale",
        vec![CERT_CODEC_PT_HIDDEN],
        &[0.1_f32; CERT_CODEC_PT_HIDDEN],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.pt_layer_mlp",
        vec![CERT_CODEC_PT_INTERMEDIATE, CERT_CODEC_PT_HIDDEN],
        &gen_vec(CERT_CODEC_PT_INTERMEDIATE * CERT_CODEC_PT_HIDDEN, 0.08),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.up_t_w",
        vec![CERT_CODEC_LATENT_DIM, CERT_CODEC_LATENT_DIM, 2],
        &gen_vec(CERT_CODEC_LATENT_DIM * CERT_CODEC_LATENT_DIM * 2, 0.08),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.up_t_b",
        vec![CERT_CODEC_LATENT_DIM],
        &[0.0_f32; CERT_CODEC_LATENT_DIM],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.up_dw_w",
        vec![CERT_CODEC_LATENT_DIM, 1, 7],
        &gen_vec(CERT_CODEC_LATENT_DIM * 7, 0.08),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.up_dw_b",
        vec![CERT_CODEC_LATENT_DIM],
        &[0.0_f32; CERT_CODEC_LATENT_DIM],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.up_norm_w",
        vec![CERT_CODEC_LATENT_DIM],
        &[1.0_f32; CERT_CODEC_LATENT_DIM],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.up_norm_b",
        vec![CERT_CODEC_LATENT_DIM],
        &[0.0_f32; CERT_CODEC_LATENT_DIM],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.up_pw1_w",
        vec![CERT_CODEC_LATENT_DIM * 4, CERT_CODEC_LATENT_DIM],
        &gen_vec(CERT_CODEC_LATENT_DIM * 4 * CERT_CODEC_LATENT_DIM, 0.08),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.up_pw1_b",
        vec![CERT_CODEC_LATENT_DIM * 4],
        &[0.0_f32; CERT_CODEC_LATENT_DIM * 4],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.up_pw2_w",
        vec![CERT_CODEC_LATENT_DIM, CERT_CODEC_LATENT_DIM * 4],
        &gen_vec(CERT_CODEC_LATENT_DIM * CERT_CODEC_LATENT_DIM * 4, 0.08),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.up_pw2_b",
        vec![CERT_CODEC_LATENT_DIM],
        &[0.0_f32; CERT_CODEC_LATENT_DIM],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.up_gamma",
        vec![CERT_CODEC_LATENT_DIM],
        &[0.1_f32; CERT_CODEC_LATENT_DIM],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.dec_in_w",
        vec![1, CERT_CODEC_LATENT_DIM, 7],
        &gen_vec(CERT_CODEC_LATENT_DIM * 7, 0.15),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.dec_in_b",
        vec![1],
        &[0.02_f32],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.res_alpha",
        vec![1],
        &[0.0_f32],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.res_beta",
        vec![1],
        &[0.0_f32],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.res_c1_w",
        vec![1, 1, 7],
        &[0.05, 0.1, 0.15, 0.25, 0.15, 0.1, 0.05],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.res_c1_b",
        vec![1],
        &[0.01_f32],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.res_c2_w",
        vec![1, 1, 1],
        &[0.5_f32],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.res_c2_b",
        vec![1],
        &[0.0_f32],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.blk8_w",
        vec![1, 1, 16],
        &gen_vec(16, 0.25),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.blk5_w",
        vec![1, 1, 10],
        &gen_vec(10, 0.25),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.blk4_w",
        vec![1, 1, 8],
        &gen_vec(8, 0.25),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.blk3_w",
        vec![1, 1, 6],
        &gen_vec(6, 0.25),
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.fin_w",
        vec![1, 1, 7],
        &[0.05, 0.1, 0.2, 0.3, 0.2, 0.1, 0.05],
    );
    push_tensor(
        &mut hot_payload,
        &mut hot_tensors,
        "cert.codec.fin_b",
        vec![1],
        &[0.0_f32],
    );

    let (byte_to_char, _) = crate::tokenizer::byte_maps();
    let mut vocab = serde_json::Map::new();
    for (byte_val, ch) in byte_to_char.iter().enumerate() {
        vocab.insert(ch.to_string(), json!(byte_val as u32));
    }
    let tokenizer_meta = json!({
        "vocab_json": serde_json::Value::Object(vocab).to_string(),
        "merges_txt": "#version: 0.2\n",
        "tokenizer_config_json": "{\"added_tokens_decoder\":{}}",
    });
    writer = writer
        .section(
            "hot_cert_weights",
            AccessClass::HotRecurrentTalker,
            hot_payload,
        )
        .section(
            METADATA_TOKENIZER_SECTION,
            AccessClass::Metadata,
            serde_json::to_vec(&tokenizer_meta).expect("serialize tokenizer metadata"),
        );
    for entry in hot_tensors {
        writer = writer.tensor(entry);
    }

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| DriverError::ArtifactError(format!("create fixture dir failed: {e}")))?;
    }
    writer.write_to_path(path)?;
    let bytes = std::fs::read(path)
        .map_err(|e| DriverError::ArtifactError(format!("read cert .fttsq failed: {e}")))?;
    let digest = PinnedDigest::of_bytes(&bytes);
    let byte_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    Ok((digest, byte_len))
}

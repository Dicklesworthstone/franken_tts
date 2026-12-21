//! Shared model-store, admission-policy, and read-only mapping driver for speech synthesis.
//!
//! This module implements the FrankenOS UCR-18 driver boundary so a supervising inference service
//! can admit speech synthesis under a shared memory budget and control model lifetimes across
//! concurrent callers without ambient caches or background downloaders.
//!
//! # Security & Isolation Contract
//!
//! - **Caller-owned model store ([`SharedModelStore`])**: only artifacts explicitly registered by
//!   the caller with a pinned SHA-256 digest can be mapped. This module never reads ambient
//!   environment variables (`FTTS_MODEL_DIR`, `HOME`, `~/.cache`) and never invokes any network
//!   downloader.
//! - **Revocable admission grants ([`AdmissionGrant`] / [`AdmissionRevoker`])**: every mapping,
//!   voice binding, acoustic input preparation, and synthesis render is bound to an active grant
//!   carrying explicit read-only mapping, placement, overlap-charging, and budget policies.
//! - **Fail-closed tamper & revocation handling**: digest mismatches, malformed digests, policy
//!   violations, or withdrawn grants fail closed immediately without retaining any stale cache
//!   entry and without falling back to a local cache or download.
//! - **Private per-session voice & request state ([`SpeechSynthesisSession`])**: voice identity
//!   ([`BoundVoice`]) and prepared acoustic inputs ([`PreparedAcousticInput`]) are bound to one
//!   `(grant_id, session_id, model_identity)` tuple and cannot cross sessions or leak into the
//!   shared model store.
//! - **Accurate residency through quiescence**: resident bytes are tracked under the caller's
//!   chosen [`OverlapChargingPolicy`] ([`OverlapChargingPolicy::SharedOncePerPinnedArtifact`] or
//!   [`OverlapChargingPolicy::ChargePerMapping`]) until the final active lease drops.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ftts_artifacts::fttsq::{
    AccessClass, FttsqError, FttsqWriter, MappedFttsq, PageAdviceApplication, StoredDtype,
    TensorEntry,
};
use ftts_artifacts::sha256::hex_digest;
use ftts_artifacts::voice::parse_voice_features;
use ftts_core::admission::{AdmissionPlan, AdmissionPolicy, AdmissionRejection, KvDtype};
use ftts_core::audio::{MAX_CODEC_PACKET_FRAMES, SAMPLE_RATE_HZ, SAMPLES_PER_FRAME};
use ftts_core::{
    CancellationToken, CodecDecoder, EngineConfig, EngineError, GenerationError,
    NormalizationOptions, PcmSynthesisResult, PreparedText, SynthesisEvent, SynthesisLanguage,
    SynthesisObserver, SynthesisRequest, TextPreparationError, TextPreparer, TtsEngine,
};
use serde_json::json;

use crate::checkpoint::{
    CODE_GROUP_COUNT, CheckpointError, CodecCheckpoint, HotElision, TALKER_HIDDEN,
    TALKER_LAYER_COUNT, TalkerCheckpoint, TextEmbeddingTable,
};
use crate::codec::{
    CODEBOOK_SIZE, CODEC_GROUPS, CausalConvWeights, CausalTransposeConvWeights, CodecConfig,
    CodecConvNextWeights, CodecDecoderBlockWeights, CodecDecoderWeights, CodecError,
    CodecPreTransformerWeights, CodecResidualUnitWeights, CodecStreamingState,
    CodecTransformerLayerWeights, CodecUpsampleStageWeights, MaterializedCodebook,
    SplitResidualVectorQuantizer,
};
use crate::generate::{
    FeedbackResidual, FeedbackTables, QwenGenerator, QwenGeneratorConfig, TextEmbeddingWeights,
};
use crate::microdecoder::{
    LayerWeights as MicroLayerWeights, MicrodecoderConfig, MicrodecoderWeights, RESIDUAL_DEPTHS,
    RESIDUAL_VOCAB, ResidualEmbeddings,
};
use crate::prompt::{CloneMode, HiddenState, PromptHeader, PromptMode};
use crate::sampler::SamplingMode;
use crate::streaming::{CodecConditioning, QwenStreamingDecoder};
use crate::talker::{PRIMARY_CODE_VOCAB_SIZE, TalkerConfig, TalkerLayerWeights, TalkerWeights};
use crate::tokenizer::{QwenTokenizer, TokenizerFiles, TokenizerRegex};

/// Model family tag for the full pinned Qwen3-TTS 0.6B Base `.fttsq` container.
pub const FULL_QWEN_06B_MODEL_FAMILY: &str = "qwen3-tts-12hz-0.6b-base";

/// Model family tag for the self-contained miniature Qwen3-TTS `.fttsq` fixture used in
/// hermetic UCR-18 parity, admission, and consumer verification suites.
pub const PINNED_MINI_MODEL_FAMILY: &str = "qwen3-tts-12hz-mini-ucr18";

/// Embedded tokenizer metadata section name inside self-contained `.fttsq` artifacts.
pub const METADATA_TOKENIZER_SECTION: &str = "metadata_tokenizer";

const MINI_HIDDEN: usize = 8;
const MINI_EMBED_WIDTH: usize = 8;
const MINI_VOCAB_ROWS: usize = 264;
const MINI_INTERMEDIATE: usize = 4;
const MINI_HEAD_DIM: usize = 4;
const MINI_Q_HEADS: usize = 2;
const MINI_KV_HEADS: usize = 1;
const MINI_MICRO_LAYERS: usize = 2;
const MINI_MICRO_Q_HEADS: usize = 4;
const MINI_MICRO_KV_HEADS: usize = 2;
const MINI_MICRO_INTERMEDIATE: usize = 16;
const MINI_CODEC_CODEBOOK_DIM: usize = 2;
const MINI_CODEC_LATENT_DIM: usize = 2;
const MINI_CODEC_WINDOW: usize = 4;

// ---------------------------------------------------------------------------
// Identity, Digest, and Policy Types
// ---------------------------------------------------------------------------

/// Caller-owned model-store identifier.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelStoreId(String);

impl ModelStoreId {
    /// Validate and construct a non-empty store identifier.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::InvalidConfiguration`] if `id` is empty or whitespace-only.
    pub fn new(id: impl Into<String>) -> Result<Self, DriverError> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err(DriverError::InvalidConfiguration(
                "model store id must not be empty".to_owned(),
            ));
        }
        Ok(Self(id))
    }

    /// Borrow the identifier string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ModelStoreId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Logical artifact identifier within a [`SharedModelStore`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArtifactId(String);

impl ArtifactId {
    /// Validate and construct a non-empty artifact identifier.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::InvalidConfiguration`] if `id` is empty or whitespace-only.
    pub fn new(id: impl Into<String>) -> Result<Self, DriverError> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err(DriverError::InvalidConfiguration(
                "artifact id must not be empty".to_owned(),
            ));
        }
        Ok(Self(id))
    }

    /// Borrow the identifier string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ArtifactId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Validated 64-character lowercase SHA-256 hex digest pinning immutable artifact bytes.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PinnedDigest(String);

impl PinnedDigest {
    /// Parse a 64-character lowercase hexadecimal SHA-256 digest.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::InvalidDigest`] for any non-64-char or non-lowercase-hex input.
    pub fn parse(hex: impl Into<String>) -> Result<Self, DriverError> {
        let hex = hex.into();
        if hex.len() != 64 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return Err(DriverError::InvalidDigest(
                "pinned digest must be 64 lowercase hexadecimal SHA-256 characters".to_owned(),
            ));
        }
        Ok(Self(hex))
    }

    /// Compute a [`PinnedDigest`] over raw bytes.
    #[must_use]
    pub fn of_bytes(bytes: &[u8]) -> Self {
        Self(hex_digest(bytes))
    }

    /// Borrow the 64-character hex string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for PinnedDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Complete caller-owned model identity pinning store, artifact, and content digest.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelIdentity {
    pub store_id: ModelStoreId,
    pub artifact_id: ArtifactId,
    pub digest: PinnedDigest,
}

impl ModelIdentity {
    /// Construct a complete model identity.
    #[must_use]
    pub const fn new(
        store_id: ModelStoreId,
        artifact_id: ArtifactId,
        digest: PinnedDigest,
    ) -> Self {
        Self {
            store_id,
            artifact_id,
            digest,
        }
    }
}

/// Memory-mapping access policy.
///
/// Only [`MappingAccessMode::ReadOnly`] is permitted by the speech synthesis driver.
/// [`MappingAccessMode::ReadWrite`] exists so callers and negative tests can verify that writable
/// mapping requests fail closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MappingAccessMode {
    /// Immutable `PROT_READ` mapping.
    ReadOnly,
    /// Writable mapping — explicitly refused by the driver.
    ReadWrite,
}

impl MappingAccessMode {
    /// Stable machine-readable policy label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "read_only",
            Self::ReadWrite => "read_write",
        }
    }
}

/// Page prefetching policy applied when mapping a pinned `.fttsq` artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PrefetchPolicy {
    /// Honor the artifact's `AccessClass` plan (`MADV_WILLNEED` for hot, `MADV_RANDOM` for cold).
    RespectAccessClass,
    /// Never issue `MADV_WILLNEED`; keep hot sections lazy/on-demand and cold sections random.
    OnDemandOnly,
}

impl PrefetchPolicy {
    /// Stable machine-readable policy label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RespectAccessClass => "respect_access_class",
            Self::OnDemandOnly => "on_demand_only",
        }
    }

    #[must_use]
    const fn allows_prefetch(self) -> bool {
        matches!(self, Self::RespectAccessClass)
    }
}

/// Memory placement domain required and audited by the admission grant.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PlacementPolicy {
    /// Default host placement.
    HostDefault,
    /// Explicit NUMA node affinity/placement domain.
    NumaNode(u32),
    /// Caller-named shared memory pool placement domain.
    SharedPool(String),
}

impl PlacementPolicy {
    /// Stable machine-readable placement description.
    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Self::HostDefault => "host_default".to_owned(),
            Self::NumaNode(node) => format!("numa_node:{node}"),
            Self::SharedPool(pool) => format!("shared_pool:{pool}"),
        }
    }
}

/// Policy governing how overlapping active mappings of the same pinned artifact are charged
/// against [`SharedModelStore`]'s resident-byte budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OverlapChargingPolicy {
    /// Overlapping leases for the same `(ModelIdentity, PrefetchPolicy, PlacementPolicy)` share
    /// one read-only mapping and charge its byte size ONCE until the last lease drops.
    SharedOncePerPinnedArtifact,
    /// Every overlapping lease charges the artifact's full byte size independently against the
    /// shared resident budget, even when sharing the underlying immutable pages.
    ChargePerMapping,
}

impl OverlapChargingPolicy {
    /// Stable machine-readable policy label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SharedOncePerPinnedArtifact => "shared_once_per_pinned_artifact",
            Self::ChargePerMapping => "charge_per_mapping",
        }
    }
}

/// Complete read-only mapping and placement policy carried by an [`AdmissionGrant`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MappingPolicy {
    pub access: MappingAccessMode,
    pub prefetch: PrefetchPolicy,
    pub placement: PlacementPolicy,
    pub overlap_charging: OverlapChargingPolicy,
}

impl MappingPolicy {
    /// Read-only default policy using the caller's overlap charging mode.
    #[must_use]
    pub const fn read_only(overlap_charging: OverlapChargingPolicy) -> Self {
        Self {
            access: MappingAccessMode::ReadOnly,
            prefetch: PrefetchPolicy::OnDemandOnly,
            placement: PlacementPolicy::HostDefault,
            overlap_charging,
        }
    }
}

/// Explicit per-request synthesis budget carried by an [`AdmissionGrant`].
///
/// Never reads ambient environment variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SynthesisBudget {
    /// Maximum frames permitted per utterance.
    pub max_frames: u64,
    /// Whether the text-length heuristic EOS backstop is active.
    pub heuristic_eos_backstop: bool,
    /// Startup / prefill wall-time allowance.
    pub stage_budget: Duration,
    /// Per-frame wall-time allowance.
    pub frame_budget: Duration,
    /// Modeled peak memory ceiling passed to `ftts-core` admission.
    pub memory_budget_bytes: u64,
    /// Codec packet cadence (`1..=MAX_CODEC_PACKET_FRAMES`).
    pub packet_frames: usize,
    /// Sampling mode (`CanonicalGreedy` or `Production`).
    pub sampling_mode: SamplingMode,
    /// Deterministic seed for `Production` sampling.
    pub seed: u64,
}

impl Default for SynthesisBudget {
    fn default() -> Self {
        Self {
            max_frames: 64,
            heuristic_eos_backstop: false,
            stage_budget: Duration::from_secs(30),
            frame_budget: Duration::from_secs(10),
            memory_budget_bytes: 2 * 1024 * 1024 * 1024,
            packet_frames: 2,
            sampling_mode: SamplingMode::CanonicalGreedy,
            seed: 0,
        }
    }
}

impl SynthesisBudget {
    fn validate(&self) -> Result<(), DriverError> {
        if self.max_frames == 0 {
            return Err(DriverError::InvalidConfiguration(
                "synthesis budget max_frames must be greater than zero".to_owned(),
            ));
        }
        if self.stage_budget.is_zero() || self.frame_budget.is_zero() {
            return Err(DriverError::InvalidConfiguration(
                "synthesis stage and frame budgets must be greater than zero".to_owned(),
            ));
        }
        if self.packet_frames == 0 || self.packet_frames > MAX_CODEC_PACKET_FRAMES {
            return Err(DriverError::InvalidConfiguration(format!(
                "packet_frames must be in 1..={MAX_CODEC_PACKET_FRAMES}, got {}",
                self.packet_frames
            )));
        }
        if self.memory_budget_bytes == 0 {
            return Err(DriverError::InvalidConfiguration(
                "memory_budget_bytes must be greater than zero".to_owned(),
            ));
        }
        Ok(())
    }

    fn engine_config(&self, resident_weights_bytes: u64) -> EngineConfig {
        EngineConfig {
            stream_queue_capacity: 8,
            synthesis_stage_budget: self.stage_budget,
            synthesis_frame_budget: self.frame_budget,
            enroll_stage_budget: self.stage_budget,
            admission: AdmissionPolicy {
                budget_bytes: self.memory_budget_bytes,
                max_new_tokens: self.max_frames,
                heuristic_eos_backstop: self.heuristic_eos_backstop,
                kv_dtype: KvDtype::F32,
                ring_buffer_bytes: 0,
                weights_resident_bytes: resident_weights_bytes,
            },
            text_stall_timeout: Duration::from_secs(60),
        }
    }
}

/// Optional explicit tokenizer files for full 0.6B `.fttsq` artifacts that do not embed
/// [`METADATA_TOKENIZER_SECTION`]. Supplied directly by the caller — never read from ambient paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnedTokenizerFiles {
    pub vocab_json: String,
    pub merges_txt: String,
    pub tokenizer_config_json: String,
}

// ---------------------------------------------------------------------------
// Error Type
// ---------------------------------------------------------------------------

/// Typed fail-closed error returned by the UCR-18 shared-store speech driver.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DriverError {
    /// Invalid configuration or malformed argument supplied by caller.
    InvalidConfiguration(String),
    /// Pinned SHA-256 string was malformed.
    InvalidDigest(String),
    /// Requested artifact is not registered in the caller's [`SharedModelStore`].
    ArtifactNotRegistered {
        store_id: String,
        artifact_id: String,
    },
    /// Grant's `store_id` did not match the supplied [`SharedModelStore`].
    StoreIdentityMismatch { expected: String, actual: String },
    /// Mapping policy violated read-only or overlap-charging requirements.
    MappingPolicyViolation(String),
    /// Requested placement policy disagrees with the grant's allowed placement.
    PlacementPolicyViolation { allowed: String, requested: String },
    /// Admission was withdrawn before or during mapping, preparation, or rendering.
    AdmissionWithdrawn { grant_id: u64, reason: String },
    /// Resident or synthesis memory budget would be exceeded.
    BudgetExceeded {
        requested_bytes: u64,
        charged_bytes: u64,
        budget_bytes: u64,
    },
    /// Artifact bytes on disk or declared digest did not match the pinned SHA-256.
    DigestMismatch {
        artifact_id: String,
        expected: String,
        actual: String,
    },
    /// Underlying `.fttsq` artifact open/parse/verify failure.
    ArtifactError(String),
    /// Checkpoint or tokenizer hydration failure.
    HydrationError(String),
    /// Voice conditioning or `.ftvoice` payload was invalid.
    InvalidVoice(String),
    /// A [`BoundVoice`] or [`PreparedAcousticInput`] was used with the wrong grant, session, or
    /// model identity.
    GrantBindingMismatch {
        expected_grant_id: u64,
        actual_grant_id: u64,
        expected_session_id: u64,
        actual_session_id: u64,
    },
    /// Cooperative cancellation fired via [`CancellationToken`].
    Cancelled,
    /// Core `ftts-core` engine admission/budget/synthesis error.
    Engine(String),
    /// Caller-supplied PCM sink returned an error.
    SinkError(String),
}

impl fmt::Display for DriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfiguration(msg) => write!(f, "invalid driver configuration: {msg}"),
            Self::InvalidDigest(msg) => write!(f, "invalid pinned digest: {msg}"),
            Self::ArtifactNotRegistered {
                store_id,
                artifact_id,
            } => write!(
                f,
                "artifact `{artifact_id}` is not registered in model store `{store_id}` (no ambient cache or download fallback)"
            ),
            Self::StoreIdentityMismatch { expected, actual } => write!(
                f,
                "model store identity mismatch: grant targets `{expected}`, caller passed `{actual}`"
            ),
            Self::MappingPolicyViolation(msg) => write!(f, "mapping policy violation: {msg}"),
            Self::PlacementPolicyViolation { allowed, requested } => write!(
                f,
                "placement policy violation: grant allows `{allowed}`, requested `{requested}`"
            ),
            Self::AdmissionWithdrawn { grant_id, reason } => {
                write!(f, "admission grant {grant_id} withdrawn: {reason}")
            }
            Self::BudgetExceeded {
                requested_bytes,
                charged_bytes,
                budget_bytes,
            } => write!(
                f,
                "shared model store memory budget exceeded: requested +{requested_bytes} bytes with {charged_bytes} charged against {budget_bytes} budget"
            ),
            Self::DigestMismatch {
                artifact_id,
                expected,
                actual,
            } => write!(
                f,
                "pinned digest mismatch for `{artifact_id}`: expected {expected}, computed {actual}"
            ),
            Self::ArtifactError(msg) => write!(f, "artifact error: {msg}"),
            Self::HydrationError(msg) => write!(f, "hydration error: {msg}"),
            Self::InvalidVoice(msg) => write!(f, "invalid voice conditioning: {msg}"),
            Self::GrantBindingMismatch {
                expected_grant_id,
                actual_grant_id,
                expected_session_id,
                actual_session_id,
            } => write!(
                f,
                "grant/session binding mismatch: session ({expected_grant_id}/{expected_session_id}) rejected handle bound to ({actual_grant_id}/{actual_session_id})"
            ),
            Self::Cancelled => f.write_str("speech synthesis cancelled"),
            Self::Engine(msg) => write!(f, "engine error: {msg}"),
            Self::SinkError(msg) => write!(f, "PCM sink error: {msg}"),
        }
    }
}

impl std::error::Error for DriverError {}

impl From<FttsqError> for DriverError {
    fn from(error: FttsqError) -> Self {
        match error {
            FttsqError::MalformedPinnedDigest { detail } => Self::InvalidDigest(detail),
            FttsqError::ArtifactDigestMismatch { expected, actual } => Self::DigestMismatch {
                artifact_id: String::new(),
                expected,
                actual,
            },
            other => Self::ArtifactError(other.to_string()),
        }
    }
}

// ---------------------------------------------------------------------------
// Admission Grants & Shared Model Store
// ---------------------------------------------------------------------------

struct GrantState {
    grant_id: u64,
    model: ModelIdentity,
    revoked: AtomicBool,
    reason: Mutex<Option<String>>,
    store_inner: Arc<Mutex<StoreInner>>,
}

impl GrantState {
    fn check_active(&self) -> Result<(), DriverError> {
        if self.revoked.load(Ordering::Acquire) {
            let reason = self
                .reason
                .lock()
                .ok()
                .and_then(|guard| guard.clone())
                .unwrap_or_else(|| "admission withdrawn".to_owned());
            return Err(DriverError::AdmissionWithdrawn {
                grant_id: self.grant_id,
                reason,
            });
        }
        Ok(())
    }

    fn withdraw(&self, reason: impl Into<String>) {
        let reason_str = reason.into();
        if let Ok(mut guard) = self.reason.lock()
            && guard.is_none()
        {
            *guard = Some(reason_str);
        }
        let was_revoked = self.revoked.swap(true, Ordering::AcqRel);
        if let Ok(mut inner) = self.store_inner.lock() {
            if !was_revoked {
                inner.total_revocations = inner.total_revocations.saturating_add(1);
            }
            // Immediately evict any cached mapping entry for this model identity so no stale
            // cache entry survives admission withdrawal. Existing live leases retain their byte
            // accounting in `detached_leases` until they drop/quiesce.
            inner.evict_model_identity_cache(&self.model);
        }
    }
}

/// Caller-held revocation handle for an issued [`AdmissionGrant`].
#[derive(Clone)]
pub struct AdmissionRevoker {
    state: Arc<GrantState>,
}

impl AdmissionRevoker {
    /// Unique identifier of the governed grant.
    #[must_use]
    pub fn grant_id(&self) -> u64 {
        self.state.grant_id
    }

    /// Withdraw admission immediately and evict any cached mapping for this grant's model identity.
    pub fn withdraw(&self, reason: impl Into<String>) {
        self.state.withdraw(reason);
    }

    /// Whether admission has already been withdrawn.
    #[must_use]
    pub fn is_withdrawn(&self) -> bool {
        self.state.revoked.load(Ordering::Acquire)
    }
}

/// Request submitted to [`SharedModelStore::issue_grant`] to obtain a scoped admission grant.
#[derive(Clone, Debug)]
pub struct AdmissionGrantRequest {
    pub artifact_id: ArtifactId,
    pub digest: PinnedDigest,
    pub mapping_policy: MappingPolicy,
    pub allowed_placement: PlacementPolicy,
    pub max_resident_bytes: u64,
    pub synthesis_budget: SynthesisBudget,
}

/// Scoped, revocable admission grant binding a pinned model identity, mapping policy, placement,
/// memory ceiling, and synthesis budget.
#[derive(Clone)]
pub struct AdmissionGrant {
    state: Arc<GrantState>,
    mapping_policy: MappingPolicy,
    allowed_placement: PlacementPolicy,
    max_resident_bytes: u64,
    synthesis_budget: SynthesisBudget,
}

impl AdmissionGrant {
    /// Monotonic identifier of this admission grant.
    #[must_use]
    pub fn grant_id(&self) -> u64 {
        self.state.grant_id
    }

    /// Pinned model identity bound to this grant.
    #[must_use]
    pub fn model_identity(&self) -> &ModelIdentity {
        &self.state.model
    }

    /// Mapping and placement policy bound to this grant.
    #[must_use]
    pub const fn mapping_policy(&self) -> &MappingPolicy {
        &self.mapping_policy
    }

    /// Placement domain authorized by this grant.
    #[must_use]
    pub const fn allowed_placement(&self) -> &PlacementPolicy {
        &self.allowed_placement
    }

    /// Maximum resident mapping bytes allowed for this grant.
    #[must_use]
    pub const fn max_resident_bytes(&self) -> u64 {
        self.max_resident_bytes
    }

    /// Synthesis budget attached to this grant.
    #[must_use]
    pub const fn synthesis_budget(&self) -> SynthesisBudget {
        self.synthesis_budget
    }

    /// Check whether this grant is still active.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::AdmissionWithdrawn`] if revoked.
    pub fn check_active(&self) -> Result<(), DriverError> {
        self.state.check_active()
    }
}

/// Point-in-time accounting snapshot of a [`SharedModelStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoreAccounting {
    pub store_id: String,
    pub overlap_charging: OverlapChargingPolicy,
    pub total_budget_bytes: u64,
    pub charged_resident_bytes: u64,
    pub peak_charged_resident_bytes: u64,
    pub active_mappings: usize,
    pub cached_artifacts: usize,
    pub quiesced: bool,
    pub total_admissions_granted: u64,
    pub total_admissions_denied: u64,
    pub total_digest_mismatches: u64,
    pub total_revocations: u64,
    pub total_cancellations: u64,
}

#[derive(Clone)]
struct RegisteredArtifact {
    path: PathBuf,
    digest: PinnedDigest,
    tokenizer_override: Option<OwnedTokenizerFiles>,
}

type CacheKey = (ModelIdentity, PrefetchPolicy, PlacementPolicy);

struct ActiveMappingRecord {
    instance_id: u64,
    mapping: Arc<MappedFttsq>,
    byte_len: u64,
    active_leases: usize,
    charged_bytes: u64,
}

struct StoreInner {
    store_id: ModelStoreId,
    total_budget_bytes: u64,
    overlap_charging: OverlapChargingPolicy,
    registered: BTreeMap<ArtifactId, RegisteredArtifact>,
    /// Live verified mappings eligible for reuse by overlapping leases.
    /// Entries are removed immediately when `active_leases == 0` OR on revocation/tamper.
    cached_mappings: BTreeMap<CacheKey, ActiveMappingRecord>,
    /// Leases whose cache entry was evicted by revocation/tamper while still held by an active
    /// session, retained solely so `charged_resident_bytes` stays accurate until drop/quiescence.
    detached_leases: BTreeMap<u64, ActiveMappingRecord>,
    grants: BTreeMap<u64, Arc<GrantState>>,
    charged_resident_bytes: u64,
    peak_charged_resident_bytes: u64,
    active_mappings: usize,
    total_admissions_granted: u64,
    total_admissions_denied: u64,
    total_digest_mismatches: u64,
    total_revocations: u64,
    total_cancellations: u64,
    next_instance_id: u64,
}

impl StoreInner {
    fn evict_model_identity_cache(&mut self, identity: &ModelIdentity) {
        let keys: Vec<CacheKey> = self
            .cached_mappings
            .keys()
            .filter(|(id, _, _)| id == identity)
            .cloned()
            .collect();
        for key in keys {
            if let Some(record) = self.cached_mappings.remove(&key)
                && record.active_leases > 0
            {
                self.detached_leases.insert(record.instance_id, record);
            }
        }
    }

    fn evict_artifact_id_cache(&mut self, artifact_id: &ArtifactId) {
        let keys: Vec<CacheKey> = self
            .cached_mappings
            .keys()
            .filter(|(id, _, _)| &id.artifact_id == artifact_id)
            .cloned()
            .collect();
        for key in keys {
            if let Some(record) = self.cached_mappings.remove(&key)
                && record.active_leases > 0
            {
                self.detached_leases.insert(record.instance_id, record);
            }
        }
    }

    fn release_lease(&mut self, key: &CacheKey, instance_id: u64, personal_charge: u64) {
        self.active_mappings = self.active_mappings.saturating_sub(1);
        let in_cache = self
            .cached_mappings
            .get(key)
            .is_some_and(|rec| rec.instance_id == instance_id);
        if in_cache {
            let remove_entry = if let Some(record) = self.cached_mappings.get_mut(key) {
                record.active_leases = record.active_leases.saturating_sub(1);
                let release_bytes = match self.overlap_charging {
                    OverlapChargingPolicy::ChargePerMapping => personal_charge,
                    OverlapChargingPolicy::SharedOncePerPinnedArtifact => {
                        if record.active_leases == 0 {
                            record.charged_bytes
                        } else {
                            0
                        }
                    }
                };
                record.charged_bytes = record.charged_bytes.saturating_sub(release_bytes);
                self.charged_resident_bytes =
                    self.charged_resident_bytes.saturating_sub(release_bytes);
                record.active_leases == 0
            } else {
                false
            };
            if remove_entry {
                self.cached_mappings.remove(key);
            }
            return;
        }
        if let Some(record) = self.detached_leases.get_mut(&instance_id) {
            record.active_leases = record.active_leases.saturating_sub(1);
            let release_bytes = match self.overlap_charging {
                OverlapChargingPolicy::ChargePerMapping => personal_charge,
                OverlapChargingPolicy::SharedOncePerPinnedArtifact => {
                    if record.active_leases == 0 {
                        record.charged_bytes
                    } else {
                        0
                    }
                }
            };
            record.charged_bytes = record.charged_bytes.saturating_sub(release_bytes);
            self.charged_resident_bytes = self.charged_resident_bytes.saturating_sub(release_bytes);
            if record.active_leases == 0 {
                self.detached_leases.remove(&instance_id);
            }
        }
    }
}

/// Caller-owned shared model store governing pinned `.fttsq` artifacts, admission grants, and
/// resident-byte accounting across concurrent synthesis sessions.
#[derive(Clone)]
pub struct SharedModelStore {
    inner: Arc<Mutex<StoreInner>>,
}

static NEXT_GRANT_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_SESSION_ID: AtomicU64 = AtomicU64::new(1);

impl SharedModelStore {
    /// Create a caller-owned model store with an explicit resident budget and overlap charging
    /// policy.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::InvalidConfiguration`] if `total_budget_bytes == 0`.
    pub fn new(
        store_id: ModelStoreId,
        total_budget_bytes: u64,
        overlap_charging: OverlapChargingPolicy,
    ) -> Result<Self, DriverError> {
        if total_budget_bytes == 0 {
            return Err(DriverError::InvalidConfiguration(
                "shared model store total_budget_bytes must be greater than zero".to_owned(),
            ));
        }
        Ok(Self {
            inner: Arc::new(Mutex::new(StoreInner {
                store_id,
                total_budget_bytes,
                overlap_charging,
                registered: BTreeMap::new(),
                cached_mappings: BTreeMap::new(),
                detached_leases: BTreeMap::new(),
                grants: BTreeMap::new(),
                charged_resident_bytes: 0,
                peak_charged_resident_bytes: 0,
                active_mappings: 0,
                total_admissions_granted: 0,
                total_admissions_denied: 0,
                total_digest_mismatches: 0,
                total_revocations: 0,
                total_cancellations: 0,
                next_instance_id: 1,
            })),
        })
    }

    /// Store identifier.
    #[must_use]
    pub fn store_id(&self) -> ModelStoreId {
        self.inner
            .lock()
            .expect("store mutex not poisoned")
            .store_id
            .clone()
    }

    /// Configured overlap charging policy.
    #[must_use]
    pub fn overlap_charging(&self) -> OverlapChargingPolicy {
        self.inner
            .lock()
            .expect("store mutex not poisoned")
            .overlap_charging
    }

    /// Register a caller-owned pinned `.fttsq` artifact path and SHA-256 digest.
    ///
    /// Re-registering an existing `artifact_id` evicts any previously cached mapping for it.
    pub fn register_pinned_artifact(
        &self,
        artifact_id: ArtifactId,
        path: impl Into<PathBuf>,
        digest: PinnedDigest,
    ) {
        self.register_pinned_artifact_with_tokenizer(artifact_id, path, digest, None);
    }

    /// Register a pinned `.fttsq` artifact along with caller-owned tokenizer files (used for full
    /// 0.6B checkpoints that do not embed [`METADATA_TOKENIZER_SECTION`]).
    pub fn register_pinned_artifact_with_tokenizer(
        &self,
        artifact_id: ArtifactId,
        path: impl Into<PathBuf>,
        digest: PinnedDigest,
        tokenizer_override: Option<OwnedTokenizerFiles>,
    ) {
        let mut inner = self.inner.lock().expect("store mutex not poisoned");
        inner.evict_artifact_id_cache(&artifact_id);
        inner.registered.insert(
            artifact_id,
            RegisteredArtifact {
                path: path.into(),
                digest,
                tokenizer_override,
            },
        );
    }

    /// Issue a revocable [`AdmissionGrant`] and its paired [`AdmissionRevoker`].
    ///
    /// Validates read-only mapping access, placement agreement, overlap charging policy agreement,
    /// registered artifact existence, pinned digest match, and synthesis budget validity BEFORE
    /// granting admission.
    ///
    /// # Errors
    ///
    /// Fails closed on any policy, registration, digest, or budget violation without retaining
    /// any cache entry.
    pub fn issue_grant(
        &self,
        request: AdmissionGrantRequest,
    ) -> Result<(AdmissionGrant, AdmissionRevoker), DriverError> {
        request.synthesis_budget.validate()?;
        if request.max_resident_bytes == 0 {
            return Err(DriverError::InvalidConfiguration(
                "grant max_resident_bytes must be greater than zero".to_owned(),
            ));
        }

        let mut inner = self.inner.lock().expect("store mutex not poisoned");
        if request.mapping_policy.access != MappingAccessMode::ReadOnly {
            inner.total_admissions_denied = inner.total_admissions_denied.saturating_add(1);
            return Err(DriverError::MappingPolicyViolation(format!(
                "only read_only mappings are permitted, rejected `{}`",
                request.mapping_policy.access.as_str()
            )));
        }
        if request.mapping_policy.placement != request.allowed_placement {
            inner.total_admissions_denied = inner.total_admissions_denied.saturating_add(1);
            return Err(DriverError::PlacementPolicyViolation {
                allowed: request.allowed_placement.describe(),
                requested: request.mapping_policy.placement.describe(),
            });
        }
        if request.mapping_policy.overlap_charging != inner.overlap_charging {
            inner.total_admissions_denied = inner.total_admissions_denied.saturating_add(1);
            return Err(DriverError::MappingPolicyViolation(format!(
                "grant overlap policy `{}` disagrees with store policy `{}`",
                request.mapping_policy.overlap_charging.as_str(),
                inner.overlap_charging.as_str()
            )));
        }

        let Some(registered) = inner.registered.get(&request.artifact_id).cloned() else {
            inner.total_admissions_denied = inner.total_admissions_denied.saturating_add(1);
            return Err(DriverError::ArtifactNotRegistered {
                store_id: inner.store_id.as_str().to_owned(),
                artifact_id: request.artifact_id.as_str().to_owned(),
            });
        };

        if registered.digest != request.digest {
            inner.total_admissions_denied = inner.total_admissions_denied.saturating_add(1);
            inner.total_digest_mismatches = inner.total_digest_mismatches.saturating_add(1);
            inner.evict_artifact_id_cache(&request.artifact_id);
            return Err(DriverError::DigestMismatch {
                artifact_id: request.artifact_id.as_str().to_owned(),
                expected: registered.digest.as_str().to_owned(),
                actual: request.digest.as_str().to_owned(),
            });
        }

        let grant_id = NEXT_GRANT_ID.fetch_add(1, Ordering::Relaxed);
        let identity =
            ModelIdentity::new(inner.store_id.clone(), request.artifact_id, request.digest);
        let state = Arc::new(GrantState {
            grant_id,
            model: identity,
            revoked: AtomicBool::new(false),
            reason: Mutex::new(None),
            store_inner: Arc::clone(&self.inner),
        });
        inner.grants.insert(grant_id, Arc::clone(&state));
        inner.total_admissions_granted = inner.total_admissions_granted.saturating_add(1);

        let grant = AdmissionGrant {
            state: Arc::clone(&state),
            mapping_policy: request.mapping_policy,
            allowed_placement: request.allowed_placement,
            max_resident_bytes: request.max_resident_bytes,
            synthesis_budget: request.synthesis_budget,
        };
        let revoker = AdmissionRevoker { state };
        Ok((grant, revoker))
    }

    /// Withdraw an issued grant by `grant_id` and immediately evict any cached mapping entry.
    pub fn withdraw_grant(&self, grant_id: u64, reason: impl Into<String>) -> bool {
        let maybe_grant = self
            .inner
            .lock()
            .expect("store mutex not poisoned")
            .grants
            .get(&grant_id)
            .cloned();
        if let Some(grant) = maybe_grant {
            grant.withdraw(reason);
            true
        } else {
            false
        }
    }

    /// Snapshot current resident-byte, lease, cache, and quiescence accounting.
    #[must_use]
    pub fn accounting(&self) -> StoreAccounting {
        let inner = self.inner.lock().expect("store mutex not poisoned");
        StoreAccounting {
            store_id: inner.store_id.as_str().to_owned(),
            overlap_charging: inner.overlap_charging,
            total_budget_bytes: inner.total_budget_bytes,
            charged_resident_bytes: inner.charged_resident_bytes,
            peak_charged_resident_bytes: inner.peak_charged_resident_bytes,
            active_mappings: inner.active_mappings,
            cached_artifacts: inner.cached_mappings.len(),
            quiesced: inner.active_mappings == 0
                && inner.charged_resident_bytes == 0
                && inner.cached_mappings.is_empty()
                && inner.detached_leases.is_empty(),
            total_admissions_granted: inner.total_admissions_granted,
            total_admissions_denied: inner.total_admissions_denied,
            total_digest_mismatches: inner.total_digest_mismatches,
            total_revocations: inner.total_revocations,
            total_cancellations: inner.total_cancellations,
        }
    }

    fn acquire_lease(
        &self,
        grant: &AdmissionGrant,
        cancellation: &CancellationToken,
    ) -> Result<(PinnedMappingLease, Option<OwnedTokenizerFiles>), DriverError> {
        let record_cancel = || {
            let mut inner = self.inner.lock().expect("store mutex not poisoned");
            inner.total_cancellations = inner.total_cancellations.saturating_add(1);
        };
        if cancellation.is_cancelled() {
            record_cancel();
            return Err(DriverError::Cancelled);
        }
        if let Err(err) = grant.check_active() {
            let mut inner = self.inner.lock().expect("store mutex not poisoned");
            inner.total_admissions_denied = inner.total_admissions_denied.saturating_add(1);
            inner.evict_model_identity_cache(grant.model_identity());
            return Err(err);
        }
        if grant.mapping_policy.access != MappingAccessMode::ReadOnly {
            return Err(DriverError::MappingPolicyViolation(format!(
                "only read_only mappings are permitted, rejected `{}`",
                grant.mapping_policy.access.as_str()
            )));
        }
        if grant.mapping_policy.placement != grant.allowed_placement {
            return Err(DriverError::PlacementPolicyViolation {
                allowed: grant.allowed_placement.describe(),
                requested: grant.mapping_policy.placement.describe(),
            });
        }

        let cache_key: CacheKey = (
            grant.model_identity().clone(),
            grant.mapping_policy.prefetch,
            grant.mapping_policy.placement.clone(),
        );

        let registered = {
            let mut inner = self.inner.lock().expect("store mutex not poisoned");
            if grant.model_identity().store_id != inner.store_id {
                inner.total_admissions_denied = inner.total_admissions_denied.saturating_add(1);
                return Err(DriverError::StoreIdentityMismatch {
                    expected: grant.model_identity().store_id.as_str().to_owned(),
                    actual: inner.store_id.as_str().to_owned(),
                });
            }
            if grant.mapping_policy.overlap_charging != inner.overlap_charging {
                inner.total_admissions_denied = inner.total_admissions_denied.saturating_add(1);
                return Err(DriverError::MappingPolicyViolation(format!(
                    "grant overlap policy `{}` disagrees with store policy `{}`",
                    grant.mapping_policy.overlap_charging.as_str(),
                    inner.overlap_charging.as_str()
                )));
            }
            let Some(reg) = inner
                .registered
                .get(&grant.model_identity().artifact_id)
                .cloned()
            else {
                inner.total_admissions_denied = inner.total_admissions_denied.saturating_add(1);
                return Err(DriverError::ArtifactNotRegistered {
                    store_id: inner.store_id.as_str().to_owned(),
                    artifact_id: grant.model_identity().artifact_id.as_str().to_owned(),
                });
            };
            if reg.digest != grant.model_identity().digest {
                inner.total_admissions_denied = inner.total_admissions_denied.saturating_add(1);
                inner.total_digest_mismatches = inner.total_digest_mismatches.saturating_add(1);
                inner.evict_artifact_id_cache(&grant.model_identity().artifact_id);
                return Err(DriverError::DigestMismatch {
                    artifact_id: grant.model_identity().artifact_id.as_str().to_owned(),
                    expected: reg.digest.as_str().to_owned(),
                    actual: grant.model_identity().digest.as_str().to_owned(),
                });
            }

            // Fast path: reuse an already-verified live read-only mapping for overlapping leases.
            if let Some(existing_bytes) = inner.cached_mappings.get(&cache_key).map(|r| r.byte_len)
            {
                if existing_bytes > grant.max_resident_bytes {
                    inner.total_admissions_denied = inner.total_admissions_denied.saturating_add(1);
                    return Err(DriverError::BudgetExceeded {
                        requested_bytes: existing_bytes,
                        charged_bytes: inner.charged_resident_bytes,
                        budget_bytes: grant.max_resident_bytes,
                    });
                }
                let additional_charge = match inner.overlap_charging {
                    OverlapChargingPolicy::SharedOncePerPinnedArtifact => 0,
                    OverlapChargingPolicy::ChargePerMapping => existing_bytes,
                };
                let projected = inner
                    .charged_resident_bytes
                    .checked_add(additional_charge)
                    .ok_or(DriverError::BudgetExceeded {
                        requested_bytes: additional_charge,
                        charged_bytes: inner.charged_resident_bytes,
                        budget_bytes: inner.total_budget_bytes,
                    })?;
                if projected > inner.total_budget_bytes {
                    inner.total_admissions_denied = inner.total_admissions_denied.saturating_add(1);
                    return Err(DriverError::BudgetExceeded {
                        requested_bytes: additional_charge,
                        charged_bytes: inner.charged_resident_bytes,
                        budget_bytes: inner.total_budget_bytes,
                    });
                }
                let record = inner
                    .cached_mappings
                    .get_mut(&cache_key)
                    .expect("checked present");
                record.active_leases = record.active_leases.saturating_add(1);
                record.charged_bytes = record.charged_bytes.saturating_add(additional_charge);
                let mapping = Arc::clone(&record.mapping);
                let instance_id = record.instance_id;
                let byte_len = record.byte_len;
                inner.charged_resident_bytes = projected;
                inner.peak_charged_resident_bytes = inner
                    .peak_charged_resident_bytes
                    .max(inner.charged_resident_bytes);
                inner.active_mappings = inner.active_mappings.saturating_add(1);
                return Ok((
                    PinnedMappingLease {
                        store_inner: Arc::clone(&self.inner),
                        cache_key,
                        instance_id,
                        mapping,
                        byte_len,
                        personal_charge: additional_charge,
                    },
                    reg.tokenizer_override,
                ));
            }
            reg
        };

        // Pre-check file length before calling mmap so an obviously oversized file fails fast.
        let file_len = std::fs::metadata(&registered.path)
            .map_err(|error| {
                DriverError::ArtifactError(format!(
                    "cannot stat pinned artifact `{}`: {error}",
                    registered.path.display()
                ))
            })?
            .len();
        {
            let mut inner = self.inner.lock().expect("store mutex not poisoned");
            if file_len > grant.max_resident_bytes {
                inner.total_admissions_denied = inner.total_admissions_denied.saturating_add(1);
                return Err(DriverError::BudgetExceeded {
                    requested_bytes: file_len,
                    charged_bytes: inner.charged_resident_bytes,
                    budget_bytes: grant.max_resident_bytes,
                });
            }
            let projected = inner.charged_resident_bytes.checked_add(file_len).ok_or(
                DriverError::BudgetExceeded {
                    requested_bytes: file_len,
                    charged_bytes: inner.charged_resident_bytes,
                    budget_bytes: inner.total_budget_bytes,
                },
            )?;
            if projected > inner.total_budget_bytes {
                inner.total_admissions_denied = inner.total_admissions_denied.saturating_add(1);
                return Err(DriverError::BudgetExceeded {
                    requested_bytes: file_len,
                    charged_bytes: inner.charged_resident_bytes,
                    budget_bytes: inner.total_budget_bytes,
                });
            }
        }

        // Open read-only and verify BOTH section digests AND whole-file pinned SHA-256 while
        // cooperatively polling both cancellation and grant withdrawal.
        let checkpoint = || -> Result<(), DriverError> {
            if cancellation.is_cancelled() {
                return Err(DriverError::Cancelled);
            }
            grant.check_active()
        };
        let mapped = match MappedFttsq::open_pinned_with_checkpoint(
            &registered.path,
            grant.model_identity().digest.as_str(),
            grant.mapping_policy.prefetch.allows_prefetch(),
            &checkpoint,
        ) {
            Ok(mapped) => Arc::new(mapped),
            Err(error) => {
                let mut inner = self.inner.lock().expect("store mutex not poisoned");
                inner.evict_artifact_id_cache(&grant.model_identity().artifact_id);
                match &error {
                    DriverError::DigestMismatch { .. } => {
                        inner.total_digest_mismatches =
                            inner.total_digest_mismatches.saturating_add(1);
                        inner.total_admissions_denied =
                            inner.total_admissions_denied.saturating_add(1);
                    }
                    DriverError::Cancelled => {
                        inner.total_cancellations = inner.total_cancellations.saturating_add(1);
                    }
                    _ => {
                        inner.total_admissions_denied =
                            inner.total_admissions_denied.saturating_add(1);
                    }
                }
                let enriched = match error {
                    DriverError::DigestMismatch {
                        expected, actual, ..
                    } => DriverError::DigestMismatch {
                        artifact_id: grant.model_identity().artifact_id.as_str().to_owned(),
                        expected,
                        actual,
                    },
                    other => other,
                };
                return Err(enriched);
            }
        };

        let byte_len = u64::try_from(mapped.len()).unwrap_or(u64::MAX);

        // Final commit under store lock: re-check grant and cancellation before publishing.
        let mut inner = self.inner.lock().expect("store mutex not poisoned");
        if cancellation.is_cancelled() {
            inner.total_cancellations = inner.total_cancellations.saturating_add(1);
            return Err(DriverError::Cancelled);
        }
        if let Err(err) = grant.check_active() {
            inner.evict_model_identity_cache(grant.model_identity());
            inner.total_admissions_denied = inner.total_admissions_denied.saturating_add(1);
            return Err(err);
        }
        if byte_len > grant.max_resident_bytes {
            inner.total_admissions_denied = inner.total_admissions_denied.saturating_add(1);
            return Err(DriverError::BudgetExceeded {
                requested_bytes: byte_len,
                charged_bytes: inner.charged_resident_bytes,
                budget_bytes: grant.max_resident_bytes,
            });
        }

        // Handle a concurrent caller having already published the exact verified mapping.
        if let Some(existing_bytes) = inner.cached_mappings.get(&cache_key).map(|r| r.byte_len) {
            let additional_charge = match inner.overlap_charging {
                OverlapChargingPolicy::SharedOncePerPinnedArtifact => 0,
                OverlapChargingPolicy::ChargePerMapping => existing_bytes,
            };
            let projected = inner
                .charged_resident_bytes
                .checked_add(additional_charge)
                .ok_or(DriverError::BudgetExceeded {
                    requested_bytes: additional_charge,
                    charged_bytes: inner.charged_resident_bytes,
                    budget_bytes: inner.total_budget_bytes,
                })?;
            if projected > inner.total_budget_bytes {
                inner.total_admissions_denied = inner.total_admissions_denied.saturating_add(1);
                return Err(DriverError::BudgetExceeded {
                    requested_bytes: additional_charge,
                    charged_bytes: inner.charged_resident_bytes,
                    budget_bytes: inner.total_budget_bytes,
                });
            }
            let record = inner
                .cached_mappings
                .get_mut(&cache_key)
                .expect("checked present");
            record.active_leases = record.active_leases.saturating_add(1);
            record.charged_bytes = record.charged_bytes.saturating_add(additional_charge);
            let shared_mapping = Arc::clone(&record.mapping);
            let instance_id = record.instance_id;
            inner.charged_resident_bytes = projected;
            inner.peak_charged_resident_bytes = inner
                .peak_charged_resident_bytes
                .max(inner.charged_resident_bytes);
            inner.active_mappings = inner.active_mappings.saturating_add(1);
            return Ok((
                PinnedMappingLease {
                    store_inner: Arc::clone(&self.inner),
                    cache_key,
                    instance_id,
                    mapping: shared_mapping,
                    byte_len: existing_bytes,
                    personal_charge: additional_charge,
                },
                registered.tokenizer_override,
            ));
        }

        let projected = inner.charged_resident_bytes.checked_add(byte_len).ok_or(
            DriverError::BudgetExceeded {
                requested_bytes: byte_len,
                charged_bytes: inner.charged_resident_bytes,
                budget_bytes: inner.total_budget_bytes,
            },
        )?;
        if projected > inner.total_budget_bytes {
            inner.total_admissions_denied = inner.total_admissions_denied.saturating_add(1);
            return Err(DriverError::BudgetExceeded {
                requested_bytes: byte_len,
                charged_bytes: inner.charged_resident_bytes,
                budget_bytes: inner.total_budget_bytes,
            });
        }

        let instance_id = inner.next_instance_id;
        inner.next_instance_id = inner.next_instance_id.saturating_add(1);
        inner.charged_resident_bytes = projected;
        inner.peak_charged_resident_bytes = inner
            .peak_charged_resident_bytes
            .max(inner.charged_resident_bytes);
        inner.active_mappings = inner.active_mappings.saturating_add(1);
        inner.cached_mappings.insert(
            cache_key.clone(),
            ActiveMappingRecord {
                instance_id,
                mapping: Arc::clone(&mapped),
                byte_len,
                active_leases: 1,
                charged_bytes: byte_len,
            },
        );

        Ok((
            PinnedMappingLease {
                store_inner: Arc::clone(&self.inner),
                cache_key,
                instance_id,
                mapping: mapped,
                byte_len,
                personal_charge: byte_len,
            },
            registered.tokenizer_override,
        ))
    }
}

struct PinnedMappingLease {
    store_inner: Arc<Mutex<StoreInner>>,
    cache_key: CacheKey,
    instance_id: u64,
    mapping: Arc<MappedFttsq>,
    byte_len: u64,
    personal_charge: u64,
}

impl Drop for PinnedMappingLease {
    fn drop(&mut self) {
        if let Ok(mut inner) = self.store_inner.lock() {
            inner.release_lease(&self.cache_key, self.instance_id, self.personal_charge);
        }
    }
}

// ---------------------------------------------------------------------------
// Private Voice Identity, Acoustic Input, and In-Memory PCM Sink
// ---------------------------------------------------------------------------

/// Caller-owned voice conditioning source kept private to one synthesis session.
#[derive(Clone, Debug)]
pub enum VoiceConditioningInput {
    /// Raw finite 1,024-wide speaker x-vector (matching standard `.spk` embeddings).
    XVector(Vec<f32>),
    /// Serialized `.ftvoice` voice pack bytes parsed strictly via `ftts-artifacts`.
    VoicePackBytes(Vec<u8>),
}

/// Caller-owned private voice identity bound to a synthesis grant.
#[derive(Clone, Debug)]
pub struct VoiceIdentity {
    voice_id: String,
    conditioning: VoiceConditioningInput,
}

impl VoiceIdentity {
    /// Create a private voice identity backed by a 1,024-float speaker embedding.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::InvalidVoice`] if `voice_id` is empty or the vector has wrong width
    /// or non-finite elements.
    pub fn from_xvector(
        voice_id: impl Into<String>,
        embedding: Vec<f32>,
    ) -> Result<Self, DriverError> {
        let voice_id = voice_id.into();
        if voice_id.trim().is_empty() {
            return Err(DriverError::InvalidVoice(
                "voice_id must not be empty".to_owned(),
            ));
        }
        validate_speaker_vector(&embedding)?;
        Ok(Self {
            voice_id,
            conditioning: VoiceConditioningInput::XVector(embedding),
        })
    }

    /// Create a private voice identity from serialized `.ftvoice` voice-pack bytes.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::InvalidVoice`] if `voice_id` is empty or the pack bytes are invalid.
    pub fn from_voice_pack_bytes(
        voice_id: impl Into<String>,
        pack_bytes: Vec<u8>,
    ) -> Result<Self, DriverError> {
        let voice_id = voice_id.into();
        if voice_id.trim().is_empty() {
            return Err(DriverError::InvalidVoice(
                "voice_id must not be empty".to_owned(),
            ));
        }
        let features = parse_voice_features(&pack_bytes)
            .map_err(|error| DriverError::InvalidVoice(error.to_string()))?;
        validate_speaker_vector(&features.embedding)?;
        Ok(Self {
            voice_id,
            conditioning: VoiceConditioningInput::VoicePackBytes(pack_bytes),
        })
    }

    /// Private caller-assigned voice identifier.
    #[must_use]
    pub fn voice_id(&self) -> &str {
        &self.voice_id
    }

    fn resolve_xvector(&self) -> Result<Vec<f32>, DriverError> {
        match &self.conditioning {
            VoiceConditioningInput::XVector(vec) => {
                validate_speaker_vector(vec)?;
                Ok(vec.clone())
            }
            VoiceConditioningInput::VoicePackBytes(bytes) => {
                let features = parse_voice_features(bytes)
                    .map_err(|error| DriverError::InvalidVoice(error.to_string()))?;
                validate_speaker_vector(&features.embedding)?;
                Ok(features.embedding)
            }
        }
    }
}

fn validate_speaker_vector(embedding: &[f32]) -> Result<(), DriverError> {
    if embedding.len() != TALKER_HIDDEN {
        return Err(DriverError::InvalidVoice(format!(
            "speaker x-vector must have {TALKER_HIDDEN} elements, got {}",
            embedding.len()
        )));
    }
    if embedding.iter().any(|v| !v.is_finite()) {
        return Err(DriverError::InvalidVoice(
            "speaker x-vector contains non-finite values".to_owned(),
        ));
    }
    if embedding.iter().all(|&v| v == 0.0) {
        return Err(DriverError::InvalidVoice(
            "speaker x-vector must not be all zeros".to_owned(),
        ));
    }
    Ok(())
}

/// Private voice handle bound to a single `(grant_id, session_id, model_identity)` scope.
#[derive(Clone, Debug)]
pub struct BoundVoice {
    grant_id: u64,
    session_id: u64,
    model_identity: ModelIdentity,
    voice_id: String,
    speaker_xvector: Vec<f32>,
}

impl BoundVoice {
    /// Grant identifier this voice binding belongs to.
    #[must_use]
    pub const fn grant_id(&self) -> u64 {
        self.grant_id
    }

    /// Session identifier this voice binding belongs to.
    #[must_use]
    pub const fn session_id(&self) -> u64 {
        self.session_id
    }

    /// Pinned model identity this voice binding belongs to.
    #[must_use]
    pub const fn model_identity(&self) -> &ModelIdentity {
        &self.model_identity
    }

    /// Private voice identifier.
    #[must_use]
    pub fn voice_id(&self) -> &str {
        &self.voice_id
    }
}

/// Private prepared acoustic input bound to a single grant, session, model identity, and voice.
#[derive(Clone)]
pub struct PreparedAcousticInput {
    grant_id: u64,
    session_id: u64,
    model_identity: ModelIdentity,
    voice_id: String,
    request: SynthesisRequest,
    wrapped_prepared: PreparedText,
    header: PromptHeader,
    tts_eos: HiddenState,
    admission_plan: AdmissionPlan,
    /// Compact gathered cold text rows for full 0.6B checkpoints; unused for mini fixtures.
    full_text_table: Option<Arc<TextEmbeddingTable>>,
}

impl fmt::Debug for PreparedAcousticInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreparedAcousticInput")
            .field("grant_id", &self.grant_id)
            .field("session_id", &self.session_id)
            .field("model_identity", &self.model_identity)
            .field("voice_id", &self.voice_id)
            .field(
                "wrapped_token_count",
                &self.wrapped_prepared.token_ids.len(),
            )
            .field("admission_plan", &self.admission_plan)
            .finish()
    }
}

impl PreparedAcousticInput {
    /// Grant identifier this prepared input is bound to.
    #[must_use]
    pub const fn grant_id(&self) -> u64 {
        self.grant_id
    }

    /// Session identifier this prepared input is bound to.
    #[must_use]
    pub const fn session_id(&self) -> u64 {
        self.session_id
    }

    /// Voice identifier this prepared input is bound to.
    #[must_use]
    pub fn voice_id(&self) -> &str {
        &self.voice_id
    }

    /// Pre-verified `ftts-core` admission plan for this prepared input.
    #[must_use]
    pub const fn admission_plan(&self) -> AdmissionPlan {
        self.admission_plan
    }

    /// Wrapped prompt token count produced by the pinned tokenizer.
    #[must_use]
    pub fn wrapped_token_count(&self) -> usize {
        self.wrapped_prepared.token_ids.len()
    }
}

/// Caller-owned sink receiving bounded 24 kHz mono `f32` PCM packets during synthesis.
pub trait PcmSampleSink {
    /// Receive one decoded packet of finite 24 kHz mono `f32` samples.
    ///
    /// # Errors
    ///
    /// Returning `Err` aborts synthesis promptly without calling [`Self::finish`].
    fn push_packet(&mut self, samples: &[f32], frames: usize) -> Result<(), String>;

    /// Finalize a completed utterance. Never invoked if synthesis fails, cancels, or is revoked.
    ///
    /// # Errors
    ///
    /// Returning `Err` marks synthesis failed.
    fn finish(&mut self) -> Result<(), String> {
        Ok(())
    }
}

/// Built-in in-memory 24 kHz mono PCM sink with exact packet accounting and digest helpers.
#[derive(Clone, Debug, Default)]
pub struct InMemoryPcmSink {
    samples: Vec<f32>,
    packet_frames: Vec<usize>,
    finished: bool,
}

impl InMemoryPcmSink {
    /// Create an empty in-memory PCM sink.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Native sample rate in Hz (24,000 Hz).
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        SAMPLE_RATE_HZ
    }

    /// Collected mono `f32` samples.
    #[must_use]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// Frame counts delivered per packet, in arrival order.
    #[must_use]
    pub fn packet_frames(&self) -> &[usize] {
        &self.packet_frames
    }

    /// Whether [`PcmSampleSink::finish`] ran on a completed utterance.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.finished
    }

    /// Deterministic SHA-256 digest over the exact IEEE-754 little-endian `f32` sample bits.
    #[must_use]
    pub fn pcm_sha256(&self) -> String {
        pcm_f32_sha256(&self.samples)
    }
}

impl PcmSampleSink for InMemoryPcmSink {
    fn push_packet(&mut self, samples: &[f32], frames: usize) -> Result<(), String> {
        self.samples.extend_from_slice(samples);
        self.packet_frames.push(frames);
        Ok(())
    }

    fn finish(&mut self) -> Result<(), String> {
        self.finished = true;
        Ok(())
    }
}

/// Deterministic SHA-256 over IEEE-754 little-endian bits of `f32` PCM samples.
#[must_use]
pub fn pcm_f32_sha256(samples: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(samples.len().saturating_mul(4));
    for &sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    hex_digest(&bytes)
}

/// Structured outcome report from [`SpeechSynthesisSession::render_to_pcm_sink`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderReport {
    pub model_identity: ModelIdentity,
    pub grant_id: u64,
    pub session_id: u64,
    pub voice_id: String,
    pub placement: PlacementPolicy,
    pub overlap_charging: OverlapChargingPolicy,
    pub sample_rate_hz: u32,
    pub synthesis: PcmSynthesisResult,
    pub resident_bytes_during_render: u64,
    pub active_mappings_during_render: usize,
}

// ---------------------------------------------------------------------------
// Hydrated Weight Backends (Full 0.6B + Pinned Mini Qwen Fixture)
// ---------------------------------------------------------------------------

enum HydratedWeights {
    FullQwen06B {
        talker: Box<TalkerCheckpoint>,
        codec: Box<CodecCheckpoint>,
        tokenizer: QwenTokenizer,
    },
    PinnedMiniQwen {
        mini: Box<HydratedMiniQwen>,
        tokenizer: QwenTokenizer,
    },
}

struct HydratedMiniQwen {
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
    residual_feedback: Vec<Vec<f32>>,
    micro_residual_embeddings: Vec<Vec<f32>>,
    micro_heads: Vec<Vec<f32>>,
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
}

impl HydratedMiniQwen {
    fn from_mapped(
        artifact: &MappedFttsq,
        checkpoint: &dyn Fn() -> Result<(), DriverError>,
    ) -> Result<Self, DriverError> {
        checkpoint()?;
        let load_f32 = |name: &str| -> Result<Vec<f32>, DriverError> {
            checkpoint()?;
            let bytes = artifact.tensor_bytes(name).map_err(|e| {
                DriverError::HydrationError(format!("missing tensor `{name}`: {e}"))
            })?;
            if bytes.len() % 4 != 0 {
                return Err(DriverError::HydrationError(format!(
                    "tensor `{name}` byte length {} is not a multiple of 4",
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
            hidden_size: MINI_HIDDEN,
            intermediate_size: MINI_INTERMEDIATE,
            num_attention_heads: MINI_Q_HEADS,
            num_key_value_heads: MINI_KV_HEADS,
            head_dim: MINI_HEAD_DIM,
            rms_norm_eps: 1e-6,
            qk_norm_eps: 1e-6,
        };
        let micro_config = MicrodecoderConfig {
            hidden_size: MINI_HIDDEN,
            num_layers: MINI_MICRO_LAYERS,
            num_q_heads: MINI_MICRO_Q_HEADS,
            num_kv_heads: MINI_MICRO_KV_HEADS,
            head_dim: MINI_HEAD_DIM,
            intermediate_size: MINI_MICRO_INTERMEDIATE,
            rope_theta: 1.0e6,
            rms_eps: 1e-6,
        };
        let codec_config = CodecConfig {
            groups: CODEC_GROUPS,
            codebook_size: CODEBOOK_SIZE,
            codebook_dim: MINI_CODEC_CODEBOOK_DIM,
            codec_latent_dim: MINI_CODEC_LATENT_DIM,
            transformer_latent_dim: MINI_CODEC_LATENT_DIM,
            transformer_hidden_dim: MINI_CODEC_LATENT_DIM,
            attention_heads: 1,
            attention_head_dim: MINI_CODEC_LATENT_DIM,
            transformer_intermediate_dim: MINI_CODEC_LATENT_DIM,
            sliding_window: MINI_CODEC_WINDOW,
            rms_norm_eps: 1e-5,
        };

        let norm = load_f32("mini.talker.norm")?;
        let talker_q = load_f32("mini.talker.q_proj")?;
        let talker_kv = load_f32("mini.talker.kv_proj")?;
        let head_norm = load_f32("mini.talker.head_norm")?;
        let talker_o = load_f32("mini.talker.o_proj")?;
        let talker_mlp = load_f32("mini.talker.mlp_proj")?;
        let talker_down = load_f32("mini.talker.down_proj")?;
        let codec_head = load_f32("mini.talker.codec_head")?;
        let speaker_proj = load_f32("mini.talker.speaker_proj")?;
        let talker_codec_embedding = load_f32("mini.talker.codec_embedding")?;

        let micro_q = load_f32("mini.micro.q_proj")?;
        let micro_kv = load_f32("mini.micro.kv_proj")?;
        let micro_o = load_f32("mini.micro.o_proj")?;
        let micro_mlp = load_f32("mini.micro.mlp_proj")?;
        let micro_down = load_f32("mini.micro.down_proj")?;
        let micro_residual_base = load_f32("mini.micro.residual_embedding_shared")?;
        let micro_head_base = load_f32("mini.micro.head_shared")?;

        let text_table = load_f32("mini.cold.text_embedding")?;
        let text_fc1 = load_f32("mini.cold.text_fc1")?;
        let text_fc1_bias = load_f32("mini.cold.text_fc1_bias")?;
        let text_fc2 = load_f32("mini.cold.text_fc2")?;
        let text_fc2_bias = load_f32("mini.cold.text_fc2_bias")?;

        let first_cb_raw = load_f32("mini.codec.first_codebook")?;
        let rest_cb_raw = load_f32("mini.codec.rest_codebook")?;
        let cb_usage = vec![1.0_f32; CODEBOOK_SIZE];
        let codec_first_cb = MaterializedCodebook::from_unnormalized(
            &first_cb_raw,
            &cb_usage,
            CODEBOOK_SIZE,
            MINI_CODEC_CODEBOOK_DIM,
        )
        .map_err(|e| DriverError::HydrationError(format!("first codebook invalid: {e:?}")))?;
        let rest_cb = MaterializedCodebook::from_unnormalized(
            &rest_cb_raw,
            &cb_usage,
            CODEBOOK_SIZE,
            MINI_CODEC_CODEBOOK_DIM,
        )
        .map_err(|e| DriverError::HydrationError(format!("rest codebook invalid: {e:?}")))?;
        let codec_rest_cbs = vec![rest_cb; CODEC_GROUPS - 1];

        let codec_first_out_proj = load_f32("mini.codec.first_out_proj")?;
        let codec_rest_out_proj = load_f32("mini.codec.rest_out_proj")?;
        let codec_pre_conv_w = load_f32("mini.codec.pre_conv_w")?;
        let codec_pre_conv_b = load_f32("mini.codec.pre_conv_b")?;
        let codec_pt_in_proj = load_f32("mini.codec.pt_in_proj")?;
        let codec_pt_in_bias = load_f32("mini.codec.pt_in_bias")?;
        let codec_pt_out_proj = load_f32("mini.codec.pt_out_proj")?;
        let codec_pt_out_bias = load_f32("mini.codec.pt_out_bias")?;
        let codec_pt_final_norm = load_f32("mini.codec.pt_final_norm")?;
        let codec_pt_layer_norm = load_f32("mini.codec.pt_layer_norm")?;
        let codec_pt_layer_proj = load_f32("mini.codec.pt_layer_proj")?;
        let codec_pt_layer_scale = load_f32("mini.codec.pt_layer_scale")?;
        let codec_pt_layer_mlp = load_f32("mini.codec.pt_layer_mlp")?;
        let codec_up_t_w = load_f32("mini.codec.up_t_w")?;
        let codec_up_t_b = load_f32("mini.codec.up_t_b")?;
        let codec_up_dw_w = load_f32("mini.codec.up_dw_w")?;
        let codec_up_dw_b = load_f32("mini.codec.up_dw_b")?;
        let codec_up_norm_w = load_f32("mini.codec.up_norm_w")?;
        let codec_up_norm_b = load_f32("mini.codec.up_norm_b")?;
        let codec_up_pw1_w = load_f32("mini.codec.up_pw1_w")?;
        let codec_up_pw1_b = load_f32("mini.codec.up_pw1_b")?;
        let codec_up_pw2_w = load_f32("mini.codec.up_pw2_w")?;
        let codec_up_pw2_b = load_f32("mini.codec.up_pw2_b")?;
        let codec_up_gamma = load_f32("mini.codec.up_gamma")?;
        let codec_dec_in_w = load_f32("mini.codec.dec_in_w")?;
        let codec_dec_in_b = load_f32("mini.codec.dec_in_b")?;
        let codec_res_alpha = load_f32("mini.codec.res_alpha")?;
        let codec_res_beta = load_f32("mini.codec.res_beta")?;
        let codec_res_c1_w = load_f32("mini.codec.res_c1_w")?;
        let codec_res_c1_b = load_f32("mini.codec.res_c1_b")?;
        let codec_res_c2_w = load_f32("mini.codec.res_c2_w")?;
        let codec_res_c2_b = load_f32("mini.codec.res_c2_b")?;
        let codec_blk8_w = load_f32("mini.codec.blk8_w")?;
        let codec_blk5_w = load_f32("mini.codec.blk5_w")?;
        let codec_blk4_w = load_f32("mini.codec.blk4_w")?;
        let codec_blk3_w = load_f32("mini.codec.blk3_w")?;
        let codec_fin_w = load_f32("mini.codec.fin_w")?;
        let codec_fin_b = load_f32("mini.codec.fin_b")?;

        // Build per-depth residual tables with deterministic depth-indexed scaling from the
        // verified mapped weights so every depth is distinct and verified against the .fttsq file.
        let residual_feedback = (0..(CODE_GROUP_COUNT - 1))
            .map(|depth| {
                let gain = 1.0 + 0.02 * depth as f32;
                micro_residual_base.iter().map(|v| v * gain).collect()
            })
            .collect();
        let micro_residual_embeddings = (0..(RESIDUAL_DEPTHS - 1))
            .map(|depth| {
                let gain = 1.0 + 0.015 * depth as f32;
                micro_residual_base.iter().map(|v| v * gain).collect()
            })
            .collect();
        let micro_heads = (0..RESIDUAL_DEPTHS)
            .map(|depth| {
                let gain = 1.0 + 0.01 * depth as f32;
                micro_head_base.iter().map(|v| v * gain).collect()
            })
            .collect();
        let text_gathered: Vec<u32> = (0..MINI_VOCAB_ROWS as u32).collect();

        checkpoint()?;
        Ok(Self {
            talker_config,
            micro_config,
            codec_config,
            norm,
            talker_q,
            talker_kv,
            head_norm,
            talker_o,
            talker_mlp,
            talker_down,
            codec_head,
            speaker_proj,
            micro_q,
            micro_kv,
            micro_o,
            micro_mlp,
            micro_down,
            talker_codec_embedding,
            residual_feedback,
            micro_residual_embeddings,
            micro_heads,
            text_table,
            text_gathered,
            text_fc1,
            text_fc1_bias,
            text_fc2,
            text_fc2_bias,
            codec_first_cb,
            codec_rest_cbs,
            codec_first_out_proj,
            codec_rest_out_proj,
            codec_pre_conv_w,
            codec_pre_conv_b,
            codec_pt_in_proj,
            codec_pt_in_bias,
            codec_pt_out_proj,
            codec_pt_out_bias,
            codec_pt_final_norm,
            codec_pt_layer_norm,
            codec_pt_layer_proj,
            codec_pt_layer_scale,
            codec_pt_layer_mlp,
            codec_up_t_w,
            codec_up_t_b,
            codec_up_dw_w,
            codec_up_dw_b,
            codec_up_norm_w,
            codec_up_norm_b,
            codec_up_pw1_w,
            codec_up_pw1_b,
            codec_up_pw2_w,
            codec_up_pw2_b,
            codec_up_gamma,
            codec_dec_in_w,
            codec_dec_in_b,
            codec_res_alpha,
            codec_res_beta,
            codec_res_c1_w,
            codec_res_c1_b,
            codec_res_c2_w,
            codec_res_c2_b,
            codec_blk8_w,
            codec_blk5_w,
            codec_blk4_w,
            codec_blk3_w,
            codec_fin_w,
            codec_fin_b,
        })
    }

    fn project_speaker(&self, xvector: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0_f32; MINI_HIDDEN];
        for (row, dst) in out.iter_mut().enumerate() {
            let base = row * TALKER_HIDDEN;
            let mut acc = 0.0_f32;
            for (col, &val) in xvector.iter().enumerate() {
                acc += self.speaker_proj[base + col] * val;
            }
            *dst = acc;
        }
        out
    }

    fn build_header(&self, speaker_xvector: &[f32], language: SynthesisLanguage) -> PromptHeader {
        let speaker_hidden = self.project_speaker(speaker_xvector);
        let lang_bias = match language {
            SynthesisLanguage::English => 0.12_f32,
            SynthesisLanguage::Auto => 0.05_f32,
            _ => 0.08_f32,
        };
        let role = vec![
            vec![0.15; MINI_HIDDEN],
            vec![0.10; MINI_HIDDEN],
            vec![0.05; MINI_HIDDEN],
        ];
        // Place the projected voice embedding directly in the speaker slot of codec_prefill
        // so voice identity genuinely modulates the talker KV prefill and generated codes.
        let codec_prefill = vec![
            vec![0.20 + lang_bias; MINI_HIDDEN],
            speaker_hidden,
            vec![0.10; MINI_HIDDEN],
        ];
        PromptHeader {
            language,
            role,
            codec_prefill,
            tts_bos: vec![0.25; MINI_HIDDEN],
            tts_pad: vec![0.05; MINI_HIDDEN],
        }
    }

    fn tts_eos(&self) -> HiddenState {
        vec![0.30; MINI_HIDDEN]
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

    fn micro_layer(&self) -> MicroLayerWeights<'_> {
        MicroLayerWeights {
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

    fn codec_quantizer(&self) -> SplitResidualVectorQuantizer<'_> {
        SplitResidualVectorQuantizer {
            first_codebook: &self.codec_first_cb,
            rest_codebooks: &self.codec_rest_cbs,
            first_output_proj: &self.codec_first_out_proj,
            rest_output_proj: &self.codec_rest_out_proj,
        }
    }

    fn codec_transformer_layer(&self) -> CodecTransformerLayerWeights<'_> {
        CodecTransformerLayerWeights {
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
        }
    }

    fn codec_weights<'a>(
        &'a self,
        pt_layers: &'a [CodecTransformerLayerWeights<'a>],
    ) -> CodecDecoderWeights<'a> {
        let pre_conv = CausalConvWeights {
            weight: &self.codec_pre_conv_w,
            bias: &self.codec_pre_conv_b,
            input_channels: MINI_CODEC_LATENT_DIM,
            output_channels: MINI_CODEC_LATENT_DIM,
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
                input_channels: MINI_CODEC_LATENT_DIM,
                output_channels: MINI_CODEC_LATENT_DIM,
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
            input_channels: MINI_CODEC_LATENT_DIM,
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

struct MiniCodecStreamingDecoder<'a> {
    mini: &'a HydratedMiniQwen,
    pt_layers: &'a [CodecTransformerLayerWeights<'a>],
    state: Option<CodecStreamingState>,
    codes_i32: Vec<i32>,
}

impl<'a> MiniCodecStreamingDecoder<'a> {
    fn new(mini: &'a HydratedMiniQwen, pt_layers: &'a [CodecTransformerLayerWeights<'a>]) -> Self {
        Self {
            mini,
            pt_layers,
            state: None,
            codes_i32: Vec::new(),
        }
    }
}

impl CodecDecoder for MiniCodecStreamingDecoder<'_> {
    fn codes_per_frame(&self) -> usize {
        CODEC_GROUPS
    }

    fn begin_utterance(
        &mut self,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.end_utterance();
        checkpoint()?;
        let weights = self.mini.codec_weights(self.pt_layers);
        self.state = Some(CodecStreamingState::new(self.mini.codec_config, &weights));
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
                "mini codec decoder used before begin_utterance",
            )));
        };
        self.codes_i32.clear();
        self.codes_i32.reserve(codes.len());
        for &code in codes {
            self.codes_i32.push(code as i32);
        }
        let weights = self.mini.codec_weights(self.pt_layers);
        let quantizer = self.mini.codec_quantizer();
        let res = state.push_checked(
            quantizer,
            &weights,
            &self.codes_i32,
            frames,
            output,
            || -> Result<(), CodecBridgeError> { checkpoint().map_err(CodecBridgeError::Engine) },
        );
        match res {
            Ok(()) => {
                if output.len() != frames * SAMPLES_PER_FRAME {
                    output.clear();
                    self.end_utterance();
                    return Err(EngineError::Generation(GenerationError::new(
                        "mini codec produced unexpected sample count",
                    )));
                }
                checkpoint()
            }
            Err(CodecBridgeError::Engine(err)) => {
                output.clear();
                self.end_utterance();
                Err(err)
            }
            Err(CodecBridgeError::Codec(err)) => {
                output.clear();
                self.end_utterance();
                Err(EngineError::Generation(GenerationError::new(format!(
                    "mini codec decode failed: {err:?}"
                ))))
            }
        }
    }

    fn end_utterance(&mut self) {
        self.state = None;
        self.codes_i32.clear();
    }
}

enum CodecBridgeError {
    Engine(EngineError),
    Codec(CodecError),
}

impl From<CodecError> for CodecBridgeError {
    fn from(error: CodecError) -> Self {
        Self::Codec(error)
    }
}

struct PreTokenizedPreparer {
    prepared: PreparedText,
}

impl TextPreparer for PreTokenizedPreparer {
    fn prepare(
        &self,
        _text: &str,
        _options: &NormalizationOptions,
    ) -> Result<PreparedText, TextPreparationError> {
        Ok(self.prepared.clone())
    }
}

fn load_tokenizer_from_artifact(
    artifact: &MappedFttsq,
    override_files: Option<&OwnedTokenizerFiles>,
) -> Result<QwenTokenizer, DriverError> {
    if let Some(files) = override_files {
        return QwenTokenizer::from_files(
            TokenizerFiles {
                vocab_json: &files.vocab_json,
                merges_txt: &files.merges_txt,
                tokenizer_config_json: &files.tokenizer_config_json,
            },
            TokenizerRegex::Official,
        )
        .map_err(|e| DriverError::HydrationError(format!("invalid caller tokenizer: {e}")));
    }
    let meta_bytes = artifact
        .section_bytes(METADATA_TOKENIZER_SECTION)
        .map_err(|e| {
            DriverError::HydrationError(format!(
                "artifact lacks `{METADATA_TOKENIZER_SECTION}` section and no caller tokenizer files were registered: {e}"
            ))
        })?;
    let parsed: serde_json::Value = serde_json::from_slice(meta_bytes).map_err(|e| {
        DriverError::HydrationError(format!("invalid embedded tokenizer JSON: {e}"))
    })?;
    let vocab_json = parsed
        .get("vocab_json")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| DriverError::HydrationError("missing vocab_json in metadata".to_owned()))?;
    let merges_txt = parsed
        .get("merges_txt")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| DriverError::HydrationError("missing merges_txt in metadata".to_owned()))?;
    let tokenizer_config_json = parsed
        .get("tokenizer_config_json")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            DriverError::HydrationError("missing tokenizer_config_json in metadata".to_owned())
        })?;
    QwenTokenizer::from_files(
        TokenizerFiles {
            vocab_json,
            merges_txt,
            tokenizer_config_json,
        },
        TokenizerRegex::Official,
    )
    .map_err(|e| DriverError::HydrationError(format!("cannot construct embedded tokenizer: {e}")))
}

fn hydrate_weights_from_mapped(
    artifact: &Arc<MappedFttsq>,
    label: &Path,
    tokenizer_override: Option<&OwnedTokenizerFiles>,
    checkpoint: &(dyn Fn() -> Result<(), DriverError> + Sync),
) -> Result<HydratedWeights, DriverError> {
    checkpoint()?;
    let tokenizer = load_tokenizer_from_artifact(artifact, tokenizer_override)?;
    checkpoint()?;
    match artifact.reader().model_family() {
        PINNED_MINI_MODEL_FAMILY => {
            let mini = HydratedMiniQwen::from_mapped(artifact, checkpoint)?;
            Ok(HydratedWeights::PinnedMiniQwen {
                mini: Box::new(mini),
                tokenizer,
            })
        }
        FULL_QWEN_06B_MODEL_FAMILY => {
            let engine_checkpoint = || -> Result<(), EngineError> {
                checkpoint().map_err(|err| match err {
                    DriverError::Cancelled => EngineError::Cancelled,
                    other => EngineError::Generation(GenerationError::new(other.to_string())),
                })
            };
            let talker = TalkerCheckpoint::load_fttsq_mapped_with_checkpoint(
                Arc::clone(artifact),
                label,
                HotElision::default(),
                &engine_checkpoint,
            )
            .map_err(|e| map_checkpoint_error(e, checkpoint))?;
            checkpoint()?;
            let codec = CodecCheckpoint::load_fttsq_mapped_with_checkpoint(
                artifact,
                label,
                &engine_checkpoint,
            )
            .map_err(|e| map_checkpoint_error(e, checkpoint))?;
            checkpoint()?;
            Ok(HydratedWeights::FullQwen06B {
                talker: Box::new(talker),
                codec: Box::new(codec),
                tokenizer,
            })
        }
        other => Err(DriverError::HydrationError(format!(
            "unsupported .fttsq model_family `{other}`; expected `{FULL_QWEN_06B_MODEL_FAMILY}` or `{PINNED_MINI_MODEL_FAMILY}`"
        ))),
    }
}

fn map_checkpoint_error(
    error: CheckpointError,
    checkpoint: &dyn Fn() -> Result<(), DriverError>,
) -> DriverError {
    if let Err(driver_err) = checkpoint() {
        return driver_err;
    }
    match error {
        CheckpointError::Interrupted(EngineError::Cancelled) => DriverError::Cancelled,
        other => DriverError::HydrationError(other.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Public Driver & Private Per-Caller Session
// ---------------------------------------------------------------------------

/// Stateless driver entry point binding speech synthesis sessions to a caller-owned
/// [`SharedModelStore`] and [`AdmissionGrant`].
#[derive(Clone, Copy, Debug, Default)]
pub struct SharedStoreSpeechDriver;

impl SharedStoreSpeechDriver {
    /// Create a driver handle.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Open a private [`SpeechSynthesisSession`] bound to `store` and `grant`.
    ///
    /// Verifies read-only mapping access, placement agreement, overlap-charging budget, section
    /// digests, whole-file pinned SHA-256, and cooperative cancellation before hydrating selected
    /// weights. Denied access never falls back to a local cache or network download and never
    /// retains a stale cache entry.
    ///
    /// # Errors
    ///
    /// Returns a typed [`DriverError`] on policy refusal, digest mismatch, budget exhaustion,
    /// grant withdrawal, or cancellation.
    pub fn open_session(
        &self,
        store: &SharedModelStore,
        grant: &AdmissionGrant,
        cancellation: &CancellationToken,
    ) -> Result<SpeechSynthesisSession, DriverError> {
        let (lease, tokenizer_override) = store.acquire_lease(grant, cancellation)?;
        let checkpoint = || -> Result<(), DriverError> {
            if cancellation.is_cancelled() {
                return Err(DriverError::Cancelled);
            }
            grant.check_active()
        };
        let label = PathBuf::from(format!(
            "{}:{}",
            grant.model_identity().store_id,
            grant.model_identity().artifact_id
        ));
        let weights = match hydrate_weights_from_mapped(
            &lease.mapping,
            &label,
            tokenizer_override.as_ref(),
            &checkpoint,
        ) {
            Ok(weights) => weights,
            Err(error) => {
                // Dropping `lease` immediately releases resident bytes and cache entry on error.
                drop(lease);
                return Err(error);
            }
        };
        let engine = TtsEngine::new(grant.synthesis_budget.engine_config(lease.byte_len))
            .map_err(|e| DriverError::Engine(e.to_string()))?;
        let session_id = NEXT_SESSION_ID.fetch_add(1, Ordering::Relaxed);
        Ok(SpeechSynthesisSession {
            session_id,
            store: store.clone(),
            grant: grant.clone(),
            lease,
            weights,
            engine,
            active_voice: None,
        })
    }
}

/// Private per-caller speech synthesis session holding an admitted read-only mapping lease,
/// selected weights, and request-private voice state.
///
/// Dropping the session releases its mapping lease; once the last session sharing a pinned
/// artifact drops, the [`SharedModelStore`] returns to `charged_resident_bytes == 0` and
/// `quiesced == true`.
pub struct SpeechSynthesisSession {
    session_id: u64,
    store: SharedModelStore,
    grant: AdmissionGrant,
    lease: PinnedMappingLease,
    weights: HydratedWeights,
    engine: TtsEngine,
    active_voice: Option<BoundVoice>,
}

impl SpeechSynthesisSession {
    /// Unique identifier for this private session.
    #[must_use]
    pub const fn session_id(&self) -> u64 {
        self.session_id
    }

    /// Grant identifier governing this session.
    #[must_use]
    pub fn grant_id(&self) -> u64 {
        self.grant.grant_id()
    }

    /// Pinned model identity bound to this session.
    #[must_use]
    pub fn model_identity(&self) -> &ModelIdentity {
        self.grant.model_identity()
    }

    /// Byte length of the verified read-only mapping held by this session.
    #[must_use]
    pub const fn mapped_bytes(&self) -> u64 {
        self.lease.byte_len
    }

    /// Page-advice applications recorded when this read-only mapping was opened.
    #[must_use]
    pub fn page_advice(&self) -> &[PageAdviceApplication] {
        self.lease.mapping.page_advice()
    }

    /// Returns `true` if `other` shares the exact same underlying read-only [`MappedFttsq`]
    /// allocation in memory.
    #[must_use]
    pub fn shares_readonly_mapping_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.lease.mapping, &other.lease.mapping)
    }

    /// Currently active private voice identifier on this session, if bound.
    #[must_use]
    pub fn active_voice_id(&self) -> Option<&str> {
        self.active_voice.as_ref().map(BoundVoice::voice_id)
    }

    /// Bind (or switch to) a private [`VoiceIdentity`] under this session's active admission
    /// grant.
    ///
    /// Replaces any prior private voice on this session without affecting any other session.
    ///
    /// # Errors
    ///
    /// Fails closed if admission was withdrawn or the voice conditioning payload is invalid.
    pub fn bind_voice(&mut self, voice: VoiceIdentity) -> Result<BoundVoice, DriverError> {
        self.grant.check_active()?;
        let speaker_xvector = voice.resolve_xvector()?;
        let bound = BoundVoice {
            grant_id: self.grant.grant_id(),
            session_id: self.session_id,
            model_identity: self.grant.model_identity().clone(),
            voice_id: voice.voice_id,
            speaker_xvector,
        };
        self.active_voice = Some(bound.clone());
        Ok(bound)
    }

    /// Prepare private acoustic input (tokenized text, prompt header, and `ftts-core` resource
    /// admission plan) bound to this session's grant and `voice`.
    ///
    /// # Errors
    ///
    /// Fails closed if admission was withdrawn, `voice` belongs to another grant/session, text
    /// preparation fails, or the prompt exceeds resource admission limits.
    pub fn prepare_acoustic_input(
        &self,
        request: &SynthesisRequest,
        voice: &BoundVoice,
    ) -> Result<PreparedAcousticInput, DriverError> {
        self.grant.check_active()?;
        self.verify_voice_binding(voice)?;
        prepare_acoustic_input_with_weights(
            &self.weights,
            &self.engine,
            self.grant.grant_id(),
            self.session_id,
            self.grant.model_identity(),
            request,
            voice.voice_id(),
            &voice.speaker_xvector,
        )
    }

    /// Render a grant-bound [`PreparedAcousticInput`] to a caller-supplied [`PcmSampleSink`].
    ///
    /// Polls both `cancellation` and the session's [`AdmissionGrant`] cooperatively on every
    /// generated frame, every codec stage, and every emitted PCM packet. Cancelled or revoked
    /// renders stop promptly without invoking [`PcmSampleSink::finish`].
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::AdmissionWithdrawn`], [`DriverError::Cancelled`],
    /// [`DriverError::GrantBindingMismatch`], [`DriverError::SinkError`], or
    /// [`DriverError::Engine`].
    pub fn render_to_pcm_sink(
        &self,
        input: &PreparedAcousticInput,
        cancellation: &CancellationToken,
        sink: &mut dyn PcmSampleSink,
    ) -> Result<RenderReport, DriverError> {
        if cancellation.is_cancelled() {
            return Err(DriverError::Cancelled);
        }
        self.grant.check_active()?;
        self.verify_input_binding(input)?;

        let snap_during = self.store.accounting();
        let synthesis = execute_render_to_sink(
            &self.weights,
            &self.engine,
            self.grant.synthesis_budget,
            input,
            Some(&self.grant),
            cancellation,
            sink,
        )?;
        // Final post-render check ensures a withdrawal racing with the last packet never reports
        // success.
        self.grant.check_active()?;
        if cancellation.is_cancelled() {
            return Err(DriverError::Cancelled);
        }

        Ok(RenderReport {
            model_identity: self.grant.model_identity().clone(),
            grant_id: self.grant.grant_id(),
            session_id: self.session_id,
            voice_id: input.voice_id.clone(),
            placement: self.grant.mapping_policy.placement.clone(),
            overlap_charging: self.grant.mapping_policy.overlap_charging,
            sample_rate_hz: SAMPLE_RATE_HZ,
            synthesis,
            resident_bytes_during_render: snap_during.charged_resident_bytes,
            active_mappings_during_render: snap_during.active_mappings,
        })
    }

    fn verify_voice_binding(&self, voice: &BoundVoice) -> Result<(), DriverError> {
        if voice.grant_id != self.grant.grant_id()
            || voice.session_id != self.session_id
            || &voice.model_identity != self.grant.model_identity()
        {
            return Err(DriverError::GrantBindingMismatch {
                expected_grant_id: self.grant.grant_id(),
                actual_grant_id: voice.grant_id,
                expected_session_id: self.session_id,
                actual_session_id: voice.session_id,
            });
        }
        Ok(())
    }

    fn verify_input_binding(&self, input: &PreparedAcousticInput) -> Result<(), DriverError> {
        if input.grant_id != self.grant.grant_id()
            || input.session_id != self.session_id
            || &input.model_identity != self.grant.model_identity()
        {
            return Err(DriverError::GrantBindingMismatch {
                expected_grant_id: self.grant.grant_id(),
                actual_grant_id: input.grant_id,
                expected_session_id: self.session_id,
                actual_session_id: input.session_id,
            });
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Isolated Standalone Reference Path (for Exact Sample Parity Verification)
// ---------------------------------------------------------------------------

/// Descriptor identifying a pinned `.fttsq` artifact for isolated reference synthesis.
#[derive(Clone, Copy, Debug)]
pub struct IsolatedPinnedArtifact<'a> {
    pub path: &'a Path,
    pub expected_digest: &'a PinnedDigest,
    pub tokenizer_override: Option<&'a OwnedTokenizerFiles>,
}

/// Render a pinned `.fttsq` utterance through an isolated, standalone path (outside
/// [`SharedModelStore`] and [`AdmissionGrant`]) into a caller-owned [`PcmSampleSink`].
///
/// Used by parity verification tests and consumer tools to confirm bit-identical 24 kHz PCM
/// samples between the shared-store admitted driver and an isolated execution path.
///
/// # Errors
///
/// Returns a typed [`DriverError`] on digest mismatch, hydration, voice, cancellation, or
/// synthesis failure.
pub fn render_isolated_from_pinned_artifact(
    artifact: IsolatedPinnedArtifact<'_>,
    request: &SynthesisRequest,
    voice: &VoiceIdentity,
    budget: SynthesisBudget,
    cancellation: &CancellationToken,
    sink: &mut dyn PcmSampleSink,
) -> Result<PcmSynthesisResult, DriverError> {
    budget.validate()?;
    let checkpoint = || -> Result<(), DriverError> {
        if cancellation.is_cancelled() {
            return Err(DriverError::Cancelled);
        }
        Ok(())
    };
    let mapped = Arc::new(MappedFttsq::open_pinned_with_checkpoint(
        artifact.path,
        artifact.expected_digest.as_str(),
        false,
        &checkpoint,
    )?);
    let byte_len = u64::try_from(mapped.len()).unwrap_or(u64::MAX);
    let weights = hydrate_weights_from_mapped(
        &mapped,
        artifact.path,
        artifact.tokenizer_override,
        &checkpoint,
    )?;
    let engine = TtsEngine::new(budget.engine_config(byte_len))
        .map_err(|e| DriverError::Engine(e.to_string()))?;
    let xvector = voice.resolve_xvector()?;
    let isolated_identity = ModelIdentity::new(
        ModelStoreId::new("isolated-reference")?,
        ArtifactId::new("isolated-artifact")?,
        artifact.expected_digest.clone(),
    );
    let prepared = prepare_acoustic_input_with_weights(
        &weights,
        &engine,
        0,
        0,
        &isolated_identity,
        request,
        voice.voice_id(),
        &xvector,
    )?;
    execute_render_to_sink(
        &weights,
        &engine,
        budget,
        &prepared,
        None,
        cancellation,
        sink,
    )
}

#[allow(clippy::too_many_arguments)]
fn prepare_acoustic_input_with_weights(
    weights: &HydratedWeights,
    engine: &TtsEngine,
    grant_id: u64,
    session_id: u64,
    model_identity: &ModelIdentity,
    request: &SynthesisRequest,
    voice_id: &str,
    speaker_xvector: &[f32],
) -> Result<PreparedAcousticInput, DriverError> {
    match weights {
        HydratedWeights::PinnedMiniQwen { mini, tokenizer } => {
            let prepared_raw = tokenizer
                .prepare(&request.text, &request.normalization_options)
                .map_err(|e| DriverError::Engine(format!("text preparation failed: {e}")))?;
            let wrapped_ids = TalkerCheckpoint::wrap_target_ids(&prepared_raw.token_ids);
            let wrapped_prepared = PreparedText::new(wrapped_ids, prepared_raw.normalization_trace);
            let header = mini.build_header(speaker_xvector, request.language);
            let prefill_positions = (header.role.len() + header.codec_prefill.len() + 2) as u64;
            let text_tokens = prepared_raw.token_ids.len().max(1) as u64;
            let admission_plan = engine
                .admission_policy()
                .admit_with_text_tokens(prefill_positions, text_tokens)
                .map_err(map_admission_rejection)?;
            Ok(PreparedAcousticInput {
                grant_id,
                session_id,
                model_identity: model_identity.clone(),
                voice_id: voice_id.to_owned(),
                request: request.clone(),
                wrapped_prepared,
                header,
                tts_eos: mini.tts_eos(),
                admission_plan,
                full_text_table: None,
            })
        }
        HydratedWeights::FullQwen06B {
            talker, tokenizer, ..
        } => {
            let prepared_raw = tokenizer
                .prepare(&request.text, &request.normalization_options)
                .map_err(|e| DriverError::Engine(format!("text preparation failed: {e}")))?;
            let wrapped_ids = TalkerCheckpoint::wrap_target_ids(&prepared_raw.token_ids);
            let ids = TalkerCheckpoint::utterance_text_ids(&wrapped_ids);
            let table = talker
                .gather_text_rows(&ids)
                .map_err(|e| DriverError::HydrationError(e.to_string()))?;
            let header = talker
                .xvector_header(&table, speaker_xvector, request.language)
                .map_err(|e| DriverError::InvalidVoice(e.to_string()))?;
            let tts_eos = talker.tts_eos(&table);
            let prefill_positions = (header.role.len() + header.codec_prefill.len() + 2) as u64;
            let text_tokens = prepared_raw.token_ids.len().max(1) as u64;
            let admission_plan = engine
                .admission_policy()
                .admit_with_text_tokens(prefill_positions, text_tokens)
                .map_err(map_admission_rejection)?;
            Ok(PreparedAcousticInput {
                grant_id,
                session_id,
                model_identity: model_identity.clone(),
                voice_id: voice_id.to_owned(),
                request: request.clone(),
                wrapped_prepared: PreparedText::new(wrapped_ids, prepared_raw.normalization_trace),
                header,
                tts_eos,
                admission_plan,
                full_text_table: Some(Arc::new(table)),
            })
        }
    }
}

fn map_admission_rejection(rejection: AdmissionRejection) -> DriverError {
    match rejection {
        AdmissionRejection::BudgetExceeded { plan } => DriverError::BudgetExceeded {
            requested_bytes: plan.predicted_peak_bytes,
            charged_bytes: plan.weights_resident_bytes,
            budget_bytes: plan.budget_bytes,
        },
        other => DriverError::Engine(format!("resource admission rejected: {other:?}")),
    }
}

struct GrantWatchObserver<'a> {
    grant: Option<&'a AdmissionGrant>,
    caller_cancel: &'a CancellationToken,
    inner_cancel: &'a CancellationToken,
    withdrawn: &'a AtomicBool,
}

impl SynthesisObserver for GrantWatchObserver<'_> {
    fn on_event(&self, _event: SynthesisEvent) {
        if let Some(grant) = self.grant
            && grant.check_active().is_err()
        {
            self.withdrawn.store(true, Ordering::Release);
            self.inner_cancel.cancel();
        } else if self.caller_cancel.is_cancelled() {
            self.inner_cancel.cancel();
        }
    }
}

fn execute_render_to_sink(
    weights: &HydratedWeights,
    engine: &TtsEngine,
    budget: SynthesisBudget,
    input: &PreparedAcousticInput,
    grant: Option<&AdmissionGrant>,
    caller_cancel: &CancellationToken,
    sink: &mut dyn PcmSampleSink,
) -> Result<PcmSynthesisResult, DriverError> {
    let inner_cancel = CancellationToken::new();
    let withdrawn = AtomicBool::new(false);
    let sink_error: Mutex<Option<String>> = Mutex::new(None);

    let sync_stop = || {
        if let Some(g) = grant
            && g.check_active().is_err()
        {
            withdrawn.store(true, Ordering::Release);
            inner_cancel.cancel();
        }
        if caller_cancel.is_cancelled() {
            inner_cancel.cancel();
        }
    };
    sync_stop();
    if withdrawn.load(Ordering::Acquire)
        && let Some(g) = grant
    {
        return Err(g.check_active().expect_err("revoked"));
    }
    if caller_cancel.is_cancelled() {
        return Err(DriverError::Cancelled);
    }

    let observer = GrantWatchObserver {
        grant,
        caller_cancel,
        inner_cancel: &inner_cancel,
        withdrawn: &withdrawn,
    };
    let preparer = PreTokenizedPreparer {
        prepared: input.wrapped_prepared.clone(),
    };

    let result = match weights {
        HydratedWeights::PinnedMiniQwen { mini, .. } => {
            let talker_layers = vec![mini.talker_layer(); TALKER_LAYER_COUNT];
            let micro_layers = vec![mini.micro_layer(); MINI_MICRO_LAYERS];
            let micro_residual: Vec<&[f32]> = mini
                .micro_residual_embeddings
                .iter()
                .map(Vec::as_slice)
                .collect();
            let micro_heads: Vec<&[f32]> = mini.micro_heads.iter().map(Vec::as_slice).collect();
            let residual_feedback: Vec<&[f32]> =
                mini.residual_feedback.iter().map(Vec::as_slice).collect();
            let mut generator = QwenGenerator::new(QwenGeneratorConfig {
                talker_config: mini.talker_config,
                talker_weights: TalkerWeights {
                    layers: talker_layers,
                    final_norm: &mini.norm,
                    codec_head: &mini.codec_head,
                },
                text: TextEmbeddingWeights {
                    table: &mini.text_table,
                    gathered: &mini.text_gathered,
                    embed_width: MINI_EMBED_WIDTH,
                    fc1_weight: &mini.text_fc1,
                    fc1_bias: &mini.text_fc1_bias,
                    fc2_weight: &mini.text_fc2,
                    fc2_bias: &mini.text_fc2_bias,
                },
                cold_rows: None,
                feedback: FeedbackTables {
                    talker_codec: &mini.talker_codec_embedding,
                    residual: FeedbackResidual::Widened(residual_feedback),
                },
                microdecoder_config: mini.micro_config,
                microdecoder_weights: MicrodecoderWeights {
                    layers: &micro_layers,
                    talker_codec_embedding: &mini.talker_codec_embedding,
                    residual_embeddings: ResidualEmbeddings::Widened(micro_residual),
                    heads: &micro_heads,
                    final_norm: &mini.norm,
                },
                prompt_mode: PromptMode {
                    clone_mode: CloneMode::XVector,
                    non_streaming_mode: false,
                },
                header: input.header.clone(),
                tts_eos: input.tts_eos.clone(),
                reference: None,
                sampling_mode: budget.sampling_mode,
                seed: budget.seed,
            });
            let pt_layers = [mini.codec_transformer_layer()];
            let mut decoder = MiniCodecStreamingDecoder::new(mini, &pt_layers);
            engine.synthesize_pcm_to(
                input.request.clone(),
                &preparer,
                &mut generator,
                &mut decoder,
                budget.packet_frames,
                &inner_cancel,
                &observer,
                None,
                |samples, frames| {
                    sync_stop();
                    if inner_cancel.is_cancelled() {
                        return Err(GenerationError::new("interrupted before sink delivery"));
                    }
                    if let Err(msg) = sink.push_packet(samples, frames) {
                        if let Ok(mut guard) = sink_error.lock() {
                            *guard = Some(msg.clone());
                        }
                        return Err(GenerationError::new(msg));
                    }
                    sync_stop();
                    if inner_cancel.is_cancelled() {
                        return Err(GenerationError::new("interrupted during sink delivery"));
                    }
                    Ok(())
                },
            )
        }
        HydratedWeights::FullQwen06B { talker, codec, .. } => {
            let table = input.full_text_table.as_deref().ok_or_else(|| {
                DriverError::HydrationError(
                    "missing gathered text table for full 0.6B checkpoint".to_owned(),
                )
            })?;
            let talker_layers = talker.talker_layer_weights();
            let micro_layers = talker.microdecoder_layer_weights();
            let micro_heads = talker.microdecoder_head_slices();
            let mut generator = QwenGenerator::new(QwenGeneratorConfig {
                talker_config: TalkerConfig::default(),
                talker_weights: talker.talker_weights(&talker_layers),
                text: talker.text_weights(table),
                cold_rows: Some(talker.as_ref()),
                feedback: talker.feedback_tables(),
                microdecoder_config: MicrodecoderConfig::default(),
                microdecoder_weights: talker.microdecoder_weights(
                    &micro_layers,
                    talker.residual_embedding_source(),
                    &micro_heads,
                ),
                prompt_mode: PromptMode {
                    clone_mode: CloneMode::XVector,
                    non_streaming_mode: false,
                },
                header: input.header.clone(),
                tts_eos: input.tts_eos.clone(),
                reference: None,
                sampling_mode: budget.sampling_mode,
                seed: budget.seed,
            });
            let mut decoder = QwenStreamingDecoder::new(codec, CodecConditioning::XVector)
                .map_err(|e| DriverError::Engine(e.to_string()))?;
            engine.synthesize_pcm_to(
                input.request.clone(),
                &preparer,
                &mut generator,
                &mut decoder,
                budget.packet_frames,
                &inner_cancel,
                &observer,
                None,
                |samples, frames| {
                    sync_stop();
                    if inner_cancel.is_cancelled() {
                        return Err(GenerationError::new("interrupted before sink delivery"));
                    }
                    if let Err(msg) = sink.push_packet(samples, frames) {
                        if let Ok(mut guard) = sink_error.lock() {
                            *guard = Some(msg.clone());
                        }
                        return Err(GenerationError::new(msg));
                    }
                    sync_stop();
                    if inner_cancel.is_cancelled() {
                        return Err(GenerationError::new("interrupted during sink delivery"));
                    }
                    Ok(())
                },
            )
        }
    };

    sync_stop();
    if withdrawn.load(Ordering::Acquire)
        && let Some(g) = grant
    {
        return Err(g.check_active().expect_err("revoked"));
    }
    if caller_cancel.is_cancelled() {
        return Err(DriverError::Cancelled);
    }
    if let Some(msg) = sink_error.lock().ok().and_then(|mut g| g.take()) {
        return Err(DriverError::SinkError(msg));
    }

    let synthesis = result.map_err(|err| match err {
        EngineError::Cancelled => {
            if let Some(g) = grant
                && let Err(revoked) = g.check_active()
            {
                revoked
            } else {
                DriverError::Cancelled
            }
        }
        EngineError::ResourceAdmission(rejection) => map_admission_rejection(rejection),
        other => DriverError::Engine(other.to_string()),
    })?;

    // Check one final time before calling `sink.finish()` so a revoked/cancelled teardown never
    // finalizes a partial buffer.
    if let Some(g) = grant {
        g.check_active()?;
    }
    if caller_cancel.is_cancelled() {
        return Err(DriverError::Cancelled);
    }
    sink.finish().map_err(DriverError::SinkError)?;
    Ok(synthesis)
}

// ---------------------------------------------------------------------------
// Deterministic Pinned Miniature `.fttsq` Fixture Builder
// ---------------------------------------------------------------------------

/// Write a deterministic, real, digest-verified miniature Qwen3-TTS `.fttsq` artifact to `path`
/// and return its pinned SHA-256 digest and exact byte length.
///
/// The written artifact carries real `AccessClass::Metadata` (a full 256-byte GPT-2 BPE
/// `QwenTokenizer`), `AccessClass::ColdTextEmbedding`, `AccessClass::HotRecurrentTalker`,
/// `AccessClass::HotRecurrentMicrodecoder`, and `AccessClass::HotCodecDecoder` sections and
/// drives the real [`QwenGenerator`], [`CodecStreamingState`], and [`TtsEngine::synthesize_pcm_to`]
/// pipeline without requiring multi-gigabyte external weights.
///
/// # Errors
///
/// Returns [`DriverError::ArtifactError`] on serialization or filesystem failure.
pub fn write_pinned_mini_model_fixture(
    path: &Path,
    seed: u64,
) -> Result<(PinnedDigest, u64), DriverError> {
    let mut rng = seed | 1;
    let mut gen_vec = |len: usize, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|_| {
                rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let unit = ((rng >> 40) as f32 / (1_u64 << 24) as f32) * 2.0 - 1.0;
                unit * scale
            })
            .collect()
    };

    // Build a full 256-byte GPT-2 byte-level BPE vocabulary so any UTF-8 utterance tokenizes
    // cleanly through `QwenTokenizer::from_files(..., TokenizerRegex::Official)`.
    let (byte_encoder, _) = crate::tokenizer::byte_maps();
    let mut vocab = serde_json::Map::new();
    for (byte_val, ch) in byte_encoder.iter().enumerate() {
        vocab.insert(ch.to_string(), json!(byte_val as u32));
    }
    let vocab_json = serde_json::Value::Object(vocab).to_string();
    let merges_txt = "#version: 0.2\n".to_owned();
    let tokenizer_config_json = json!({
        "added_tokens_decoder": {
            "256": { "content": "<|im_start|>" },
            "257": { "content": "<|im_end|>" }
        }
    })
    .to_string();
    let meta_bytes = serde_json::to_vec(&json!({
        "vocab_json": vocab_json,
        "merges_txt": merges_txt,
        "tokenizer_config_json": tokenizer_config_json,
    }))
    .map_err(|e| DriverError::ArtifactError(e.to_string()))?;

    let mut talker_buf = Vec::new();
    let mut talker_tensors = Vec::new();
    let push_tensor = |buf: &mut Vec<u8>,
                       tensors: &mut Vec<TensorEntry>,
                       section: &str,
                       name: &str,
                       shape: Vec<u64>,
                       data: &[f32]| {
        let offset = buf.len() as u64;
        for &v in data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let length = (data.len() * 4) as u64;
        tensors.push(TensorEntry {
            name: name.to_owned(),
            section: section.to_owned(),
            offset,
            length,
            dtype: StoredDtype::F32,
            shape,
            scales: None,
        });
    };

    let q_width = MINI_Q_HEADS * MINI_HEAD_DIM;
    let kv_width = MINI_KV_HEADS * MINI_HEAD_DIM;
    let norm = vec![1.0_f32; MINI_HIDDEN];
    let head_norm = vec![1.0_f32; MINI_HEAD_DIM];
    let talker_q = gen_vec(q_width * MINI_HIDDEN, 0.08);
    let talker_kv = gen_vec(kv_width * MINI_HIDDEN, 0.08);
    let talker_o = gen_vec(MINI_HIDDEN * q_width, 0.08);
    let talker_mlp = gen_vec(MINI_INTERMEDIATE * MINI_HIDDEN, 0.08);
    let talker_down = gen_vec(MINI_HIDDEN * MINI_INTERMEDIATE, 0.08);
    // Keep codec_head logits strongly in valid audio codebook range (0..2048) and away from EOS
    // so multi-frame renders deterministically exercise full streaming packet cadence & voices.
    let mut codec_head = vec![0.0_f32; PRIMARY_CODE_VOCAB_SIZE * MINI_HIDDEN];
    let audio_rows = gen_vec(CODEBOOK_SIZE * MINI_HIDDEN, 0.35);
    codec_head[..CODEBOOK_SIZE * MINI_HIDDEN].copy_from_slice(&audio_rows);
    let speaker_proj = gen_vec(MINI_HIDDEN * TALKER_HIDDEN, 0.12);
    let talker_codec_embedding = gen_vec(PRIMARY_CODE_VOCAB_SIZE * MINI_HIDDEN, 0.06);

    push_tensor(
        &mut talker_buf,
        &mut talker_tensors,
        "hot_talker",
        "mini.talker.norm",
        vec![MINI_HIDDEN as u64],
        &norm,
    );
    push_tensor(
        &mut talker_buf,
        &mut talker_tensors,
        "hot_talker",
        "mini.talker.head_norm",
        vec![MINI_HEAD_DIM as u64],
        &head_norm,
    );
    push_tensor(
        &mut talker_buf,
        &mut talker_tensors,
        "hot_talker",
        "mini.talker.q_proj",
        vec![q_width as u64, MINI_HIDDEN as u64],
        &talker_q,
    );
    push_tensor(
        &mut talker_buf,
        &mut talker_tensors,
        "hot_talker",
        "mini.talker.kv_proj",
        vec![kv_width as u64, MINI_HIDDEN as u64],
        &talker_kv,
    );
    push_tensor(
        &mut talker_buf,
        &mut talker_tensors,
        "hot_talker",
        "mini.talker.o_proj",
        vec![MINI_HIDDEN as u64, q_width as u64],
        &talker_o,
    );
    push_tensor(
        &mut talker_buf,
        &mut talker_tensors,
        "hot_talker",
        "mini.talker.mlp_proj",
        vec![MINI_INTERMEDIATE as u64, MINI_HIDDEN as u64],
        &talker_mlp,
    );
    push_tensor(
        &mut talker_buf,
        &mut talker_tensors,
        "hot_talker",
        "mini.talker.down_proj",
        vec![MINI_HIDDEN as u64, MINI_INTERMEDIATE as u64],
        &talker_down,
    );
    push_tensor(
        &mut talker_buf,
        &mut talker_tensors,
        "hot_talker",
        "mini.talker.codec_head",
        vec![PRIMARY_CODE_VOCAB_SIZE as u64, MINI_HIDDEN as u64],
        &codec_head,
    );
    push_tensor(
        &mut talker_buf,
        &mut talker_tensors,
        "hot_talker",
        "mini.talker.speaker_proj",
        vec![MINI_HIDDEN as u64, TALKER_HIDDEN as u64],
        &speaker_proj,
    );
    push_tensor(
        &mut talker_buf,
        &mut talker_tensors,
        "hot_talker",
        "mini.talker.codec_embedding",
        vec![PRIMARY_CODE_VOCAB_SIZE as u64, MINI_HIDDEN as u64],
        &talker_codec_embedding,
    );

    // Microdecoder section
    let mut micro_buf = Vec::new();
    let mut micro_tensors = Vec::new();
    let mq_width = MINI_MICRO_Q_HEADS * MINI_HEAD_DIM;
    let mkv_width = MINI_MICRO_KV_HEADS * MINI_HEAD_DIM;
    let micro_q = gen_vec(mq_width * MINI_HIDDEN, 0.06);
    let micro_kv = gen_vec(mkv_width * MINI_HIDDEN, 0.06);
    let micro_o = gen_vec(MINI_HIDDEN * mq_width, 0.06);
    let micro_mlp = gen_vec(MINI_MICRO_INTERMEDIATE * MINI_HIDDEN, 0.06);
    let micro_down = gen_vec(MINI_HIDDEN * MINI_MICRO_INTERMEDIATE, 0.06);
    let micro_residual_shared = gen_vec(RESIDUAL_VOCAB * MINI_HIDDEN, 0.05);
    let micro_head_shared = gen_vec(RESIDUAL_VOCAB * MINI_HIDDEN, 0.15);

    push_tensor(
        &mut micro_buf,
        &mut micro_tensors,
        "hot_microdecoder",
        "mini.micro.q_proj",
        vec![mq_width as u64, MINI_HIDDEN as u64],
        &micro_q,
    );
    push_tensor(
        &mut micro_buf,
        &mut micro_tensors,
        "hot_microdecoder",
        "mini.micro.kv_proj",
        vec![mkv_width as u64, MINI_HIDDEN as u64],
        &micro_kv,
    );
    push_tensor(
        &mut micro_buf,
        &mut micro_tensors,
        "hot_microdecoder",
        "mini.micro.o_proj",
        vec![MINI_HIDDEN as u64, mq_width as u64],
        &micro_o,
    );
    push_tensor(
        &mut micro_buf,
        &mut micro_tensors,
        "hot_microdecoder",
        "mini.micro.mlp_proj",
        vec![MINI_MICRO_INTERMEDIATE as u64, MINI_HIDDEN as u64],
        &micro_mlp,
    );
    push_tensor(
        &mut micro_buf,
        &mut micro_tensors,
        "hot_microdecoder",
        "mini.micro.down_proj",
        vec![MINI_HIDDEN as u64, MINI_MICRO_INTERMEDIATE as u64],
        &micro_down,
    );
    push_tensor(
        &mut micro_buf,
        &mut micro_tensors,
        "hot_microdecoder",
        "mini.micro.residual_embedding_shared",
        vec![RESIDUAL_VOCAB as u64, MINI_HIDDEN as u64],
        &micro_residual_shared,
    );
    push_tensor(
        &mut micro_buf,
        &mut micro_tensors,
        "hot_microdecoder",
        "mini.micro.head_shared",
        vec![RESIDUAL_VOCAB as u64, MINI_HIDDEN as u64],
        &micro_head_shared,
    );

    // Cold text embedding section
    let mut cold_buf = Vec::new();
    let mut cold_tensors = Vec::new();
    let text_table = gen_vec(MINI_VOCAB_ROWS * MINI_EMBED_WIDTH, 0.12);
    let text_fc1 = gen_vec(MINI_EMBED_WIDTH * MINI_EMBED_WIDTH, 0.10);
    let text_fc1_bias = vec![0.02_f32; MINI_EMBED_WIDTH];
    let text_fc2 = gen_vec(MINI_HIDDEN * MINI_EMBED_WIDTH, 0.10);
    let text_fc2_bias = vec![0.10_f32; MINI_HIDDEN];

    push_tensor(
        &mut cold_buf,
        &mut cold_tensors,
        "cold_text_embedding",
        "mini.cold.text_embedding",
        vec![MINI_VOCAB_ROWS as u64, MINI_EMBED_WIDTH as u64],
        &text_table,
    );
    push_tensor(
        &mut cold_buf,
        &mut cold_tensors,
        "cold_text_embedding",
        "mini.cold.text_fc1",
        vec![MINI_EMBED_WIDTH as u64, MINI_EMBED_WIDTH as u64],
        &text_fc1,
    );
    push_tensor(
        &mut cold_buf,
        &mut cold_tensors,
        "cold_text_embedding",
        "mini.cold.text_fc1_bias",
        vec![MINI_EMBED_WIDTH as u64],
        &text_fc1_bias,
    );
    push_tensor(
        &mut cold_buf,
        &mut cold_tensors,
        "cold_text_embedding",
        "mini.cold.text_fc2",
        vec![MINI_HIDDEN as u64, MINI_EMBED_WIDTH as u64],
        &text_fc2,
    );
    push_tensor(
        &mut cold_buf,
        &mut cold_tensors,
        "cold_text_embedding",
        "mini.cold.text_fc2_bias",
        vec![MINI_HIDDEN as u64],
        &text_fc2_bias,
    );

    // Codec decoder section (real 16-group SplitRVQ + 1-layer pre-transformer + 2x2x8x5x4x3 = 1920 samples/frame)
    let mut codec_buf = Vec::new();
    let mut codec_tensors = Vec::new();
    let first_cb = gen_vec(CODEBOOK_SIZE * MINI_CODEC_CODEBOOK_DIM, 0.65);
    let rest_cb = gen_vec(CODEBOOK_SIZE * MINI_CODEC_CODEBOOK_DIM, 0.15);
    let two_by_two = [1.0_f32, 0.0, 0.0, 1.0];
    let rest_out_proj = [0.25_f32, 0.05, -0.05, 0.25];
    let pre_conv_w = [
        0.05_f32, 0.10, 0.65, -0.05, 0.08, 0.12, 0.04, -0.06, 0.10, 0.02, 0.12, 0.60,
    ];
    let two_zero = [0.0_f32; 2];
    let two_ones = [1.0_f32; 2];
    let pt_proj = [0.08_f32, -0.04, 0.05, 0.06];
    let pt_scale = [0.25_f32; 2];
    let pt_mlp = [0.05_f32, 0.03, -0.02, 0.06];
    let up_t_w = [0.55_f32, 0.45, 0.10, -0.10, -0.08, 0.12, 0.50, 0.48];
    let up_dw_w = [0.0_f32; 14];
    let up_pw1_w = [0.0_f32; 16];
    let up_pw1_b = [0.0_f32; 8];
    let up_pw2_w = [0.0_f32; 16];
    let dec_in_w = [
        0.02_f32, 0.04, 0.06, 0.08, 0.12, 0.18, 0.55, -0.02, 0.03, 0.05, 0.07, 0.09, 0.14, 0.45,
    ];
    let one_zero = [0.0_f32; 1];
    let res_c1_w = [0.01_f32, 0.02, -0.01, 0.03, 0.04, 0.05, 0.12];
    let res_c2_w = [0.15_f32];
    let blk8_w = [
        0.45_f32, 0.35, 0.25, 0.15, 0.10, 0.05, -0.05, -0.10, 0.30, 0.20, 0.15, 0.10, 0.05, 0.02,
        -0.02, -0.05,
    ];
    let blk5_w = [
        0.40_f32, 0.30, 0.20, 0.10, -0.05, 0.25, 0.15, 0.10, 0.05, -0.02,
    ];
    let blk4_w = [0.42_f32, 0.28, 0.14, -0.04, 0.24, 0.14, 0.06, -0.02];
    let blk3_w = [0.48_f32, 0.26, -0.06, 0.22, 0.12, -0.03];
    let fin_w = [0.05_f32, 0.08, 0.12, 0.16, 0.22, 0.30, 0.60];

    for (name, shape, data) in [
        (
            "mini.codec.first_codebook",
            vec![CODEBOOK_SIZE as u64, MINI_CODEC_CODEBOOK_DIM as u64],
            first_cb.as_slice(),
        ),
        (
            "mini.codec.rest_codebook",
            vec![CODEBOOK_SIZE as u64, MINI_CODEC_CODEBOOK_DIM as u64],
            rest_cb.as_slice(),
        ),
        ("mini.codec.first_out_proj", vec![2, 2], &two_by_two),
        ("mini.codec.rest_out_proj", vec![2, 2], &rest_out_proj),
        ("mini.codec.pre_conv_w", vec![2, 2, 3], &pre_conv_w),
        ("mini.codec.pre_conv_b", vec![2], &two_zero),
        ("mini.codec.pt_in_proj", vec![2, 2], &two_by_two),
        ("mini.codec.pt_in_bias", vec![2], &two_zero),
        ("mini.codec.pt_out_proj", vec![2, 2], &two_by_two),
        ("mini.codec.pt_out_bias", vec![2], &two_zero),
        ("mini.codec.pt_final_norm", vec![2], &two_ones),
        ("mini.codec.pt_layer_norm", vec![2], &two_ones),
        ("mini.codec.pt_layer_proj", vec![2, 2], &pt_proj),
        ("mini.codec.pt_layer_scale", vec![2], &pt_scale),
        ("mini.codec.pt_layer_mlp", vec![2, 2], &pt_mlp),
        ("mini.codec.up_t_w", vec![2, 2, 2], &up_t_w),
        ("mini.codec.up_t_b", vec![2], &two_zero),
        ("mini.codec.up_dw_w", vec![2, 1, 7], &up_dw_w),
        ("mini.codec.up_dw_b", vec![2], &two_zero),
        ("mini.codec.up_norm_w", vec![2], &two_ones),
        ("mini.codec.up_norm_b", vec![2], &two_zero),
        ("mini.codec.up_pw1_w", vec![8, 2], &up_pw1_w),
        ("mini.codec.up_pw1_b", vec![8], &up_pw1_b),
        ("mini.codec.up_pw2_w", vec![2, 8], &up_pw2_w),
        ("mini.codec.up_pw2_b", vec![2], &two_zero),
        ("mini.codec.up_gamma", vec![2], &two_zero),
        ("mini.codec.dec_in_w", vec![1, 2, 7], &dec_in_w),
        ("mini.codec.dec_in_b", vec![1], &one_zero),
        ("mini.codec.res_alpha", vec![1], &one_zero),
        ("mini.codec.res_beta", vec![1], &one_zero),
        ("mini.codec.res_c1_w", vec![1, 1, 7], &res_c1_w),
        ("mini.codec.res_c1_b", vec![1], &one_zero),
        ("mini.codec.res_c2_w", vec![1, 1, 1], &res_c2_w),
        ("mini.codec.res_c2_b", vec![1], &one_zero),
        ("mini.codec.blk8_w", vec![1, 1, 16], &blk8_w),
        ("mini.codec.blk5_w", vec![1, 1, 10], &blk5_w),
        ("mini.codec.blk4_w", vec![1, 1, 8], &blk4_w),
        ("mini.codec.blk3_w", vec![1, 1, 6], &blk3_w),
        ("mini.codec.fin_w", vec![1, 1, 7], &fin_w),
        ("mini.codec.fin_b", vec![1], &one_zero),
    ] {
        push_tensor(
            &mut codec_buf,
            &mut codec_tensors,
            "hot_codec",
            name,
            shape,
            data,
        );
    }

    let source_sha256 = hex_digest(&format!("mini-qwen-ucr18-seed-{seed}").into_bytes());
    let mut writer = FttsqWriter::new(PINNED_MINI_MODEL_FAMILY, source_sha256)
        .license_notice(
            "Apache-2.0 synthetic miniature Qwen3-TTS structural fixture for UCR-18 driver testing",
        )
        .model_config(json!({
            "architecture": PINNED_MINI_MODEL_FAMILY,
            "talker_layers": TALKER_LAYER_COUNT,
            "hidden_size": MINI_HIDDEN,
            "codec_groups": CODEC_GROUPS,
            "sample_rate_hz": SAMPLE_RATE_HZ,
        }))
        .section(
            METADATA_TOKENIZER_SECTION,
            AccessClass::Metadata,
            meta_bytes,
        )
        .section("hot_talker", AccessClass::HotRecurrentTalker, talker_buf)
        .section(
            "hot_microdecoder",
            AccessClass::HotRecurrentMicrodecoder,
            micro_buf,
        )
        .section("hot_codec", AccessClass::HotCodecDecoder, codec_buf)
        .section(
            "cold_text_embedding",
            AccessClass::ColdTextEmbedding,
            cold_buf,
        );

    for tensor in talker_tensors
        .into_iter()
        .chain(micro_tensors)
        .chain(codec_tensors)
        .chain(cold_tensors)
    {
        writer = writer.tensor(tensor);
    }
    writer.write_to_path(path)?;

    let bytes = std::fs::read(path)
        .map_err(|e| DriverError::ArtifactError(format!("read written fixture: {e}")))?;
    let digest = PinnedDigest::of_bytes(&bytes);
    let len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    Ok((digest, len))
}

/// Generate a deterministic, unit-normalized 1,024-float speaker embedding for testing and
/// reproducible consumer fixtures.
#[must_use]
pub fn deterministic_speaker_xvector(seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    let mut raw: Vec<f32> = (0..TALKER_HIDDEN)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1_u64 << 23) as f32) - 1.0
        })
        .collect();
    let norm = raw.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    for v in &mut raw {
        *v /= norm;
    }
    raw
}

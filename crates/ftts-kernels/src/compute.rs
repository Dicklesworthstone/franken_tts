//! Bounded, host-free compute interface for `ftts-kernels`.
//!
//! This module separates pure kernel math from host resource ownership:
//!
//! - **Injected scratch ([`ScratchBuffer`])**: callers supply a fixed byte budget and inspect
//!   exact per-stage requirements up front; insufficient scratch fails with a typed
//!   [`ComputeError::InsufficientScratch`] before any worker executes, and active reservations
//!   always return to zero on completion, cancellation, or fault.
//! - **Injected worker grants ([`WorkerGrant`] + [`WorkExecutor`])**: callers pass an executor
//!   and a per-stage worker grant that may vary across stages (`1 -> 4 -> 2 -> 1`). This module
//!   never spawns OS threads, never touches ambient environment variables, and never acquires a
//!   global thread pool.
//! - **Injected cancellation ([`CancellationToken`])**: checked before admission, between bounded
//!   chunks, and before committing staged output so cancelled jobs leave caller outputs untouched
//!   and release all scratch/mapping/worker accounting cleanly.
//! - **Injected revocable mapping handles ([`MappingHandle`])**: weight tensors are accessed
//!   through generation-fenced read-only leases acquired per bounded chunk and released immediately
//!   afterward. Revoking a handle drops its backing once active chunk leases end and rejects all
//!   subsequent chunk accesses with [`ComputeError::MappingLost`] without stale reads.
//! - **Explicit scalar reference selection ([`ComputeMathProfile::ScalarReference`])**: always
//!   available alongside [`ComputeMathProfile::Dispatched`] for bit-for-bit comparison.

use crate::f32ref::{self, AttentionMask, F32LinearAccumulation, F32SoftmaxArithmetic};
use crate::int8::{self, Int8Tier, QuantizedMatrix};
use crate::packed_gemm::{self, F32GemmLevel};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard};

/// Output-column chunk width for Q8 / W8A16 mapping-backed kernel stages.
const Q8_CHUNK_COLS: usize = 16;
/// Output-column chunk width for dense f32 mapping-backed stages.
/// A multiple of every `packed_gemm` register-tile width (8, 16, 32) so every chunk stays on the
/// full packed path and remains bit-identical to the unchunked scalar/packed kernels.
const F32_CHUNK_COLS: usize = packed_gemm::STRIPE_COLUMNS;
/// Element chunk width for elementwise cancellation checks.
const ELEMENTWISE_CHUNK: usize = 64;

/// Synthesis kernel stage identifier for diagnostics, errors, and stage reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageKind {
    RmsNorm,
    LinearQ8Dynamic,
    LinearW8A16,
    GqaAttention,
    LinearF32,
    Gelu,
}

impl StageKind {
    /// Stable machine-readable stage name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RmsNorm => "rms_norm",
            Self::LinearQ8Dynamic => "linear_q8_dynamic",
            Self::LinearW8A16 => "linear_w8a16",
            Self::GqaAttention => "gqa_attention",
            Self::LinearF32 => "linear_f32",
            Self::Gelu => "gelu",
        }
    }
}

/// Selects between the strict scalar reference implementation and the dispatched pure-Rust /
/// ISA-accelerated route available in this build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeMathProfile {
    /// Strict left-to-right scalar reference (`Int8Tier::Scalar`, `F32GemmLevel::Portable`).
    ScalarReference,
    /// Dispatched tier available in this build (`Int8Tier::dispatch()`, `F32GemmLevel::dispatch()`),
    /// pinned bit-identical to [`Self::ScalarReference`].
    Dispatched,
}

impl ComputeMathProfile {
    /// Stable machine-readable name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ScalarReference => "scalar-reference",
            Self::Dispatched => "dispatched",
        }
    }

    #[must_use]
    fn int8_tier(self) -> Int8Tier {
        match self {
            Self::ScalarReference => Int8Tier::Scalar,
            Self::Dispatched => Int8Tier::dispatch(),
        }
    }

    #[must_use]
    fn f32_gemm_level(self) -> F32GemmLevel {
        match self {
            Self::ScalarReference => F32GemmLevel::Portable,
            Self::Dispatched => F32GemmLevel::dispatch(),
        }
    }
}

/// Bounded typed errors returned by the compute interface.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComputeError {
    /// Caller supplied a zero worker grant.
    InvalidWorkerGrant { requested: usize },
    /// Input, weight, mask, or output dimensions disagreed with the stage contract.
    InvalidShape {
        stage: StageKind,
        detail: &'static str,
    },
    /// Caller-provided scratch buffer was smaller than the stage's bounded requirement.
    InsufficientScratch {
        stage: StageKind,
        required_bytes: usize,
        available_bytes: usize,
    },
    /// A weight mapping was revoked or its generation changed before or during execution.
    MappingLost {
        mapping_id: u64,
        expected_generation: u64,
        observed_generation: u64,
    },
    /// A mapping view named an offset/length outside the handle's byte extent.
    MappingOutOfBounds {
        mapping_id: u64,
        offset: usize,
        len: usize,
        mapping_len: usize,
    },
    /// Caller cancelled execution via [`CancellationToken`].
    Cancelled {
        stage: StageKind,
        completed_units: usize,
        total_units: usize,
    },
    /// The injected [`WorkExecutor`] was shut down before or while waiting to dispatch.
    ExecutorShutdown,
    /// A worker partition panicked inside the executor.
    ExecutorPanicked,
}

impl fmt::Display for ComputeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWorkerGrant { requested } => {
                write!(f, "invalid worker grant: requested {requested}, need >= 1")
            }
            Self::InvalidShape { stage, detail } => {
                write!(f, "invalid shape for {}: {detail}", stage.as_str())
            }
            Self::InsufficientScratch {
                stage,
                required_bytes,
                available_bytes,
            } => write!(
                f,
                "insufficient scratch for {}: required {required_bytes} bytes, available {available_bytes} bytes",
                stage.as_str()
            ),
            Self::MappingLost {
                mapping_id,
                expected_generation,
                observed_generation,
            } => write!(
                f,
                "mapping {mapping_id} lost (expected generation {expected_generation}, observed {observed_generation})"
            ),
            Self::MappingOutOfBounds {
                mapping_id,
                offset,
                len,
                mapping_len,
            } => write!(
                f,
                "mapping {mapping_id} slice [{offset}..+{len}] exceeds mapping length {mapping_len}"
            ),
            Self::Cancelled {
                stage,
                completed_units,
                total_units,
            } => write!(
                f,
                "stage {} cancelled after {completed_units}/{total_units} units",
                stage.as_str()
            ),
            Self::ExecutorShutdown => write!(f, "compute executor has been shut down"),
            Self::ExecutorPanicked => write!(f, "compute executor worker panicked"),
        }
    }
}

impl std::error::Error for ComputeError {}

/// Explicit per-stage compute worker budget granted by the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkerGrant {
    max_workers: usize,
}

impl WorkerGrant {
    /// Creates a validated worker grant (`max_workers >= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidWorkerGrant`] when `max_workers == 0`.
    pub fn new(max_workers: usize) -> Result<Self, ComputeError> {
        if max_workers == 0 {
            return Err(ComputeError::InvalidWorkerGrant { requested: 0 });
        }
        Ok(Self { max_workers })
    }

    /// Single-worker (serial) grant.
    #[must_use]
    pub const fn serial() -> Self {
        Self { max_workers: 1 }
    }

    /// Maximum worker slots this grant authorizes.
    #[must_use]
    pub const fn max_workers(self) -> usize {
        self.max_workers
    }
}

/// Cooperative, lock-free cancellation token injected by the caller.
#[derive(Clone, Debug, Default)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl CancellationToken {
    /// Creates a live, uncancelled token.
    #[must_use]
    pub fn new() -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Signals cancellation; idempotent and lock-free.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Whether cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// Resource accounting snapshot for a [`MappingHandle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappingAccounting {
    pub mapping_id: u64,
    pub generation: u64,
    pub byte_len: usize,
    pub active: bool,
    pub active_leases: usize,
    pub total_leases: u64,
    pub mapping_loss_rejections: u64,
    pub backing_dropped: bool,
}

enum MappingBacking {
    OwnedBytes(Arc<[u8]>),
    #[cfg(feature = "host-adapter")]
    HostMapped(Arc<crate::mmap::MappedFile>),
}

impl MappingBacking {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::OwnedBytes(bytes) => bytes,
            #[cfg(feature = "host-adapter")]
            Self::HostMapped(mapped) => mapped.as_slice(),
        }
    }
}

struct MappingInner {
    mapping_id: u64,
    byte_len: usize,
    generation: AtomicU64,
    revoked: AtomicBool,
    active_leases: AtomicUsize,
    total_leases: AtomicU64,
    mapping_loss_rejections: AtomicU64,
    backing_dropped: AtomicBool,
    backing: RwLock<Option<MappingBacking>>,
}

impl MappingInner {
    fn try_reclaim_backing(&self) {
        if !self.revoked.load(Ordering::Acquire) {
            return;
        }
        if let Ok(mut guard) = self.backing.try_write()
            && self.active_leases.load(Ordering::Acquire) == 0
            && guard.take().is_some()
        {
            self.backing_dropped.store(true, Ordering::Release);
        }
    }
}

/// Generation-fenced, revocable read-only weight mapping handle injected by the caller.
///
/// The kernel crate never opens files or calls `mmap` through this type; callers inject either
/// in-memory bytes ([`MappingHandle::from_bytes`]) or a host-adapter-managed mapping
/// (`host::HostMappingAdapter::open_file`).
#[derive(Clone)]
pub struct MappingHandle {
    inner: Arc<MappingInner>,
}

impl fmt::Debug for MappingHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MappingHandle")
            .field("accounting", &self.accounting())
            .finish()
    }
}

struct MappingLease<'a> {
    inner: &'a MappingInner,
    guard: Option<RwLockReadGuard<'a, Option<MappingBacking>>>,
}

impl MappingLease<'_> {
    fn bytes(&self) -> &[u8] {
        self.guard
            .as_ref()
            .and_then(|guard| guard.as_ref())
            .map_or(&[], MappingBacking::as_slice)
    }
}

impl Drop for MappingLease<'_> {
    fn drop(&mut self) {
        // Release the read lock BEFORE decrementing `active_leases` and reclaiming revoked
        // backing so `try_write()` immediately succeeds when the last active lease finishes.
        drop(self.guard.take());
        if self.inner.active_leases.fetch_sub(1, Ordering::AcqRel) == 1
            && self.inner.revoked.load(Ordering::Acquire)
        {
            self.inner.try_reclaim_backing();
        }
    }
}

impl MappingHandle {
    /// Creates a revocable mapping handle over caller-owned read-only bytes (zero host I/O).
    #[must_use]
    pub fn from_bytes(mapping_id: u64, bytes: impl Into<Arc<[u8]>>) -> Self {
        let bytes = bytes.into();
        let byte_len = bytes.len();
        Self {
            inner: Arc::new(MappingInner {
                mapping_id,
                byte_len,
                generation: AtomicU64::new(1),
                revoked: AtomicBool::new(false),
                active_leases: AtomicUsize::new(0),
                total_leases: AtomicU64::new(0),
                mapping_loss_rejections: AtomicU64::new(0),
                backing_dropped: AtomicBool::new(false),
                backing: RwLock::new(Some(MappingBacking::OwnedBytes(bytes))),
            }),
        }
    }

    #[cfg(feature = "host-adapter")]
    pub(crate) fn from_host_mapped(mapping_id: u64, mapped: Arc<crate::mmap::MappedFile>) -> Self {
        let byte_len = mapped.len();
        Self {
            inner: Arc::new(MappingInner {
                mapping_id,
                byte_len,
                generation: AtomicU64::new(1),
                revoked: AtomicBool::new(false),
                active_leases: AtomicUsize::new(0),
                total_leases: AtomicU64::new(0),
                mapping_loss_rejections: AtomicU64::new(0),
                backing_dropped: AtomicBool::new(false),
                backing: RwLock::new(Some(MappingBacking::HostMapped(mapped))),
            }),
        }
    }

    /// Caller-assigned identifier for this mapping.
    #[must_use]
    pub fn id(&self) -> u64 {
        self.inner.mapping_id
    }

    /// Current generation counter; incremented whenever the mapping is revoked.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.inner.generation.load(Ordering::Acquire)
    }

    /// Declared byte length of the mapping.
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.byte_len
    }

    /// Whether the mapping is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.byte_len == 0
    }

    /// Whether this mapping is still active (not revoked).
    #[must_use]
    pub fn is_live(&self) -> bool {
        !self.inner.revoked.load(Ordering::Acquire)
    }

    /// Whether the underlying backing allocation / OS mapping has been dropped.
    #[must_use]
    pub fn is_backing_dropped(&self) -> bool {
        self.inner.backing_dropped.load(Ordering::Acquire)
    }

    /// Revokes this mapping handle, bumps its generation, and drops its backing as soon as no
    /// bounded chunk lease holds it (immediately if idle, without blocking).
    pub fn revoke(&self) -> u64 {
        self.inner.revoked.store(true, Ordering::Release);
        let new_gen = self.inner.generation.fetch_add(1, Ordering::AcqRel) + 1;
        self.inner.try_reclaim_backing();
        new_gen
    }

    /// Snapshot of mapping lease/revocation accounting.
    #[must_use]
    pub fn accounting(&self) -> MappingAccounting {
        MappingAccounting {
            mapping_id: self.inner.mapping_id,
            generation: self.inner.generation.load(Ordering::Acquire),
            byte_len: self.inner.byte_len,
            active: !self.inner.revoked.load(Ordering::Acquire),
            active_leases: self.inner.active_leases.load(Ordering::Acquire),
            total_leases: self.inner.total_leases.load(Ordering::Acquire),
            mapping_loss_rejections: self.inner.mapping_loss_rejections.load(Ordering::Acquire),
            backing_dropped: self.inner.backing_dropped.load(Ordering::Acquire),
        }
    }

    fn is_live_at(&self, expected_generation: u64) -> bool {
        !self.inner.revoked.load(Ordering::Acquire)
            && self.inner.generation.load(Ordering::Acquire) == expected_generation
    }

    fn validate_generation(&self, expected_generation: u64) -> Result<(), ComputeError> {
        let observed = self.inner.generation.load(Ordering::Acquire);
        if self.inner.revoked.load(Ordering::Acquire) || observed != expected_generation {
            self.inner
                .mapping_loss_rejections
                .fetch_add(1, Ordering::Relaxed);
            return Err(ComputeError::MappingLost {
                mapping_id: self.inner.mapping_id,
                expected_generation,
                observed_generation: observed,
            });
        }
        Ok(())
    }

    fn acquire_lease(&self, expected_generation: u64) -> Result<MappingLease<'_>, ComputeError> {
        self.validate_generation(expected_generation)?;
        let guard = self
            .inner
            .backing
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let observed = self.inner.generation.load(Ordering::Acquire);
        if self.inner.revoked.load(Ordering::Acquire)
            || observed != expected_generation
            || guard.is_none()
        {
            drop(guard);
            self.inner
                .mapping_loss_rejections
                .fetch_add(1, Ordering::Relaxed);
            return Err(ComputeError::MappingLost {
                mapping_id: self.inner.mapping_id,
                expected_generation,
                observed_generation: observed,
            });
        }
        self.inner.active_leases.fetch_add(1, Ordering::AcqRel);
        self.inner.total_leases.fetch_add(1, Ordering::Relaxed);
        Ok(MappingLease {
            inner: &self.inner,
            guard: Some(guard),
        })
    }
}

/// Validated byte-range descriptor for a quantized `[n, k]` weight matrix inside a
/// [`MappingHandle`].
#[derive(Clone, Debug)]
pub struct Q8WeightMapping {
    mapping: MappingHandle,
    expected_generation: u64,
    data_offset: usize,
    scales_offset: usize,
    bias_offset: Option<usize>,
    n: usize,
    k: usize,
}

impl Q8WeightMapping {
    /// Binds a quantized `[n, k]` weight matrix and optional `[n]` f32 bias inside `mapping`.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::MappingLost`] if `mapping` is already revoked, or
    /// [`ComputeError::MappingOutOfBounds`] if any byte span exceeds `mapping.len()`.
    pub fn new(
        mapping: MappingHandle,
        data_offset: usize,
        scales_offset: usize,
        bias_offset: Option<usize>,
        n: usize,
        k: usize,
    ) -> Result<Self, ComputeError> {
        let expected_generation = mapping.generation();
        mapping.validate_generation(expected_generation)?;
        let data_bytes = n.checked_mul(k).ok_or(ComputeError::MappingOutOfBounds {
            mapping_id: mapping.id(),
            offset: data_offset,
            len: usize::MAX,
            mapping_len: mapping.len(),
        })?;
        let scales_bytes = n.checked_mul(4).ok_or(ComputeError::MappingOutOfBounds {
            mapping_id: mapping.id(),
            offset: scales_offset,
            len: usize::MAX,
            mapping_len: mapping.len(),
        })?;
        validate_mapping_span(&mapping, data_offset, data_bytes)?;
        validate_mapping_span(&mapping, scales_offset, scales_bytes)?;
        if let Some(bias_off) = bias_offset {
            validate_mapping_span(&mapping, bias_off, scales_bytes)?;
        }
        Ok(Self {
            mapping,
            expected_generation,
            data_offset,
            scales_offset,
            bias_offset,
            n,
            k,
        })
    }

    /// Packs a [`QuantizedMatrix`] and optional bias into a fresh in-memory [`MappingHandle`] and
    /// returns both the controller handle and its validated [`Q8WeightMapping`] view.
    #[must_use]
    pub fn from_quantized(
        mapping_id: u64,
        weight: &QuantizedMatrix,
        bias: Option<&[f32]>,
    ) -> (MappingHandle, Self) {
        if let Some(bias) = bias {
            assert_eq!(bias.len(), weight.n, "bias length must equal n");
        }
        let data_len = weight.data.len();
        let scales_offset = align_up(data_len, 4);
        let scales_len = weight.scales.len() * 4;
        let bias_offset = bias.map(|_| scales_offset + scales_len);
        let total_len = bias_offset.map_or(scales_offset + scales_len, |off| off + scales_len);
        let mut bytes = vec![0_u8; total_len];
        for (dst, &val) in bytes[..data_len].iter_mut().zip(&weight.data) {
            *dst = val.to_ne_bytes()[0];
        }
        for (idx, &scale) in weight.scales.iter().enumerate() {
            let start = scales_offset + idx * 4;
            bytes[start..start + 4].copy_from_slice(&scale.to_le_bytes());
        }
        if let (Some(bias), Some(off)) = (bias, bias_offset) {
            for (idx, &b) in bias.iter().enumerate() {
                let start = off + idx * 4;
                bytes[start..start + 4].copy_from_slice(&b.to_le_bytes());
            }
        }
        let handle = MappingHandle::from_bytes(mapping_id, bytes);
        let view = Self::new(
            handle.clone(),
            0,
            scales_offset,
            bias_offset,
            weight.n,
            weight.k,
        )
        .expect("freshly packed Q8 mapping is always valid and in bounds");
        (handle, view)
    }

    /// Output rows `n`.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// Reduction depth `k`.
    #[must_use]
    pub const fn k(&self) -> usize {
        self.k
    }

    /// Whether an optional bias vector is attached.
    #[must_use]
    pub const fn has_bias(&self) -> bool {
        self.bias_offset.is_some()
    }

    /// Underlying mapping handle.
    #[must_use]
    pub const fn mapping(&self) -> &MappingHandle {
        &self.mapping
    }
}

/// Validated byte-range descriptor for a dense f32 `[n, k]` weight matrix (and optional `[n]`
/// bias) stored as little-endian IEEE 754 `f32` values inside a [`MappingHandle`].
#[derive(Clone, Debug)]
pub struct F32WeightMapping {
    mapping: MappingHandle,
    expected_generation: u64,
    weight_offset: usize,
    bias_offset: Option<usize>,
    n: usize,
    k: usize,
}

impl F32WeightMapping {
    /// Binds a dense f32 `[n, k]` weight matrix and optional `[n]` bias inside `mapping`.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::MappingLost`] if `mapping` is already revoked, or
    /// [`ComputeError::MappingOutOfBounds`] if any byte span exceeds `mapping.len()`.
    pub fn new(
        mapping: MappingHandle,
        weight_offset: usize,
        bias_offset: Option<usize>,
        n: usize,
        k: usize,
    ) -> Result<Self, ComputeError> {
        let expected_generation = mapping.generation();
        mapping.validate_generation(expected_generation)?;
        let weight_bytes = n
            .checked_mul(k)
            .and_then(|elems| elems.checked_mul(4))
            .ok_or(ComputeError::MappingOutOfBounds {
                mapping_id: mapping.id(),
                offset: weight_offset,
                len: usize::MAX,
                mapping_len: mapping.len(),
            })?;
        validate_mapping_span(&mapping, weight_offset, weight_bytes)?;
        if let Some(bias_off) = bias_offset {
            let bias_bytes = n.checked_mul(4).ok_or(ComputeError::MappingOutOfBounds {
                mapping_id: mapping.id(),
                offset: bias_off,
                len: usize::MAX,
                mapping_len: mapping.len(),
            })?;
            validate_mapping_span(&mapping, bias_off, bias_bytes)?;
        }
        Ok(Self {
            mapping,
            expected_generation,
            weight_offset,
            bias_offset,
            n,
            k,
        })
    }

    /// Packs `[n, k]` f32 weights and optional `[n]` bias into an in-memory [`MappingHandle`].
    #[must_use]
    pub fn from_slices(
        mapping_id: u64,
        weight: &[f32],
        bias: Option<&[f32]>,
        n: usize,
        k: usize,
    ) -> (MappingHandle, Self) {
        assert_eq!(weight.len(), n * k, "weight must be [n, k]");
        if let Some(bias) = bias {
            assert_eq!(bias.len(), n, "bias must be [n]");
        }
        let weight_bytes = weight.len() * 4;
        let bias_offset = bias.map(|_| weight_bytes);
        let total_len = bias.map_or(weight_bytes, |b| weight_bytes + b.len() * 4);
        let mut bytes = vec![0_u8; total_len];
        for (idx, &val) in weight.iter().enumerate() {
            let start = idx * 4;
            bytes[start..start + 4].copy_from_slice(&val.to_le_bytes());
        }
        if let (Some(bias), Some(off)) = (bias, bias_offset) {
            for (idx, &b) in bias.iter().enumerate() {
                let start = off + idx * 4;
                bytes[start..start + 4].copy_from_slice(&b.to_le_bytes());
            }
        }
        let handle = MappingHandle::from_bytes(mapping_id, bytes);
        let view = Self::new(handle.clone(), 0, bias_offset, n, k)
            .expect("freshly packed f32 mapping is always valid and in bounds");
        (handle, view)
    }

    /// Output rows `n`.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// Reduction depth `k`.
    #[must_use]
    pub const fn k(&self) -> usize {
        self.k
    }

    /// Underlying mapping handle.
    #[must_use]
    pub const fn mapping(&self) -> &MappingHandle {
        &self.mapping
    }
}

fn validate_mapping_span(
    mapping: &MappingHandle,
    offset: usize,
    len: usize,
) -> Result<(), ComputeError> {
    let end = offset
        .checked_add(len)
        .ok_or(ComputeError::MappingOutOfBounds {
            mapping_id: mapping.id(),
            offset,
            len,
            mapping_len: mapping.len(),
        })?;
    if end > mapping.len() {
        return Err(ComputeError::MappingOutOfBounds {
            mapping_id: mapping.id(),
            offset,
            len,
            mapping_len: mapping.len(),
        });
    }
    Ok(())
}

const fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

/// Complete byte-level accounting for caller-injected [`ScratchBuffer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchAccounting {
    /// Total byte budget configured by the caller.
    pub capacity_bytes: usize,
    /// Bytes currently reserved by an active stage (always 0 when idle).
    pub active_bytes: usize,
    /// High-water mark across all admitted stages.
    pub peak_bytes: usize,
    /// Byte demand of the most recent admission check (admitted or rejected).
    pub last_requested_bytes: usize,
    /// Total stage scratch reservations granted.
    pub allocations_total: u64,
    /// Total stage scratch reservations released.
    pub releases_total: u64,
    /// Number of stages rejected with [`ComputeError::InsufficientScratch`].
    pub insufficient_rejections: u64,
}

/// Caller-owned bounded scratch buffer with exact byte accounting and zero per-stage heap
/// allocation during execution.
#[derive(Debug)]
pub struct ScratchBuffer {
    capacity_bytes: usize,
    f32_storage: Vec<f32>,
    i8_storage: Vec<i8>,
    accounting: ScratchAccounting,
}

impl ScratchBuffer {
    /// Allocates a bounded scratch buffer of `capacity_bytes` up front.
    #[must_use]
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_bytes,
            f32_storage: vec![0.0_f32; capacity_bytes / 4],
            i8_storage: vec![0_i8; capacity_bytes],
            accounting: ScratchAccounting {
                capacity_bytes,
                active_bytes: 0,
                peak_bytes: 0,
                last_requested_bytes: 0,
                allocations_total: 0,
                releases_total: 0,
                insufficient_rejections: 0,
            },
        }
    }

    /// Configured scratch budget in bytes.
    #[must_use]
    pub const fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    /// Current scratch accounting snapshot.
    #[must_use]
    pub const fn accounting(&self) -> ScratchAccounting {
        self.accounting
    }

    fn reserve(
        &mut self,
        stage: StageKind,
        req_f32s: usize,
        req_i8s: usize,
    ) -> Result<ScratchLease<'_>, ComputeError> {
        let required_bytes = scratch_bytes_for(req_f32s, req_i8s);
        self.accounting.last_requested_bytes = required_bytes;
        if required_bytes > self.capacity_bytes
            || req_f32s > self.f32_storage.len()
            || req_i8s > self.i8_storage.len()
        {
            self.accounting.insufficient_rejections =
                self.accounting.insufficient_rejections.saturating_add(1);
            return Err(ComputeError::InsufficientScratch {
                stage,
                required_bytes,
                available_bytes: self.capacity_bytes,
            });
        }
        self.accounting.active_bytes = required_bytes;
        self.accounting.peak_bytes = self.accounting.peak_bytes.max(required_bytes);
        self.accounting.allocations_total = self.accounting.allocations_total.saturating_add(1);
        Ok(ScratchLease {
            f32_slice: &mut self.f32_storage[..req_f32s],
            i8_slice: &mut self.i8_storage[..req_i8s],
            accounting: &mut self.accounting,
            reserved_bytes: required_bytes,
        })
    }
}

struct ScratchLease<'a> {
    f32_slice: &'a mut [f32],
    i8_slice: &'a mut [i8],
    accounting: &'a mut ScratchAccounting,
    reserved_bytes: usize,
}

impl Drop for ScratchLease<'_> {
    fn drop(&mut self) {
        self.accounting.active_bytes = self
            .accounting
            .active_bytes
            .saturating_sub(self.reserved_bytes);
        self.accounting.releases_total = self.accounting.releases_total.saturating_add(1);
    }
}

const fn scratch_bytes_for(f32_count: usize, i8_count: usize) -> usize {
    f32_count.saturating_mul(4).saturating_add(i8_count)
}

/// Exact scratch bytes required for [`ComputeSession::linear_q8_dynamic`].
#[must_use]
pub fn required_scratch_linear_q8_dynamic(m: usize, n: usize, k: usize, workers: usize) -> usize {
    let partitions = q8_partition_count(n, workers.max(1));
    let (req_f32s, req_i8s) = q8_dynamic_scratch_counts(m, n, k, partitions);
    scratch_bytes_for(req_f32s, req_i8s)
}

/// Exact scratch bytes required for [`ComputeSession::linear_w8a16`].
#[must_use]
pub fn required_scratch_linear_w8a16(m: usize, n: usize, k: usize, workers: usize) -> usize {
    let partitions = q8_partition_count(n, workers.max(1));
    let (req_f32s, req_i8s) = w8a16_scratch_counts(m, n, k, partitions);
    scratch_bytes_for(req_f32s, req_i8s)
}

/// Exact scratch bytes required for [`ComputeSession::linear_f32`].
#[must_use]
pub fn required_scratch_linear_f32(
    m: usize,
    k: usize,
    n: usize,
    workers: usize,
    profile: ComputeMathProfile,
) -> usize {
    let partitions = f32_partition_count(n, workers.max(1));
    let req_f32s = f32_linear_scratch_floats(m, k, n, partitions, profile.f32_gemm_level());
    scratch_bytes_for(req_f32s, 0)
}

/// Exact scratch bytes required for [`ComputeSession::gqa_attention`].
#[must_use]
pub fn required_scratch_gqa_attention(
    query_positions: usize,
    key_positions: usize,
    q_heads: usize,
    head_dim: usize,
    workers: usize,
) -> usize {
    let partitions = attention_partition_count(q_heads, workers.max(1));
    let req_f32s = attention_scratch_floats(
        query_positions,
        key_positions,
        q_heads,
        head_dim,
        partitions,
    );
    scratch_bytes_for(req_f32s, 0)
}

/// Exact scratch bytes required for [`ComputeSession::rms_norm`].
#[must_use]
pub const fn required_scratch_rms_norm(rows: usize, dim: usize) -> usize {
    scratch_bytes_for(rows.saturating_mul(dim), 0)
}

/// Exact scratch bytes required for [`ComputeSession::gelu`].
#[must_use]
pub const fn required_scratch_gelu(len: usize) -> usize {
    scratch_bytes_for(len, 0)
}

fn q8_partition_count(n: usize, requested_workers: usize) -> usize {
    if n == 0 {
        return 1;
    }
    requested_workers.min(n.div_ceil(Q8_CHUNK_COLS)).max(1)
}

fn f32_partition_count(n: usize, requested_workers: usize) -> usize {
    if n == 0 {
        return 1;
    }
    requested_workers.min(n.div_ceil(F32_CHUNK_COLS)).max(1)
}

fn attention_partition_count(q_heads: usize, requested_workers: usize) -> usize {
    if q_heads == 0 {
        return 1;
    }
    requested_workers.min(q_heads).max(1)
}

fn q8_dynamic_scratch_counts(m: usize, n: usize, k: usize, partitions: usize) -> (usize, usize) {
    // f32: x_scales[m] + staged_out[m * n] + per-partition (chunk_scales[16] + chunk_bias[16])
    let per_part_f32s = Q8_CHUNK_COLS * 2;
    let req_f32s = m
        .saturating_add(m.saturating_mul(n))
        .saturating_add(partitions.saturating_mul(per_part_f32s));
    // i8: x_q[m * k] + per-partition chunk_weights[16 * k]
    let per_part_i8s = Q8_CHUNK_COLS.saturating_mul(k);
    let req_i8s = m
        .saturating_mul(k)
        .saturating_add(partitions.saturating_mul(per_part_i8s));
    (req_f32s, req_i8s)
}

fn w8a16_scratch_counts(m: usize, n: usize, k: usize, partitions: usize) -> (usize, usize) {
    // f32: staged_out[m * n] + per-partition (chunk_scales[16] + chunk_bias[16])
    let per_part_f32s = Q8_CHUNK_COLS * 2;
    let req_f32s = m
        .saturating_mul(n)
        .saturating_add(partitions.saturating_mul(per_part_f32s));
    // i8: per-partition chunk_weights[16 * k]
    let req_i8s = partitions.saturating_mul(Q8_CHUNK_COLS.saturating_mul(k));
    (req_f32s, req_i8s)
}

fn f32_linear_scratch_floats(
    m: usize,
    k: usize,
    n: usize,
    partitions: usize,
    level: F32GemmLevel,
) -> usize {
    let panel_floats = packed_gemm::required_panel_floats(level, k);
    let chunk_weight_floats = F32_CHUNK_COLS.saturating_mul(k);
    let chunk_bias_floats = F32_CHUNK_COLS;
    let chunk_out_floats = m.saturating_mul(F32_CHUNK_COLS);
    let per_part = panel_floats
        .saturating_add(chunk_weight_floats)
        .saturating_add(chunk_bias_floats)
        .saturating_add(chunk_out_floats);
    m.saturating_mul(n)
        .saturating_add(partitions.saturating_mul(per_part))
}

fn attention_scratch_floats(
    query_positions: usize,
    key_positions: usize,
    q_heads: usize,
    head_dim: usize,
    partitions: usize,
) -> usize {
    query_positions
        .saturating_mul(q_heads)
        .saturating_mul(head_dim)
        .saturating_add(partitions.saturating_mul(key_positions))
}

/// Complete worker lifecycle and dispatch accounting for a [`WorkExecutor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkerAccounting {
    pub max_workers: usize,
    pub spawned_workers: usize,
    pub joined_workers: usize,
    pub active_workers: usize,
    pub peak_active_workers: usize,
    pub dispatches_completed: u64,
    pub rejected_after_shutdown: u64,
    pub shutdown: bool,
}

/// Caller-supplied parallel execution substrate.
///
/// The portable compute core never spawns OS threads directly; instead callers pass either
/// [`SerialExecutor`] (zero threads) or a bounded host/service executor such as
/// `host::HostWorkerPool`.
pub trait WorkExecutor: Sync {
    /// Maximum worker slots this executor can engage (including the calling thread).
    fn max_workers(&self) -> usize;

    /// Executes disjoint partition indices `0..partitions` with at most `requested_workers`
    /// worker slots, returning the actual number of worker slots engaged for this dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidWorkerGrant`] when `requested_workers == 0`,
    /// [`ComputeError::ExecutorShutdown`] if the executor is shut down, or
    /// [`ComputeError::ExecutorPanicked`] if a worker panicked.
    fn execute_partitions(
        &self,
        requested_workers: usize,
        partitions: usize,
        work: &(dyn Fn(usize) + Sync),
    ) -> Result<usize, ComputeError>;

    /// Resource and lifecycle accounting snapshot.
    fn accounting(&self) -> WorkerAccounting;
}

/// Zero-thread portable [`WorkExecutor`] that runs all partitions synchronously on the caller.
#[derive(Debug, Default)]
pub struct SerialExecutor {
    shutdown: AtomicBool,
    active: AtomicUsize,
    peak_active: AtomicUsize,
    dispatches_completed: AtomicU64,
    rejected_after_shutdown: AtomicU64,
}

impl SerialExecutor {
    /// Creates a new active serial executor (spawns zero OS threads).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            shutdown: AtomicBool::new(false),
            active: AtomicUsize::new(0),
            peak_active: AtomicUsize::new(0),
            dispatches_completed: AtomicU64::new(0),
            rejected_after_shutdown: AtomicU64::new(0),
        }
    }

    /// Marks the executor shut down; all subsequent dispatches fail with
    /// [`ComputeError::ExecutorShutdown`].
    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
    }
}

impl WorkExecutor for SerialExecutor {
    fn max_workers(&self) -> usize {
        if self.shutdown.load(Ordering::Acquire) {
            0
        } else {
            1
        }
    }

    fn execute_partitions(
        &self,
        requested_workers: usize,
        partitions: usize,
        work: &(dyn Fn(usize) + Sync),
    ) -> Result<usize, ComputeError> {
        if requested_workers == 0 {
            return Err(ComputeError::InvalidWorkerGrant { requested: 0 });
        }
        if self.shutdown.load(Ordering::Acquire) {
            self.rejected_after_shutdown.fetch_add(1, Ordering::Relaxed);
            return Err(ComputeError::ExecutorShutdown);
        }
        if partitions == 0 {
            self.dispatches_completed.fetch_add(1, Ordering::Relaxed);
            return Ok(0);
        }
        self.active.store(1, Ordering::Release);
        self.peak_active.fetch_max(1, Ordering::Relaxed);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            for partition in 0..partitions {
                work(partition);
            }
        }));
        self.active.store(0, Ordering::Release);
        if outcome.is_err() {
            return Err(ComputeError::ExecutorPanicked);
        }
        self.dispatches_completed.fetch_add(1, Ordering::Relaxed);
        Ok(1)
    }

    fn accounting(&self) -> WorkerAccounting {
        let is_shutdown = self.shutdown.load(Ordering::Acquire);
        WorkerAccounting {
            max_workers: usize::from(!is_shutdown),
            spawned_workers: 0,
            joined_workers: 0,
            active_workers: self.active.load(Ordering::Acquire),
            peak_active_workers: self.peak_active.load(Ordering::Acquire),
            dispatches_completed: self.dispatches_completed.load(Ordering::Acquire),
            rejected_after_shutdown: self.rejected_after_shutdown.load(Ordering::Acquire),
            shutdown: is_shutdown,
        }
    }
}

/// Optional per-stage execution hooks (used by deterministic audit/fault tests without sleeps).
#[derive(Clone, Copy, Default)]
pub struct StageHooks<'a> {
    /// Invoked after each bounded chunk completes inside a partition with `(stage, chunk_index)`.
    pub on_chunk_complete: Option<&'a (dyn Fn(StageKind, usize) + Sync)>,
}

/// Per-stage execution receipt capturing exact worker count, math profile, and scratch usage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageReport {
    pub stage: StageKind,
    pub math_profile: ComputeMathProfile,
    pub requested_workers: usize,
    pub actual_workers: usize,
    pub partitions: usize,
    pub scratch_bytes_used: usize,
    pub int8_tier: Option<Int8Tier>,
    pub f32_gemm_level: Option<F32GemmLevel>,
}

/// Bounded compute session tying together caller-injected executor, scratch, cancellation, and
/// math profile selection.
pub struct ComputeSession<'a, E: WorkExecutor + ?Sized> {
    executor: &'a E,
    scratch: &'a mut ScratchBuffer,
    cancel: CancellationToken,
    profile: ComputeMathProfile,
    hooks: StageHooks<'a>,
}

impl<'a, E: WorkExecutor + ?Sized> ComputeSession<'a, E> {
    /// Creates a new bounded compute session.
    pub fn new(
        executor: &'a E,
        scratch: &'a mut ScratchBuffer,
        cancel: CancellationToken,
        profile: ComputeMathProfile,
    ) -> Self {
        Self {
            executor,
            scratch,
            cancel,
            profile,
            hooks: StageHooks::default(),
        }
    }

    /// Attaches optional deterministic chunk-completion hooks.
    #[must_use]
    pub fn with_hooks(mut self, hooks: StageHooks<'a>) -> Self {
        self.hooks = hooks;
        self
    }

    /// Active math profile (`ScalarReference` vs `Dispatched`).
    #[must_use]
    pub const fn math_profile(&self) -> ComputeMathProfile {
        self.profile
    }

    /// Current scratch accounting snapshot.
    #[must_use]
    pub fn scratch_accounting(&self) -> ScratchAccounting {
        self.scratch.accounting()
    }

    /// Current executor worker accounting snapshot.
    #[must_use]
    pub fn worker_accounting(&self) -> WorkerAccounting {
        self.executor.accounting()
    }

    /// Bounded RMSNorm stage using caller scratch and cancellation.
    ///
    /// Bit-identical to [`f32ref::rms_norm`].
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError`] on shape mismatch, insufficient scratch, or cancellation.
    pub fn rms_norm(
        &mut self,
        x: &[f32],
        weight: &[f32],
        eps: f32,
        rows: usize,
        dim: usize,
        out: &mut [f32],
    ) -> Result<StageReport, ComputeError> {
        let stage = StageKind::RmsNorm;
        let expected = rows.checked_mul(dim).ok_or(ComputeError::InvalidShape {
            stage,
            detail: "rows * dim overflow",
        })?;
        if dim == 0 || x.len() != expected || out.len() != expected || weight.len() != dim {
            return Err(ComputeError::InvalidShape {
                stage,
                detail: "dim must be > 0, x/out must be [rows, dim], and weight must be [dim]",
            });
        }
        if self.cancel.is_cancelled() {
            return Err(ComputeError::Cancelled {
                stage,
                completed_units: 0,
                total_units: rows,
            });
        }
        let lease = self.scratch.reserve(stage, expected, 0)?;
        let scratch_bytes_used = lease.reserved_bytes;
        for row in 0..rows {
            if self.cancel.is_cancelled() {
                return Err(ComputeError::Cancelled {
                    stage,
                    completed_units: row,
                    total_units: rows,
                });
            }
            let base = row * dim;
            f32ref::rms_norm(
                &x[base..base + dim],
                weight,
                eps,
                1,
                dim,
                &mut lease.f32_slice[base..base + dim],
            );
            if let Some(cb) = self.hooks.on_chunk_complete {
                cb(stage, row);
            }
        }
        if self.cancel.is_cancelled() {
            return Err(ComputeError::Cancelled {
                stage,
                completed_units: rows,
                total_units: rows,
            });
        }
        out.copy_from_slice(lease.f32_slice);
        Ok(StageReport {
            stage,
            math_profile: self.profile,
            requested_workers: 1,
            actual_workers: 1,
            partitions: 1,
            scratch_bytes_used,
            int8_tier: None,
            f32_gemm_level: None,
        })
    }

    /// Bounded exact-erf GELU stage (`libm::erff` pure Rust) using caller scratch and cancellation.
    ///
    /// Bit-identical to [`f32ref::portable_gelu_f32`].
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError`] on shape mismatch, insufficient scratch, or cancellation.
    pub fn gelu(&mut self, x: &[f32], out: &mut [f32]) -> Result<StageReport, ComputeError> {
        let stage = StageKind::Gelu;
        if x.len() != out.len() {
            return Err(ComputeError::InvalidShape {
                stage,
                detail: "x and out lengths must match",
            });
        }
        let total_chunks = x.len().div_ceil(ELEMENTWISE_CHUNK);
        if self.cancel.is_cancelled() {
            return Err(ComputeError::Cancelled {
                stage,
                completed_units: 0,
                total_units: total_chunks,
            });
        }
        let lease = self.scratch.reserve(stage, x.len(), 0)?;
        let scratch_bytes_used = lease.reserved_bytes;
        for (chunk_idx, (src, dst)) in x
            .chunks(ELEMENTWISE_CHUNK)
            .zip(lease.f32_slice.chunks_mut(ELEMENTWISE_CHUNK))
            .enumerate()
        {
            if self.cancel.is_cancelled() {
                return Err(ComputeError::Cancelled {
                    stage,
                    completed_units: chunk_idx,
                    total_units: total_chunks,
                });
            }
            for (&val, slot) in src.iter().zip(dst.iter_mut()) {
                *slot = f32ref::portable_gelu_f32(val);
            }
            if let Some(cb) = self.hooks.on_chunk_complete {
                cb(stage, chunk_idx);
            }
        }
        if self.cancel.is_cancelled() {
            return Err(ComputeError::Cancelled {
                stage,
                completed_units: total_chunks,
                total_units: total_chunks,
            });
        }
        out.copy_from_slice(lease.f32_slice);
        Ok(StageReport {
            stage,
            math_profile: self.profile,
            requested_workers: 1,
            actual_workers: 1,
            partitions: 1,
            scratch_bytes_used,
            int8_tier: None,
            f32_gemm_level: None,
        })
    }

    /// Bounded W8A8 dynamic-activation quantized linear projection backed by a revocable
    /// [`Q8WeightMapping`], caller scratch, worker grant, and cancellation token.
    ///
    /// Bit-identical to [`int8::linear_q8_dynamic`].
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError`] on invalid shape, insufficient scratch, mapping loss,
    /// cancellation, or executor shutdown.
    pub fn linear_q8_dynamic(
        &mut self,
        x: &[f32],
        weight: &Q8WeightMapping,
        m: usize,
        grant: WorkerGrant,
        out: &mut [f32],
    ) -> Result<StageReport, ComputeError> {
        let stage = StageKind::LinearQ8Dynamic;
        let (n, k) = (weight.n, weight.k);
        let mk = m.checked_mul(k).ok_or(ComputeError::InvalidShape {
            stage,
            detail: "m * k overflow",
        })?;
        let mn = m.checked_mul(n).ok_or(ComputeError::InvalidShape {
            stage,
            detail: "m * n overflow",
        })?;
        if k == 0 || x.len() != mk || out.len() != mn {
            return Err(ComputeError::InvalidShape {
                stage,
                detail: "k must be > 0, x must be [m, k], and out must be [m, n]",
            });
        }
        let requested_workers = grant.max_workers();
        let partitions = q8_partition_count(n, requested_workers);
        if self.cancel.is_cancelled() {
            return Err(ComputeError::Cancelled {
                stage,
                completed_units: 0,
                total_units: partitions,
            });
        }
        weight
            .mapping
            .validate_generation(weight.expected_generation)?;
        if self.executor.max_workers() == 0 {
            let _ = self
                .executor
                .execute_partitions(requested_workers, 0, &|_| {});
            return Err(ComputeError::ExecutorShutdown);
        }

        let (req_f32s, req_i8s) = q8_dynamic_scratch_counts(m, n, k, partitions);
        let lease = self.scratch.reserve(stage, req_f32s, req_i8s)?;
        let scratch_bytes_used = lease.reserved_bytes;

        // Partition scratch deterministically without heap allocation:
        // f32: [x_scales: m] [staged_out: m * n] [per-part scales+bias: partitions * 32]
        // i8:  [x_q: m * k]  [per-part chunk weights: partitions * (16 * k)]
        let (x_scales, rest_f32) = lease.f32_slice.split_at_mut(m);
        let (staged_out, part_meta_f32) = rest_f32.split_at_mut(mn);
        let (x_q, part_w_i8) = lease.i8_slice.split_at_mut(mk);

        for (row_idx, ((x_row, q_row), scale)) in x
            .chunks_exact(k)
            .zip(x_q.chunks_exact_mut(k))
            .zip(x_scales.iter_mut())
            .enumerate()
        {
            if self.cancel.is_cancelled() {
                return Err(ComputeError::Cancelled {
                    stage,
                    completed_units: row_idx,
                    total_units: m,
                });
            }
            if !x_row.iter().all(|v| v.is_finite()) {
                return Err(ComputeError::InvalidShape {
                    stage,
                    detail: "non-finite activation value",
                });
            }
            *scale = int8::quantize_row_q8(x_row, q_row);
        }
        let x_q: &[i8] = x_q;
        let x_scales: &[f32] = x_scales;

        let ranges = partition_ranges(n, partitions, Q8_CHUNK_COLS);
        let mut slots: Vec<Mutex<Q8PartScratch<'_>>> = Vec::with_capacity(ranges.len());
        let mut out_rem = staged_out;
        let mut meta_rem = part_meta_f32;
        let mut wi8_rem = part_w_i8;
        for &(col_start, col_end) in &ranges {
            let stripe_n = col_end - col_start;
            let (out_slot, next_out) = out_rem.split_at_mut(m * stripe_n);
            out_rem = next_out;
            let (meta_slot, next_meta) = meta_rem.split_at_mut(Q8_CHUNK_COLS * 2);
            meta_rem = next_meta;
            let (w_slot, next_w) = wi8_rem.split_at_mut(Q8_CHUNK_COLS * k);
            wi8_rem = next_w;
            slots.push(Mutex::new(Q8PartScratch {
                col_start,
                col_end,
                out_slot,
                meta_slot,
                w_slot,
            }));
        }

        let tier = self.profile.int8_tier();
        let mapping_err: Mutex<Option<ComputeError>> = Mutex::new(None);
        let completed_chunks = AtomicUsize::new(0);
        let cancel = &self.cancel;
        let hooks = self.hooks;

        let actual_workers =
            self.executor
                .execute_partitions(requested_workers, ranges.len(), &|part_idx| {
                    let mut guard = slots[part_idx]
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let Q8PartScratch {
                        col_start,
                        col_end,
                        out_slot,
                        meta_slot,
                        w_slot,
                    } = &mut *guard;
                    let col_start = *col_start;
                    let stripe_n = *col_end - col_start;
                    let (chunk_scales, chunk_bias) = meta_slot.split_at_mut(Q8_CHUNK_COLS);

                    let mut local_col = 0;
                    while local_col < stripe_n {
                        if cancel.is_cancelled() {
                            return;
                        }
                        let chunk_n = (stripe_n - local_col).min(Q8_CHUNK_COLS);
                        let global_col = col_start + local_col;

                        // Acquire a short-lived generation-fenced lease for this chunk only.
                        let chunk_lease =
                            match weight.mapping.acquire_lease(weight.expected_generation) {
                                Ok(l) => l,
                                Err(err) => {
                                    let mut slot = mapping_err
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                    if slot.is_none() {
                                        *slot = Some(err);
                                    }
                                    return;
                                }
                            };
                        let raw = chunk_lease.bytes();
                        let w_src_start = weight.data_offset + global_col * k;
                        let w_src = &raw[w_src_start..w_src_start + chunk_n * k];
                        for (dst, &byte) in w_slot[..chunk_n * k].iter_mut().zip(w_src) {
                            *dst = i8::from_ne_bytes([byte]);
                        }
                        let s_src_start = weight.scales_offset + global_col * 4;
                        for (idx, dst) in chunk_scales[..chunk_n].iter_mut().enumerate() {
                            let off = s_src_start + idx * 4;
                            *dst = f32::from_le_bytes([
                                raw[off],
                                raw[off + 1],
                                raw[off + 2],
                                raw[off + 3],
                            ]);
                        }
                        let bias_slice = weight.bias_offset.map(|bias_off| {
                            let b_src_start = bias_off + global_col * 4;
                            for (idx, dst) in chunk_bias[..chunk_n].iter_mut().enumerate() {
                                let off = b_src_start + idx * 4;
                                *dst = f32::from_le_bytes([
                                    raw[off],
                                    raw[off + 1],
                                    raw[off + 2],
                                    raw[off + 3],
                                ]);
                            }
                            &chunk_bias[..chunk_n]
                        });
                        // Release the mapping lease before running compute so revocation never
                        // waits across chunks.
                        drop(chunk_lease);

                        let abort = || {
                            cancel.is_cancelled()
                                || !weight.mapping.is_live_at(weight.expected_generation)
                        };
                        // Write directly into partition's contiguous chunk region [m, chunk_n].
                        let chunk_out_start = local_col * m;
                        let chunk_out =
                            &mut out_slot[chunk_out_start..chunk_out_start + m * chunk_n];
                        let ok = int8::linear_q8_stripe_cancellable(
                            x_q,
                            x_scales,
                            &w_slot[..chunk_n * k],
                            &chunk_scales[..chunk_n],
                            bias_slice,
                            m,
                            chunk_n,
                            k,
                            tier,
                            chunk_out,
                            &abort,
                        );
                        if !ok {
                            if !weight.mapping.is_live_at(weight.expected_generation) {
                                let err = weight
                                    .mapping
                                    .validate_generation(weight.expected_generation)
                                    .unwrap_err();
                                let mut slot = mapping_err
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                if slot.is_none() {
                                    *slot = Some(err);
                                }
                            }
                            return;
                        }
                        let done = completed_chunks.fetch_add(1, Ordering::AcqRel);
                        if let Some(cb) = hooks.on_chunk_complete {
                            cb(stage, done);
                        }
                        local_col += chunk_n;
                    }
                })?;

        if let Some(err) = mapping_err
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            return Err(err);
        }
        weight
            .mapping
            .validate_generation(weight.expected_generation)?;
        let total_chunks = n.div_ceil(Q8_CHUNK_COLS);
        if self.cancel.is_cancelled() {
            return Err(ComputeError::Cancelled {
                stage,
                completed_units: completed_chunks.load(Ordering::Acquire),
                total_units: total_chunks,
            });
        }

        // Commit staged chunks into caller's row-major `out[m, n]` ONLY after every partition
        // completed cleanly without cancellation or mapping loss.
        for slot_mutex in slots {
            let part = slot_mutex
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let stripe_n = part.col_end - part.col_start;
            let mut local_col = 0;
            while local_col < stripe_n {
                let chunk_n = (stripe_n - local_col).min(Q8_CHUNK_COLS);
                let chunk_out = &part.out_slot[local_col * m..(local_col + chunk_n) * m];
                for row in 0..m {
                    let dst_base = row * n + part.col_start + local_col;
                    let src_base = row * chunk_n;
                    out[dst_base..dst_base + chunk_n]
                        .copy_from_slice(&chunk_out[src_base..src_base + chunk_n]);
                }
                local_col += chunk_n;
            }
        }

        Ok(StageReport {
            stage,
            math_profile: self.profile,
            requested_workers,
            actual_workers,
            partitions: ranges.len(),
            scratch_bytes_used,
            int8_tier: Some(tier),
            f32_gemm_level: None,
        })
    }

    /// Bounded W8A16 weight-only quantized linear projection backed by a revocable
    /// [`Q8WeightMapping`], caller scratch, worker grant, and cancellation token.
    ///
    /// Bit-identical to [`int8::linear_w8a16`].
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError`] on invalid shape, insufficient scratch, mapping loss,
    /// cancellation, or executor shutdown.
    pub fn linear_w8a16(
        &mut self,
        x: &[f32],
        weight: &Q8WeightMapping,
        m: usize,
        grant: WorkerGrant,
        out: &mut [f32],
    ) -> Result<StageReport, ComputeError> {
        let stage = StageKind::LinearW8A16;
        let (n, k) = (weight.n, weight.k);
        let mk = m.checked_mul(k).ok_or(ComputeError::InvalidShape {
            stage,
            detail: "m * k overflow",
        })?;
        let mn = m.checked_mul(n).ok_or(ComputeError::InvalidShape {
            stage,
            detail: "m * n overflow",
        })?;
        if k == 0 || x.len() != mk || out.len() != mn {
            return Err(ComputeError::InvalidShape {
                stage,
                detail: "k must be > 0, x must be [m, k], and out must be [m, n]",
            });
        }
        let requested_workers = grant.max_workers();
        let partitions = q8_partition_count(n, requested_workers);
        if self.cancel.is_cancelled() {
            return Err(ComputeError::Cancelled {
                stage,
                completed_units: 0,
                total_units: partitions,
            });
        }
        weight
            .mapping
            .validate_generation(weight.expected_generation)?;
        if self.executor.max_workers() == 0 {
            let _ = self
                .executor
                .execute_partitions(requested_workers, 0, &|_| {});
            return Err(ComputeError::ExecutorShutdown);
        }

        let (req_f32s, req_i8s) = w8a16_scratch_counts(m, n, k, partitions);
        let lease = self.scratch.reserve(stage, req_f32s, req_i8s)?;
        let scratch_bytes_used = lease.reserved_bytes;

        let (staged_out, part_meta_f32) = lease.f32_slice.split_at_mut(mn);
        let part_w_i8 = &mut *lease.i8_slice;

        let ranges = partition_ranges(n, partitions, Q8_CHUNK_COLS);
        let mut slots: Vec<Mutex<Q8PartScratch<'_>>> = Vec::with_capacity(ranges.len());
        let mut out_rem = staged_out;
        let mut meta_rem = part_meta_f32;
        let mut wi8_rem = part_w_i8;
        for &(col_start, col_end) in &ranges {
            let stripe_n = col_end - col_start;
            let (out_slot, next_out) = out_rem.split_at_mut(m * stripe_n);
            out_rem = next_out;
            let (meta_slot, next_meta) = meta_rem.split_at_mut(Q8_CHUNK_COLS * 2);
            meta_rem = next_meta;
            let (w_slot, next_w) = wi8_rem.split_at_mut(Q8_CHUNK_COLS * k);
            wi8_rem = next_w;
            slots.push(Mutex::new(Q8PartScratch {
                col_start,
                col_end,
                out_slot,
                meta_slot,
                w_slot,
            }));
        }

        let mapping_err: Mutex<Option<ComputeError>> = Mutex::new(None);
        let completed_chunks = AtomicUsize::new(0);
        let cancel = &self.cancel;
        let hooks = self.hooks;

        let actual_workers =
            self.executor
                .execute_partitions(requested_workers, ranges.len(), &|part_idx| {
                    let mut guard = slots[part_idx]
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let Q8PartScratch {
                        col_start,
                        col_end,
                        out_slot,
                        meta_slot,
                        w_slot,
                    } = &mut *guard;
                    let col_start = *col_start;
                    let stripe_n = *col_end - col_start;
                    let (chunk_scales, chunk_bias) = meta_slot.split_at_mut(Q8_CHUNK_COLS);

                    let mut local_col = 0;
                    while local_col < stripe_n {
                        if cancel.is_cancelled() {
                            return;
                        }
                        let chunk_n = (stripe_n - local_col).min(Q8_CHUNK_COLS);
                        let global_col = col_start + local_col;

                        let chunk_lease =
                            match weight.mapping.acquire_lease(weight.expected_generation) {
                                Ok(l) => l,
                                Err(err) => {
                                    let mut slot = mapping_err
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                    if slot.is_none() {
                                        *slot = Some(err);
                                    }
                                    return;
                                }
                            };
                        let raw = chunk_lease.bytes();
                        let w_src_start = weight.data_offset + global_col * k;
                        let w_src = &raw[w_src_start..w_src_start + chunk_n * k];
                        for (dst, &byte) in w_slot[..chunk_n * k].iter_mut().zip(w_src) {
                            *dst = i8::from_ne_bytes([byte]);
                        }
                        let s_src_start = weight.scales_offset + global_col * 4;
                        for (idx, dst) in chunk_scales[..chunk_n].iter_mut().enumerate() {
                            let off = s_src_start + idx * 4;
                            *dst = f32::from_le_bytes([
                                raw[off],
                                raw[off + 1],
                                raw[off + 2],
                                raw[off + 3],
                            ]);
                        }
                        let bias_slice = weight.bias_offset.map(|bias_off| {
                            let b_src_start = bias_off + global_col * 4;
                            for (idx, dst) in chunk_bias[..chunk_n].iter_mut().enumerate() {
                                let off = b_src_start + idx * 4;
                                *dst = f32::from_le_bytes([
                                    raw[off],
                                    raw[off + 1],
                                    raw[off + 2],
                                    raw[off + 3],
                                ]);
                            }
                            &chunk_bias[..chunk_n]
                        });
                        drop(chunk_lease);

                        let abort = || {
                            cancel.is_cancelled()
                                || !weight.mapping.is_live_at(weight.expected_generation)
                        };
                        let chunk_out_start = local_col * m;
                        let chunk_out =
                            &mut out_slot[chunk_out_start..chunk_out_start + m * chunk_n];
                        let ok = int8::linear_w8a16_stripe_cancellable(
                            x,
                            &w_slot[..chunk_n * k],
                            &chunk_scales[..chunk_n],
                            bias_slice,
                            m,
                            chunk_n,
                            k,
                            chunk_out,
                            &abort,
                        );
                        if !ok {
                            if !weight.mapping.is_live_at(weight.expected_generation) {
                                let err = weight
                                    .mapping
                                    .validate_generation(weight.expected_generation)
                                    .unwrap_err();
                                let mut slot = mapping_err
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                if slot.is_none() {
                                    *slot = Some(err);
                                }
                            }
                            return;
                        }
                        let done = completed_chunks.fetch_add(1, Ordering::AcqRel);
                        if let Some(cb) = hooks.on_chunk_complete {
                            cb(stage, done);
                        }
                        local_col += chunk_n;
                    }
                })?;

        if let Some(err) = mapping_err
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            return Err(err);
        }
        weight
            .mapping
            .validate_generation(weight.expected_generation)?;
        let total_chunks = n.div_ceil(Q8_CHUNK_COLS);
        if self.cancel.is_cancelled() {
            return Err(ComputeError::Cancelled {
                stage,
                completed_units: completed_chunks.load(Ordering::Acquire),
                total_units: total_chunks,
            });
        }

        for slot_mutex in slots {
            let part = slot_mutex
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let stripe_n = part.col_end - part.col_start;
            let mut local_col = 0;
            while local_col < stripe_n {
                let chunk_n = (stripe_n - local_col).min(Q8_CHUNK_COLS);
                let chunk_out = &part.out_slot[local_col * m..(local_col + chunk_n) * m];
                for row in 0..m {
                    let dst_base = row * n + part.col_start + local_col;
                    let src_base = row * chunk_n;
                    out[dst_base..dst_base + chunk_n]
                        .copy_from_slice(&chunk_out[src_base..src_base + chunk_n]);
                }
                local_col += chunk_n;
            }
        }

        Ok(StageReport {
            stage,
            math_profile: self.profile,
            requested_workers,
            actual_workers,
            partitions: ranges.len(),
            scratch_bytes_used,
            int8_tier: None,
            f32_gemm_level: None,
        })
    }

    /// Bounded dense f32 projection backed by a revocable [`F32WeightMapping`], caller-injected
    /// packed-panel scratch (zero TLS allocation), worker grant, and cancellation token.
    ///
    /// Bit-identical to [`f32ref::linear`] and [`packed_gemm::linear_packed`].
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError`] on invalid shape, insufficient scratch, mapping loss,
    /// cancellation, or executor shutdown.
    pub fn linear_f32(
        &mut self,
        x: &[f32],
        weight: &F32WeightMapping,
        m: usize,
        grant: WorkerGrant,
        out: &mut [f32],
    ) -> Result<StageReport, ComputeError> {
        let stage = StageKind::LinearF32;
        let (n, k) = (weight.n, weight.k);
        let mk = m.checked_mul(k).ok_or(ComputeError::InvalidShape {
            stage,
            detail: "m * k overflow",
        })?;
        let mn = m.checked_mul(n).ok_or(ComputeError::InvalidShape {
            stage,
            detail: "m * n overflow",
        })?;
        if k == 0 || x.len() != mk || out.len() != mn {
            return Err(ComputeError::InvalidShape {
                stage,
                detail: "k must be > 0, x must be [m, k], and out must be [m, n]",
            });
        }
        let requested_workers = grant.max_workers();
        let partitions = f32_partition_count(n, requested_workers);
        if self.cancel.is_cancelled() {
            return Err(ComputeError::Cancelled {
                stage,
                completed_units: 0,
                total_units: partitions,
            });
        }
        weight
            .mapping
            .validate_generation(weight.expected_generation)?;
        if self.executor.max_workers() == 0 {
            let _ = self
                .executor
                .execute_partitions(requested_workers, 0, &|_| {});
            return Err(ComputeError::ExecutorShutdown);
        }

        let level = self.profile.f32_gemm_level();
        let req_f32s = f32_linear_scratch_floats(m, k, n, partitions, level);
        let lease = self.scratch.reserve(stage, req_f32s, 0)?;
        let scratch_bytes_used = lease.reserved_bytes;

        let panel_floats = packed_gemm::required_panel_floats(level, k);
        let chunk_w_floats = F32_CHUNK_COLS * k;
        let chunk_out_floats = m * F32_CHUNK_COLS;
        let (staged_out, work_rest) = lease.f32_slice.split_at_mut(mn);

        let ranges = partition_ranges(n, partitions, F32_CHUNK_COLS);
        let mut slots: Vec<Mutex<F32PartScratch<'_>>> = Vec::with_capacity(ranges.len());
        let mut out_rem = staged_out;
        let mut work_rem = work_rest;
        for &(col_start, col_end) in &ranges {
            let stripe_n = col_end - col_start;
            let (out_slot, next_out) = out_rem.split_at_mut(m * stripe_n);
            out_rem = next_out;
            let (panel_slot, rem1) = work_rem.split_at_mut(panel_floats);
            let (w_slot, rem2) = rem1.split_at_mut(chunk_w_floats);
            let (bias_slot, rem3) = rem2.split_at_mut(F32_CHUNK_COLS);
            let (chunk_out_slot, rem4) = rem3.split_at_mut(chunk_out_floats);
            work_rem = rem4;
            slots.push(Mutex::new(F32PartScratch {
                col_start,
                col_end,
                out_slot,
                panel_slot,
                w_slot,
                bias_slot,
                chunk_out_slot,
            }));
        }

        let mapping_err: Mutex<Option<ComputeError>> = Mutex::new(None);
        let completed_chunks = AtomicUsize::new(0);
        let cancel = &self.cancel;
        let hooks = self.hooks;

        let actual_workers =
            self.executor
                .execute_partitions(requested_workers, ranges.len(), &|part_idx| {
                    let mut guard = slots[part_idx]
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let F32PartScratch {
                        col_start,
                        col_end,
                        out_slot,
                        panel_slot,
                        w_slot,
                        bias_slot,
                        chunk_out_slot,
                    } = &mut *guard;
                    let col_start = *col_start;
                    let stripe_n = *col_end - col_start;

                    let mut local_col = 0;
                    while local_col < stripe_n {
                        if cancel.is_cancelled() {
                            return;
                        }
                        let chunk_n = (stripe_n - local_col).min(F32_CHUNK_COLS);
                        let global_col = col_start + local_col;

                        let chunk_lease =
                            match weight.mapping.acquire_lease(weight.expected_generation) {
                                Ok(l) => l,
                                Err(err) => {
                                    let mut slot = mapping_err
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                    if slot.is_none() {
                                        *slot = Some(err);
                                    }
                                    return;
                                }
                            };
                        let raw = chunk_lease.bytes();
                        let w_byte_start = weight.weight_offset + global_col * k * 4;
                        for (idx, dst) in w_slot[..chunk_n * k].iter_mut().enumerate() {
                            let off = w_byte_start + idx * 4;
                            *dst = f32::from_le_bytes([
                                raw[off],
                                raw[off + 1],
                                raw[off + 2],
                                raw[off + 3],
                            ]);
                        }
                        let bias_slice = weight.bias_offset.map(|bias_off| {
                            let b_byte_start = bias_off + global_col * 4;
                            for (idx, dst) in bias_slot[..chunk_n].iter_mut().enumerate() {
                                let off = b_byte_start + idx * 4;
                                *dst = f32::from_le_bytes([
                                    raw[off],
                                    raw[off + 1],
                                    raw[off + 2],
                                    raw[off + 3],
                                ]);
                            }
                            &bias_slot[..chunk_n]
                        });
                        drop(chunk_lease);

                        let abort = || {
                            cancel.is_cancelled()
                                || !weight.mapping.is_live_at(weight.expected_generation)
                        };
                        let chunk_out = &mut chunk_out_slot[..m * chunk_n];
                        let ok = packed_gemm::linear_packed_with_scratch(
                            level,
                            x,
                            &w_slot[..chunk_n * k],
                            bias_slice,
                            m,
                            k,
                            chunk_n,
                            chunk_out,
                            panel_slot,
                            &abort,
                        );
                        if !ok {
                            if !weight.mapping.is_live_at(weight.expected_generation) {
                                let err = weight
                                    .mapping
                                    .validate_generation(weight.expected_generation)
                                    .unwrap_err();
                                let mut slot = mapping_err
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                if slot.is_none() {
                                    *slot = Some(err);
                                }
                            }
                            return;
                        }
                        for row in 0..m {
                            let dst_base = row * stripe_n + local_col;
                            let src_base = row * chunk_n;
                            out_slot[dst_base..dst_base + chunk_n]
                                .copy_from_slice(&chunk_out[src_base..src_base + chunk_n]);
                        }
                        let done = completed_chunks.fetch_add(1, Ordering::AcqRel);
                        if let Some(cb) = hooks.on_chunk_complete {
                            cb(stage, done);
                        }
                        local_col += chunk_n;
                    }
                })?;

        if let Some(err) = mapping_err
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            return Err(err);
        }
        weight
            .mapping
            .validate_generation(weight.expected_generation)?;
        let total_chunks = n.div_ceil(F32_CHUNK_COLS);
        if self.cancel.is_cancelled() {
            return Err(ComputeError::Cancelled {
                stage,
                completed_units: completed_chunks.load(Ordering::Acquire),
                total_units: total_chunks,
            });
        }

        for slot_mutex in slots {
            let part = slot_mutex
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let stripe_n = part.col_end - part.col_start;
            for row in 0..m {
                let dst_base = row * n + part.col_start;
                let src_base = row * stripe_n;
                out[dst_base..dst_base + stripe_n]
                    .copy_from_slice(&part.out_slot[src_base..src_base + stripe_n]);
            }
        }

        Ok(StageReport {
            stage,
            math_profile: self.profile,
            requested_workers,
            actual_workers,
            partitions: ranges.len(),
            scratch_bytes_used,
            int8_tier: None,
            f32_gemm_level: Some(level),
        })
    }

    /// Bounded GQA attention partitioned over query heads using caller-injected score scratch
    /// (zero TLS allocation), worker grant, and cancellation token.
    ///
    /// Bit-identical to [`f32ref::gqa_attention`].
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError`] on invalid shape, insufficient scratch, cancellation, or executor
    /// shutdown.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attention(
        &mut self,
        queries: &[f32],
        keys: &[f32],
        values: &[f32],
        mask: &[f32],
        query_positions: usize,
        key_positions: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        grant: WorkerGrant,
        out: &mut [f32],
    ) -> Result<StageReport, ComputeError> {
        let stage = StageKind::GqaAttention;
        if kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) || head_dim == 0 {
            return Err(ComputeError::InvalidShape {
                stage,
                detail: "invalid GQA head geometry",
            });
        }
        let q_len = query_positions
            .checked_mul(q_heads)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(ComputeError::InvalidShape {
                stage,
                detail: "query buffer overflow",
            })?;
        let kv_len = key_positions
            .checked_mul(kv_heads)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(ComputeError::InvalidShape {
                stage,
                detail: "kv buffer overflow",
            })?;
        let mask_len =
            query_positions
                .checked_mul(key_positions)
                .ok_or(ComputeError::InvalidShape {
                    stage,
                    detail: "mask overflow",
                })?;
        if queries.len() != q_len
            || keys.len() != kv_len
            || values.len() != kv_len
            || mask.len() != mask_len
            || out.len() != q_len
        {
            return Err(ComputeError::InvalidShape {
                stage,
                detail: "queries/keys/values/mask/out shape mismatch",
            });
        }
        let requested_workers = grant.max_workers();
        let partitions = attention_partition_count(q_heads, requested_workers);
        if self.cancel.is_cancelled() {
            return Err(ComputeError::Cancelled {
                stage,
                completed_units: 0,
                total_units: q_heads,
            });
        }
        if self.executor.max_workers() == 0 {
            let _ = self
                .executor
                .execute_partitions(requested_workers, 0, &|_| {});
            return Err(ComputeError::ExecutorShutdown);
        }

        let req_f32s = attention_scratch_floats(
            query_positions,
            key_positions,
            q_heads,
            head_dim,
            partitions,
        );
        let lease = self.scratch.reserve(stage, req_f32s, 0)?;
        let scratch_bytes_used = lease.reserved_bytes;

        let (staged_out, scores_rest) = lease.f32_slice.split_at_mut(q_len);
        let head_ranges = partition_ranges(q_heads, partitions, 1);
        let mut slots: Vec<Mutex<AttentionPartScratch<'_>>> = Vec::with_capacity(head_ranges.len());
        let mut out_rem = staged_out;
        let mut score_rem = scores_rest;
        for &(head_start, head_end) in &head_ranges {
            let stripe_heads = head_end - head_start;
            let (out_slot, next_out) =
                out_rem.split_at_mut(query_positions * stripe_heads * head_dim);
            out_rem = next_out;
            let (score_slot, next_score) = score_rem.split_at_mut(key_positions);
            score_rem = next_score;
            slots.push(Mutex::new(AttentionPartScratch {
                head_start,
                head_end,
                out_slot,
                score_slot,
            }));
        }

        let completed_heads = AtomicUsize::new(0);
        let cancel = &self.cancel;
        let hooks = self.hooks;

        let actual_workers = self.executor.execute_partitions(
            requested_workers,
            head_ranges.len(),
            &|part_idx| {
                let mut guard = slots[part_idx]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let AttentionPartScratch {
                    head_start,
                    head_end,
                    out_slot,
                    score_slot,
                } = &mut *guard;
                let head_start = *head_start;
                let stripe_heads = *head_end - head_start;
                let abort = || cancel.is_cancelled();
                for head_offset in 0..stripe_heads {
                    if cancel.is_cancelled() {
                        return;
                    }
                    let head = head_start + head_offset;
                    let head_out_len = query_positions * head_dim;
                    let head_slice =
                        &mut out_slot[head_offset * head_out_len..(head_offset + 1) * head_out_len];
                    let ok = f32ref::gqa_attention_heads_into_local_with_scratch(
                        queries,
                        keys,
                        values,
                        AttentionMask::Dense(mask),
                        query_positions,
                        key_positions,
                        q_heads,
                        kv_heads,
                        head_dim,
                        F32SoftmaxArithmetic::ReciprocalMultiply,
                        F32LinearAccumulation::Scalar,
                        head..head + 1,
                        score_slot,
                        head_slice,
                        &abort,
                    );
                    if !ok {
                        return;
                    }
                    let done = completed_heads.fetch_add(1, Ordering::AcqRel);
                    if let Some(cb) = hooks.on_chunk_complete {
                        cb(stage, done);
                    }
                }
            },
        )?;

        if self.cancel.is_cancelled() {
            return Err(ComputeError::Cancelled {
                stage,
                completed_units: completed_heads.load(Ordering::Acquire),
                total_units: q_heads,
            });
        }

        for slot_mutex in slots {
            let part = slot_mutex
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let stripe_heads = part.head_end - part.head_start;
            let head_out_len = query_positions * head_dim;
            for head_offset in 0..stripe_heads {
                let head = part.head_start + head_offset;
                let head_slice =
                    &part.out_slot[head_offset * head_out_len..(head_offset + 1) * head_out_len];
                for qp in 0..query_positions {
                    let dst_base = (qp * q_heads + head) * head_dim;
                    let src_base = qp * head_dim;
                    out[dst_base..dst_base + head_dim]
                        .copy_from_slice(&head_slice[src_base..src_base + head_dim]);
                }
            }
        }

        Ok(StageReport {
            stage,
            math_profile: self.profile,
            requested_workers,
            actual_workers,
            partitions: head_ranges.len(),
            scratch_bytes_used,
            int8_tier: None,
            f32_gemm_level: None,
        })
    }
}

struct Q8PartScratch<'a> {
    col_start: usize,
    col_end: usize,
    out_slot: &'a mut [f32],
    meta_slot: &'a mut [f32],
    w_slot: &'a mut [i8],
}

struct F32PartScratch<'a> {
    col_start: usize,
    col_end: usize,
    out_slot: &'a mut [f32],
    panel_slot: &'a mut [f32],
    w_slot: &'a mut [f32],
    bias_slot: &'a mut [f32],
    chunk_out_slot: &'a mut [f32],
}

struct AttentionPartScratch<'a> {
    head_start: usize,
    head_end: usize,
    out_slot: &'a mut [f32],
    score_slot: &'a mut [f32],
}

/// Splits `0..total` into non-empty disjoint ranges aligned to `align` (except the final range
/// which absorbs any remainder), producing at most `partitions` ranges.
fn partition_ranges(total: usize, partitions: usize, align: usize) -> Vec<(usize, usize)> {
    if total == 0 {
        return Vec::new();
    }
    let align = align.max(1);
    let step = total.div_ceil(partitions.max(1)).next_multiple_of(align);
    let mut ranges = Vec::with_capacity(partitions.max(1));
    let mut start = 0;
    while start < total {
        let end = (start + step).min(total);
        ranges.push((start, end));
        start = end;
    }
    ranges
}

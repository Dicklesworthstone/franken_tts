//! Isolated host adapter for `ftts-kernels` (opt-in via the `host-adapter` feature).
//!
//! All host-specific resource acquisition that a shared inference service may need to control or
//! exclude is isolated here:
//!
//! - **Thread QoS / affinity** ([`request_user_initiated_qos_for_current_thread`],
//!   [`available_host_parallelism`])
//! - **Monotonic host clocks** ([`HostMonotonicClock`])
//! - **Bounded, owned, cleanly shuttable worker pools** ([`HostWorkerPool`]) implementing
//!   [`crate::compute::WorkExecutor`] with dynamic per-call [`crate::compute::WorkerGrant`]
//! - **Host file-to-mapping adaptation** ([`HostMappingAdapter`]) bridging [`crate::mmap::MappedFile`]
//!   into revocable [`crate::compute::MappingHandle`]s.
//!
//! Portable consumers building with `--no-default-features` exclude this module completely and
//! link zero `libc` symbols and spawn zero OS threads.

use crate::compute::{ComputeError, MappingHandle, WorkExecutor, WorkerAccounting};
use crate::mmap::MappedFile;
use std::io;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Requests elevated foreground QoS on Apple hosts (`QOS_CLASS_USER_INITIATED`).
///
/// This is the sole thread-affinity/QoS `libc` island in `ftts-kernels`. Non-Apple platforms
/// intentionally return `false` without mutating host scheduling state.
#[cfg(target_vendor = "apple")]
pub fn request_user_initiated_qos_for_current_thread() -> bool {
    // SAFETY: changes only the calling thread's scheduling class; touches no memory or pointers.
    #[allow(unsafe_code)]
    unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INITIATED, 0) == 0
    }
}

/// Non-Apple host targets leave thread scheduling unchanged and report `false`.
#[cfg(not(target_vendor = "apple"))]
pub fn request_user_initiated_qos_for_current_thread() -> bool {
    false
}

/// Host hardware thread count queried from the OS (`1` if unavailable).
#[must_use]
pub fn available_host_parallelism() -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::thread::available_parallelism().map_or(1, usize::from)
    }
    #[cfg(target_arch = "wasm32")]
    {
        1
    }
}

/// Monotonic host clock isolated in the host adapter.
#[derive(Clone, Copy, Debug)]
pub struct HostMonotonicClock {
    started: Instant,
}

impl HostMonotonicClock {
    /// Captures the current monotonic timestamp.
    #[must_use]
    pub fn now() -> Self {
        Self {
            started: Instant::now(),
        }
    }

    /// Elapsed monotonic duration since capture.
    #[must_use]
    pub fn elapsed(self) -> Duration {
        self.started.elapsed()
    }
}

/// Bridges host filesystem mappings ([`MappedFile`]) into generation-fenced, revocable
/// [`MappingHandle`]s consumed by [`crate::compute::ComputeSession`].
pub struct HostMappingAdapter;

impl HostMappingAdapter {
    /// Opens `path` through [`MappedFile::open`] and wraps it in a revocable [`MappingHandle`].
    ///
    /// Revoking the returned handle unmaps/drops the underlying [`MappedFile`] as soon as all
    /// active bounded chunk leases complete.
    ///
    /// # Errors
    ///
    /// Propagates any [`MappedFile::open`] I/O error.
    pub fn open_file(mapping_id: u64, path: impl AsRef<Path>) -> io::Result<MappingHandle> {
        let mapped = MappedFile::open(path)?;
        Ok(MappingHandle::from_host_mapped(
            mapping_id,
            Arc::new(mapped),
        ))
    }
}

/// Configuration for [`HostWorkerPool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostWorkerConfig {
    /// Whether worker threads call [`request_user_initiated_qos_for_current_thread`] on startup.
    pub apply_qos: bool,
    /// Optional bounded spin window before parking on the condvar (zero parks immediately).
    pub spin_window: Duration,
    /// Worker stack size in bytes.
    pub stack_size_bytes: usize,
    /// OS thread name prefix (`{name_prefix}-{worker_id}`).
    pub name_prefix: String,
}

impl Default for HostWorkerConfig {
    fn default() -> Self {
        Self {
            apply_qos: true,
            spin_window: Duration::ZERO,
            stack_size_bytes: 8 * 1024 * 1024,
            name_prefix: "ftts-worker".to_owned(),
        }
    }
}

#[derive(Clone, Copy)]
struct WorkEnvelope {
    work_ptr: *const (dyn Fn(usize) + Sync + 'static),
    partitions: usize,
    active_workers: usize,
}

// SAFETY: `work_ptr` points to a `Sync` closure owned by the caller of
// `HostWorkerPool::execute_partitions`, which blocks until `pending == 0` before returning or
// unwinding (even if `shutdown()` is called concurrently). Thus no worker ever dereferences
// `work_ptr` after the caller's stack frame exits.
unsafe impl Send for WorkEnvelope {}
// SAFETY: workers only invoke the shared `Sync` closure concurrently on disjoint partition IDs.
unsafe impl Sync for WorkEnvelope {}

struct PoolState {
    shutdown: bool,
    busy: bool,
    generation: u64,
    active_work: Option<WorkEnvelope>,
    pending: usize,
    panicked: bool,
    parked_workers: usize,
    waiting_callers: usize,
    max_workers: usize,
    spawned_workers: usize,
    joined_workers: usize,
    active_workers: usize,
    peak_active_workers: usize,
    dispatches_completed: u64,
    rejected_after_shutdown: u64,
}

struct PoolShared {
    state: Mutex<PoolState>,
    go_cv: Condvar,
    done_cv: Condvar,
    gate_cv: Condvar,
    spin_window: Duration,
}

/// Owned, bounded, cleanly shuttable OS worker pool implementing [`WorkExecutor`].
///
/// Unlike the legacy process-global `team::armed()` pool, `HostWorkerPool`:
/// - Is explicitly owned and bounded by the caller (`max_workers` total slots including caller).
/// - Honors changing per-call [`crate::compute::WorkerGrant`]s (`1..=max_workers`) without
///   recreating threads (and engages zero background workers when grant == 1).
/// - Shuts down cleanly via [`Self::shutdown`] (and automatically in [`Drop`]), waking all
///   parked workers and any waiting callers with [`ComputeError::ExecutorShutdown`] and joining
///   every spawned OS thread.
pub struct HostWorkerPool {
    shared: Arc<PoolShared>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

impl HostWorkerPool {
    /// Creates an owned host worker pool with `max_workers` total slots (`max_workers - 1`
    /// background threads plus the calling thread).
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidWorkerGrant`] when `max_workers == 0`.
    pub fn new(max_workers: usize) -> Result<Self, ComputeError> {
        Self::with_config(max_workers, HostWorkerConfig::default())
    }

    /// Creates an owned host worker pool with explicit [`HostWorkerConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidWorkerGrant`] when `max_workers == 0`.
    pub fn with_config(max_workers: usize, config: HostWorkerConfig) -> Result<Self, ComputeError> {
        if max_workers == 0 {
            return Err(ComputeError::InvalidWorkerGrant { requested: 0 });
        }
        let background = max_workers - 1;
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                shutdown: false,
                busy: false,
                generation: 0,
                active_work: None,
                pending: 0,
                panicked: false,
                parked_workers: 0,
                waiting_callers: 0,
                max_workers,
                spawned_workers: 0,
                joined_workers: 0,
                active_workers: 0,
                peak_active_workers: 0,
                dispatches_completed: 0,
                rejected_after_shutdown: 0,
            }),
            go_cv: Condvar::new(),
            done_cv: Condvar::new(),
            gate_cv: Condvar::new(),
            spin_window: config.spin_window,
        });

        let mut handles = Vec::with_capacity(background);
        for worker_id in 1..=background {
            let worker_shared = Arc::clone(&shared);
            let apply_qos = config.apply_qos;
            let name = format!("{}-{worker_id}", config.name_prefix);
            let spawn_result = std::thread::Builder::new()
                .name(name)
                .stack_size(config.stack_size_bytes)
                .spawn(move || {
                    if apply_qos {
                        let _ = request_user_initiated_qos_for_current_thread();
                    }
                    pool_worker_loop(&worker_shared, worker_id);
                });
            match spawn_result {
                Ok(handle) => handles.push(handle),
                Err(_) => {
                    // Clean up any threads already spawned before returning a bounded error.
                    {
                        let mut st = lock_pool(&shared);
                        st.shutdown = true;
                        st.spawned_workers = handles.len();
                        shared.go_cv.notify_all();
                        shared.gate_cv.notify_all();
                    }
                    let mut joined = 0_usize;
                    for handle in handles {
                        let _ = handle.join();
                        joined += 1;
                    }
                    lock_pool(&shared).joined_workers = joined;
                    return Err(ComputeError::ExecutorShutdown);
                }
            }
        }
        lock_pool(&shared).spawned_workers = handles.len();

        Ok(Self {
            shared,
            threads: Mutex::new(handles),
        })
    }

    /// Number of background worker threads currently parked waiting for work.
    #[must_use]
    pub fn parked_workers(&self) -> usize {
        lock_pool(&self.shared).parked_workers
    }

    /// Number of dispatch callers currently blocked waiting for an in-flight dispatch to finish.
    #[must_use]
    pub fn waiting_callers(&self) -> usize {
        lock_pool(&self.shared).waiting_callers
    }

    /// Whether [`Self::shutdown`] has been triggered.
    #[must_use]
    pub fn is_shutdown(&self) -> bool {
        lock_pool(&self.shared).shutdown
    }

    /// Shuts down the pool cleanly:
    ///
    /// - Marks the pool shut down and wakes all callers waiting for the dispatch gate so they
    ///   immediately observe [`ComputeError::ExecutorShutdown`].
    /// - Wakes all parked worker threads to exit cleanly (any in-flight dispatch finishes before
    ///   its participating workers exit, preserving borrow soundness).
    /// - Joins every spawned OS thread before returning. Idempotent.
    pub fn shutdown(&self) {
        {
            let mut st = lock_pool(&self.shared);
            st.shutdown = true;
            self.shared.go_cv.notify_all();
            self.shared.gate_cv.notify_all();
        }
        let handles = {
            let mut guard = self
                .threads
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::take(&mut *guard)
        };
        let mut joined = 0_usize;
        for handle in handles {
            let _ = handle.join();
            joined += 1;
        }
        if joined > 0 {
            let mut st = lock_pool(&self.shared);
            st.joined_workers = st.joined_workers.saturating_add(joined);
        }
    }
}

impl Drop for HostWorkerPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl WorkExecutor for HostWorkerPool {
    fn max_workers(&self) -> usize {
        let st = lock_pool(&self.shared);
        if st.shutdown { 0 } else { st.max_workers }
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

        // Acquire the dispatch gate, waking immediately if shutdown occurs while waiting.
        let engaged = {
            let mut st = lock_pool(&self.shared);
            while st.busy && !st.shutdown {
                st.waiting_callers += 1;
                st = self
                    .shared
                    .gate_cv
                    .wait(st)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st.waiting_callers -= 1;
            }
            if st.shutdown {
                st.rejected_after_shutdown = st.rejected_after_shutdown.saturating_add(1);
                return Err(ComputeError::ExecutorShutdown);
            }
            if partitions == 0 {
                st.dispatches_completed = st.dispatches_completed.saturating_add(1);
                return Ok(0);
            }
            let engaged = requested_workers.min(st.max_workers).min(partitions).max(1);
            st.busy = true;
            st.active_workers = engaged;
            st.peak_active_workers = st.peak_active_workers.max(engaged);
            st.panicked = false;
            engaged
        };

        if engaged == 1 {
            // Single-worker grant runs purely on the caller without waking any background thread.
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                for partition in 0..partitions {
                    work(partition);
                }
            }));
            {
                let mut st = lock_pool(&self.shared);
                st.busy = false;
                st.active_workers = 0;
                if outcome.is_ok() {
                    st.dispatches_completed = st.dispatches_completed.saturating_add(1);
                }
                self.shared.gate_cv.notify_all();
            }
            return if outcome.is_ok() {
                Ok(1)
            } else {
                Err(ComputeError::ExecutorPanicked)
            };
        }

        // SAFETY: erasing the lifetime of `work` is sound because we wait below until
        // `st.pending == 0` (even if the caller panics or `shutdown()` runs concurrently) and
        // clear `st.active_work = None` before `execute_partitions` returns.
        let work_ptr: *const (dyn Fn(usize) + Sync + 'static) = unsafe {
            std::mem::transmute::<
                *const (dyn Fn(usize) + Sync + '_),
                *const (dyn Fn(usize) + Sync + 'static),
            >(work)
        };
        let envelope = WorkEnvelope {
            work_ptr,
            partitions,
            active_workers: engaged,
        };

        {
            let mut st = lock_pool(&self.shared);
            st.active_work = Some(envelope);
            st.pending = engaged - 1;
            st.generation = st.generation.wrapping_add(1);
            self.shared.go_cv.notify_all();
        }

        let caller_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut partition = 0;
            while partition < partitions {
                work(partition);
                partition += engaged;
            }
        }));

        let worker_panicked = {
            let mut st = lock_pool(&self.shared);
            while st.pending > 0 {
                st = self
                    .shared
                    .done_cv
                    .wait(st)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            let panicked = st.panicked;
            st.active_work = None;
            st.busy = false;
            st.active_workers = 0;
            if caller_outcome.is_ok() && !panicked {
                st.dispatches_completed = st.dispatches_completed.saturating_add(1);
            }
            self.shared.gate_cv.notify_all();
            panicked
        };

        if caller_outcome.is_err() || worker_panicked {
            return Err(ComputeError::ExecutorPanicked);
        }
        Ok(engaged)
    }

    fn accounting(&self) -> WorkerAccounting {
        let st = lock_pool(&self.shared);
        WorkerAccounting {
            max_workers: if st.shutdown { 0 } else { st.max_workers },
            spawned_workers: st.spawned_workers,
            joined_workers: st.joined_workers,
            active_workers: st.active_workers,
            peak_active_workers: st.peak_active_workers,
            dispatches_completed: st.dispatches_completed,
            rejected_after_shutdown: st.rejected_after_shutdown,
            shutdown: st.shutdown,
        }
    }
}

fn lock_pool(shared: &PoolShared) -> std::sync::MutexGuard<'_, PoolState> {
    shared
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn pool_worker_loop(shared: &PoolShared, worker_id: usize) {
    let mut seen = 0_u64;
    loop {
        if !shared.spin_window.is_zero() {
            let clock = HostMonotonicClock::now();
            while clock.elapsed() < shared.spin_window {
                std::hint::spin_loop();
                if let Ok(st) = shared.state.try_lock()
                    && (st.generation != seen || st.shutdown)
                {
                    break;
                }
            }
        }

        let envelope = {
            let mut st = lock_pool(shared);
            while st.generation == seen && !st.shutdown {
                st.parked_workers += 1;
                st = shared
                    .go_cv
                    .wait(st)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st.parked_workers -= 1;
            }
            if st.generation == seen && st.shutdown {
                return;
            }
            seen = st.generation;
            match st.active_work {
                Some(env) if worker_id < env.active_workers => env,
                _ => {
                    if st.shutdown {
                        return;
                    }
                    continue;
                }
            }
        };

        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: `envelope.work_ptr` remains valid until `st.pending` reaches 0 below.
            let work = unsafe { &*envelope.work_ptr };
            let mut partition = worker_id;
            while partition < envelope.partitions {
                work(partition);
                partition += envelope.active_workers;
            }
        }));

        let mut st = lock_pool(shared);
        if outcome.is_err() {
            st.panicked = true;
        }
        st.pending -= 1;
        if st.pending == 0 {
            shared.done_cv.notify_all();
        }
    }
}

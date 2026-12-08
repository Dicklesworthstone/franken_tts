//! Per-request work accounting for shared-model execution.
//!
//! Wall-clock admission/deadline policy stays with the engine. These clocks count
//! only an operation's participating requests, so another row cannot consume a
//! request's no-progress interval. Backends explicitly delimit serial and shared
//! work; checking a deadline alone never starts a clock.

use std::{
    cell::Cell,
    time::{Duration, Instant},
};

use crate::{EngineConfig, EngineError, EngineStage};

#[derive(Default)]
pub(crate) struct ActiveWork {
    elapsed: Cell<Duration>,
    started: Cell<Option<Instant>>,
    depth: Cell<usize>,
    progress: Cell<Option<Duration>>,
}

impl ActiveWork {
    fn elapsed(&self) -> Duration {
        self.elapsed.get().saturating_add(
            self.started
                .get()
                .map_or(Duration::ZERO, |start| start.elapsed()),
        )
    }

    pub(crate) fn check(&self, frames: usize, config: &EngineConfig) -> Result<(), EngineError> {
        self.check_at(self.elapsed(), frames, config)
    }

    fn check_at(
        &self,
        elapsed: Duration,
        frames: usize,
        config: &EngineConfig,
    ) -> Result<(), EngineError> {
        let (last, allowance) =
            self.progress
                .get()
                .map_or((Duration::ZERO, config.synthesis_stage_budget), |last| {
                    (
                        last,
                        config
                            .synthesis_frame_budget
                            .checked_mul(u32::try_from(frames.max(1)).unwrap_or(u32::MAX))
                            .unwrap_or(Duration::MAX),
                    )
                });
        if elapsed.saturating_sub(last) > allowance {
            return Err(EngineError::BudgetExceeded(EngineStage::Synthesis));
        }
        Ok(())
    }

    fn enter(&self) {
        let depth = self.depth.get();
        if depth == 0 {
            self.started.set(Some(Instant::now()));
        }
        self.depth.set(depth + 1);
    }

    fn leave(&self) {
        let depth = self.depth.get();
        debug_assert!(depth > 0);
        self.depth.set(depth - 1);
        if depth == 1 {
            let started = self.started.take().expect("active work has a start");
            self.elapsed
                .set(self.elapsed.get().saturating_add(started.elapsed()));
        }
    }
}

/// A request's cancellation/deadline checkpoint and explicit active-work clock.
///
/// A backend must hold [`Self::scope`] only while doing work for this request.
/// Serial fallbacks hold one scope; a genuinely shared operation holds a scope
/// for each participating row. Nested scopes are allowed and never double-count.
/// Scopes do not grant progress or frame credit. Continue to call [`Self::check`]
/// at bounded work seams, including after an operation and before publishing it.
/// A scope's drop stops accounting even during an unwind.
#[derive(Clone, Copy)]
pub struct WorkCheckpoint<'a> {
    checkpoint: &'a dyn Fn() -> Result<(), EngineError>,
    clock: Option<&'a ActiveWork>,
    config: Option<&'a EngineConfig>,
    frames: usize,
    on_error: Option<&'a dyn Fn(&EngineError)>,
}

impl<'a> WorkCheckpoint<'a> {
    /// Retain a checkpoint-only caller's behavior without installing an interval
    /// clock. This is useful when an existing public backend API delegates to its
    /// work-aware implementation; engine batch facades supply tracked controls.
    pub fn untracked(checkpoint: &'a dyn Fn() -> Result<(), EngineError>) -> Self {
        Self {
            checkpoint,
            clock: None,
            config: None,
            frames: 1,
            on_error: None,
        }
    }

    pub(crate) fn tracked(
        checkpoint: &'a dyn Fn() -> Result<(), EngineError>,
        clock: &'a ActiveWork,
        config: &'a EngineConfig,
        frames: usize,
    ) -> Self {
        Self {
            checkpoint,
            clock: Some(clock),
            config: Some(config),
            frames,
            on_error: None,
        }
    }

    /// Observe the final result of the complete check, including interval expiry.
    /// Replaces any previous observer without re-running the original checkpoint.
    #[must_use]
    pub fn observing_errors(self, on_error: &'a dyn Fn(&EngineError)) -> Self {
        Self {
            on_error: Some(on_error),
            ..self
        }
    }

    pub(crate) fn with_frames(self, frames: usize) -> Self {
        Self { frames, ..self }
    }

    /// Check the existing wall-clock/cancellation policy, then the current work
    /// interval. Being idle neither charges time nor refreshes progress.
    ///
    /// # Errors
    /// Returns the caller's interruption, or a synthesis budget expiration.
    pub fn check(&self) -> Result<(), EngineError> {
        self.checked_elapsed().map(|_| ())
    }

    fn checked_elapsed(&self) -> Result<Option<Duration>, EngineError> {
        (self.checkpoint)()
            .and_then(|()| {
                if let (Some(clock), Some(config)) = (self.clock, self.config) {
                    let elapsed = clock.elapsed();
                    clock.check_at(elapsed, self.frames, config)?;
                    return Ok(Some(elapsed));
                }
                Ok(None)
            })
            .inspect_err(|error| {
                if let Some(observe) = self.on_error {
                    observe(error);
                }
            })
    }

    /// Start attributable work. Do not hold this across unrelated peer operations
    /// or while waiting for another continuation-text chunk.
    #[must_use]
    pub fn scope(&self) -> WorkScope<'a> {
        if let Some(clock) = self.clock {
            clock.enter();
        }
        WorkScope { clock: self.clock }
    }

    pub(crate) fn record_progress(&self) -> Result<(), EngineError> {
        // The exact timestamp that passed the deadline becomes the progress
        // boundary; a second, later sample must not erase intervening work.
        if let (Some(elapsed), Some(clock)) = (self.checked_elapsed()?, self.clock) {
            clock.progress.set(Some(elapsed));
        }
        Ok(())
    }
}

/// Ends an attributable work span on drop. Nested spans share one running clock.
pub struct WorkScope<'a> {
    clock: Option<&'a ActiveWork>,
}

impl Drop for WorkScope<'_> {
    fn drop(&mut self) {
        if let Some(clock) = self.clock {
            clock.leave();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_prefix_cannot_bank_interval_time_and_partial_packets_use_actual_size() {
        let config = EngineConfig {
            synthesis_stage_budget: Duration::from_secs(10),
            synthesis_frame_budget: Duration::from_millis(10),
            ..EngineConfig::default()
        };
        let clock = ActiveWork::default();
        let checkpoint = WorkCheckpoint::tracked(&|| Ok(()), &clock, &config, 1);
        for frame in 0..256 {
            clock.elapsed.set(Duration::from_micros(frame));
            checkpoint.record_progress().unwrap();
        }
        clock.elapsed.set(Duration::from_millis(11));
        assert!(matches!(
            checkpoint.check(),
            Err(EngineError::BudgetExceeded(_))
        ));
        assert_eq!(clock.progress.get(), Some(Duration::from_micros(255)));
        clock.elapsed.set(Duration::from_millis(70));
        checkpoint.with_frames(7).check().unwrap();
        clock.elapsed.set(Duration::from_millis(71));
        assert!(checkpoint.with_frames(7).record_progress().is_err());
        checkpoint.with_frames(16).record_progress().unwrap();
    }

    #[test]
    fn observer_sees_final_interval_error_once_without_fresh_credit() {
        let config = EngineConfig {
            synthesis_frame_budget: Duration::from_millis(10),
            ..EngineConfig::default()
        };
        let clock = ActiveWork::default();
        clock.progress.set(Some(Duration::ZERO));
        clock.elapsed.set(Duration::from_millis(11));
        let calls = Cell::new(0);
        let observed = Cell::new(0);
        let wall = || {
            calls.set(calls.get() + 1);
            Ok(())
        };
        let observe = |error: &EngineError| {
            assert_eq!(*error, EngineError::BudgetExceeded(EngineStage::Synthesis));
            observed.set(observed.get() + 1);
        };
        let checkpoint =
            WorkCheckpoint::tracked(&wall, &clock, &config, 1).observing_errors(&observe);
        assert!(checkpoint.record_progress().is_err());
        assert_eq!(calls.get(), 1);
        assert_eq!(observed.get(), 1);
        assert_eq!(clock.progress.get(), Some(Duration::ZERO));
    }

    #[test]
    fn nested_scopes_keep_one_start_and_unwind_stops_work() {
        let clock = ActiveWork::default();
        let peer = ActiveWork::default();
        let config = EngineConfig::default();
        let checkpoint = WorkCheckpoint::tracked(&|| Ok(()), &clock, &config, 1);
        {
            let outer = checkpoint.scope();
            let started = clock.started.get();
            {
                let _inner = checkpoint.scope();
                assert_eq!(clock.depth.get(), 2);
                assert_eq!(clock.started.get(), started);
            }
            assert_eq!(clock.depth.get(), 1);
            assert_eq!(clock.started.get(), started);
            drop(outer);
        }
        assert_eq!(clock.depth.get(), 0);
        assert_eq!(clock.started.get(), None);
        assert_eq!(peer.elapsed(), Duration::ZERO);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _scope = checkpoint.scope();
            panic!("cancelled operation unwound");
        }));
        assert_eq!(clock.depth.get(), 0);
        assert_eq!(clock.started.get(), None);
    }
}

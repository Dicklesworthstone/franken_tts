//! One cooperative active-work budget for a reference's native enrollment.
//!
//! The CLI owns selection, recognition, cleanup and publication around the model
//! adapters, so it cannot rely on `TtsEngine::enroll` to bound those stages. Human
//! confirmation waits are excluded; every other checkpoint uses the same clock.

use std::cell::Cell;
use std::ffi::OsStr;
use std::time::{Duration, Instant};

use ftts_core::{EngineError, EngineStage};

use crate::{CancelState, Environment, FttsError, synth};

const ENVIRONMENT_NAME: &str = "FTTS_STAGE_BUDGET_ENROLL_MS";

/// Match the core engine's positive-millisecond override and fixed default.
/// Use the captured CLI environment so embedded/test dispatch does not read
/// process-global environment state a second time.
pub(crate) fn configured(environment: &Environment) -> Duration {
    environment
        .stage_budget_values
        .get(OsStr::new(ENVIRONMENT_NAME))
        .and_then(|value| value.to_str())
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|milliseconds| *milliseconds > 0)
        .map(Duration::from_millis)
        .unwrap_or_else(|| ftts_core::EngineConfig::default().enroll_stage_budget)
}

pub(crate) struct EnrollmentChild(pub(crate) std::process::Child);

impl Drop for EnrollmentChild {
    fn drop(&mut self) {
        // Settle the direct helper on every early return. Helpers own their subprocesses and
        // must not leave inherited pipes open; this is not process-tree containment.
        if !matches!(self.0.try_wait(), Ok(Some(_))) {
            let _ = self.0.kill();
        }
        let _ = self.0.wait();
    }
}

enum EnrollmentCancellation<'a> {
    State(&'a CancelState),
    Check(&'a dyn Fn() -> bool),
}

pub(crate) struct EnrollmentBudget<'a> {
    cancellation: EnrollmentCancellation<'a>,
    limit: Duration,
    started: Instant,
    excluded: Cell<Duration>,
}

impl<'a> EnrollmentBudget<'a> {
    pub(crate) fn new(limit: Duration, cancellation: &'a CancelState) -> Self {
        Self::started_at(limit, cancellation, Instant::now())
    }

    /// Borrow the caller's live control without replacing or cancelling its token.
    /// Batch jobs and talk sessions do not own a separate one-shot CancelState.
    pub(crate) fn with_cancellation_check(
        limit: Duration,
        cancelled: &'a dyn Fn() -> bool,
    ) -> Self {
        Self {
            cancellation: EnrollmentCancellation::Check(cancelled),
            limit,
            started: Instant::now(),
            excluded: Cell::new(Duration::ZERO),
        }
    }

    pub(crate) fn started_at(
        limit: Duration,
        cancellation: &'a CancelState,
        started: Instant,
    ) -> Self {
        Self {
            cancellation: EnrollmentCancellation::State(cancellation),
            limit,
            started,
            excluded: Cell::new(Duration::ZERO),
        }
    }

    fn elapsed_at(&self, now: Instant) -> Duration {
        now.saturating_duration_since(self.started)
            .saturating_sub(self.excluded.get())
    }

    fn cancelled(&self) -> bool {
        match self.cancellation {
            EnrollmentCancellation::State(state) => state.was_tripped(),
            EnrollmentCancellation::Check(check) => check(),
        }
    }

    pub(crate) fn remaining(&self) -> Duration {
        self.limit.saturating_sub(self.elapsed_at(Instant::now()))
    }

    /// Stop a local helper for either reason; the caller checks the typed result
    /// afterward so a deadline is never mistaken for cancellation or bad text.
    pub(crate) fn stop_requested(&self) -> bool {
        self.cancelled() || self.remaining().is_zero()
    }

    pub(crate) fn engine_checkpoint(&self) -> Result<(), EngineError> {
        self.engine_checkpoint_at(Instant::now())
    }

    fn engine_checkpoint_at(&self, now: Instant) -> Result<(), EngineError> {
        if self.cancelled() {
            return Err(EngineError::Cancelled);
        }
        if self.elapsed_at(now) >= self.limit {
            return Err(EngineError::BudgetExceeded(EngineStage::Enrollment));
        }
        Ok(())
    }

    pub(crate) fn checkpoint(&self) -> Result<(), FttsError> {
        self.checkpoint_at(Instant::now())
    }

    pub(crate) fn checkpoint_at(&self, now: Instant) -> Result<(), FttsError> {
        match self.engine_checkpoint_at(now) {
            Err(EngineError::BudgetExceeded(_)) => Err(FttsError::BudgetTimeout(format!(
                "enrollment exceeded its {} ms active-work budget; raise {ENVIRONMENT_NAME} for a longer reference or slower encoder",
                self.limit.as_millis(),
            ))),
            result => result.map_err(synth::engine_error),
        }
    }

    /// One clock covers resolution, decoding, cleanup and encoding. A late
    /// source/model error must not conceal cancellation or expiry during that work.
    pub(crate) fn run<T>(
        &self,
        work: impl FnOnce() -> Result<T, FttsError>,
    ) -> Result<T, FttsError> {
        self.checkpoint()?;
        let result = work();
        self.checkpoint()?;
        result
    }

    /// Exclude only a caller's explicit interactive decision, never model work,
    /// verifier time, filesystem work, or an automatic retry.
    pub(crate) fn excluding_wait<T>(&self, wait: impl FnOnce() -> T) -> Result<T, FttsError> {
        self.checkpoint()?;
        let result = self.excluding_wait_with_clock(wait, Instant::now);
        // An answer such as "no" or EOF must not hide cancellation that arrived
        // while the caller was blocked on the interactive decision.
        self.checkpoint()?;
        Ok(result)
    }

    fn excluding_wait_with_clock<T>(
        &self,
        wait: impl FnOnce() -> T,
        clock: impl Fn() -> Instant,
    ) -> T {
        let started = clock();
        let result = wait();
        self.excluded.set(
            self.excluded
                .get()
                .saturating_add(clock().saturating_duration_since(started)),
        );
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    #[test]
    fn captured_override_matches_the_core_default_and_positive_integer_policy() {
        let mut environment = Environment::default();
        let default = ftts_core::EngineConfig::default().enroll_stage_budget;
        assert_eq!(default, Duration::from_secs(30));
        assert_eq!(configured(&environment), default);
        for (value, expected) in [
            ("125", Duration::from_millis(125)),
            ("0", default),
            ("-1", default),
            ("", default),
            (" 125", default),
            ("not-a-duration", default),
            ("18446744073709551616", default),
            ("18446744073709551615", Duration::from_millis(u64::MAX)),
        ] {
            environment
                .stage_budget_values
                .insert(OsString::from(ENVIRONMENT_NAME), OsString::from(value));
            assert_eq!(configured(&environment), expected, "{value}");
        }
    }

    #[test]
    fn one_clock_bounds_all_stages_without_cancelling_the_user_token() {
        let cancellation = CancelState::new();
        let started = Instant::now();
        let limit = Duration::from_millis(100);
        let budget = EnrollmentBudget::started_at(limit, &cancellation, started);
        budget
            .checkpoint_at(started + Duration::from_millis(99))
            .unwrap();
        assert!(matches!(
            budget.checkpoint_at(started + limit),
            Err(FttsError::BudgetTimeout(_))
        ));
        assert!(!cancellation.was_tripped());
        cancellation.token.cancel();
        assert!(matches!(
            budget.checkpoint_at(started + limit + Duration::from_secs(1)),
            Err(FttsError::Cancelled(_))
        ));
    }

    #[test]
    fn borrowed_control_stops_preparation_and_wins_over_racing_stage_errors() {
        let cancelled = Cell::new(false);
        let check = || cancelled.get();
        let budget = EnrollmentBudget::with_cancellation_check(Duration::from_secs(30), &check);
        assert_eq!(budget.run(|| Ok(17)).unwrap(), 17);
        let result: Result<(), _> = budget.run(|| {
            cancelled.set(true);
            Err(FttsError::Input("the decoder also failed".into()))
        });
        assert!(matches!(result, Err(FttsError::Cancelled(_))));

        let entered = Cell::new(false);
        let result = budget.run(|| {
            entered.set(true);
            Ok(())
        });
        assert!(matches!(result, Err(FttsError::Cancelled(_))));
        assert!(
            !entered.get(),
            "pre-cancelled work must not open or encode a source"
        );
    }

    #[test]
    fn expired_preparation_refuses_work_without_modifying_the_caller_token() {
        let cancellation = CancelState::new();
        let budget = EnrollmentBudget::started_at(
            Duration::from_secs(1),
            &cancellation,
            Instant::now() - Duration::from_secs(2),
        );
        let entered = Cell::new(false);
        let result = budget.run(|| {
            entered.set(true);
            Ok(())
        });
        assert!(matches!(result, Err(FttsError::BudgetTimeout(_))));
        assert!(!entered.get());
        assert!(!cancellation.was_tripped());
    }

    #[test]
    fn interactive_wait_is_excluded_without_resetting_spent_work() {
        let cancellation = CancelState::new();
        let started = Instant::now();
        let budget =
            EnrollmentBudget::started_at(Duration::from_millis(100), &cancellation, started);
        let clock = Cell::new(started + Duration::from_millis(40));
        let response = budget.excluding_wait_with_clock(
            || {
                clock.set(clock.get() + Duration::from_secs(60));
                true
            },
            || clock.get(),
        );
        assert!(response);
        budget
            .checkpoint_at(clock.get() + Duration::from_millis(59))
            .unwrap();
        assert!(matches!(
            budget.checkpoint_at(clock.get() + Duration::from_millis(60)),
            Err(FttsError::BudgetTimeout(_))
        ));
    }

    #[test]
    fn each_reference_gets_a_fresh_budget() {
        let cancellation = CancelState::new();
        let started = Instant::now();
        let limit = Duration::from_millis(100);
        let first = EnrollmentBudget::started_at(limit, &cancellation, started);
        let next_started = started + Duration::from_secs(20);
        assert!(matches!(
            first.checkpoint_at(next_started),
            Err(FttsError::BudgetTimeout(_))
        ));
        let next = EnrollmentBudget::started_at(limit, &cancellation, next_started);
        next.checkpoint_at(next_started).unwrap();
    }

    #[test]
    fn cancellation_during_a_prompt_wins_over_yes_no_and_eof() {
        for answer in [Some(true), Some(false), None] {
            let cancellation = CancelState::new();
            let budget = EnrollmentBudget::new(Duration::from_secs(30), &cancellation);
            let result = budget.excluding_wait(|| {
                cancellation.token.cancel();
                Ok::<_, std::io::Error>(answer)
            });
            assert!(matches!(result, Err(FttsError::Cancelled(_))), "{answer:?}");
        }
    }
}

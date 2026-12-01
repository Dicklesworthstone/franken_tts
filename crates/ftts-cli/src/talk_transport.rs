//! Bounded, failure-aware transport waits for the process-owned talk session.
//!
//! A Rust deadline cannot interrupt an OS write already in progress. Output tasks therefore
//! own every object they touch, and teardown bounds how long it waits for them. The caller
//! claims process stdio once, before spawning any task: a timed-out old writer can never
//! overlap a later talk session in the same process. A failure is terminal for the session;
//! no successful delivery receipt may be inferred from a timed-out write or fence.

use std::fmt;
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Transport inactivity policy, independent of model loading and inference budgets.
pub(crate) const STALL_TIMEOUT: Duration = Duration::from_secs(5);
const WAIT_POLL: Duration = Duration::from_millis(5);

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TransportError {
    /// The request stopped before this item was accepted. The session is still usable.
    Cancelled,
    /// The session is no longer usable; the first fault remains authoritative.
    Failed(String),
}

impl fmt::Display for TransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => f.write_str("synthesis cancelled while waiting for output"),
            Self::Failed(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for TransportError {}

/// Enforce the process-stdio ownership contract even after a failed startup.
/// A detached input reader or blocked output writer must never meet a later session.
pub(crate) fn claim_stdio(claimed: &AtomicBool) -> Result<(), TransportError> {
    claimed
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .map(|_| ())
        .map_err(|_| {
            TransportError::Failed(
                "this process has already owned a talk session; start a new ftts talk process"
                    .to_owned(),
            )
        })
}

#[derive(Default)]
struct TransportState {
    failure: Option<String>,
    writes: Vec<PendingWrite>,
    next_write: u64,
}

struct PendingWrite {
    id: u64,
    deadline: Instant,
    operation: String,
}

#[derive(Clone)]
pub(crate) struct Transport {
    state: Arc<Mutex<TransportState>>,
    timeout: Duration,
}

impl Transport {
    pub(crate) fn new(timeout: Duration) -> Self {
        Self {
            state: Arc::new(Mutex::new(TransportState::default())),
            timeout,
        }
    }

    pub(crate) fn deadline(&self) -> Instant {
        Instant::now() + self.timeout
    }

    pub(crate) fn check(&self) -> Result<(), TransportError> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Self::check_state(&mut state)
    }

    fn check_state(state: &mut TransportState) -> Result<(), TransportError> {
        if state.failure.is_none() {
            let expired = state
                .writes
                .iter()
                .find(|write| Instant::now() >= write.deadline);
            if let Some(write) = expired {
                state.failure = Some(format!(
                    "{}: output write stalled; drain PCM and events and restart ftts talk",
                    write.operation,
                ));
            }
        }
        match &state.failure {
            Some(message) => Err(TransportError::Failed(message.clone())),
            None => Ok(()),
        }
    }

    /// Record only the first failure so shutdown races cannot replace its cause.
    pub(crate) fn fail(&self, message: impl Into<String>) -> TransportError {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let message = state.failure.get_or_insert_with(|| message.into());
        TransportError::Failed(message.clone())
    }

    pub(crate) fn send<T>(
        &self,
        sender: &SyncSender<T>,
        item: T,
        cancelled: impl Fn() -> bool,
        operation: &str,
    ) -> Result<(), TransportError> {
        self.send_until(sender, item, cancelled, self.deadline(), operation)
    }

    /// The same deadline can cover a fence's enqueue and acknowledgement.
    pub(crate) fn send_until<T>(
        &self,
        sender: &SyncSender<T>,
        mut item: T,
        cancelled: impl Fn() -> bool,
        deadline: Instant,
        operation: &str,
    ) -> Result<(), TransportError> {
        loop {
            self.check()?;
            if cancelled() {
                return Err(TransportError::Cancelled);
            }
            if Instant::now() >= deadline {
                return Err(self.fail(format!("{operation}: timed out waiting for delivery")));
            }
            match sender.try_send(item) {
                Ok(()) => return Ok(()),
                Err(TrySendError::Full(returned)) => item = returned,
                Err(TrySendError::Disconnected(_)) => {
                    return Err(self.fail(format!("{operation}: receiver disconnected")));
                }
            }
            self.wait_before_retry(deadline, operation)?;
        }
    }

    /// Idle queues have no inactivity deadline: a quiet conversation is valid.
    /// A fault elsewhere still wakes this consumer within the polling interval.
    pub(crate) fn receive<T>(&self, receiver: &Receiver<T>) -> Result<Option<T>, TransportError> {
        loop {
            self.check()?;
            match receiver.recv_timeout(WAIT_POLL) {
                Ok(item) => {
                    self.check()?;
                    return Ok(Some(item));
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Ok(None),
            }
        }
    }

    pub(crate) fn receive_until<T>(
        &self,
        receiver: &Receiver<T>,
        deadline: Instant,
        operation: &str,
    ) -> Result<T, TransportError> {
        loop {
            self.check()?;
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(self.fail(format!("{operation}: timed out waiting for delivery")));
            }
            match receiver.recv_timeout(WAIT_POLL.min(remaining)) {
                Ok(item) => {
                    self.check()?;
                    if Instant::now() >= deadline {
                        return Err(
                            self.fail(format!("{operation}: timed out waiting for delivery"))
                        );
                    }
                    return Ok(item);
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(self.fail(format!("{operation}: acknowledgement disconnected")));
                }
            }
        }
    }

    /// Accounting belongs after this call. If an abandoned OS write returns late,
    /// the post-write checkpoint forbids a late delivery event or success receipt.
    pub(crate) fn write_chunk(
        &self,
        writer: &mut impl Write,
        bytes: &[u8],
        operation: &str,
    ) -> Result<(), TransportError> {
        let id = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            Self::check_state(&mut state)?;
            let id = state.next_write;
            state.next_write = state.next_write.wrapping_add(1);
            state.writes.push(PendingWrite {
                id,
                deadline: self.deadline(),
                operation: operation.to_owned(),
            });
            id
        };
        // No shared lock spans the OS operation. Existing router/queue polls inspect
        // its deadline even when this is the final output and no queue fills.
        let result = writer.write_all(bytes).and_then(|()| writer.flush());
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let settled = Self::check_state(&mut state);
        state.writes.retain(|write| write.id != id);
        settled?;
        if let Err(error) = result {
            let message = format!("{operation}: {error}");
            state.failure = Some(message.clone());
            return Err(TransportError::Failed(message));
        }
        Ok(())
    }

    /// Every owned output task reports panics as a session fault, including while
    /// the router is otherwise idle. No borrowed model/session state may escape.
    pub(crate) fn spawn_worker<T, F>(
        &self,
        operation: &'static str,
        work: F,
    ) -> JoinHandle<Result<T, TransportError>>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T, TransportError> + Send + 'static,
    {
        let transport = self.clone();
        thread::spawn(move || match catch_unwind(AssertUnwindSafe(work)) {
            Ok(Ok(value)) => Ok(value),
            Ok(Err(error)) => Err(transport.fail(format!("{operation}: {error}"))),
            Err(_) => Err(transport.fail(format!("{operation}: worker panicked"))),
        })
    }

    /// Unlike a scoped OS writer, this handle can be abandoned on a deadline.
    /// claim_stdio prevents a later session from reusing its process streams.
    pub(crate) fn join_worker<T>(
        &self,
        worker: JoinHandle<Result<T, TransportError>>,
        operation: &str,
    ) -> Result<T, TransportError> {
        let deadline = self.deadline();
        while !worker.is_finished() {
            self.wait_before_retry(deadline, operation)?;
        }
        match worker.join() {
            Ok(result) => result,
            Err(_) => Err(self.fail(format!("{operation}: worker panicked"))),
        }
    }

    /// Scoped inference must also wake the router if it unwinds before posting Done.
    pub(crate) fn panic_guard(&self, operation: &'static str) -> PanicGuard {
        PanicGuard {
            transport: self.clone(),
            operation,
        }
    }

    fn wait_before_retry(&self, deadline: Instant, operation: &str) -> Result<(), TransportError> {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(self.fail(format!(
                "{operation}: output stalled; drain PCM and events and restart ftts talk"
            )));
        }
        thread::sleep(WAIT_POLL.min(remaining));
        Ok(())
    }
}

pub(crate) struct PanicGuard {
    transport: Transport,
    operation: &'static str,
}

impl Drop for PanicGuard {
    fn drop(&mut self) {
        if thread::panicking() {
            self.transport
                .fail(format!("{}: worker panicked", self.operation));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;
    use std::sync::mpsc::{channel, sync_channel};

    fn short_transport() -> Transport {
        Transport::new(Duration::from_millis(30))
    }

    #[test]
    fn cancelled_full_queue_preserves_accepted_data_without_poisoning_the_session() {
        let transport = Transport::new(Duration::from_secs(1));
        let (sender, receiver) = sync_channel(1);
        sender.send(7).unwrap();
        let cancelled = Arc::new(AtomicBool::new(false));
        let request = cancelled.clone();
        let producer_transport = transport.clone();
        let (entered_tx, entered_rx) = sync_channel(1);
        let (done_tx, done_rx) = sync_channel(1);
        let worker = thread::spawn(move || {
            let result = producer_transport.send(
                &sender,
                8,
                || {
                    // The probe only needs a signal that cancellation was inspected.
                    let _ = entered_tx.try_send(());
                    request.load(Ordering::Acquire)
                },
                "PCM queue",
            );
            done_tx.send(result).unwrap();
        });
        entered_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        cancelled.store(true, Ordering::Release);
        let result = done_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(result, Err(TransportError::Cancelled));
        worker.join().unwrap();
        assert_eq!(receiver.try_recv(), Ok(7));
        assert!(transport.check().is_ok());
    }

    #[test]
    fn full_output_queue_times_out_and_latches_the_first_failure() {
        let transport = short_transport();
        let (sender, receiver) = sync_channel(1);
        sender.send(7).unwrap();
        let error = transport
            .send(&sender, 8, || false, "PCM queue")
            .unwrap_err();
        assert!(matches!(&error, TransportError::Failed(message) if message.contains("PCM queue")));
        assert_eq!(transport.fail("later event error"), error);
        let (other, other_receiver) = sync_channel(1);
        assert_eq!(transport.send(&other, 9, || false, "events"), Err(error));
        assert!(other_receiver.try_recv().is_err());
        assert_eq!(receiver.try_recv(), Ok(7));
    }

    #[test]
    fn lost_or_late_fence_acknowledgements_cannot_become_success() {
        let transport = short_transport();
        let (sender, receiver) = sync_channel::<()>(1);
        let error = transport
            .receive_until(&receiver, transport.deadline(), "PCM drain")
            .unwrap_err();
        sender.send(()).unwrap();
        assert_eq!(
            transport.receive_until(&receiver, transport.deadline(), "PCM drain"),
            Err(error)
        );

        let transport = short_transport();
        let (sender, receiver) = sync_channel::<()>(1);
        drop(sender);
        assert!(matches!(
            transport.receive_until(&receiver, transport.deadline(), "PCM drain"),
            Err(TransportError::Failed(message)) if message.contains("disconnected")
        ));
    }

    struct ParkedWriter {
        entered: SyncSender<()>,
        release: Receiver<()>,
    }

    impl Write for ParkedWriter {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.entered.send(()).unwrap();
            self.release.recv().unwrap();
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn blocked_os_write_has_bounded_teardown_and_no_late_success() {
        let transport = short_transport();
        let (entered, entered_rx) = sync_channel(1);
        let (release, release_rx) = sync_channel(1);
        let mut writer = ParkedWriter {
            entered,
            release: release_rx,
        };
        let delivered = Arc::new(AtomicBool::new(false));
        let reported = delivered.clone();
        let writing_transport = transport.clone();
        let (ended, ended_rx) = channel();
        let worker = transport.spawn_worker("PCM writer", move || {
            let result = writing_transport.write_chunk(&mut writer, b"pcm", "PCM write");
            if result.is_ok() {
                reported.store(true, Ordering::Release);
            }
            ended.send(()).unwrap();
            result
        });
        entered_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        let (_idle_sender, idle_receiver) = sync_channel::<()>(1);
        // No later output or shutdown is needed to detect the stuck last write.
        assert!(transport.receive(&idle_receiver).is_err());
        assert!(transport.join_worker(worker, "PCM writer").is_err());
        assert!(!delivered.load(Ordering::Acquire));
        release.send(()).unwrap();
        ended_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(!delivered.load(Ordering::Acquire));
        assert!(transport.check().is_err());
    }

    #[test]
    fn output_worker_panics_poison_idle_session_waits() {
        let transport = short_transport();
        let worker = transport.spawn_worker("event writer", || -> Result<(), TransportError> {
            panic!("simulated output failure");
        });
        assert!(transport.join_worker(worker, "event writer").is_err());
        let (_sender, receiver) = sync_channel::<()>(1);
        assert!(transport.receive(&receiver).is_err());
    }

    #[test]
    fn scoped_worker_unwind_poisoning_survives_a_caught_panic() {
        let transport = short_transport();
        let result = catch_unwind(AssertUnwindSafe(|| {
            let _guard = transport.panic_guard("synthesis");
            panic!("simulated inference unwind");
        }));
        assert!(result.is_err());
        assert!(matches!(
            transport.check(),
            Err(TransportError::Failed(message)) if message.contains("synthesis")
        ));
    }

    #[test]
    fn process_stdio_cannot_be_reclaimed_after_a_failed_session() {
        let claimed = AtomicBool::new(false);
        claim_stdio(&claimed).unwrap();
        assert!(claim_stdio(&claimed).is_err());
    }

    #[test]
    fn healthy_output_preserves_bytes_and_idle_disconnect_is_normal() {
        let transport = short_transport();
        let mut bytes = Vec::new();
        transport.write_chunk(&mut bytes, b"first", "PCM").unwrap();
        transport.write_chunk(&mut bytes, b"second", "PCM").unwrap();
        assert_eq!(bytes, b"firstsecond");
        let (sender, receiver) = sync_channel::<()>(1);
        drop(sender);
        assert_eq!(transport.receive(&receiver), Ok(None));
        assert!(transport.check().is_ok());
    }

    #[test]
    fn idle_conversation_outlives_output_deadlines() {
        let transport = short_transport();
        let (sender, receiver) = sync_channel(1);
        let producer = thread::spawn(move || {
            thread::sleep(Duration::from_millis(90));
            sender.send(42).unwrap();
        });
        assert_eq!(transport.receive(&receiver), Ok(Some(42)));
        producer.join().unwrap();
        assert!(transport.check().is_ok());
    }

    #[test]
    fn expired_enqueue_deadline_cannot_accept_even_into_an_empty_queue() {
        let transport = short_transport();
        let (sender, receiver) = sync_channel(1);
        assert!(
            transport
                .send_until(
                    &sender,
                    42,
                    || false,
                    Instant::now() - Duration::from_millis(1),
                    "PCM queue",
                )
                .is_err()
        );
        assert!(receiver.try_recv().is_err());
        assert!(transport.check().is_err());
    }

    /// Re-executed with stdout piped and deliberately unread. This reaches a real
    /// blocking OS write without model weights or a simulated Write implementation.
    #[test]
    fn stalled_pipe_child() {
        let Ok(mode) = std::env::var("FTTS_TEST_STALLED_PIPE_CHILD") else {
            return;
        };
        let transport = Transport::new(Duration::from_secs(1));
        let (entered, entered_rx) = sync_channel(1);
        let delivered = Arc::new(AtomicBool::new(false));
        let writer_delivered = Arc::clone(&delivered);
        let writer_transport = transport.clone();
        let writer = transport.spawn_worker("blocked pipe writer", move || {
            entered.send(()).unwrap();
            writer_transport.write_chunk(
                &mut std::io::stdout(),
                &vec![1; 4 * 1024 * 1024],
                "blocked pipe write",
            )?;
            writer_delivered.store(true, Ordering::Release);
            Ok(())
        });
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        if mode == "pcm-cancel" {
            let (queue, _receiver) = sync_channel(1);
            queue.send(1).unwrap();
            assert_eq!(
                transport.send(&queue, 2, || true, "cancelled PCM queue"),
                Err(TransportError::Cancelled),
            );
        }
        assert!(transport.join_worker(writer, "pipe shutdown").is_err());
        assert!(!delivered.load(Ordering::Acquire));
        assert!(transport.check().is_err());
        let (queue, receiver) = sync_channel(1);
        assert!(
            transport
                .send(&queue, (), || false, "next utterance")
                .is_err()
        );
        assert!(receiver.try_recv().is_err());
        // A detached OS writer cannot pin process shutdown, and no successful
        // delivery or next utterance was authorized before this fatal exit.
        std::process::exit(9);
    }

    #[test]
    fn unread_os_pipes_do_not_pin_cancel_or_shutdown() {
        use std::process::{Command, Stdio};
        for mode in ["pcm-cancel", "events-shutdown"] {
            let mut child = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "talk_transport::tests::stalled_pipe_child",
                    "--nocapture",
                ])
                .env("FTTS_TEST_STALLED_PIPE_CHILD", mode)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            let deadline = Instant::now() + Duration::from_secs(10);
            let status = loop {
                if let Some(status) = child.try_wait().unwrap() {
                    break status;
                }
                if Instant::now() >= deadline {
                    child.kill().unwrap();
                    let output = child.wait_with_output().unwrap();
                    panic!(
                        "{mode}: unread output pinned process shutdown: {}",
                        String::from_utf8_lossy(&output.stderr),
                    );
                }
                thread::sleep(Duration::from_millis(10));
            };
            let output = child.wait_with_output().unwrap();
            assert_eq!(
                status.code(),
                Some(9),
                "{mode}: expected the transport exit code: {}",
                String::from_utf8_lossy(&output.stderr),
            );
        }
    }
}

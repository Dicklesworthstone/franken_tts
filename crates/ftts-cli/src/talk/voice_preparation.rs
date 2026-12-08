//! One owned voice-preparation worker behind the talk control router.
//!
//! The router alone installs contexts. Pending generations and deferred operations
//! stay bounded, and cancelling a replacement never removes the last usable voice.

use std::collections::{HashMap, VecDeque};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};

use ftts_core::{CancellationToken, SynthesisLanguage};

use super::{FttsError, RouterIn, Transport, transport_error};
use crate::session_protocol::{MAX_SESSION_CONTEXTS, MAX_SESSION_LINE_BYTES};
use crate::synth::VoiceConditioning;

const DEFERRED_OPERATIONS: usize = 16;

pub(super) type VoiceResolver<'a> =
    dyn Fn(&str, &CancellationToken) -> Result<VoiceConditioning, FttsError> + Sync + 'a;

pub(super) struct OpenRequest {
    pub context: String,
    pub voice: String,
    pub seed: u64,
    pub language: SynthesisLanguage,
    pub explicit_language: Option<SynthesisLanguage>,
    pub id: Option<String>,
}

struct PendingOpen {
    request: OpenRequest,
    generation: u64,
    cancellation: CancellationToken,
    deferred: VecDeque<String>,
}

struct PrepareJob {
    context: String,
    voice: String,
    generation: u64,
    cancellation: CancellationToken,
}

pub(super) struct CompletedOpen {
    pub request: OpenRequest,
    pub result: Result<VoiceConditioning, FttsError>,
    pub deferred: VecDeque<String>,
}

pub(super) struct VoicePreparations {
    jobs: SyncSender<PrepareJob>,
    stop: CancellationToken,
    pending: HashMap<String, PendingOpen>,
    waiting: VecDeque<String>,
    in_flight: Option<u64>,
    next_generation: u64,
}

impl VoicePreparations {
    pub fn contains(&self, context: &str) -> bool {
        self.pending.contains_key(context)
    }

    pub fn contexts(&self) -> impl Iterator<Item = &str> {
        self.pending.keys().map(String::as_str)
    }

    pub fn has_deferred(&self, context: &str) -> bool {
        self.pending
            .get(context)
            .is_some_and(|pending| !pending.deferred.is_empty())
    }

    /// Queue a dependent operation without acknowledging it before it is applied.
    /// A full queue refuses the new operation, leaving all previously queued text.
    pub fn defer(&mut self, context: &str, line: String) -> bool {
        let count: usize = self
            .pending
            .values()
            .map(|pending| pending.deferred.len())
            .sum();
        let bytes: usize = self
            .pending
            .values()
            .flat_map(|pending| &pending.deferred)
            .map(String::len)
            .sum();
        if count >= DEFERRED_OPERATIONS || line.len() > MAX_SESSION_LINE_BYTES.saturating_sub(bytes)
        {
            return false;
        }
        let Some(pending) = self.pending.get_mut(context) else {
            return false;
        };
        pending.deferred.push_back(line);
        true
    }

    /// The caller has validated context capacity and the open operation's fields.
    /// At most one job runs; the remaining bounded contexts wait without a worker.
    pub fn submit(&mut self, request: OpenRequest) -> Result<Option<OpenRequest>, FttsError> {
        if self.pending.len() >= MAX_SESSION_CONTEXTS && !self.contains(&request.context) {
            return Err(FttsError::Input(
                "too many pending voice preparations".into(),
            ));
        }
        let generation = self.next_generation;
        self.next_generation = generation.checked_add(1).ok_or_else(|| {
            FttsError::SessionTransport("voice preparation generation space exhausted".into())
        })?;
        let replaced = self.cancel(&request.context);
        let context = request.context.clone();
        self.pending.insert(
            context.clone(),
            PendingOpen {
                request,
                generation,
                cancellation: CancellationToken::new(),
                deferred: VecDeque::new(),
            },
        );
        self.waiting.push_back(context);
        self.dispatch_next()?;
        Ok(replaced)
    }

    pub fn cancel(&mut self, context: &str) -> Option<OpenRequest> {
        let pending = self.pending.remove(context)?;
        pending.cancellation.cancel();
        self.waiting.retain(|waiting| waiting != context);
        Some(pending.request)
    }

    pub fn cancel_all(&mut self) {
        for pending in self.pending.values() {
            pending.cancellation.cancel();
        }
        self.pending.clear();
        self.waiting.clear();
    }

    pub fn complete(
        &mut self,
        context: &str,
        generation: u64,
        result: Result<VoiceConditioning, FttsError>,
    ) -> Result<Option<CompletedOpen>, FttsError> {
        if self.in_flight != Some(generation) {
            return Ok(None);
        }
        self.in_flight = None;
        let matching = self
            .pending
            .get(context)
            .is_some_and(|pending| pending.generation == generation);
        let completed = if matching {
            let pending = self.pending.remove(context).expect("matching pending open");
            Some(CompletedOpen {
                request: pending.request,
                result,
                deferred: pending.deferred,
            })
        } else {
            // Cancel/close/reopen already invalidated this result. Never install it.
            None
        };
        self.dispatch_next()?;
        Ok(completed)
    }

    fn dispatch_next(&mut self) -> Result<(), FttsError> {
        if self.in_flight.is_some() {
            return Ok(());
        }
        while let Some(context) = self.waiting.pop_front() {
            let Some(pending) = self.pending.get(&context) else {
                continue;
            };
            let job = PrepareJob {
                context,
                voice: pending.request.voice.clone(),
                generation: pending.generation,
                cancellation: pending.cancellation.clone(),
            };
            match self.jobs.try_send(job) {
                Ok(()) => {
                    self.in_flight = Some(pending.generation);
                    return Ok(());
                }
                Err(TrySendError::Full(_)) => {
                    return Err(FttsError::SessionTransport(
                        "voice preparation worker already has an outstanding job".into(),
                    ));
                }
                Err(TrySendError::Disconnected(_)) => {
                    return Err(FttsError::SessionTransport(
                        "voice preparation worker stopped".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

impl Drop for VoicePreparations {
    fn drop(&mut self) {
        // Stop result delivery before the scoped join, even if the router inbox
        // is full and its receiver outlives the route call.
        self.stop.cancel();
        self.cancel_all();
    }
}

fn prepare_voices(
    jobs: &Receiver<PrepareJob>,
    router: &SyncSender<RouterIn>,
    voices: &VoiceResolver<'_>,
    stop: &CancellationToken,
    transport: &Transport,
) {
    let _panic_guard = transport.panic_guard("voice preparation");
    while let Ok(Some(job)) = transport.receive(jobs) {
        if stop.is_cancelled() {
            return;
        }
        let result = job
            .cancellation
            .checkpoint()
            .map_err(crate::synth::engine_error)
            .and_then(|()| {
                let result = voices(&job.voice, &job.cancellation);
                job.cancellation
                    .checkpoint()
                    .map_err(crate::synth::engine_error)?;
                result
            });
        // A cancelled job still releases the router's in-flight slot. Only the
        // session stop can suppress its reply; that stop also closes this owner.
        if transport
            .send(
                router,
                RouterIn::VoicePrepared {
                    context: job.context,
                    generation: job.generation,
                    result,
                },
                || stop.is_cancelled(),
                "voice preparation completion",
            )
            .is_err()
        {
            return;
        }
    }
}

/// The checked resolver must cooperate with its cancellation token. The legacy
/// public callback adapter has the same caller-controlled blocking boundary as
/// before; this owner never detaches an unbounded resolver thread.
pub(super) fn with_voice_preparation(
    voices: &VoiceResolver<'_>,
    router: &SyncSender<RouterIn>,
    transport: &Transport,
    work: impl FnOnce(&mut VoicePreparations) -> Result<(), FttsError>,
) -> Result<(), FttsError> {
    let (jobs, receiver) = sync_channel(1);
    let stop = CancellationToken::new();
    std::thread::scope(|scope| {
        let worker_stop = stop.clone();
        let worker = scope.spawn(move || {
            prepare_voices(&receiver, router, voices, &worker_stop, transport);
        });
        let mut preparation = VoicePreparations {
            jobs,
            stop,
            pending: HashMap::new(),
            waiting: VecDeque::new(),
            in_flight: None,
            next_generation: 1,
        };
        let result = work(&mut preparation);
        drop(preparation);
        if worker.join().is_err() {
            return Err(transport_error(
                transport.fail("voice preparation worker panicked"),
            ));
        }
        result
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn request() -> OpenRequest {
        OpenRequest {
            context: "c".into(),
            voice: "test".into(),
            seed: 0,
            language: SynthesisLanguage::English,
            explicit_language: None,
            id: None,
        }
    }

    #[test]
    fn voice_preparation_teardown_does_not_wait_for_a_full_completion_inbox() {
        let (done_tx, done_rx) = sync_channel(1);
        let worker = std::thread::spawn(move || {
            let (router, _inbox) = sync_channel(1);
            router.send(RouterIn::StdinClosed).unwrap();
            let transport = Transport::new(Duration::from_secs(5));
            let (resolved_tx, resolved_rx) = sync_channel(1);
            let voices = |_: &str, _: &CancellationToken| {
                resolved_tx.send(()).unwrap();
                Ok(VoiceConditioning::XVector(vec![0.0; 1024]))
            };
            let result = with_voice_preparation(&voices, &router, &transport, |preparations| {
                preparations.submit(request())?;
                resolved_rx.recv_timeout(Duration::from_secs(1)).unwrap();
                // Keep the full receiver alive through owner teardown. No receiver
                // drop can rescue a blocking completion send in this regression.
                Ok(())
            });
            done_tx.send(result).unwrap();
        });
        done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("owner stop must interrupt the blocked completion send")
            .unwrap();
        worker.join().unwrap();
    }

    #[test]
    fn voice_preparation_panic_wakes_the_router_and_returns_a_terminal_error() {
        let (router, inbox) = sync_channel(1);
        let transport = Transport::new(Duration::from_secs(1));
        let voices = |_: &str, _: &CancellationToken| -> Result<VoiceConditioning, FttsError> {
            panic!("scripted resolver failure");
        };
        let result = with_voice_preparation(&voices, &router, &transport, |preparations| {
            preparations.submit(request())?;
            transport
                .receive_until(&inbox, transport.deadline(), "voice preparation completion")
                .map_err(transport_error)?;
            Ok(())
        });
        assert!(matches!(result, Err(FttsError::SessionTransport(message))
            if message.contains("voice preparation") && message.contains("panicked")));
    }
}

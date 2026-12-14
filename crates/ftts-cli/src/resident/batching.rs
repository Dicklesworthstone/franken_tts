//! Opt-in finite cohorts of concurrent buffered x-vector requests.
//!
//! A single model owner renders through the existing batch facade. Bounded I/O
//! workers receive complete requests and deliver replies independently. Streaming
//! and ICL retain the serial route, including its primed-reference cache.

use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ftts_core::admission::AdmissionPlan;
use ftts_core::audio::SAMPLES_PER_FRAME;
use ftts_core::batching::{BatchSchedulerConfig, BatchingPolicy};
use ftts_core::{CancellationToken, GenerationError};
use serde_json::Value;

use super::{
    FttsError, ModelBundle, PreparedRequest, RequestRefusal, ResidentModel, SynthesizedAudio,
    artifact_stamp, audio_header, handle_request, hydrate_with_checkpoint, prepare_request,
    read_request, remove_state_if_ours, reply, synthesis_failure,
};
use crate::synth::{self, BatchSynthesisRequest};

const MAX_BATCH_SIZE: usize = 8;
const COHORT_WAIT: Duration = Duration::from_millis(5);
const IO_POLL: Duration = Duration::from_millis(50);
const REPLY_DEADLINE: Duration = Duration::from_secs(5);
// This includes outputs still owned by previous cohorts' reply writers.
const MAX_RETAINED_PCM_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Config {
    pub(super) max_batch_size: usize,
}

impl Config {
    pub(super) fn from_environment() -> Self {
        Self::from_value(std::env::var("FTTS_RESIDENT_BATCH_MAX").ok().as_deref())
    }

    fn from_value(value: Option<&str>) -> Self {
        Self {
            max_batch_size: value
                .and_then(|value| value.trim().parse::<usize>().ok())
                .filter(|value| (1..=MAX_BATCH_SIZE).contains(value))
                .unwrap_or(1),
        }
    }

    fn max_connections(self) -> usize {
        self.max_batch_size * 2
    }
}

struct ConnectionSlot(Arc<AtomicUsize>);

impl ConnectionSlot {
    fn new(slots: &Arc<AtomicUsize>) -> Self {
        slots.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(slots))
    }
}

impl Drop for ConnectionSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Cancellation follows this connection through queueing, rendering and writing.
/// The watcher is joined on all owner exits, including an unwinding render.
struct PeerWatch {
    finished: Arc<AtomicBool>,
    wake: TcpStream,
    worker: Option<JoinHandle<()>>,
}

impl PeerWatch {
    fn start(stream: &TcpStream, cancellation: CancellationToken) -> io::Result<Self> {
        stream.set_read_timeout(Some(IO_POLL))?;
        let mut reader = stream.try_clone()?;
        let wake = stream.try_clone()?;
        let finished = Arc::new(AtomicBool::new(false));
        let done = Arc::clone(&finished);
        let worker = std::thread::Builder::new()
            .name("ftts-resident-peer".into())
            .spawn(move || {
                let mut byte = [0];
                while !done.load(Ordering::Acquire) {
                    match reader.read(&mut byte) {
                        Err(error)
                            if matches!(
                                error.kind(),
                                io::ErrorKind::WouldBlock
                                    | io::ErrorKind::TimedOut
                                    | io::ErrorKind::Interrupted
                            ) => {}
                        _ => {
                            if !done.load(Ordering::Acquire) {
                                cancellation.cancel();
                            }
                            break;
                        }
                    }
                }
            })?;
        Ok(Self {
            finished,
            wake,
            worker: Some(worker),
        })
    }
}

impl Drop for PeerWatch {
    fn drop(&mut self) {
        self.finished.store(true, Ordering::Release);
        let _ = self.wake.shutdown(Shutdown::Read);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

struct Client {
    stream: TcpStream,
    wire: Value,
    prepared: PreparedRequest,
    cancellation: CancellationToken,
    _watch: Option<PeerWatch>,
    _slot: ConnectionSlot,
}

/// A total reply deadline, including slow successful writes. Short syscall
/// timeouts allow cancellation to interrupt a full but still-open TCP socket.
struct DeadlineWriter {
    stream: TcpStream,
    cancellation: CancellationToken,
    started: Instant,
    budget: Duration,
}

impl DeadlineWriter {
    fn new(
        stream: TcpStream,
        cancellation: CancellationToken,
        budget: Duration,
    ) -> io::Result<Self> {
        stream.set_write_timeout(Some(IO_POLL.min(budget)))?;
        Ok(Self {
            stream,
            cancellation,
            started: Instant::now(),
            budget,
        })
    }
}

impl Write for DeadlineWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        loop {
            if self.cancellation.is_cancelled() {
                return Err(io::Error::new(
                    io::ErrorKind::ConnectionAborted,
                    "resident client cancelled",
                ));
            }
            if self.started.elapsed() >= self.budget {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "resident reply deadline exceeded",
                ));
            }
            match self.stream.write(bytes) {
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::WouldBlock
                            | io::ErrorKind::TimedOut
                            | io::ErrorKind::Interrupted
                    ) => {}
                outcome => return outcome,
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(()) // TcpStream has no user-space output buffer.
    }
}

fn send_refusal(stream: TcpStream, refusal: &RequestRefusal) {
    if let Ok(mut writer) = DeadlineWriter::new(stream, CancellationToken::new(), REPLY_DEADLINE) {
        let _ = writeln!(writer, "{}", refusal.reply());
    }
}

struct Readers<'a> {
    bundle: &'a ModelBundle,
    token: &'a str,
    port: u16,
    state_file: &'a Path,
    slots: &'a Arc<AtomicUsize>,
    retiring: &'a Arc<AtomicBool>,
    ready: &'a mpsc::SyncSender<Client>,
    config: Config,
}

impl Readers<'_> {
    fn accept_available(&self, listener: &TcpListener) -> Result<(), FttsError> {
        while self.slots.load(Ordering::Acquire) < self.config.max_connections()
            && !self.retiring.load(Ordering::Acquire)
        {
            let stream = match listener.accept() {
                Ok((stream, _)) => stream,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
                Err(error) => {
                    return Err(FttsError::Generic(format!(
                        "resident accept failed: {error}"
                    )));
                }
            };
            let slot = ConnectionSlot::new(self.slots);
            let bundle = self.bundle.clone();
            let token = self.token.to_owned();
            let state_file = self.state_file.to_path_buf();
            let port = self.port;
            let ready = self.ready.clone();
            let retiring = Arc::clone(self.retiring);
            // Spawn failures drop the closure's socket and slot. The client can
            // follow the existing transport-failure fallback without lost audio.
            let _ = std::thread::Builder::new()
                .name("ftts-resident-request".into())
                .spawn(move || {
                    let mut stream = stream;
                    let Some(wire) = read_request(&mut stream) else {
                        return;
                    };
                    let prepared = match prepare_request(&wire, &bundle, &token) {
                        Ok(prepared) => prepared,
                        Err(refusal) => {
                            if refusal.retire {
                                remove_state_if_ours(&state_file, port);
                                retiring.store(true, Ordering::Release);
                            }
                            send_refusal(stream, &refusal);
                            return;
                        }
                    };
                    let cancellation = CancellationToken::new();
                    let watch = if prepared.batch_eligible() && prepared.cancel_on_disconnect {
                        match PeerWatch::start(&stream, cancellation.clone()) {
                            Ok(watch) => Some(watch),
                            Err(_) => return,
                        }
                    } else {
                        None
                    };
                    let _ = ready.send(Client {
                        stream,
                        wire,
                        prepared,
                        cancellation,
                        _watch: watch,
                        _slot: slot,
                    });
                });
        }
        Ok(())
    }
}

fn drain_ready(ready: &mpsc::Receiver<Client>, pending: &mut VecDeque<Client>) {
    pending.extend(ready.try_iter());
}

/// Completed requests stay FIFO. Serial-only requests form cohort boundaries.
fn take_cohort(pending: &mut VecDeque<Client>, limit: usize) -> Vec<Client> {
    let mut clients = Vec::new();
    while clients.len() < limit
        && pending
            .front()
            .is_some_and(|client| client.prepared.batch_eligible())
    {
        clients.push(pending.pop_front().expect("front was present"));
    }
    clients
}

pub(super) fn run(
    listener: TcpListener,
    bundle: ModelBundle,
    token: String,
    port: u16,
    state_file: PathBuf,
    idle: Duration,
    config: Config,
) -> Result<(), FttsError> {
    let mut listener = Some(listener);
    let slots = Arc::new(AtomicUsize::new(0));
    let retained = Arc::new(AtomicU64::new(0));
    let retiring = Arc::new(AtomicBool::new(false));
    let (ready_tx, ready_rx) = mpsc::sync_channel(config.max_connections());
    let readers = Readers {
        bundle: &bundle,
        token: &token,
        port,
        state_file: &state_file,
        slots: &slots,
        retiring: &retiring,
        ready: &ready_tx,
        config,
    };
    let mut pending = VecDeque::new();
    let mut resident: ResidentModel = None;
    let mut deadline = Instant::now() + idle;
    let mut accept_failure = None;
    loop {
        drain_ready(&ready_rx, &mut pending);
        if resident
            .as_ref()
            .is_some_and(|(_, _, stamp)| *stamp != artifact_stamp(&bundle))
        {
            retiring.store(true, Ordering::Release);
        }
        if retiring.load(Ordering::Acquire) {
            // Stop accepting, but let earlier response owners finish. Every
            // queued client gets a transport-shaped refusal and can retry inline.
            drop(listener.take());
            remove_state_if_ours(&state_file, port);
            for client in pending.drain(..) {
                send_response(
                    client,
                    Response::Record(
                        RequestRefusal::new("stale", "resident is retiring; reconnect").reply(),
                    ),
                    None,
                );
            }
            if slots.load(Ordering::Acquire) == 0 {
                return accept_failure.map_or(Ok(()), Err);
            }
            std::thread::sleep(Duration::from_millis(1));
            continue;
        }
        let listener = listener.as_ref().expect("active listener");
        if let Err(error) = readers.accept_available(listener) {
            accept_failure = Some(error);
            retiring.store(true, Ordering::Release);
            continue;
        }
        drain_ready(&ready_rx, &mut pending);
        if retiring.load(Ordering::Acquire) {
            continue;
        }
        let Some(first) = pending.front() else {
            if slots.load(Ordering::Acquire) == 0 && Instant::now() >= deadline {
                remove_state_if_ours(&state_file, port);
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(1));
            continue;
        };
        if !first.prepared.batch_eligible() {
            // The serial route retains its original output policy; do not
            // overlap it with PCM still owned by concurrent reply writers.
            if retained.load(Ordering::Acquire) != 0 {
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            let client = pending.pop_front().expect("front was present");
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                handle_request(
                    client.stream,
                    client.wire,
                    &bundle,
                    &token,
                    port,
                    &mut resident,
                )
            }));
            if matches!(outcome, Ok(true)) {
                retiring.store(true, Ordering::Release);
            }
            deadline = Instant::now() + idle;
            continue;
        }
        let until = Instant::now() + COHORT_WAIT;
        while pending.len() < config.max_batch_size
            && pending
                .iter()
                .all(|client| client.prepared.batch_eligible())
            && Instant::now() < until
            && !retiring.load(Ordering::Acquire)
        {
            if let Err(error) = readers.accept_available(listener) {
                accept_failure = Some(error);
                retiring.store(true, Ordering::Release);
                break;
            }
            drain_ready(&ready_rx, &mut pending);
            std::thread::sleep(Duration::from_millis(1));
        }
        if retiring.load(Ordering::Acquire) {
            continue;
        }
        let clients = take_cohort(&mut pending, config.max_batch_size);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            render_cohort(clients, &bundle, &mut resident, &retained, config);
        }));
        deadline = Instant::now() + idle;
    }
}

struct PcmReservation {
    ledger: Arc<AtomicU64>,
    bytes: u64,
}

impl Drop for PcmReservation {
    fn drop(&mut self) {
        self.ledger.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

fn retained_pcm_bytes(plan: AdmissionPlan) -> Result<u64, FttsError> {
    plan.predicted_max_frames
        .checked_mul(SAMPLES_PER_FRAME as u64)
        .and_then(|samples| samples.checked_mul(size_of::<f32>() as u64))
        .ok_or_else(|| FttsError::BudgetTimeout("resident PCM reservation overflow".into()))
}

/// The model owner reserves; writer threads only release. Include existing
/// writers' PCM and the current cohort's shared weights plus private state.
fn reserve_pcm(
    ledger: &Arc<AtomicU64>,
    bytes: u64,
    model_and_state_bytes: u64,
    budget_bytes: u64,
) -> Result<PcmReservation, FttsError> {
    let retained = ledger
        .load(Ordering::Acquire)
        .checked_add(bytes)
        .ok_or_else(|| FttsError::BudgetTimeout("resident retained-output overflow".into()))?;
    let peak = retained
        .checked_add(model_and_state_bytes)
        .ok_or_else(|| FttsError::BudgetTimeout("resident cohort reservation overflow".into()))?;
    if retained > MAX_RETAINED_PCM_BYTES || peak > budget_bytes {
        return Err(FttsError::BudgetTimeout(format!(
            "resident batch needs {peak} bytes including {retained} bytes of retained PCM; engine budget is {budget_bytes} bytes and resident PCM limit is {MAX_RETAINED_PCM_BYTES}; reduce FTTS_RESIDENT_BATCH_MAX or FTTS_MAX_FRAMES"
        )));
    }
    ledger.fetch_add(bytes, Ordering::AcqRel);
    Ok(PcmReservation {
        ledger: Arc::clone(ledger),
        bytes,
    })
}

struct BufferedPcm {
    samples: Vec<f32>,
    sample_limit: usize,
    frame_limit: u64,
    ttfa: Option<Duration>,
    audible: Option<Duration>,
    reservation: PcmReservation,
}

impl BufferedPcm {
    fn new(reservation: PcmReservation) -> Result<Self, FttsError> {
        let sample_limit =
            usize::try_from(reservation.bytes / size_of::<f32>() as u64).map_err(|_| {
                FttsError::BudgetTimeout("resident output does not fit this platform".into())
            })?;
        let mut samples = Vec::new();
        samples.try_reserve_exact(sample_limit).map_err(|error| {
            FttsError::BudgetTimeout(format!("cannot reserve resident PCM: {error}"))
        })?;
        if samples.capacity() > sample_limit {
            return Err(FttsError::BudgetTimeout(
                "resident PCM capacity exceeds its reservation".into(),
            ));
        }
        let frame_limit = reservation.bytes / size_of::<f32>() as u64 / SAMPLES_PER_FRAME as u64;
        Ok(Self {
            samples,
            sample_limit,
            frame_limit,
            ttfa: None,
            audible: None,
            reservation,
        })
    }

    fn append(
        &mut self,
        samples: &[f32],
        _frames: usize,
        elapsed: Duration,
    ) -> Result<(), GenerationError> {
        // Bound retained samples independently of packet framing. The core
        // PCM adapter validates its frame/sample contract before delivery.
        if samples.len() > self.sample_limit.saturating_sub(self.samples.len()) {
            return Err(GenerationError::new(
                "resident batch produced PCM outside its admission reservation",
            ));
        }
        self.samples.extend_from_slice(samples);
        if !samples.is_empty() {
            self.ttfa.get_or_insert(elapsed);
        }
        if self.audible.is_none()
            && samples
                .iter()
                .any(|sample| sample.abs() > synth::AUDIBLE_FLOOR)
        {
            self.audible = Some(elapsed);
        }
        Ok(())
    }
}

enum Response {
    Record(Value),
    Audio(SynthesizedAudio),
    Failure(FttsError),
}

fn send_response(client: Client, response: Response, reservation: Option<PcmReservation>) {
    send_response_with_deadline(client, response, reservation, REPLY_DEADLINE);
}

fn send_response_with_deadline(
    client: Client,
    response: Response,
    reservation: Option<PcmReservation>,
    budget: Duration,
) {
    // This writer owns the allocation/slot until actual socket delivery ends.
    // Its deadline is independent of every other client's rendering and reply.
    let _ = std::thread::Builder::new()
        .name("ftts-resident-reply".into())
        .spawn(move || {
            let Client {
                stream,
                cancellation,
                _watch,
                _slot,
                ..
            } = client;
            let _reservation = reservation;
            let Ok(mut writer) = DeadlineWriter::new(stream, cancellation, budget) else {
                return;
            };
            match response {
                Response::Audio(audio) => {
                    if writeln!(writer, "{}", audio_header(&audio, None)).is_ok() {
                        let _ = reply::write_pcm(&mut writer, &audio.pcm);
                    }
                }
                Response::Record(record) => {
                    let _ = writeln!(writer, "{record}");
                }
                Response::Failure(error) => {
                    let _ = writeln!(writer, "{}", synthesis_failure(&error));
                }
            }
            drop(_watch);
            drop(_slot);
        });
}

fn cohort_hydration_checkpoint(
    cancellations: &[CancellationToken],
) -> Result<(), ftts_core::EngineError> {
    if cancellations.iter().any(|token| !token.is_cancelled()) {
        Ok(())
    } else {
        Err(ftts_core::EngineError::Cancelled)
    }
}

fn render_cohort(
    clients: Vec<Client>,
    bundle: &ModelBundle,
    resident: &mut ResidentModel,
    ledger: &Arc<AtomicU64>,
    config: Config,
) {
    // Do not wake a cold model for clients which disconnected in the queue.
    let clients: Vec<_> = clients
        .into_iter()
        .filter(|client| !client.cancellation.is_cancelled())
        .collect();
    if clients.is_empty() {
        return;
    }
    // Hydration belongs to the whole admitted cohort. One disconnected client
    // must not cancel weights still needed by another; once all have left, stop
    // hashing/hydration and avoid publishing an abandoned cold model.
    let cancellations: Vec<_> = clients
        .iter()
        .map(|client| client.cancellation.clone())
        .collect();
    if let Err(error) = hydrate_with_checkpoint(bundle, resident, artifact_stamp(bundle), &|| {
        cohort_hydration_checkpoint(&cancellations)
    }) {
        let record = error.reply();
        for client in clients {
            send_response(client, Response::Record(record.clone()), None);
        }
        return;
    }
    let (model, engine, _) = resident.as_ref().expect("hydrated above");
    let started = Instant::now();
    let requests: Vec<_> = clients
        .iter()
        .map(|client| BatchSynthesisRequest {
            request: &client.prepared.request,
            voice: &client.prepared.voice,
            seed: client.prepared.seed,
            cancellation: client.cancellation.clone(),
            packet_frames: 4,
        })
        .collect();
    let plans = synth::batch_admission_plans(model, engine, &requests);
    let mut outcomes: Vec<Option<Result<SynthesizedAudio, FttsError>>> =
        (0..clients.len()).map(|_| None).collect();
    let mut buffers: Vec<Option<BufferedPcm>> = (0..clients.len()).map(|_| None).collect();
    let mut selected = Vec::new();
    let mut weights = 0_u64;
    let mut private = 0_u64;
    for (index, plan) in plans.into_iter().enumerate() {
        let allocation = plan.and_then(|plan| {
            clients[index]
                .cancellation
                .checkpoint()
                .map_err(synth::engine_error)?;
            let candidate_weights = weights.max(plan.weights_resident_bytes);
            let candidate_private = plan
                .predicted_peak_bytes
                .checked_sub(plan.weights_resident_bytes)
                .and_then(|bytes| private.checked_add(bytes));
            let candidate_total = candidate_private
                .and_then(|bytes| candidate_weights.checked_add(bytes))
                .ok_or_else(|| {
                    FttsError::BudgetTimeout("resident cohort state reservation overflow".into())
                })?;
            let reservation = reserve_pcm(
                ledger,
                retained_pcm_bytes(plan)?,
                candidate_total,
                engine.admission_policy().budget_bytes,
            )?;
            let buffer = BufferedPcm::new(reservation)?;
            weights = candidate_weights;
            private = candidate_private.expect("checked above");
            Ok(buffer)
        });
        match allocation {
            Ok(buffer) => {
                buffers[index] = Some(buffer);
                selected.push(index);
            }
            Err(error) => outcomes[index] = Some(Err(error)),
        }
    }
    let selected_requests: Vec<_> = selected
        .iter()
        .map(|&index| BatchSynthesisRequest {
            request: requests[index].request,
            voice: requests[index].voice,
            seed: requests[index].seed,
            cancellation: requests[index].cancellation.clone(),
            packet_frames: 4,
        })
        .collect();
    if !selected_requests.is_empty() {
        let batch_config = BatchSchedulerConfig {
            policy: BatchingPolicy::Throughput {
                max_batch_size: config.max_batch_size,
                queue_delay: Duration::ZERO,
            },
            max_admitted_streams: config.max_batch_size,
            ..BatchSchedulerConfig::default()
        };
        let result = synth::synthesize_batch_to(
            model,
            engine,
            &selected_requests,
            batch_config,
            |row, samples, frames| {
                buffers[selected[row]]
                    .as_mut()
                    .expect("selected output reserved")
                    .append(samples, frames, started.elapsed())
            },
        );
        match result {
            Ok(results) => {
                for (index, result) in selected.iter().copied().zip(results) {
                    outcomes[index] = Some(result.and_then(|result| {
                        let output = buffers[index].as_mut().expect("selected output reserved");
                        if result.sample_count != output.samples.len() as u64
                            || result.synthesis.generated_frames > output.frame_limit
                        {
                            return Err(FttsError::Generic(
                                "resident output disagrees with the synthesis receipt".into(),
                            ));
                        }
                        Ok(SynthesizedAudio::from_pcm_result(
                            clients[index].prepared.request.language,
                            clients[index].prepared.seed,
                            result.synthesis,
                            std::mem::take(&mut output.samples),
                            output.ttfa,
                            output.audible,
                        ))
                    }));
                }
            }
            Err(error) => {
                let message = error.to_string();
                let code = error.exit_code().as_u8();
                for &index in &selected {
                    outcomes[index] =
                        Some(Err(super::wire_error(u64::from(code), message.clone())));
                }
            }
        }
    }
    deliver_outcomes(clients, outcomes, buffers);
}

fn deliver_outcomes(
    clients: Vec<Client>,
    mut outcomes: Vec<Option<Result<SynthesizedAudio, FttsError>>>,
    mut buffers: Vec<Option<BufferedPcm>>,
) {
    for (index, client) in clients.into_iter().enumerate() {
        let output = buffers[index].take();
        let (response, reservation) = match outcomes[index]
            .take()
            .expect("every cohort row has an outcome")
        {
            Ok(audio) => (
                Response::Audio(audio),
                output.map(|buffer| buffer.reservation),
            ),
            Err(error) => {
                // No PCM is returned for a failed buffered request. Release its
                // allocation before a possibly slow error-reply writer starts.
                drop(output);
                (Response::Failure(error), None)
            }
        };
        send_response(client, response, reservation);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cohort_hydration_keeps_healthy_clients_until_the_last_cancellation() {
        let first = CancellationToken::new();
        let second = CancellationToken::new();
        let cancellations = [first.clone(), second.clone()];
        assert_eq!(cohort_hydration_checkpoint(&cancellations), Ok(()));
        first.cancel();
        assert_eq!(cohort_hydration_checkpoint(&cancellations), Ok(()));
        second.cancel();
        assert_eq!(
            cohort_hydration_checkpoint(&cancellations),
            Err(ftts_core::EngineError::Cancelled)
        );
        assert_eq!(
            cohort_hydration_checkpoint(&[]),
            Err(ftts_core::EngineError::Cancelled)
        );
    }
    use crate::synth::VoiceConditioning;
    use ftts_core::admission::{AdmissionPolicy, StopReason};
    use ftts_core::{NormalizationMode, SynthesisLanguage, SynthesisRequest, UtteranceStart};
    use ftts_model_qwen::sampler::SamplingMode;
    use std::io::BufReader;
    use std::net::Ipv4Addr;

    fn pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        (client, listener.accept().unwrap().0)
    }

    fn prepared(seed: u64) -> PreparedRequest {
        PreparedRequest {
            request: SynthesisRequest::new(format!("request {seed}")),
            voice: VoiceConditioning::XVector(vec![0.25; 1024]),
            seed,
            stream_frames: None,
            cancel_on_disconnect: true,
            talk: false,
            live_text: false,
            tokenizer_sha256: None,
        }
    }

    fn client(seed: u64, slots: &Arc<AtomicUsize>) -> (TcpStream, Client) {
        let (peer, stream) = pair();
        (
            peer,
            Client {
                stream,
                wire: Value::Null,
                prepared: prepared(seed),
                cancellation: CancellationToken::new(),
                _watch: None,
                _slot: ConnectionSlot::new(slots),
            },
        )
    }

    fn until(mut condition: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(2);
        while !condition() {
            assert!(
                Instant::now() < deadline,
                "bounded resident owner did not settle"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    fn audio(pcm: Vec<f32>, language: SynthesisLanguage, marker: usize) -> SynthesizedAudio {
        let frames = (pcm.len() / SAMPLES_PER_FRAME) as u64;
        SynthesizedAudio {
            language,
            stop_reason: StopReason::EndOfSpeech,
            frame_limit: frames.max(20),
            utterance_start: UtteranceStart::Fresh,
            normalization: None,
            seed: marker as u64,
            sampling_mode: SamplingMode::Production,
            frames,
            prepared_token_count: marker,
            pcm,
            ttfa: Some(Duration::from_millis(7)),
            ttfa_audible: Some(Duration::from_millis(9)),
        }
    }

    fn plan(frames: u64) -> AdmissionPlan {
        let policy = AdmissionPolicy {
            budget_bytes: u64::MAX,
            ..AdmissionPolicy::default()
        };
        let mut plan = policy.admit_with_text_tokens(1, 1).unwrap();
        plan.predicted_max_frames = frames;
        plan
    }

    #[test]
    fn batching_requires_an_explicit_bounded_opt_in_and_has_a_distinct_resident_identity() {
        for value in [
            None,
            Some("0"),
            Some("9"),
            Some("-1"),
            Some("invalid"),
            Some("999999999999999999999"),
        ] {
            assert_eq!(Config::from_value(value).max_batch_size, 1);
        }
        assert_eq!(Config::from_value(Some(" 2 ")).max_batch_size, 2);
        assert_eq!(Config::from_value(Some("8")).max_connections(), 16);
        let root = Path::new("resident-test-model");
        let serial = super::super::state_filename_with_batch(root, false, 1);
        let batch = super::super::state_filename_with_batch(root, false, 2);
        let strict = super::super::state_filename_with_batch(root, true, 2);
        assert_ne!(serial, batch);
        assert_ne!(batch, strict);
        assert!(!serial.contains("-batch"));
        assert!(batch.ends_with("-batch2.json"));
        assert!(strict.ends_with("-strict-batch2.json"));
    }

    #[test]
    fn serial_streaming_and_icl_requests_are_fifo_cohort_boundaries() {
        let slots = Arc::new(AtomicUsize::new(0));
        let mut peers = Vec::new();
        let mut pending = VecDeque::new();
        for seed in 0..5 {
            let (peer, mut client) = client(seed, &slots);
            if seed == 2 {
                client.prepared.stream_frames = Some(2);
            }
            if seed == 4 {
                client.prepared.voice = VoiceConditioning::Icl {
                    transcript: "reference".into(),
                    codec_codes: vec![0; 16],
                    embedding: vec![0.25; 1024],
                };
            }
            peers.push(peer);
            pending.push_back(client);
        }
        let cohort = take_cohort(&mut pending, 8);
        assert_eq!(
            cohort
                .iter()
                .map(|row| row.prepared.seed)
                .collect::<Vec<_>>(),
            [0, 1]
        );
        assert_eq!(pending.front().unwrap().prepared.seed, 2);
        assert!(take_cohort(&mut pending, 8).is_empty());
        drop(cohort);
        drop(pending.pop_front());
        let cohort = take_cohort(&mut pending, 8);
        assert_eq!(
            cohort
                .iter()
                .map(|row| row.prepared.seed)
                .collect::<Vec<_>>(),
            [3]
        );
        assert!(!pending.front().unwrap().prepared.batch_eligible());
        drop(cohort);
        drop(pending);
        assert_eq!(slots.load(Ordering::Acquire), 0);
        drop(peers);
    }

    #[test]
    fn incomplete_and_unauthenticated_connections_do_not_hold_a_complete_request() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let mut slow = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
        slow.write_all(b"{").unwrap();
        let mut rejected = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
        rejected
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        rejected.write_all(b"{\"token\":\"wrong\"}\n").unwrap();
        let mut healthy = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
        let root = PathBuf::from("resident-reader-test-model");
        let bundle = ModelBundle {
            main: root.join("model.safetensors"),
            codec: root.join("codec.safetensors"),
            canonical_main: None,
            root,
        };
        let speaker = [0.25; 1024];
        let wire = super::super::WireRequest {
            language: SynthesisLanguage::French,
            text: "Bonjour.",
            normalize: "verbatim",
            text_locale: None,
            trace: false,
            speaker: &speaker,
            seed: 73,
        };
        let mut wire: Value = serde_json::from_slice(
            &super::super::request_line(&bundle, &wire, &[], None, None, "secret").unwrap(),
        )
        .unwrap();
        wire.as_object_mut().unwrap().remove("stream_frames");
        writeln!(healthy, "{wire}").unwrap();
        let slots = Arc::new(AtomicUsize::new(0));
        let retiring = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::sync_channel(4);
        let readers = Readers {
            bundle: &bundle,
            token: "secret",
            port,
            state_file: Path::new("unused-resident-test-state"),
            slots: &slots,
            retiring: &retiring,
            ready: &tx,
            config: Config { max_batch_size: 2 },
        };
        readers.accept_available(&listener).unwrap();
        assert!(slots.load(Ordering::Acquire) <= 4);
        let client = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("complete request waited for the incomplete peer");
        assert!(client.prepared.batch_eligible());
        assert_eq!(client.prepared.seed, 73);
        assert_eq!(client.prepared.request.language, SynthesisLanguage::French);
        assert_eq!(
            client.prepared.request.normalization_options.mode,
            NormalizationMode::Verbatim
        );
        let denied: Value =
            serde_json::from_slice(&reply::header(&mut BufReader::new(&mut rejected)).unwrap())
                .unwrap();
        assert_eq!(denied["kind"], "auth");
        assert!(!retiring.load(Ordering::Acquire));
        drop(slow);
        drop(healthy);
        until(|| client.cancellation.is_cancelled());
        drop(client);
        until(|| slots.load(Ordering::Acquire) == 0);
    }

    #[test]
    fn queued_peer_cancellation_and_normal_watcher_shutdown_are_independent() {
        let (peer, server) = pair();
        let cancelled = CancellationToken::new();
        let watch = PeerWatch::start(&server, cancelled.clone()).unwrap();
        drop(peer);
        until(|| cancelled.is_cancelled());
        drop(watch);
        let (mut peer, mut server) = pair();
        let live = CancellationToken::new();
        let watch = PeerWatch::start(&server, live.clone()).unwrap();
        drop(watch);
        assert!(!live.is_cancelled());
        server.write_all(b"done").unwrap();
        let mut received = [0; 4];
        peer.read_exact(&mut received).unwrap();
        assert_eq!(&received, b"done");
    }

    #[test]
    fn retained_pcm_reservations_include_previous_writers_and_refusals_do_not_spend_budget() {
        let ledger = Arc::new(AtomicU64::new(0));
        let old = reserve_pcm(&ledger, 100, 600, 1000).unwrap();
        assert!(reserve_pcm(&ledger, 301, 600, 1000).is_err());
        assert_eq!(ledger.load(Ordering::Acquire), 100);
        let current = reserve_pcm(&ledger, 300, 600, 1000).unwrap();
        assert_eq!(ledger.load(Ordering::Acquire), 400);
        assert!(reserve_pcm(&ledger, MAX_RETAINED_PCM_BYTES, 0, u64::MAX).is_err());
        assert_eq!(ledger.load(Ordering::Acquire), 400);
        drop(old);
        assert_eq!(ledger.load(Ordering::Acquire), 300);
        drop(current);
        assert_eq!(ledger.load(Ordering::Acquire), 0);
        assert_eq!(
            retained_pcm_bytes(plan(3)).unwrap(),
            3 * SAMPLES_PER_FRAME as u64 * 4
        );
        assert!(retained_pcm_bytes(plan(u64::MAX)).is_err());
        assert!(reserve_pcm(&ledger, 1, u64::MAX, u64::MAX).is_err());
        assert_eq!(ledger.load(Ordering::Acquire), 0);
    }

    #[test]
    fn buffered_packets_preserve_sample_bits_and_refuse_an_unreserved_suffix() {
        let ledger = Arc::new(AtomicU64::new(0));
        let bytes = SAMPLES_PER_FRAME as u64 * 4;
        let mut buffer = BufferedPcm::new(reserve_pcm(&ledger, bytes, 0, bytes).unwrap()).unwrap();
        let samples: Vec<_> = (0..SAMPLES_PER_FRAME)
            .map(|i| [f32::from_bits(0x8000_0000), f32::from_bits(1), 0.25, -0.75][i % 4])
            .collect();
        // A trimmed callback and a separate tail can fill the same admission.
        let split = samples.len() / 3;
        buffer
            .append(&samples[..split], 1, Duration::from_millis(9))
            .unwrap();
        buffer
            .append(&samples[split..], 0, Duration::from_millis(10))
            .unwrap();
        assert!(buffer.samples.capacity() <= buffer.sample_limit);
        let bits: Vec<_> = buffer
            .samples
            .iter()
            .map(|sample| sample.to_bits())
            .collect();
        assert_eq!(
            bits,
            samples
                .iter()
                .map(|sample| sample.to_bits())
                .collect::<Vec<_>>()
        );
        assert!(buffer.append(&[0.5], 0, Duration::from_millis(11)).is_err());
        assert_eq!(buffer.samples.len(), SAMPLES_PER_FRAME);
        assert_eq!(buffer.ttfa, Some(Duration::from_millis(9)));
        assert_eq!(buffer.audible, Some(Duration::from_millis(9)));
        drop(buffer);
        assert_eq!(ledger.load(Ordering::Acquire), 0);
    }

    #[test]
    fn per_row_errors_and_distinct_pcm_replies_keep_original_client_indices() {
        let slots = Arc::new(AtomicUsize::new(0));
        let ledger = Arc::new(AtomicU64::new(0));
        let mut peers = Vec::new();
        let mut clients = Vec::new();
        for seed in 0..3 {
            let (peer, client) = client(seed, &slots);
            peers.push(BufReader::new(peer));
            clients.push(client);
        }
        let mut outcomes = vec![
            Some(Err(FttsError::Input("row zero refused".into()))),
            None,
            None,
        ];
        let mut buffers = vec![None, None, None];
        // A refused row can have produced partial buffered audio; no writer
        // should retain that failed row's allocation while reporting its error.
        buffers[0] = Some(
            BufferedPcm::new(
                reserve_pcm(&ledger, SAMPLES_PER_FRAME as u64 * 4, 0, u64::MAX).unwrap(),
            )
            .unwrap(),
        );
        for index in 1..3 {
            let bytes = SAMPLES_PER_FRAME as u64 * 4;
            let mut buffer =
                BufferedPcm::new(reserve_pcm(&ledger, bytes, 0, u64::MAX).unwrap()).unwrap();
            buffer
                .append(
                    &vec![index as f32 * 0.125; SAMPLES_PER_FRAME],
                    1,
                    Duration::from_millis(index as u64),
                )
                .unwrap();
            outcomes[index] = Some(Ok(audio(
                std::mem::take(&mut buffer.samples),
                if index == 1 {
                    SynthesisLanguage::German
                } else {
                    SynthesisLanguage::French
                },
                100 + index,
            )));
            buffers[index] = Some(buffer);
        }
        deliver_outcomes(clients, outcomes, buffers);
        assert!(ledger.load(Ordering::Acquire) <= 2 * SAMPLES_PER_FRAME as u64 * 4);
        for (index, peer) in peers.iter_mut().enumerate() {
            let record: Value = serde_json::from_slice(&reply::header(peer).unwrap()).unwrap();
            if index == 0 {
                assert_eq!(record["exit_code"], 4);
                assert!(
                    record["message"]
                        .as_str()
                        .unwrap()
                        .contains("row zero refused")
                );
                continue;
            }
            assert_eq!(record["ok"], true);
            assert_eq!(record["prepared_token_count"], 100 + index);
            assert_eq!(
                record["language"],
                if index == 1 { "german" } else { "french" }
            );
            let pcm = reply::read_pcm(peer, SAMPLES_PER_FRAME).unwrap();
            assert!(
                pcm.iter()
                    .all(|sample| sample.to_bits() == (index as f32 * 0.125).to_bits())
            );
        }
        until(|| slots.load(Ordering::Acquire) == 0 && ledger.load(Ordering::Acquire) == 0);
    }

    #[test]
    fn stalled_reply_does_not_block_a_healthy_peer_and_returns_its_reservation() {
        let slots = Arc::new(AtomicUsize::new(0));
        let ledger = Arc::new(AtomicU64::new(0));
        let (slow_peer, slow) = client(1, &slots);
        let (healthy_peer, healthy) = client(2, &slots);
        let slow_bytes = 4096 * SAMPLES_PER_FRAME as u64 * 4;
        let reservation = reserve_pcm(&ledger, slow_bytes, 0, u64::MAX).unwrap();
        send_response_with_deadline(
            slow,
            Response::Audio(audio(
                vec![0.25; slow_bytes as usize / 4],
                SynthesisLanguage::English,
                1,
            )),
            Some(reservation),
            Duration::from_millis(150),
        );
        send_response(
            healthy,
            Response::Audio(audio(
                vec![0.5; SAMPLES_PER_FRAME],
                SynthesisLanguage::English,
                2,
            )),
            None,
        );
        let mut healthy_peer = BufReader::new(healthy_peer);
        let record: Value =
            serde_json::from_slice(&reply::header(&mut healthy_peer).unwrap()).unwrap();
        assert_eq!(record["prepared_token_count"], 2);
        assert_eq!(
            reply::read_pcm(&mut healthy_peer, SAMPLES_PER_FRAME).unwrap(),
            vec![0.5; SAMPLES_PER_FRAME]
        );
        until(|| slots.load(Ordering::Acquire) == 0 && ledger.load(Ordering::Acquire) == 0);
        drop(slow_peer);
    }

    #[test]
    fn a_cancelled_full_socket_writer_exits_without_waiting_for_a_reader() {
        let (peer, server) = pair();
        let cancellation = CancellationToken::new();
        let worker_cancel = cancellation.clone();
        let (done, receive) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let mut writer =
                DeadlineWriter::new(server, worker_cancel, Duration::from_secs(2)).unwrap();
            let result = writer.write_all(&vec![0; 32 * 1024 * 1024]);
            done.send(result).unwrap();
        });
        assert!(matches!(
            receive.recv_timeout(Duration::from_millis(75)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        cancellation.cancel();
        let result = receive.recv_timeout(Duration::from_secs(1));
        drop(peer); // release a regressed writer before asserting/joining
        worker.join().unwrap();
        assert_eq!(
            result.unwrap().unwrap_err().kind(),
            io::ErrorKind::ConnectionAborted
        );
    }

    #[test]
    fn successful_writes_do_not_restart_the_total_reply_deadline() {
        let (mut peer, server) = pair();
        let mut writer =
            DeadlineWriter::new(server, CancellationToken::new(), Duration::from_millis(30))
                .unwrap();
        writer.write_all(b"first").unwrap();
        let mut first = [0; 5];
        peer.read_exact(&mut first).unwrap();
        assert_eq!(&first, b"first");
        std::thread::sleep(Duration::from_millis(40));
        assert_eq!(
            writer.write_all(b"second").unwrap_err().kind(),
            io::ErrorKind::TimedOut
        );
    }

    #[test]
    fn cancelled_cohort_releases_slots_without_hydrating_a_model_or_reserving_pcm() {
        let slots = Arc::new(AtomicUsize::new(0));
        let ledger = Arc::new(AtomicU64::new(0));
        let (mut peer, client) = client(1, &slots);
        client.cancellation.cancel();
        let root = PathBuf::from("unused-cancelled-cohort-model");
        let bundle = ModelBundle {
            main: root.join("model.safetensors"),
            codec: root.join("codec.safetensors"),
            canonical_main: None,
            root,
        };
        let mut resident = None;
        render_cohort(
            vec![client],
            &bundle,
            &mut resident,
            &ledger,
            Config { max_batch_size: 2 },
        );
        assert!(resident.is_none());
        assert_eq!(slots.load(Ordering::Acquire), 0);
        assert_eq!(ledger.load(Ordering::Acquire), 0);
        let mut byte = [0];
        assert_eq!(
            peer.read(&mut byte).unwrap(),
            0,
            "cancelled cohort attempted hydration and emitted a reply"
        );
    }

    #[test]
    fn legacy_half_closed_request_is_not_mistaken_for_peer_cancellation() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let mut peer = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let root = PathBuf::from("resident-legacy-test-model");
        let bundle = ModelBundle {
            main: root.join("model.safetensors"),
            codec: root.join("codec.safetensors"),
            canonical_main: None,
            root,
        };
        let speaker = [0.25; 1024];
        let request = super::super::WireRequest {
            language: SynthesisLanguage::English,
            text: "Legacy.",
            normalize: "verbatim",
            text_locale: None,
            trace: false,
            speaker: &speaker,
            seed: 99,
        };
        let mut wire: Value = serde_json::from_slice(
            &super::super::request_line(&bundle, &request, &[], None, None, "secret").unwrap(),
        )
        .unwrap();
        wire.as_object_mut().unwrap().remove("cancel_on_disconnect");
        wire.as_object_mut().unwrap().remove("stream_frames");
        writeln!(peer, "{wire}").unwrap();
        peer.shutdown(Shutdown::Write).unwrap();
        let slots = Arc::new(AtomicUsize::new(0));
        let retiring = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::sync_channel(4);
        let readers = Readers {
            bundle: &bundle,
            token: "secret",
            port,
            state_file: Path::new("unused-legacy-test-state"),
            slots: &slots,
            retiring: &retiring,
            ready: &tx,
            config: Config { max_batch_size: 2 },
        };
        readers.accept_available(&listener).unwrap();
        let client = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(client.prepared.batch_eligible());
        assert!(!client.prepared.cancel_on_disconnect);
        assert!(client._watch.is_none());
        assert!(!client.cancellation.is_cancelled());
        send_response(
            client,
            Response::Audio(audio(
                vec![0.25; SAMPLES_PER_FRAME],
                SynthesisLanguage::English,
                99,
            )),
            None,
        );
        let mut peer = BufReader::new(peer);
        let record: Value = serde_json::from_slice(&reply::header(&mut peer).unwrap()).unwrap();
        assert_eq!(record["prepared_token_count"], 99);
        assert_eq!(
            reply::read_pcm(&mut peer, SAMPLES_PER_FRAME).unwrap(),
            vec![0.25; SAMPLES_PER_FRAME]
        );
        until(|| slots.load(Ordering::Acquire) == 0);
    }

    #[test]
    fn retirement_drains_a_request_which_finishes_reading_after_the_listener_closes() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let root = PathBuf::from("resident-drain-test-model");
        let bundle = ModelBundle {
            main: root.join("model.safetensors"),
            codec: root.join("codec.safetensors"),
            canonical_main: None,
            root,
        };
        let speaker = [0.25; 1024];
        let request = super::super::WireRequest {
            language: SynthesisLanguage::English,
            text: "Already accepted.",
            normalize: "verbatim",
            text_locale: None,
            trace: false,
            speaker: &speaker,
            seed: 7,
        };
        let wire =
            super::super::request_line(&bundle, &request, &[], None, None, "secret").unwrap();
        // This connection enters the accept queue before the retirement request,
        // but its request reader cannot complete until retirement has started.
        let mut pending = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
        pending
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        pending.write_all(&wire[..1]).unwrap();
        let mut outdated = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
        outdated
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mismatch = serde_json::json!({
            "token": "secret", "protocol": super::super::PROTOCOL + 1,
            "version": env!("CARGO_PKG_VERSION"),
        });
        writeln!(outdated, "{mismatch}").unwrap();
        let (done, finished) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let result = run(
                listener,
                bundle,
                "secret".to_owned(),
                port,
                PathBuf::from("unused-resident-drain-state"),
                Duration::from_secs(5),
                Config { max_batch_size: 2 },
            );
            let _ = done.send(result);
        });
        let mut outdated = BufReader::new(outdated);
        let record: Value = serde_json::from_slice(&reply::header(&mut outdated).unwrap()).unwrap();
        assert_eq!(record["kind"], "version");
        pending.write_all(&wire[1..]).unwrap();
        let mut pending = BufReader::new(pending);
        let record: Value = serde_json::from_slice(&reply::header(&mut pending).unwrap()).unwrap();
        assert_eq!(
            record["kind"], "stale",
            "retiring daemon started another render"
        );
        finished
            .recv_timeout(Duration::from_secs(2))
            .unwrap()
            .unwrap();
        worker.join().unwrap();
    }

    #[test]
    fn a_retiring_serial_handler_returns_control_and_preserves_other_clients() {
        let (retired_peer, retired_stream) = pair();
        let slots = Arc::new(AtomicUsize::new(0));
        let (healthy_peer, healthy) = client(2, &slots);
        let root = PathBuf::from("resident-retirement-test-model");
        let bundle = ModelBundle {
            main: root.join("model.safetensors"),
            codec: root.join("codec.safetensors"),
            canonical_main: None,
            root,
        };
        let mut resident = None;
        // Authentication succeeds, but the old protocol requests retirement.
        // The handler must return control to the owner so other clients drain.
        let wire = serde_json::json!({
            "token": "secret", "protocol": super::super::PROTOCOL + 1,
            "version": env!("CARGO_PKG_VERSION"),
        });
        assert!(handle_request(
            retired_stream,
            wire,
            &bundle,
            "secret",
            0,
            &mut resident
        ));
        assert!(resident.is_none());
        let mut retired_peer = BufReader::new(retired_peer);
        let record: Value =
            serde_json::from_slice(&reply::header(&mut retired_peer).unwrap()).unwrap();
        assert_eq!(record["kind"], "version");
        send_response(
            healthy,
            Response::Audio(audio(
                vec![0.5; SAMPLES_PER_FRAME],
                SynthesisLanguage::English,
                2,
            )),
            None,
        );
        let mut healthy_peer = BufReader::new(healthy_peer);
        let record: Value =
            serde_json::from_slice(&reply::header(&mut healthy_peer).unwrap()).unwrap();
        assert_eq!(record["prepared_token_count"], 2);
        assert_eq!(
            reply::read_pcm(&mut healthy_peer, SAMPLES_PER_FRAME).unwrap(),
            vec![0.5; SAMPLES_PER_FRAME]
        );
        until(|| slots.load(Ordering::Acquire) == 0);
    }
}

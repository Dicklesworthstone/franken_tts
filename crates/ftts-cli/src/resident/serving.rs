//! Bounded connection IO around one model owner. Socket readers and writers never
//! perform inference, and the owner never waits for a client's PCM consumer.

use std::io::{self, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::thread;
use std::time::{Duration, Instant};

use ftts_core::{CancellationToken, SynthesisLanguage, audio::SAMPLES_PER_FRAME};
use serde_json::{Value, json};

use super::{LiveRequest, compute, peer, prepare_connection, process_math_mode, streaming};
use crate::error::FttsError;
use crate::synth::{ModelBundle, PcmPacketSink};

const OUTPUT_QUEUE_PACKETS: usize = 8;
const IO_POLL: Duration = Duration::from_millis(100);
const WRITE_STALL: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, Debug)]
pub(super) struct ServingConfig {
    pub max_streams: usize,
    pub max_connections: usize,
    pub queue_delay: Duration,
    pub queue_timeout: Duration,
}

impl ServingConfig {
    pub(super) fn from_environment() -> Result<Self, FttsError> {
        Self::from_values(|name| std::env::var(name).ok())
    }

    fn from_values(get: impl Fn(&str) -> Option<String>) -> Result<Self, FttsError> {
        let setting = |name, default, min, max| {
            let value = match get(name) {
                Some(raw) => raw.parse::<usize>().map_err(|_| {
                    FttsError::Usage(format!("{name} must be an integer from {min} to {max}"))
                })?,
                None => default,
            };
            if !(min..=max).contains(&value) {
                return Err(FttsError::Usage(format!(
                    "{name} must be an integer from {min} to {max}"
                )));
            }
            Ok(value)
        };
        let max_streams = setting("FTTS_RESIDENT_MAX_STREAMS", 1, 1, 32)?;
        let max_connections = setting("FTTS_RESIDENT_MAX_CONNECTIONS", 16, 1, 128)?;
        if max_connections < max_streams {
            return Err(FttsError::Usage(
                "FTTS_RESIDENT_MAX_CONNECTIONS must be at least FTTS_RESIDENT_MAX_STREAMS".into(),
            ));
        }
        Ok(Self {
            max_streams,
            max_connections,
            queue_delay: Duration::from_millis(setting("FTTS_RESIDENT_QUEUE_MS", 2, 0, 100)? as u64),
            queue_timeout: Duration::from_secs(setting(
                "FTTS_RESIDENT_QUEUE_TIMEOUT_SECS",
                30,
                1,
                600,
            )? as u64),
        })
    }
}

#[derive(Default)]
pub(super) struct Shared {
    pub stopping: AtomicBool,
    pub retiring: AtomicBool,
    pub connections: AtomicUsize,
}

struct ConnectionSlot<'a>(&'a AtomicUsize);

impl<'a> ConnectionSlot<'a> {
    fn take(count: &'a AtomicUsize, limit: usize) -> Option<Self> {
        count
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < limit).then_some(n + 1)
            })
            .ok()
            .map(|_| Self(count))
    }
}

impl Drop for ConnectionSlot<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct StopOnDrop<'a>(&'a AtomicBool);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

struct CancelOnDrop(CancellationToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

pub(super) struct Job {
    pub request: LiveRequest,
    pub reply: ReplySink,
    pub cancellation: CancellationToken,
    pub received: Instant,
}

pub(super) enum Outbound {
    Begin(SynthesisLanguage),
    Packet { pcm: Vec<f32>, frames: usize },
}

pub(super) struct ReplyReceiver {
    pub packets: Receiver<Outbound>,
    pub terminal: Receiver<Value>,
    peer_closed: Arc<AtomicBool>,
}

/// A full PCM queue fails just this request. The terminal has a separate one-slot
/// channel, so finishing/cancelling a row never waits behind its own audio.
pub(super) struct ReplySink {
    packets: SyncSender<Outbound>,
    terminal: SyncSender<Value>,
    cancellation: CancellationToken,
    packet_frames: u8,
    samples: u64,
    started: bool,
    finished: bool,
    failure: Option<FttsError>,
}

impl ReplySink {
    pub(super) fn channel(
        packet_frames: u8,
        cancellation: CancellationToken,
    ) -> (Self, ReplyReceiver) {
        let (packets, receive_packets) = mpsc::sync_channel(OUTPUT_QUEUE_PACKETS);
        let (terminal, receive_terminal) = mpsc::sync_channel(1);
        (
            Self {
                packets,
                terminal,
                cancellation,
                packet_frames,
                samples: 0,
                started: false,
                finished: false,
                failure: None,
            },
            ReplyReceiver {
                packets: receive_packets,
                terminal: receive_terminal,
                peer_closed: Arc::new(AtomicBool::new(false)),
            },
        )
    }

    pub(super) fn begin(&mut self, language: SynthesisLanguage) -> Result<(), FttsError> {
        if !self.started {
            self.send(Outbound::Begin(language))?;
            self.started = true;
        }
        Ok(())
    }

    pub(super) fn packet(&mut self, pcm: &[f32], frames: usize) -> Result<(), FttsError> {
        if !self.started
            || self.finished
            || frames == 0
            || frames > usize::from(self.packet_frames)
            || pcm.len() != frames * SAMPLES_PER_FRAME
        {
            return Err(FttsError::Generic("invalid resident codec packet".into()));
        }
        if self.cancellation.is_cancelled() {
            return Err(FttsError::Cancelled("resident request cancelled".into()));
        }
        self.send(Outbound::Packet {
            pcm: pcm.to_vec(),
            frames,
        })?;
        self.samples += pcm.len() as u64;
        Ok(())
    }

    fn send(&mut self, value: Outbound) -> Result<(), FttsError> {
        match self.packets.try_send(value) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_)) => {
                self.cancellation.cancel();
                let message =
                    "resident output queue is full; the audio consumer must drain promptly";
                self.failure = Some(FttsError::BudgetTimeout(message.into()));
                Err(FttsError::BudgetTimeout(message.into()))
            }
            Err(TrySendError::Disconnected(_)) => {
                self.cancellation.cancel();
                Err(FttsError::Cancelled("resident client disconnected".into()))
            }
        }
    }

    pub(super) fn samples(&self) -> u64 {
        self.samples
    }

    pub(super) fn finish(&mut self, response: Value) {
        if self.finished {
            return;
        }
        let response = self
            .failure
            .take()
            .map_or(response, |error| error_reply(&error));
        let _ = self.terminal.try_send(response);
        self.finished = true;
    }

    pub(super) fn fail(&mut self, error: FttsError) {
        self.finish(error_reply(&error));
    }
}

impl Drop for ReplySink {
    fn drop(&mut self) {
        if !self.finished {
            self.fail(FttsError::Generic(
                "resident synthesis ended without a result".into(),
            ));
        }
    }
}

fn error_reply(error: &FttsError) -> Value {
    json!({
        "ok": false,
        "kind": "synthesis",
        "exit_code": error.exit_code().as_u8(),
        "message": error.to_string(),
    })
}

pub(super) fn run(
    listener: &TcpListener,
    bundle: &ModelBundle,
    token: &str,
    port: u16,
    idle: Duration,
    config: ServingConfig,
) -> Result<(), FttsError> {
    let shared = Shared::default();
    let (inbox, requests) = mpsc::sync_channel(config.max_connections);
    thread::scope(|scope| {
        // This guard runs before the scope waits for readers/writers, including
        // during unwinding. Every socket operation polls this flag.
        let _stop = StopOnDrop(&shared.stopping);
        let acceptor = thread::Builder::new()
            .name("ftts-resident-accept".into())
            .spawn_scoped(scope, || {
                let result = accept_connections(
                    scope, listener, bundle, token, port, config, &shared, &inbox,
                );
                if result.is_err() {
                    shared.stopping.store(true, Ordering::Release);
                }
                result
            })
            .map_err(|error| {
                FttsError::Generic(format!("cannot start resident listener: {error}"))
            })?;
        let result = compute::run(&requests, bundle, port, idle, config, &shared);
        drain_replies(&requests, &shared, config.max_connections, WRITE_STALL);
        shared.stopping.store(true, Ordering::Release);
        let accepted = acceptor
            .join()
            .map_err(|_| FttsError::Generic("resident listener panicked".into()))?
            .map_err(|error| FttsError::Generic(format!("resident listener failed: {error}")));
        result.and(accepted)
    })
}

/// Finished model rows may still have a few accepted packets in their IO queues.
/// Stop accepting, refuse late arrivals, and allow those packets to drain before
/// closing the process. A peer making arbitrarily slow progress cannot retain
/// this retiring daemon indefinitely.
fn drain_replies(receiver: &Receiver<Job>, shared: &Shared, limit: usize, timeout: Duration) {
    shared.retiring.store(true, Ordering::Release);
    let start = Instant::now();
    loop {
        for mut job in receiver.try_iter().take(limit) {
            job.reply.finish(json!({
                "ok": false,
                "kind": "stale",
                "message": "resident daemon is retiring; retry with the current model",
            }));
        }
        if shared.connections.load(Ordering::Acquire) == 0
            || shared.stopping.load(Ordering::Acquire)
            || start.elapsed() >= timeout
        {
            return;
        }
        thread::sleep(Duration::from_millis(5));
    }
}

#[allow(clippy::too_many_arguments)]
fn accept_connections<'scope, 'env>(
    scope: &'scope thread::Scope<'scope, 'env>,
    listener: &'scope TcpListener,
    bundle: &'scope ModelBundle,
    token: &'scope str,
    port: u16,
    config: ServingConfig,
    shared: &'scope Shared,
    inbox: &'scope SyncSender<Job>,
) -> io::Result<()> {
    while !shared.stopping.load(Ordering::Acquire) && !shared.retiring.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((mut stream, _)) => {
                let Some(slot) = ConnectionSlot::take(&shared.connections, config.max_connections)
                else {
                    // This tiny refusal must not block the acceptor. The usual case
                    // writes it in one syscall; a stalled socket is simply closed.
                    stream.set_nonblocking(true)?;
                    let response = error_reply(&FttsError::BudgetTimeout(
                        "resident connection limit reached; retry after another request completes"
                            .into(),
                    ));
                    let _ = writeln!(stream, "{response}");
                    continue;
                };
                thread::Builder::new()
                    .name("ftts-resident-io".into())
                    .spawn_scoped(scope, move || {
                        let _slot = slot;
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            connection(stream, bundle, token, port, config, shared, inbox);
                        }));
                    })?;
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(5));
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

fn connection(
    mut stream: TcpStream,
    bundle: &ModelBundle,
    token: &str,
    port: u16,
    config: ServingConfig,
    shared: &Shared,
    inbox: &SyncSender<Job>,
) {
    let mut prepared = None;
    prepare_connection(
        &mut stream,
        bundle,
        token,
        port,
        &shared.retiring,
        &shared.stopping,
        |request| prepared = Some(request),
    );
    let Some(request) = prepared else { return };
    let cancellation = CancellationToken::new();
    let _cancel = CancelOnDrop(cancellation.clone());
    let (reply, receiver) = ReplySink::channel(request.packet_frames, cancellation.clone());
    let peer_closed = Arc::clone(&receiver.peer_closed);
    let watch_peer = request.cancel_on_disconnect;
    let packet_frames = request.packet_frames;
    let job = Job {
        request,
        reply,
        cancellation: cancellation.clone(),
        received: Instant::now(),
    };
    if stream.set_write_timeout(Some(IO_POLL)).is_err() {
        return;
    }
    let serve = || {
        let mut writer = SocketWriter {
            stream: &stream,
            shared,
            cancellation: &cancellation,
        };
        let received = job.received;
        match inbox.try_send(job) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => {
                let response = error_reply(&FttsError::BudgetTimeout(
                    "resident request queue is full".into(),
                ));
                return writeln!(writer, "{response}");
            }
            Err(TrySendError::Disconnected(_)) => {
                let response =
                    error_reply(&FttsError::Generic("resident model owner stopped".into()));
                return writeln!(writer, "{response}");
            }
        }
        write_replies(
            &mut writer,
            receiver,
            packet_frames,
            received,
            config.queue_timeout,
            shared,
            &cancellation,
        )
    };
    if watch_peer {
        let _ = peer::while_connected(
            &stream,
            || {
                peer_closed.store(true, Ordering::Release);
                cancellation.cancel();
                // Wake a blocked writer as well as the model's next checkpoint.
                let _ = stream.shutdown(Shutdown::Both);
            },
            serve,
        );
    } else {
        let _ = serve();
    }
}

/// Socket writes are permitted only in the connection worker. Short timeouts
/// let process shutdown cancel model work even while its peer is not reading.
struct SocketWriter<'a> {
    stream: &'a TcpStream,
    shared: &'a Shared,
    cancellation: &'a CancellationToken,
}

impl Write for SocketWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let start = Instant::now();
        loop {
            if self.shared.stopping.load(Ordering::Acquire) {
                self.cancellation.cancel();
                // `write_all` retries Interrupted forever; shutdown is terminal.
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "resident shutting down",
                ));
            }
            match self.stream.write(bytes) {
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::WouldBlock
                            | io::ErrorKind::TimedOut
                            | io::ErrorKind::Interrupted
                    ) =>
                {
                    if start.elapsed() >= WRITE_STALL {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "resident client stopped reading",
                        ));
                    }
                }
                result => return result,
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn write_replies(
    writer: &mut (impl Write + Send),
    receiver: ReplyReceiver,
    packet_frames: u8,
    received: Instant,
    queue_timeout: Duration,
    shared: &Shared,
    cancellation: &CancellationToken,
) -> io::Result<()> {
    let mut writer = streaming::PacketWriter {
        writer,
        packet_frames,
        sent_samples: 0,
        write_failed: false,
    };
    let mut started = false;
    loop {
        if shared.stopping.load(Ordering::Acquire) || receiver.peer_closed.load(Ordering::Acquire) {
            cancellation.cancel();
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "resident connection closed",
            ));
        }
        let wait = if started {
            IO_POLL
        } else {
            IO_POLL.min(queue_timeout.saturating_sub(received.elapsed()))
        };
        match receiver.packets.recv_timeout(wait) {
            Ok(Outbound::Begin(language)) => {
                if started {
                    return Err(io::Error::other("duplicate resident stream header"));
                }
                started = true;
                let header = json!({"ok": true, "stream": true, "language": language.as_str(), "math_mode": process_math_mode()});
                writeln!(writer.writer, "{header}")?;
            }
            Ok(Outbound::Packet { pcm, frames }) => {
                if !started {
                    return Err(io::Error::other("resident audio precedes stream header"));
                }
                writer.deliver(&pcm, frames).map_err(io::Error::other)?;
            }
            Err(RecvTimeoutError::Timeout) => {
                if !started && received.elapsed() >= queue_timeout {
                    cancellation.cancel();
                    let response = error_reply(&FttsError::BudgetTimeout(
                        "resident request expired while waiting for model capacity".into(),
                    ));
                    return writeln!(writer.writer, "{response}");
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                // The owner publishes terminal before dropping the packet sender.
                // All accepted packets are drained before their final sample count.
                let response = receiver
                    .terminal
                    .try_recv()
                    .map_err(|_| io::Error::other("missing resident terminal record"))?;
                if response["ok"].as_bool() == Some(true)
                    && (!started
                        || response["samples"].as_u64() != Some(writer.sent_samples as u64))
                {
                    return Err(io::Error::other(
                        "resident terminal sample count disagrees with packets",
                    ));
                }
                return writeln!(writer.writer, "{response}");
            }
        }
    }
}

#[cfg(test)]
mod tests;

//! Bounded duplex text controls, owned by one authenticated utterance connection.
//!
//! The socket reader never touches model state or writes replies. Cancellation
//! bypasses its bounded command queue; only the compute owner acknowledges text.

use std::io::{self, Read};
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::time::{Duration, Instant};

use ftts_core::CancellationToken;
use serde_json::Value;

use crate::error::FttsError;

const CONTROL_QUEUE: usize = 4;
const MAX_CONTROL_BYTES: usize = 512 * 1024;
const MAX_CONTROL_TOKENS: usize = 32_768;
const READ_POLL: Duration = Duration::from_millis(100);
const PARTIAL_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug)]
pub(super) enum Command {
    Append { sequence: u64, token_ids: Vec<u32> },
    Finish { sequence: u64 },
}

pub(super) struct Inbox {
    pub commands: Receiver<Command>,
    failure: Receiver<FttsError>,
}

impl Inbox {
    pub(super) fn take_failure(&self) -> Option<FttsError> {
        self.failure.try_recv().ok()
    }
}

pub(super) struct Sender {
    commands: SyncSender<Command>,
    failure: SyncSender<FttsError>,
}

pub(super) fn channel() -> (Sender, Inbox) {
    let (commands, receive_commands) = mpsc::sync_channel(CONTROL_QUEUE);
    // A malformed/full control lane must retain its actual failure independently
    // of the command capacity. The cancellation token wakes the owner promptly.
    let (failure, receive_failure) = mpsc::sync_channel(1);
    (
        Sender { commands, failure },
        Inbox {
            commands: receive_commands,
            failure: receive_failure,
        },
    )
}

impl Sender {
    pub(super) fn command(&self, command: Command) -> Result<(), FttsError> {
        match self.commands.try_send(command) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_)) => Err(FttsError::BudgetTimeout(
                "resident text control queue is full; wait for each acknowledgement".into(),
            )),
            Err(TrySendError::Disconnected(_)) => Err(FttsError::Cancelled(
                "resident utterance no longer accepts controls".into(),
            )),
        }
    }

    pub(super) fn fail(&self, error: FttsError, cancellation: &CancellationToken) {
        let _ = self.failure.try_send(error);
        cancellation.cancel();
    }
}

enum Parsed {
    Command(Command),
    Cancel,
}

fn parse(bytes: &[u8], sequence: u64, live_text: bool) -> Result<Parsed, FttsError> {
    let invalid = || FttsError::Input("invalid resident text control".into());
    let value: Value = serde_json::from_slice(bytes).map_err(|_| invalid())?;
    let fields = value.as_object().ok_or_else(invalid)?;
    let op = fields
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(invalid)?;
    if op == "cancel" {
        return if fields.len() == 1 {
            Ok(Parsed::Cancel)
        } else {
            Err(invalid())
        };
    }
    if !live_text {
        return Err(FttsError::Input(
            "resident utterance was started with closed text input".into(),
        ));
    }
    if fields.get("sequence").and_then(Value::as_u64) != Some(sequence) {
        return Err(FttsError::Input(
            "resident text control sequence must increase consecutively from 1".into(),
        ));
    }
    match op {
        "append" if fields.len() == 3 => {
            let ids = fields
                .get("token_ids")
                .and_then(Value::as_array)
                .ok_or_else(invalid)?;
            if ids.len() > MAX_CONTROL_TOKENS {
                return Err(FttsError::Input(
                    "resident text control exceeds the token bound".into(),
                ));
            }
            let token_ids = ids
                .iter()
                .map(|id| {
                    id.as_u64()
                        .and_then(|id| u32::try_from(id).ok())
                        .ok_or_else(invalid)
                })
                .collect::<Result<_, _>>()?;
            Ok(Parsed::Command(Command::Append {
                sequence,
                token_ids,
            }))
        }
        "finish" if fields.len() == 2 => Ok(Parsed::Command(Command::Finish { sequence })),
        _ => Err(invalid()),
    }
}

struct Decoder {
    pending: Vec<u8>,
    sequence: u64,
    live_text: bool,
    partial_started: Option<Instant>,
}

impl Decoder {
    fn new(live_text: bool) -> Self {
        Self {
            pending: Vec::new(),
            sequence: 1,
            live_text,
            partial_started: None,
        }
    }

    /// Returns false for an explicit cancel. A complete line, never a partial
    /// read, advances the sequence. Coalesced post-handshake bytes are preserved.
    fn feed(
        &mut self,
        mut bytes: &[u8],
        sender: &Sender,
        cancellation: &CancellationToken,
    ) -> Result<bool, FttsError> {
        while !bytes.is_empty() {
            let newline = bytes.iter().position(|&byte| byte == b'\n');
            let length = newline.unwrap_or(bytes.len());
            if self.pending.len().saturating_add(length) > MAX_CONTROL_BYTES {
                return Err(FttsError::Input(
                    "resident text control exceeds the byte bound".into(),
                ));
            }
            self.partial_started.get_or_insert_with(Instant::now);
            self.pending.extend_from_slice(&bytes[..length]);
            if newline.is_none() {
                break;
            }
            match parse(&self.pending, self.sequence, self.live_text)? {
                Parsed::Cancel => {
                    cancellation.cancel();
                    return Ok(false);
                }
                Parsed::Command(command) => sender.command(command)?,
            }
            self.sequence = self.sequence.checked_add(1).ok_or_else(|| {
                FttsError::Input("resident text control sequence exhausted".into())
            })?;
            self.pending.clear();
            self.partial_started = None;
            bytes = &bytes[length + 1..];
        }
        Ok(true)
    }

    fn partial_expired(&self) -> bool {
        self.partial_started
            .is_some_and(|start| start.elapsed() >= PARTIAL_TIMEOUT)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn while_connected<T>(
    stream: &TcpStream,
    prefix: Vec<u8>,
    live_text: bool,
    sender: Sender,
    cancellation: &CancellationToken,
    peer_closed: &AtomicBool,
    stopping: &AtomicBool,
    render: impl FnOnce() -> T,
) -> io::Result<T> {
    stream.set_read_timeout(Some(READ_POLL))?;
    let finished = AtomicBool::new(false);
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("ftts-resident-controls".into())
            .spawn_scoped(scope, || {
                let mut decoder = Decoder::new(live_text);
                let mut reader = stream;
                let mut bytes = [0; 4096];
                let mut input = prefix.as_slice();
                loop {
                    if finished.load(Ordering::Acquire)
                        || stopping.load(Ordering::Acquire)
                        || cancellation.is_cancelled()
                    {
                        break;
                    }
                    if decoder.partial_expired() {
                        sender.fail(
                            FttsError::BudgetTimeout(
                                "resident text control was not completed before its deadline"
                                    .into(),
                            ),
                            cancellation,
                        );
                        break;
                    }
                    match decoder.feed(input, &sender, cancellation) {
                        Ok(true) => {}
                        Ok(false) => break,
                        Err(error) => {
                            sender.fail(error, cancellation);
                            break;
                        }
                    }
                    match reader.read(&mut bytes) {
                        Ok(0) => {
                            if !finished.load(Ordering::Acquire) {
                                peer_closed.store(true, Ordering::Release);
                                cancellation.cancel();
                                let _ = stream.shutdown(Shutdown::Both);
                            }
                            break;
                        }
                        Ok(length) => input = &bytes[..length],
                        Err(error)
                            if matches!(
                                error.kind(),
                                io::ErrorKind::WouldBlock
                                    | io::ErrorKind::TimedOut
                                    | io::ErrorKind::Interrupted
                            ) =>
                        {
                            input = &[]
                        }
                        Err(_) => {
                            if !finished.load(Ordering::Acquire) {
                                peer_closed.store(true, Ordering::Release);
                                cancellation.cancel();
                                let _ = stream.shutdown(Shutdown::Both);
                            }
                            break;
                        }
                    }
                }
            })?;
        struct Finish<'a>(&'a AtomicBool, &'a TcpStream);
        impl Drop for Finish<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
                let _ = self.1.shutdown(Shutdown::Read);
            }
        }
        let _finish = Finish(&finished, stream);
        Ok(render())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::{Ipv4Addr, TcpListener};

    #[test]
    fn split_and_coalesced_controls_preserve_sequence_and_cancel_bypasses_a_full_queue() {
        let (sender, inbox) = channel();
        let cancellation = CancellationToken::new();
        let mut decoder = Decoder::new(true);
        assert!(
            decoder
                .feed(br#"{"op":"append","seq"#, &sender, &cancellation)
                .unwrap()
        );
        assert!(inbox.commands.try_recv().is_err());
        decoder.partial_started = Some(Instant::now() - PARTIAL_TIMEOUT);
        assert!(decoder.partial_expired());
        assert!(
            decoder
                .feed(
                    b"uence\":1,\"token_ids\":[7]}\n{\"op\":\"finish\",\"sequence\":2}\n",
                    &sender,
                    &cancellation
                )
                .unwrap()
        );
        assert!(
            matches!(inbox.commands.try_recv().unwrap(), Command::Append {sequence: 1, token_ids} if token_ids == [7])
        );
        assert!(matches!(
            inbox.commands.try_recv().unwrap(),
            Command::Finish { sequence: 2 }
        ));
        for sequence in 3..3 + CONTROL_QUEUE as u64 {
            decoder
                .feed(
                    format!("{{\"op\":\"append\",\"sequence\":{sequence},\"token_ids\":[8]}}\n")
                        .as_bytes(),
                    &sender,
                    &cancellation,
                )
                .unwrap();
        }
        assert!(
            !decoder
                .feed(b"{\"op\":\"cancel\"}\n", &sender, &cancellation)
                .unwrap()
        );
        assert!(cancellation.is_cancelled());
        assert_eq!(inbox.commands.try_iter().count(), CONTROL_QUEUE);
        assert!(inbox.take_failure().is_none());
    }

    #[test]
    fn malformed_out_of_order_and_oversized_controls_are_refused_before_queueing() {
        for input in [
            r#"{"op":"append","sequence":0,"token_ids":[]}"#,
            r#"{"op":"append","sequence":2,"token_ids":[]}"#,
            r#"{"op":"append","sequence":1,"token_ids":[-1]}"#,
            r#"{"op":"append","sequence":1,"token_ids":[4294967296]}"#,
            r#"{"op":"finish","sequence":1,"stream_id":2}"#,
            r#"{"op":"cancel","sequence":1}"#,
            r#"{"op":"unknown","sequence":1}"#,
        ] {
            assert!(parse(input.as_bytes(), 1, true).is_err(), "{input}");
        }
        assert!(parse(br#"{"op":"finish","sequence":1}"#, 1, false).is_err());
        assert!(matches!(
            parse(br#"{"op":"cancel"}"#, 1, false),
            Ok(Parsed::Cancel)
        ));
        let oversized = serde_json::json!({"op":"append","sequence":1,"token_ids":vec![0;MAX_CONTROL_TOKENS+1]}).to_string();
        assert!(parse(oversized.as_bytes(), 1, true).is_err());
        let (sender, inbox) = channel();
        let mut decoder = Decoder::new(true);
        assert!(
            decoder
                .feed(
                    &vec![b' '; MAX_CONTROL_BYTES + 1],
                    &sender,
                    &CancellationToken::new()
                )
                .is_err()
        );
        assert!(inbox.commands.try_recv().is_err());
    }

    #[test]
    fn overload_retains_failure_and_cancels_only_its_utterance() {
        let (sender, inbox) = channel();
        let cancelled = CancellationToken::new();
        let peer = CancellationToken::new();
        for sequence in 1..=CONTROL_QUEUE as u64 {
            sender.command(Command::Finish { sequence }).unwrap();
        }
        let error = sender.command(Command::Finish { sequence: 5 }).unwrap_err();
        sender.fail(error, &cancelled);
        assert!(cancelled.is_cancelled());
        assert!(!peer.is_cancelled());
        assert!(matches!(
            inbox.take_failure(),
            Some(FttsError::BudgetTimeout(_))
        ));
        assert_eq!(inbox.commands.try_iter().count(), CONTROL_QUEUE);
    }

    #[test]
    fn connection_reads_preserved_prefix_and_cancel_keeps_reply_half_open() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut server = listener.accept().unwrap().0;
        let (sender, inbox) = channel();
        let cancellation = CancellationToken::new();
        let peer_closed = AtomicBool::new(false);
        while_connected(
            &server,
            b"{\"op\":\"finish\",\"sequence\":1}\n".to_vec(),
            true,
            sender,
            &cancellation,
            &peer_closed,
            &AtomicBool::new(false),
            || {
                assert!(matches!(
                    inbox.commands.recv_timeout(Duration::from_secs(2)).unwrap(),
                    Command::Finish { sequence: 1 }
                ));
                client.write_all(b"{\"op\":\"cancel\"}\n").unwrap();
                let deadline = Instant::now() + Duration::from_secs(2);
                while !cancellation.is_cancelled() && Instant::now() < deadline {
                    std::thread::yield_now();
                }
                assert!(cancellation.is_cancelled());
            },
        )
        .unwrap();
        assert!(!peer_closed.load(Ordering::Acquire));
        server.write_all(b"cancelled\n").unwrap();
        let mut received = [0; 10];
        client.read_exact(&mut received).unwrap();
        assert_eq!(&received, b"cancelled\n");
    }
}

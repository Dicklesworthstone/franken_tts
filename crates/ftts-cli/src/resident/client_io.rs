//! Client request and text-control writes share the same socket polling policy.
//! Only complete newline-terminated records can start work on the daemon.
use std::io::{self, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

const IO_POLL: Duration = Duration::from_millis(100);
const WRITE_LIMIT: Duration = Duration::from_secs(5);

pub(super) fn configure_socket(stream: &TcpStream) -> io::Result<()> {
    stream.set_read_timeout(Some(IO_POLL))?;
    stream.set_write_timeout(Some(IO_POLL))
}

pub(super) fn retryable(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted
    )
}

/// Resume partial writes at their accepted offset and check cancellation between
/// syscalls. One deadline covers the entire record, including a trickling peer.
pub(super) fn write_line(
    writer: &mut impl Write,
    mut remaining: &[u8],
    cancelled: &dyn Fn() -> bool,
) -> io::Result<()> {
    let start = Instant::now();
    while !remaining.is_empty() {
        if cancelled() {
            return Err(io::ErrorKind::ConnectionAborted.into());
        }
        if start.elapsed() >= WRITE_LIMIT {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "resident request write stalled",
            ));
        }
        match writer.write(remaining) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(count) => remaining = &remaining[count..],
            Err(error) if retryable(&error) => {}
            Err(error) => return Err(error),
        }
    }
    writer.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    struct ShortWrites {
        received: Vec<u8>,
        stall: bool,
    }

    impl Write for ShortWrites {
        fn write(&mut self, chunk: &[u8]) -> io::Result<usize> {
            self.stall = !self.stall;
            if self.stall {
                return Err(io::ErrorKind::TimedOut.into());
            }
            let count = chunk.len().min(2);
            self.received.extend_from_slice(&chunk[..count]);
            Ok(count)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn request_retries_keep_exact_offsets_and_cancel_before_the_delimiter() {
        let line = b"request\n";
        for cancel in [false, true] {
            let mut sink = ShortWrites {
                received: Vec::new(),
                stall: false,
            };
            let polls = Cell::new(0);
            let result = write_line(&mut sink, line, &|| {
                polls.set(polls.get() + 1);
                cancel && polls.get() == 4
            });
            if cancel {
                assert_eq!(result.unwrap_err().kind(), io::ErrorKind::ConnectionAborted);
                assert_eq!(sink.received, &line[..2]);
            } else {
                result.unwrap();
                assert_eq!(sink.received, line);
            }
        }
    }
}

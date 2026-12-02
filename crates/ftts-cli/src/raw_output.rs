//! Interruptible Unix stdio for one-shot synthesis and batch receipts. Direct descriptor
//! writes count accepted bytes, and idle text input remains interruptible before EOF.
use std::io::{self, Read, Write};
use std::os::fd::AsFd;
use std::time::Instant;

use rustix::event::{PollFd, PollFlags, Timespec, poll};
use rustix::fs::{FileType, OFlags, fcntl_getfl, fcntl_setfl, fstat};
use rustix::io::{Errno, read, write};

const CANCEL_POLL: Timespec = Timespec {
    tv_sec: 0,
    tv_nsec: 25_000_000,
};

pub(super) struct RawStream<F: AsFd> {
    fd: F,
    restore_blocking: bool,
    abandoned: Option<io::ErrorKind>,
    cancelled: fn() -> bool,
}

impl<F: AsFd> RawStream<F> {
    pub(super) fn new(fd: F, cancelled: fn() -> bool) -> io::Result<Self> {
        let kind = FileType::from_raw_mode(fstat(&fd)?.st_mode);
        let mut restore_blocking = false;
        if matches!(kind, FileType::Fifo | FileType::Socket) {
            let flags = fcntl_getfl(&fd)?;
            if !flags.contains(OFlags::NONBLOCK) {
                fcntl_setfl(&fd, flags | OFlags::NONBLOCK)?;
                restore_blocking = true;
            }
        }
        Ok(Self {
            fd,
            restore_blocking,
            abandoned: None,
            cancelled,
        })
    }
}

impl<F: AsFd> Read for RawStream<F> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        if bytes.is_empty() {
            return Ok(0);
        }
        loop {
            if (self.cancelled)() {
                // read_to_end retries Interrupted; a cancelled request must return.
                return Err(io::Error::other("cancelled while waiting for text input"));
            }
            let mut fds = [PollFd::new(&self.fd, PollFlags::IN)];
            match poll(&mut fds, Some(&CANCEL_POLL)) {
                Ok(0) | Err(Errno::INTR) => continue,
                Err(error) => return Err(error.into()),
                Ok(_) => {}
            }
            match read(&self.fd, &mut *bytes) {
                Ok(count) => return Ok(count),
                Err(Errno::AGAIN | Errno::INTR) => continue,
                Err(error) => return Err(error.into()),
            }
        }
    }
}

impl<F: AsFd> Write for RawStream<F> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        // A short successful write returns to the caller and starts a fresh
        // window. Idle time between packets (including model work) is free.
        let mut stalled_since = None;
        loop {
            if let Some(kind) = self.abandoned {
                let message = if kind == io::ErrorKind::TimedOut {
                    "command output stalled for five seconds; drain both stdout and stderr"
                } else {
                    "cancelled while waiting for output"
                };
                return Err(io::Error::new(kind, message));
            }
            match write(&self.fd, bytes) {
                Ok(count) => return Ok(count),
                Err(Errno::INTR) => continue,
                Err(Errno::AGAIN) => {
                    if (self.cancelled)() {
                        // A partial NDJSON line must never acquire a second event as its suffix.
                        // Interrupted is retried indefinitely by Write::write_all.
                        self.abandoned = Some(io::ErrorKind::Other);
                        continue;
                    }
                    if stalled_since.get_or_insert_with(Instant::now).elapsed()
                        >= crate::talk_transport::STALL_TIMEOUT
                    {
                        self.abandoned = Some(io::ErrorKind::TimedOut);
                        continue;
                    }
                    let mut fds = [PollFd::new(&self.fd, PollFlags::OUT)];
                    match poll(&mut fds, Some(&CANCEL_POLL)) {
                        Ok(_) | Err(Errno::INTR) => {}
                        Err(error) => return Err(error.into()),
                    }
                }
                Err(error) => return Err(error.into()),
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl<F: AsFd> Drop for RawStream<F> {
    fn drop(&mut self) {
        if self.restore_blocking
            && let Ok(flags) = fcntl_getfl(&self.fd)
        {
            let _ = fcntl_setfl(&self.fd, flags - OFlags::NONBLOCK);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn timed_out_stream_cannot_append_to_a_partial_record() {
        let (mut reader, writer) = io::pipe().unwrap();
        let mut output = RawStream::new(&writer, || false).unwrap();
        loop {
            match write(&writer, &[0; 4096]) {
                Ok(_) => {}
                Err(Errno::AGAIN) => break,
                other => panic!("unexpected pipe result: {other:?}"),
            }
        }
        let (done, receipt) = mpsc::channel();
        std::thread::scope(|scope| {
            let worker = scope.spawn(move || {
                let result = output.write_all(&[1; 4096]);
                done.send(result).unwrap();
                output
            });
            let result = receipt.recv_timeout(Duration::from_secs(8));
            // Free capacity before asserting or joining, even if the bound regresses.
            reader.read_exact(&mut [0; 4096]).unwrap();
            assert_eq!(result.unwrap().unwrap_err().kind(), io::ErrorKind::TimedOut);
            let mut output = worker.join().unwrap();
            assert_eq!(
                output.write_all(b"next record").unwrap_err().kind(),
                io::ErrorKind::TimedOut
            );
        });
    }

    #[test]
    fn unread_open_pipe_releases_writer_and_restores_descriptor_flags() {
        static CANCEL: AtomicBool = AtomicBool::new(false);
        let (reader, writer) = io::pipe().unwrap();
        let flags = fcntl_getfl(&writer).unwrap();
        let mut output = RawStream::new(&writer, || CANCEL.load(Ordering::Acquire)).unwrap();
        // Fill the pipe without consuming any of its bytes. Leave both ends open.
        loop {
            match write(&writer, &[0; 4096]) {
                Ok(_) => {}
                Err(Errno::AGAIN) => break,
                other => panic!("unexpected pipe result: {other:?}"),
            }
        }
        let (done, receipt) = mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(move || done.send(output.write_all(&[1; 4096])).unwrap());
            assert!(matches!(
                receipt.recv_timeout(Duration::from_millis(75)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ));
            CANCEL.store(true, Ordering::Release);
            let outcome = receipt.recv_timeout(Duration::from_secs(2));
            // Unpark a broken implementation before the scoped join on test failure.
            drop(reader);
            assert!(outcome.unwrap().is_err());
        });
        assert_eq!(fcntl_getfl(&writer).unwrap(), flags);
    }
}

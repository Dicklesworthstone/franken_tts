//! One request owns its connection through the final reply. Closing it abandons
//! the render. The read half is idle once the daemon has parsed the request.

use std::io::{self, Read};
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

pub(super) fn while_connected<T>(
    stream: &TcpStream,
    cancel: impl FnOnce() + Send,
    render: impl FnOnce() -> T,
) -> io::Result<T> {
    // Some platforms do not immediately wake a concurrent read on shutdown.
    // A short timeout also lets the watcher observe normal scope completion.
    stream.set_read_timeout(Some(Duration::from_millis(100)))?;
    let finished = AtomicBool::new(false);
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("ftts-resident-peer".into())
            .spawn_scoped(scope, || {
                let mut reader = stream;
                let mut byte = [0];
                while !finished.load(Ordering::Acquire) {
                    match reader.read(&mut byte) {
                        Err(e)
                            if matches!(
                                e.kind(),
                                io::ErrorKind::WouldBlock
                                    | io::ErrorKind::TimedOut
                                    | io::ErrorKind::Interrupted
                            ) =>
                        {
                            continue;
                        }
                        // EOF, socket failure, or unexpected trailing input all
                        // end the one-request protocol.
                        _ => {
                            if !finished.load(Ordering::Acquire) {
                                cancel();
                            }
                            break;
                        }
                    }
                }
            })?;
        // Wake the scoped reader on normal return AND unwinding. The write half
        // stays open for the daemon's reply.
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
    use std::sync::mpsc;

    fn sockets() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        (client, listener.accept().unwrap().0)
    }

    #[test]
    fn abandoned_client_interrupts_outstanding_work() {
        let (client, server) = sockets();
        let (tx, rx) = mpsc::channel();
        while_connected(
            &server,
            || tx.send(()).unwrap(),
            || {
                drop(client);
                rx.recv_timeout(Duration::from_secs(2)).unwrap();
            },
        )
        .unwrap();
    }

    #[test]
    fn completed_render_preserves_reply_and_does_not_cancel() {
        let (mut client, mut server) = sockets();
        let result = while_connected(&server, || panic!("live peer cancelled"), || 42).unwrap();
        server.write_all(&[result]).unwrap();
        let mut received = [0];
        client.read_exact(&mut received).unwrap();
        assert_eq!(received, [42]);
    }

    #[test]
    fn render_panic_releases_watcher_with_live_client() {
        let (_client, server) = sockets();
        assert!(
            std::panic::catch_unwind(|| {
                let _ = while_connected(&server, || {}, || panic!("render failed"));
            })
            .is_err()
        );
    }
}

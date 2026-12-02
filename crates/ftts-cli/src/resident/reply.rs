//! A buffered resident reply is one bounded JSON line followed by little-endian
//! float samples. Apply the client's time and cancellation limits to both.

use std::io::{self, BufRead, Read, Write};
use std::time::{Duration, Instant};

pub(super) struct ReplyInput<'a, R> {
    source: R,
    start: Instant,
    timeout: Duration,
    cancelled: &'a dyn Fn() -> bool,
}

impl<'a, R> ReplyInput<'a, R> {
    pub(super) fn new(source: R, timeout: Duration, cancelled: &'a dyn Fn() -> bool) -> Self {
        Self {
            source,
            start: Instant::now(),
            timeout,
            cancelled,
        }
    }
}

impl<R: Read> Read for ReplyInput<'_, R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        loop {
            if (self.cancelled)() {
                return Err(io::ErrorKind::ConnectionAborted.into());
            }
            if self.start.elapsed() >= self.timeout {
                return Err(io::ErrorKind::TimedOut.into());
            }
            match self.source.read(buffer) {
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
                result => return result,
            }
        }
    }
}

pub(super) fn header(reader: &mut impl BufRead) -> io::Result<Vec<u8>> {
    const LIMIT: u64 = 64 * 1024;
    let mut bytes = Vec::new();
    reader.take(LIMIT).read_until(b'\n', &mut bytes)?;
    if bytes.last() != Some(&b'\n') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unterminated resident reply",
        ));
    }
    Ok(bytes)
}

// Grow only as validated PCM arrives. A bad sample count followed by EOF must
// not cause a large allocation. No whole-utterance byte copy in either process.
pub(super) fn read_pcm(reader: &mut impl Read, samples: usize) -> io::Result<Vec<f32>> {
    let mut pcm = Vec::new();
    let mut block = [0u8; 8192];
    while pcm.len() < samples {
        let count = (samples - pcm.len()).min(block.len() / 4);
        let bytes = &mut block[..count * 4];
        reader.read_exact(bytes)?;
        pcm.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b)),
        );
    }
    Ok(pcm)
}

pub(super) fn write_pcm(writer: &mut impl Write, pcm: &[f32]) -> io::Result<()> {
    let mut block = [0u8; 8192];
    for samples in pcm.chunks(block.len() / 4) {
        let bytes = &mut block[..samples.len() * 4];
        for (dst, sample) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(samples) {
            dst.copy_from_slice(&sample.to_le_bytes());
        }
        writer.write_all(bytes)?;
    }
    writer.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::io::{BufReader, Cursor};

    #[test]
    fn pcm_crosses_blocks_without_changing_any_sample_bits() {
        let pcm: Vec<_> = (0..4099).map(|i| f32::from_bits(0xff80_0000 | i)).collect();
        let mut wire = b"{\"ok\":true}\n".to_vec();
        write_pcm(&mut wire, &pcm).unwrap();
        let mut reader = BufReader::with_capacity(7, Cursor::new(wire));
        assert_eq!(header(&mut reader).unwrap(), b"{\"ok\":true}\n");
        let actual = read_pcm(&mut reader, pcm.len()).unwrap();
        assert_eq!(
            actual.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
            pcm.iter().map(|s| s.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn incomplete_replies_do_not_complete() {
        assert!(header(&mut &b"{}"[..]).is_err());
        let over = vec![b' '; 65_536];
        assert!(header(&mut over.as_slice()).is_err());
        assert!(read_pcm(&mut &b"abc"[..], 200_000_000).is_err());
    }

    struct Stall;
    impl Read for Stall {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            std::thread::sleep(Duration::from_millis(1));
            Err(io::ErrorKind::WouldBlock.into())
        }
    }

    #[test]
    fn stalled_payload_honors_deadline_and_cancellation() {
        let mut input = ReplyInput::new(Stall, Duration::from_millis(5), &|| false);
        assert_eq!(
            read_pcm(&mut input, 1).unwrap_err().kind(),
            io::ErrorKind::TimedOut
        );
        let calls = Cell::new(0);
        let cancelled = || {
            calls.set(calls.get() + 1);
            calls.get() >= 3
        };
        let mut input = ReplyInput::new(Stall, Duration::from_secs(30), &cancelled);
        assert_eq!(
            read_pcm(&mut input, 1).unwrap_err().kind(),
            io::ErrorKind::ConnectionAborted
        );
    }
}

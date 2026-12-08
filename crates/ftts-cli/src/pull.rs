//! Restartable, pinned model downloads. Only verified files get their final names.
use super::{FttsError, ModelManifestFile, output_error};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub(super) fn lock_directory(dir: &Path) -> Result<File, FttsError> {
    fs::create_dir_all(dir).map_err(output_error)?;
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600).custom_flags(
            rustix::fs::OFlags::NOFOLLOW.bits() as i32 | rustix::fs::OFlags::NONBLOCK.bits() as i32,
        );
    }
    let lock = options
        .open(dir.join(".ftts-pull.lock"))
        .map_err(output_error)?;
    if !lock.metadata().map_err(output_error)?.is_file() {
        return Err(FttsError::Input("pull lock must be a regular file".into()));
    }
    lock.lock().map_err(output_error)?;
    Ok(lock)
}

fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest.as_os_str().to_owned();
    name.push(".part");
    PathBuf::from(name)
}

// Never truncate through an existing link. On Unix validate the open descriptor's
// link count before writing. On other platforms detach a retained prefix by copying
// it to a freshly created file before appending.
fn open_part(path: &Path, total: u64, force: bool) -> Result<File, FttsError> {
    let mut options = OpenOptions::new();
    options.read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600).custom_flags(
            rustix::fs::OFlags::NOFOLLOW.bits() as i32 | rustix::fs::OFlags::NONBLOCK.bits() as i32,
        );
    }
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if !force && meta.is_file() && meta.len() <= total {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    let f = options.open(path).map_err(output_error)?;
                    let m = f.metadata().map_err(output_error)?;
                    if m.is_file() && m.nlink() == 1 && m.len() <= total {
                        return Ok(f);
                    }
                }
                #[cfg(not(unix))]
                {
                    let fresh = super::stage_output(path, &[], "model download")?;
                    let mut f = options.open(&fresh.path).map_err(output_error)?;
                    let input = File::open(path).map_err(output_error)?;
                    io::copy(&mut input.take(total), &mut f).map_err(output_error)?;
                    fs::rename(&fresh.path, path).map_err(output_error)?;
                    return Ok(f);
                }
            }
            fs::remove_file(path).map_err(output_error)?;
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(output_error(e)),
    }
    options.create_new(true).open(path).map_err(output_error)
}

enum TransferError {
    RangeUnsupported,
    Oversized,
    Failed(FttsError),
}

fn fetch(url: &str, file: &mut File, offset: u64, total: u64) -> Result<(), TransferError> {
    let fail = |e: io::Error| TransferError::Failed(output_error(e));
    let remaining = total - offset;
    let mut cmd = Command::new("curl");
    cmd.args([
        "--disable",
        "-fsSL",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--connect-timeout",
        "30",
        "--speed-limit",
        "1024",
        "--speed-time",
        "60",
        "--max-filesize",
    ])
    .arg(remaining.to_string());
    if offset != 0 {
        cmd.arg("--continue-at").arg(offset.to_string());
    }
    let mut child = cmd.arg(url).stdout(Stdio::piped()).spawn().map_err(|e| {
        TransferError::Failed(FttsError::Generic(format!(
            "cannot start curl for model download: {e}"
        )))
    })?;
    let mut body = child.stdout.take().expect("curl stdout was piped");
    let copied = io::copy(&mut (&mut body).take(remaining), file).and_then(|_| {
        let mut extra = [0u8; 1];
        body.read(&mut extra)
    });
    drop(body);
    if !matches!(copied, Ok(0)) {
        let _ = child.kill();
    }
    let status = child.wait().map_err(fail)?;
    if copied.map_err(fail)? != 0 || status.code() == Some(63) {
        return Err(TransferError::Oversized);
    }
    if offset != 0 && matches!(status.code(), Some(33 | 36)) {
        return Err(TransferError::RangeUnsupported);
    }
    if !status.success() {
        return Err(TransferError::Failed(FttsError::Generic(format!(
            "curl failed downloading {url} ({status})"
        ))));
    }
    Ok(())
}

pub(super) fn download(
    pin: &ModelManifestFile,
    dest: &Path,
    urls: &[String],
    force: bool,
    out: &mut dyn Write,
) -> Result<(), FttsError> {
    transfer(pin, dest, urls, force, out, fetch)
}

fn transfer(
    pin: &ModelManifestFile,
    dest: &Path,
    urls: &[String],
    force: bool,
    out: &mut dyn Write,
    mut fetch: impl FnMut(&str, &mut File, u64, u64) -> Result<(), TransferError>,
) -> Result<(), FttsError> {
    if let Some(dir) = dest.parent() {
        fs::create_dir_all(dir).map_err(output_error)?;
    }
    let path = part_path(dest);
    let mut file = open_part(&path, pin.bytes, force)?;
    let mut last = FttsError::Generic(format!("could not download {}", pin.asset));
    let mut full_only = Vec::new();
    for url in urls {
        // Retry a progressing transfer or restart after detecting a bad prefix.
        for attempt in 0..2 {
            let start = file.seek(SeekFrom::End(0)).map_err(output_error)?;
            if start > 0 && start < pin.bytes {
                writeln!(
                    out,
                    "{}: resuming at byte {start} of {}",
                    pin.dest, pin.bytes
                )
                .map_err(output_error)?;
            }
            let result = if start == pin.bytes {
                Ok(())
            } else {
                fetch(url, &mut file, start, pin.bytes)
            };
            let length = file.metadata().map_err(output_error)?.len();
            if matches!(result, Err(TransferError::Oversized)) {
                // Keep the prefix that predates this rejected response.
                file.set_len(start).map_err(output_error)?;
                last =
                    FttsError::ArtifactFormat(format!("{url} exceeded the pinned transfer size"));
                break;
            }
            if length == pin.bytes {
                let digest =
                    ftts_artifacts::sha256::hex_digest_file(&path).map_err(output_error)?;
                if digest == pin.sha256 {
                    file.sync_all().map_err(output_error)?;
                    drop(file);
                    return fs::rename(&path, dest).map_err(output_error);
                }
                file.set_len(0).map_err(output_error)?;
                last = FttsError::ArtifactFormat(format!(
                    "downloaded {} carries sha256 {digest}, expected {}",
                    pin.asset, pin.sha256
                ));
                if start != 0 && attempt == 0 {
                    continue;
                }
                break;
            }
            match result {
                Err(TransferError::RangeUnsupported) => {
                    file.set_len(start).map_err(output_error)?;
                    full_only.push(url);
                    last = FttsError::Generic(format!("{url} declined a resumed transfer"));
                    break;
                }
                Err(TransferError::Oversized) => unreachable!("oversized response rejected above"),
                Err(TransferError::Failed(e)) => last = e,
                Ok(()) => {
                    last = FttsError::Generic(format!(
                        "{} stopped after {length} of {} bytes",
                        pin.asset, pin.bytes
                    ))
                }
            }
            if length <= start {
                break;
            }
        }
    }
    let mut retained = file.metadata().map_err(output_error)?.len();
    drop(file);
    // A server that ignores Range has to start over. Keep the existing prefix
    // available until its replacement is either longer or fully verified.
    for url in full_only {
        let fresh = super::stage_output(&path, &[], "model download")?;
        let mut full = OpenOptions::new()
            .write(true)
            .open(&fresh.path)
            .map_err(output_error)?;
        let result = fetch(url, &mut full, 0, pin.bytes);
        let length = full.metadata().map_err(output_error)?.len();
        if matches!(result, Err(TransferError::Oversized)) || length > pin.bytes {
            last = FttsError::ArtifactFormat(format!("{url} exceeded the pinned transfer size"));
            continue;
        }
        if length == pin.bytes {
            let digest =
                ftts_artifacts::sha256::hex_digest_file(&fresh.path).map_err(output_error)?;
            if digest == pin.sha256 {
                full.sync_all().map_err(output_error)?;
                drop(full);
                fs::rename(&fresh.path, dest).map_err(output_error)?;
                let _ = fs::remove_file(&path);
                return Ok(());
            }
            last = FttsError::ArtifactFormat(format!(
                "downloaded {} carries sha256 {digest}, expected {}",
                pin.asset, pin.sha256
            ));
            continue;
        }
        if let Err(TransferError::Failed(e)) = result {
            last = e;
        }
        if length > retained {
            full.sync_all().map_err(output_error)?;
            drop(full);
            fs::rename(&fresh.path, &path).map_err(output_error)?;
            retained = length;
        }
    }
    Err(last.with_detail(&format!(
        "{retained} of {} staging bytes retained; retry ftts pull",
        pin.bytes
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> (ModelManifestFile, PathBuf) {
        let dir = crate::tests::voice_writer_test_dir(name);
        let pin = ModelManifestFile {
            asset: "weights".into(),
            dest: "weights".into(),
            bytes: 6,
            sha256: ftts_artifacts::sha256::hex_digest(b"abcdef"),
        };
        (pin, dir.join("weights"))
    }

    fn interrupted() -> TransferError {
        TransferError::Failed(FttsError::Generic("disconnected".into()))
    }

    #[test]
    fn resumes_across_invocations_and_mirrors_without_exposing_partial_weights() {
        let (pin, dest) = fixture("pull-resume");
        fs::write(&dest, b"old model").unwrap();
        let urls = ["primary".into(), "fallback".into()];
        let first = transfer(
            &pin,
            &dest,
            &urls,
            false,
            &mut Vec::new(),
            |_, file, offset, _| {
                if offset == 0 {
                    file.write_all(b"abc").unwrap();
                }
                Err(interrupted())
            },
        );
        assert!(first.unwrap_err().to_string().contains("3 of 6"));
        assert_eq!(fs::read(&dest).unwrap(), b"old model");
        let mut calls = Vec::new();
        transfer(
            &pin,
            &dest,
            &urls,
            false,
            &mut Vec::new(),
            |url, file, offset, _| {
                calls.push((url.to_owned(), offset));
                if url == "primary" {
                    return Err(TransferError::RangeUnsupported);
                }
                file.write_all(b"def").unwrap();
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(calls, [("primary".into(), 3), ("fallback".into(), 3)]);
        assert_eq!(fs::read(&dest).unwrap(), b"abcdef");
        assert!(!part_path(&dest).exists());
    }

    #[test]
    fn unsupported_range_and_corrupt_prefix_each_recover_from_byte_zero() {
        for (name, no_range) in [("pull-no-range", true), ("pull-bad-prefix", false)] {
            let (pin, dest) = fixture(name);
            fs::write(part_path(&dest), b"bad").unwrap();
            let mut starts = Vec::new();
            transfer(
                &pin,
                &dest,
                &["first".into()],
                false,
                &mut Vec::new(),
                |_, file, start, _| {
                    starts.push(start);
                    if start != 0 && no_range {
                        return Err(TransferError::RangeUnsupported);
                    }
                    file.write_all(&b"abcdef"[start as usize..]).unwrap();
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(starts, [3, 0]);
            assert_eq!(fs::read(&dest).unwrap(), b"abcdef");
        }
    }

    #[test]
    fn interrupted_full_only_fallback_preserves_the_longest_prefix() {
        let (pin, dest) = fixture("pull-longest-prefix");
        for (fresh, expected) in [(b"ab".as_slice(), b"abc".as_slice()), (b"abcde", b"abcde")] {
            fs::write(part_path(&dest), b"abc").unwrap();
            let result = transfer(
                &pin,
                &dest,
                &["mirror".into()],
                false,
                &mut Vec::new(),
                |_, f, start, _| {
                    if start > 0 {
                        return Err(TransferError::RangeUnsupported);
                    }
                    f.write_all(fresh).unwrap();
                    Err(interrupted())
                },
            );
            assert!(result.is_err());
            assert_eq!(fs::read(part_path(&dest)).unwrap(), expected);
        }
    }

    #[test]
    fn complete_partial_publishes_without_network_and_force_fetches_again() {
        let (pin, dest) = fixture("pull-finished");
        fs::write(part_path(&dest), b"abcdef").unwrap();
        let urls = ["primary".into()];
        transfer(&pin, &dest, &urls, false, &mut Vec::new(), |_, _, _, _| {
            panic!("already complete")
        })
        .unwrap();
        fs::write(part_path(&dest), b"abc").unwrap();
        transfer(
            &pin,
            &dest,
            &urls,
            true,
            &mut Vec::new(),
            |_, f, start, _| {
                assert_eq!(start, 0);
                f.write_all(b"abcdef").unwrap();
                Ok(())
            },
        )
        .unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn resume_never_appends_to_a_linked_file() {
        for hard in [false, true] {
            let (pin, dest) = fixture(if hard {
                "pull-hard-link"
            } else {
                "pull-symlink"
            });
            let other = dest.with_extension("original");
            fs::write(&other, b"123").unwrap();
            if hard {
                fs::hard_link(&other, part_path(&dest)).unwrap();
            } else {
                std::os::unix::fs::symlink(&other, part_path(&dest)).unwrap();
            }
            transfer(
                &pin,
                &dest,
                &["primary".into()],
                false,
                &mut Vec::new(),
                |_, f, start, _| {
                    assert_eq!(start, 0);
                    f.write_all(b"abcdef").unwrap();
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(fs::read(&other).unwrap(), b"123");
        }
    }
}

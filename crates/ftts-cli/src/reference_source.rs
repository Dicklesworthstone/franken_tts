//! Container provenance for enrollment paths that reopen a recording to decode or verify it.

use std::path::Path;

use crate::FttsError;

pub(crate) struct ReferenceSource<'a> {
    path: &'a Path,
    digest: String,
    checkpoint: &'a dyn Fn() -> Result<(), FttsError>,
}

fn digest_file(
    path: &Path,
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
) -> Result<String, FttsError> {
    checkpoint()?;
    let metadata = std::fs::metadata(path).map_err(|error| {
        FttsError::Input(format!(
            "cannot inspect reference {}: {error}",
            path.display()
        ))
    })?;
    if !metadata.is_file() {
        return Err(FttsError::Input(format!(
            "reference {} must be a local regular file",
            path.display()
        )));
    }
    ftts_artifacts::sha256::hex_digest_file_with_checkpoint(path, checkpoint, |error| {
        FttsError::Input(format!("cannot hash reference {}: {error}", path.display()))
    })
}

impl<'a> ReferenceSource<'a> {
    /// Capture the source before decoding, without retaining the container in memory.
    pub(crate) fn capture(path: &'a Path) -> Result<Self, FttsError> {
        Self::capture_with_checkpoint(path, &|| Ok(()))
    }

    pub(crate) fn capture_with_checkpoint(
        path: &'a Path,
        checkpoint: &'a dyn Fn() -> Result<(), FttsError>,
    ) -> Result<Self, FttsError> {
        Ok(Self {
            path,
            digest: digest_file(path, checkpoint)?,
            checkpoint,
        })
    }

    /// Recheck the same captured fingerprint between bounded recognition attempts.
    /// Every recheck uses the original owner's checkpoint throughout the read.
    pub(crate) fn verify_unchanged(&self) -> Result<(), FttsError> {
        if digest_file(self.path, self.checkpoint)? != self.digest {
            return Err(FttsError::Input(
                "reference recording changed during enrollment; retry with an unchanged recording"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// Call after the decoder and any external transcript verifier finish reading the path.
    pub(crate) fn verified_digest(self) -> Result<String, FttsError> {
        self.verify_unchanged()?;
        Ok(self.digest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_recording_hash_preserves_capture_and_recheck_interruptions() {
        use std::cell::Cell;

        let path = std::env::temp_dir().join(format!(
            "ftts-reference-hash-checkpoints-{}",
            std::process::id()
        ));
        let bytes = vec![0x5a; (3 << 20) + 7];
        std::fs::write(&path, &bytes).unwrap();
        let polls = Cell::new(0);
        let stop = Cell::new(Some(4usize));
        let expired = Cell::new(false);
        let checkpoint = || {
            polls.set(polls.get() + 1);
            if Some(polls.get()) != stop.get() {
                return Ok(());
            }
            if expired.get() {
                Err(FttsError::BudgetTimeout("hash deadline".into()))
            } else {
                Err(FttsError::Cancelled("hash cancelled".into()))
            }
        };

        assert!(matches!(
            ReferenceSource::capture_with_checkpoint(&path, &checkpoint),
            Err(FttsError::Cancelled(_))
        ));
        assert_eq!(polls.get(), 4);
        stop.set(None);
        polls.set(0);
        let captured = ReferenceSource::capture_with_checkpoint(&path, &checkpoint).unwrap();
        assert!(polls.get() > 4, "capture must checkpoint between reads");
        assert_eq!(captured.digest, ftts_artifacts::sha256::hex_digest(&bytes));
        expired.set(true);
        stop.set(Some(4));
        polls.set(0);
        assert!(matches!(
            captured.verify_unchanged(),
            Err(FttsError::BudgetTimeout(_))
        ));
        assert_eq!(polls.get(), 4);
        stop.set(None);
        captured.verify_unchanged().unwrap();

        std::fs::remove_file(&path).unwrap();
        assert!(matches!(
            captured.verified_digest(),
            Err(FttsError::Input(_))
        ));
    }

    #[test]
    fn changed_reference_is_refused_before_recording_its_provenance() {
        let dir = std::env::temp_dir().join(format!(
            "ftts-ref-fingerprint-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        assert!(ReferenceSource::capture(&dir).is_err());
        let path = dir.join("source");
        std::fs::write(&path, b"abc").unwrap();
        assert_eq!(
            ReferenceSource::capture(&path)
                .unwrap()
                .verified_digest()
                .unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let source = ReferenceSource::capture(&path).unwrap();
        source.verify_unchanged().unwrap();
        // Same container length; metadata-only checks could silently pair new text with old PCM.
        std::fs::write(&path, b"abd").unwrap();
        assert!(source.verify_unchanged().is_err());
        let error = source.verified_digest().unwrap_err();
        assert!(matches!(error, FttsError::Input(_)));
        assert!(error.to_string().contains("changed during enrollment"));
    }
}

//! Container provenance for enrollment paths that reopen a recording to decode or verify it.

use std::path::Path;

use crate::FttsError;

pub(crate) struct ReferenceSource<'a> {
    path: &'a Path,
    digest: String,
}

fn digest_file(path: &Path) -> Result<String, FttsError> {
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
    ftts_artifacts::sha256::hex_digest_file(path).map_err(|error| {
        FttsError::Input(format!("cannot hash reference {}: {error}", path.display()))
    })
}

impl<'a> ReferenceSource<'a> {
    /// Capture the source before decoding, without retaining the container in memory.
    pub(crate) fn capture(path: &'a Path) -> Result<Self, FttsError> {
        Ok(Self {
            path,
            digest: digest_file(path)?,
        })
    }

    /// Recheck the same captured fingerprint between bounded recognition attempts.
    /// Hashing streams the original container; callers charge this I/O to their
    /// existing work budget and check cancellation before and after it.
    pub(crate) fn verify_unchanged(&self) -> Result<(), FttsError> {
        if digest_file(self.path)? != self.digest {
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

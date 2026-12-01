//! Reusable Qwen voice-feature enrollment for the blocking engine facade.
//!
//! Input is already-decoded mono 24 kHz PCM. The caller owns recording selection,
//! transcript verification, consent, cleanup and `.ftvoice` packaging. Both the
//! x-vector and optional ICL codec codes are computed from this exact same signal.

use std::path::Path;

use ftts_artifacts::fttsq::MappedFttsq;
use ftts_core::{
    EngineError, EnrollmentCodecLimits, EnrollmentEncoder, EnrollmentLimits, EnrollmentRequest,
    EnrollmentResult,
};

use crate::checkpoint::CheckpointError;
use crate::speaker::{self, Encoder as SpeakerEncoder};
use crate::speech_encoder::{self, SpeechEncoder};

/// Maximum duration of one enrolled reference, before any encoder allocations.
///
/// This is an input bound, not a measured peak-RSS guarantee. Select a short
/// representative excerpt from longer recordings before invoking enrollment.
pub const MAX_REFERENCE_SECONDS: usize = 30;

/// Qwen's input and output geometry, available before loading encoder weights.
#[must_use]
pub const fn limits(with_codec_encoder: bool) -> EnrollmentLimits {
    EnrollmentLimits {
        sample_rate: speaker::SPEAKER_SAMPLE_RATE_HZ,
        min_samples: speaker::SPEAKER_MIN_AUDIO_SAMPLES,
        max_samples: speaker::SPEAKER_SAMPLE_RATE_HZ as usize * MAX_REFERENCE_SECONDS,
        embedding_dim: speaker::ENC_DIM,
        codec: if with_codec_encoder {
            Some(EnrollmentCodecLimits {
                code_groups: speech_encoder::CODE_GROUPS,
                vocabulary_size: speech_encoder::CODEBOOK_SIZE as u32,
                samples_per_frame: speech_encoder::ENCODE_DOWNSAMPLE_RATE,
            })
        } else {
            None
        },
    }
}

/// Extract a finite speaker vector from prepared features, including for CLI
/// callers that select and clean their own reference before loading weights.
pub fn speaker_embedding(
    encoder: &SpeakerEncoder,
    mel: &speaker::LogMel,
    checkpoint: &dyn Fn() -> Result<(), EngineError>,
) -> Result<Vec<f32>, EngineError> {
    if mel.frames == 0 || mel.frames.checked_mul(speaker::MEL_DIM) != Some(mel.values.len()) {
        return Err(EngineError::Enrollment(
            "invalid speaker feature dimensions".to_owned(),
        ));
    }
    let embedding = encoder.encode_with_checkpoint(&mel.values, mel.frames, checkpoint)?;
    if embedding.iter().any(|value| !value.is_finite()) {
        return Err(EngineError::Enrollment(
            "speaker encoder produced a non-finite x-vector".to_owned(),
        ));
    }
    Ok(embedding)
}

/// Loaded, reusable ECAPA speaker encoder and optional ICL speech encoder.
///
/// All request state is local to `encode`; immutable weights can be retained
/// across references. Pass an `Arc<QwenEnrollmentEncoder>` to
/// `ftts_core::TtsEngine::enroll` to get engine admission, budgets and cancellation.
pub struct QwenEnrollmentEncoder {
    speaker: SpeakerEncoder,
    codec: Option<SpeechEncoder>,
}

impl QwenEnrollmentEncoder {
    /// Reuse already-loaded encoder weights without loading the talker or decoder.
    #[must_use]
    pub fn new(speaker: SpeakerEncoder, codec: Option<SpeechEncoder>) -> Self {
        Self { speaker, codec }
    }

    /// Load speaker weights from an explicit raw checkpoint, optionally with a
    /// separate speech-tokenizer checkpoint or `.fttsq` artifact for ICL references.
    pub fn load(
        speaker_checkpoint: &Path,
        codec_checkpoint: Option<&Path>,
    ) -> Result<Self, CheckpointError> {
        Ok(Self::new(
            SpeakerEncoder::load(speaker_checkpoint)?,
            codec_checkpoint.map(load_codec_encoder).transpose()?,
        ))
    }

    /// Load speaker weights from a canonical artifact. The optional ICL source
    /// accepts either a raw speech-tokenizer checkpoint or a `.fttsq` artifact.
    /// Pass the speaker artifact again to use codec tensors embedded in it;
    /// its verified mapping is reused. `None` remains embedding-only enrollment.
    /// A missing requested codec never silently downgrades ICL to an x-vector.
    pub fn load_fttsq(
        speaker_artifact: &Path,
        codec_checkpoint: Option<&Path>,
    ) -> Result<Self, CheckpointError> {
        let artifact = crate::checkpoint::open_fttsq(speaker_artifact)?;
        if codec_checkpoint == Some(speaker_artifact) {
            return Self::load_fttsq_mapped(&artifact, speaker_artifact, true);
        }
        Ok(Self::new(
            SpeakerEncoder::load_fttsq_mapped(&artifact, speaker_artifact)?,
            codec_checkpoint.map(load_codec_encoder).transpose()?,
        ))
    }

    /// Load both enrollment encoders from a single, already-verified artifact.
    /// Requesting codec support requires the original `encoder.*` F32 tensors;
    /// omitting it does not hydrate that enrollment-only section.
    pub fn load_fttsq_mapped(
        artifact: &MappedFttsq,
        label: &Path,
        include_codec: bool,
    ) -> Result<Self, CheckpointError> {
        Ok(Self::new(
            SpeakerEncoder::load_fttsq_mapped(artifact, label)?,
            include_codec
                .then(|| SpeechEncoder::load_fttsq_mapped(artifact, label))
                .transpose()?,
        ))
    }
}

fn load_codec_encoder(path: &Path) -> Result<SpeechEncoder, CheckpointError> {
    if path
        .extension()
        .is_some_and(|extension| extension == "fttsq")
    {
        SpeechEncoder::load_fttsq(path)
    } else {
        SpeechEncoder::load(path)
    }
}

impl EnrollmentEncoder for QwenEnrollmentEncoder {
    fn limits(&self) -> EnrollmentLimits {
        limits(self.codec.is_some())
    }

    fn encode(
        &self,
        request: &EnrollmentRequest,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<EnrollmentResult, EngineError> {
        checkpoint()?;
        let limits = self.limits();
        // Also protect callers invoking the adapter directly, outside TtsEngine.
        request.validate(&limits)?;
        let mel = speaker::log_mel_from_24khz_pcm(&request.pcm)
            .map_err(|error| EngineError::Enrollment(error.to_string()))?;
        checkpoint()?;
        let embedding = speaker_embedding(&self.speaker, &mel, checkpoint)?;
        drop(mel);
        let codec_codes = if request.include_codec_codes {
            let codec = self.codec.as_ref().ok_or_else(|| {
                EngineError::Enrollment("ICL enrollment requires a codec encoder".to_owned())
            })?;
            Some(codec.encode_24khz_pcm_with_checkpoint(&request.pcm, checkpoint)?)
        } else {
            None
        };
        checkpoint()?;
        let result = EnrollmentResult {
            embedding,
            codec_codes,
        };
        result.validate(&limits, request)?;
        checkpoint()?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_reference_limits_refuse_wrong_rate_long_audio_and_missing_icl_encoder() {
        let mut request = EnrollmentRequest {
            pcm: vec![0.0; 1_920],
            sample_rate: 24_000,
            include_codec_codes: false,
        };
        request.validate(&limits(false)).unwrap();
        request.sample_rate = 48_000;
        assert!(request.validate(&limits(false)).is_err());
        request.sample_rate = 24_000;
        request.include_codec_codes = true;
        assert!(request.validate(&limits(false)).is_err());
        request.validate(&limits(true)).unwrap();
        request.pcm = vec![0.0; 24_000 * MAX_REFERENCE_SECONDS + 1];
        assert!(request.validate(&limits(true)).is_err());
    }

    #[test]
    fn icl_frame_count_is_ceil_rounded_and_all_code_groups_are_validated() {
        let request = EnrollmentRequest {
            pcm: vec![0.0; 1_921],
            sample_rate: 24_000,
            include_codec_codes: true,
        };
        let mut result = EnrollmentResult {
            embedding: vec![0.1; speaker::ENC_DIM],
            codec_codes: Some(vec![2_047; 2 * speech_encoder::CODE_GROUPS]),
        };
        result.validate(&limits(true), &request).unwrap();
        result.codec_codes.as_mut().unwrap()[31] = 2_048;
        assert!(result.validate(&limits(true), &request).is_err());
        result.codec_codes = None;
        assert!(result.validate(&limits(true), &request).is_err());
    }

    #[test]
    #[ignore = "requires real speaker/codec weights; set FTTS_MODEL_DIR"]
    fn enrollment_features_match_direct_encoders_without_numerical_changes() {
        let root = std::env::var_os("FTTS_MODEL_DIR").expect("set FTTS_MODEL_DIR");
        let root = Path::new(&root);
        let encoder = QwenEnrollmentEncoder::load(
            &root.join("model.safetensors"),
            Some(&root.join("speech_tokenizer/model.safetensors")),
        )
        .unwrap();
        let request = EnrollmentRequest {
            pcm: (0..2_048).map(|i| (i as f32 * 0.03).sin() * 0.25).collect(),
            sample_rate: 24_000,
            include_codec_codes: true,
        };
        let mel = speaker::log_mel_from_24khz_pcm(&request.pcm).unwrap();
        let expected_embedding = encoder.speaker.encode(&mel.values, mel.frames);
        let expected_codes = encoder
            .codec
            .as_ref()
            .unwrap()
            .encode_24khz_pcm(&request.pcm)
            .unwrap();
        let result = encoder.encode(&request, &|| Ok(())).unwrap();
        assert_eq!(result.embedding, expected_embedding);
        assert_eq!(result.codec_codes, Some(expected_codes));
        assert_eq!(
            encoder.encode(&request, &|| Err(EngineError::Cancelled)),
            Err(EngineError::Cancelled)
        );
    }
}

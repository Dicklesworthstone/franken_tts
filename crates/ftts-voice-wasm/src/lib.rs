//! Model-independent browser creation and conversion of `.ftvoice` recipes.
//!
//! Fresh QUICK recipes, parsing, privacy conversion and serialization use the native
//! artifact library. Fresh enrollment retains the original input identity and the
//! host's consent answer; conversion preserves an imported pack's original metadata.
//! This crate exposes no inference engine, model loader or worker-team interface.

use wasm_bindgen::prelude::*;

/// Largest browser voice export input or output, including a portable recording.
pub const MAX_VOICE_FILE_BYTES: usize = 64 * 1024 * 1024;

/// Create a private `.ftvoice` from a freshly enrolled QUICK speaker embedding.
///
/// Before enrollment cleanup, the host must hash the finite mono 24 kHz input as
/// consecutive little-endian `f32` values and retain its sample count. The source
/// digest identifies that exact PCM representation, not a WAV container. The
/// constructor records the representation alongside the browser engine version.
/// No recording, transcript, codec tokens or invented preprocessing are embedded.
///
/// `consent_attested` is the answer captured by the host's interactive enrollment
/// interface; it is never silently promoted to `true`. This API is for fresh
/// enrollment and must not replace an imported pack's original provenance.
///
/// The count is a JavaScript number so fractional and non-finite inputs can be
/// rejected before any integer conversion.
///
/// # Errors
///
/// Throws for an embedding that is not exactly 1,024 finite values, malformed
/// source hashes, or a non-integer source count outside 385..=1,440,000 samples.
#[wasm_bindgen]
pub fn create_quick_voice(
    embedding: &[f32],
    source_pcm_sha256: &str,
    source_frames: f64,
    consent_attested: bool,
) -> Result<Vec<u8>, JsValue> {
    create_quick_voice_bytes(
        embedding,
        source_pcm_sha256,
        source_frames,
        consent_attested,
    )
    .map_err(|error| JsValue::from_str(&format!("quick voice rejected: {error}")))
}

fn create_quick_voice_bytes(
    embedding: &[f32],
    source_pcm_sha256: &str,
    source_frames: f64,
    consent_attested: bool,
) -> Result<Vec<u8>, String> {
    use ftts_artifacts::voice::{
        ConsentAttestation, ConsentMethod, MAX_QUICK_SOURCE_FRAMES, MIN_QUICK_SOURCE_FRAMES,
        VoicePack, serialize_voice_pack,
    };

    if !source_frames.is_finite()
        || source_frames.fract() != 0.0
        || !(MIN_QUICK_SOURCE_FRAMES as f64..=MAX_QUICK_SOURCE_FRAMES as f64)
            .contains(&source_frames)
    {
        return Err(format!(
            "source_frames must be an integer in {MIN_QUICK_SOURCE_FRAMES}..={MAX_QUICK_SOURCE_FRAMES} mono 24 kHz input samples"
        ));
    }
    // The checked bounds are exactly representable as f64 and far below u64::MAX.
    let source_frames = source_frames as u64;
    let pack = VoicePack::from_quick_enrollment(
        embedding,
        source_pcm_sha256,
        source_frames,
        ConsentAttestation {
            attested: consent_attested,
            method: ConsentMethod::Interactive,
        },
        concat!("ftts-browser ", env!("CARGO_PKG_VERSION")),
    )
    .map_err(|error| error.to_string())?;
    serialize_voice_pack(&pack).map_err(|error| error.to_string())
}

/// Export a retained `.ftvoice` as `private` or `minimal`, without loading a model.
///
/// Private removes every embedded recording while preserving available reference
/// transcript and codec features. Minimal also removes those features, retaining
/// speaker embeddings and the original consent and provenance. Multi-reference
/// members are converted with the same policy. The original input is never changed.
///
/// The complete retained artifact is required: synthesis conditioning alone cannot
/// reconstruct consent or source recipes.
///
/// # Errors
///
/// Throws for unknown profiles, oversized files, unsupported formats or corrupt
/// sections. A raw `.spk` has no provenance to preserve and cannot be converted.
#[wasm_bindgen]
pub fn export_voice_profile(bytes: &[u8], profile: &str) -> Result<Vec<u8>, JsValue> {
    export_voice_profile_bytes(bytes, profile)
        .map_err(|error| JsValue::from_str(&format!("voice export rejected: {error}")))
}

fn export_voice_profile_bytes(bytes: &[u8], profile: &str) -> Result<Vec<u8>, String> {
    use ftts_artifacts::voice::{VoiceProfile, parse_voice_pack, serialize_voice_pack};

    let profile = match profile {
        "private" => VoiceProfile::Private,
        "minimal" => VoiceProfile::Minimal,
        _ => return Err("voice export profile must be private or minimal".to_owned()),
    };
    if bytes.is_empty() || bytes.len() > MAX_VOICE_FILE_BYTES {
        return Err(format!(
            "voice export requires a .ftvoice file of up to {MAX_VOICE_FILE_BYTES} bytes"
        ));
    }
    let pack = parse_voice_pack(bytes)
        .and_then(|pack| pack.into_profile(profile))
        .map_err(|error| error.to_string())?;
    let exported = serialize_voice_pack(&pack).map_err(|error| error.to_string())?;
    if exported.len() > MAX_VOICE_FILE_BYTES {
        return Err(format!(
            "exported voice exceeds the {MAX_VOICE_FILE_BYTES}-byte file limit"
        ));
    }
    Ok(exported)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ftts_artifacts::voice::{
        ConsentAttestation, ConsentMethod, VoicePack, VoiceProfile, parse_voice_pack,
        serialize_voice_pack,
    };

    fn imported_pack(quality: bool) -> VoicePack {
        VoicePack {
            profile: VoiceProfile::Private,
            consent: ConsentAttestation {
                attested: true,
                method: ConsentMethod::Flag,
            },
            language: Some("en".to_owned()),
            transcript: quality.then(|| "b\nab".to_owned()),
            speech_regions: Vec::new(),
            diagnostics: None,
            preprocessing: None,
            provenance: Default::default(),
            embedding: vec![0.25; ftts_artifacts::voice::SPEAKER_EMBEDDING_LEN],
            codec_codes: quality.then(|| (0..32).collect()),
            reference_audio: None,
            mean_members: Vec::new(),
            section_digests: Default::default(),
        }
    }

    #[test]
    fn browser_quick_creation_retains_exact_embedding_consent_and_pcm_identity() {
        let mut embedding = vec![0.25; ftts_artifacts::voice::SPEAKER_EMBEDDING_LEN];
        embedding[..4].copy_from_slice(&[-0.0, f32::from_bits(1), f32::MAX, -f32::MAX]);
        let expected_bits: Vec<_> = embedding.iter().map(|sample| sample.to_bits()).collect();
        let source_hash = "ab".repeat(32);
        for attested in [false, true] {
            let bytes =
                create_quick_voice_bytes(&embedding, &source_hash, 72_000.0, attested).unwrap();
            let original = parse_voice_pack(&bytes).unwrap();
            assert_eq!(original.profile, VoiceProfile::Private);
            assert!(bytes.len() < MAX_VOICE_FILE_BYTES);
            assert_eq!(
                bytes,
                create_quick_voice_bytes(&embedding, &source_hash, 72_000.0, attested).unwrap()
            );
            for profile in ["private", "minimal"] {
                let exported = export_voice_profile_bytes(&bytes, profile).unwrap();
                let pack = parse_voice_pack(&exported).unwrap();
                assert_eq!(pack.profile.as_str(), profile);
                assert_eq!(
                    pack.embedding
                        .iter()
                        .map(|sample| sample.to_bits())
                        .collect::<Vec<_>>(),
                    expected_bits
                );
                assert_eq!(
                    pack.consent,
                    ConsentAttestation {
                        attested,
                        method: ConsentMethod::Interactive
                    }
                );
                assert_eq!(
                    pack.provenance.source_audio_sha256,
                    Some(source_hash.clone())
                );
                assert_eq!(pack.provenance.source_frames, Some(72_000));
                assert_eq!(
                    pack.provenance.engine,
                    concat!(
                        "ftts-browser ",
                        env!("CARGO_PKG_VERSION"),
                        "; source=pcm-f32le-mono-24000"
                    )
                );
                assert!(pack.reference_audio.is_none());
                assert!(pack.transcript.is_none());
                assert!(pack.codec_codes.is_none());
                assert!(pack.language.is_none());
                assert!(pack.preprocessing.is_none());
                assert!(pack.diagnostics.is_none());
                assert!(pack.speech_regions.is_empty());
                assert!(pack.mean_members.is_empty());
                assert_eq!(pack.section_digests.len(), 1);
                assert_eq!(pack.provenance, original.provenance);
            }
        }
        assert_eq!(
            embedding
                .iter()
                .map(|sample| sample.to_bits())
                .collect::<Vec<_>>(),
            expected_bits
        );
    }

    #[test]
    fn browser_quick_creation_rejects_invalid_inputs_without_coercion() {
        let embedding = vec![0.25; ftts_artifacts::voice::SPEAKER_EMBEDDING_LEN];
        let source_hash = "ab".repeat(32);
        for frames in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -1.0,
            -0.0,
            384.0,
            385.5,
            72_000.25,
            1_440_001.0,
            f64::MAX,
        ] {
            assert!(
                create_quick_voice_bytes(&embedding, &source_hash, frames, true)
                    .unwrap_err()
                    .contains("source_frames")
            );
        }
        for frames in [385.0, 1_440_000.0] {
            let bytes = create_quick_voice_bytes(&embedding, &source_hash, frames, false).unwrap();
            let pack = parse_voice_pack(&bytes).unwrap();
            assert_eq!(pack.provenance.source_frames, Some(frames as u64));
            assert!(!pack.consent.attested);
        }
        for hash in [
            "".to_owned(),
            "a".repeat(63),
            "AB".repeat(32),
            "g".repeat(64),
        ] {
            assert!(
                create_quick_voice_bytes(&embedding, &hash, 72_000.0, true)
                    .unwrap_err()
                    .contains("source_audio_sha256")
            );
        }
        assert!(
            create_quick_voice_bytes(&embedding[..1_023], &source_hash, 72_000.0, true).is_err()
        );
        for non_finite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut invalid = embedding.clone();
            invalid[11] = non_finite;
            assert!(create_quick_voice_bytes(&invalid, &source_hash, 72_000.0, true).is_err());
        }
    }

    #[test]
    fn browser_profile_export_preserves_private_icl_and_original_recipe() {
        let mut original = imported_pack(true);
        original.profile = VoiceProfile::Portable;
        original.reference_audio = Some(vec![0x42; 8_192]);
        original.provenance.source_audio_sha256 = Some("a".repeat(64));
        original.provenance.source_frames = Some(24_000);
        original.provenance.engine = "original enrollment engine".to_owned();
        let bytes = serialize_voice_pack(&original).unwrap();
        assert_eq!(&bytes[8..12], &1_u32.to_le_bytes());
        for (name, profile) in [
            ("private", VoiceProfile::Private),
            ("minimal", VoiceProfile::Minimal),
        ] {
            let exported = export_voice_profile_bytes(&bytes, name).unwrap();
            let pack = parse_voice_pack(&exported).unwrap();
            assert_eq!(&exported[8..12], &1_u32.to_le_bytes());
            assert_eq!(pack.profile, profile);
            assert_eq!(pack.embedding, original.embedding);
            assert_eq!(pack.consent, original.consent);
            assert_eq!(pack.provenance, original.provenance);
            assert!(pack.reference_audio.is_none());
            assert!(!pack.section_digests.contains_key("reference_audio"));
            if profile == VoiceProfile::Private {
                assert_eq!(pack.language, original.language);
                assert_eq!(pack.transcript, original.transcript);
                assert_eq!(pack.codec_codes, original.codec_codes);
            } else {
                assert!(pack.transcript.is_none());
                assert!(pack.codec_codes.is_none());
                assert!(pack.language.is_none());
            }
            assert_eq!(
                exported,
                serialize_voice_pack(&original.clone().into_profile(profile).unwrap()).unwrap()
            );
            assert_eq!(
                export_voice_profile_bytes(&exported, name).unwrap(),
                exported
            );
        }
        assert_eq!(bytes, serialize_voice_pack(&original).unwrap());
        assert_eq!(
            parse_voice_pack(&bytes).unwrap().reference_audio,
            original.reference_audio
        );
    }

    #[test]
    fn browser_profile_export_removes_all_mean_member_recordings() {
        let members = [0.25, 0.75]
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                let mut member = imported_pack(false);
                member.profile = VoiceProfile::Portable;
                member.reference_audio = Some(vec![index as u8; 256]);
                member.embedding.fill(value);
                member.provenance.source_audio_sha256 = Some(format!("{index:064x}"));
                member
            })
            .collect();
        let original = VoicePack::from_mean_members(members).unwrap();
        let bytes = serialize_voice_pack(&original).unwrap();
        for (name, profile) in [
            ("private", VoiceProfile::Private),
            ("minimal", VoiceProfile::Minimal),
        ] {
            let exported = export_voice_profile_bytes(&bytes, name).unwrap();
            let pack = parse_voice_pack(&exported).unwrap();
            assert_eq!(&exported[8..12], &2_u32.to_le_bytes());
            assert_eq!(pack.profile, profile);
            assert_eq!(pack.embedding, original.embedding);
            assert_eq!(pack.consent, original.consent);
            assert_eq!(pack.provenance, original.provenance);
            assert_eq!(pack.mean_members.len(), original.mean_members.len());
            for (member, source) in pack.mean_members.iter().zip(&original.mean_members) {
                assert_eq!(member.profile, profile);
                assert!(member.reference_audio.is_none());
                assert!(!member.section_digests.contains_key("reference_audio"));
                assert_eq!(member.embedding, source.embedding);
                assert_eq!(member.provenance, source.provenance);
                assert_eq!(member.consent, source.consent);
            }
            assert_eq!(
                exported,
                serialize_voice_pack(&original.clone().into_profile(profile).unwrap()).unwrap()
            );
            assert_eq!(
                export_voice_profile_bytes(&exported, name).unwrap(),
                exported
            );
        }
        assert_eq!(bytes, serialize_voice_pack(&original).unwrap());
    }

    #[test]
    fn browser_profile_export_rejects_bad_inputs_before_publishing_bytes() {
        let bytes = serialize_voice_pack(&imported_pack(true)).unwrap();
        for profile in ["", "portable", "original", "PRIVATE"] {
            assert!(
                export_voice_profile_bytes(&bytes, profile)
                    .unwrap_err()
                    .contains("profile")
            );
        }
        for bytes in [
            Vec::new(),
            vec![0; ftts_artifacts::voice::EMBEDDING_BYTES],
            vec![0; MAX_VOICE_FILE_BYTES + 1],
        ] {
            assert!(export_voice_profile_bytes(&bytes, "private").is_err());
        }
        let mut corrupt = bytes.clone();
        *corrupt.last_mut().unwrap() ^= 1;
        assert!(
            export_voice_profile_bytes(&corrupt, "minimal")
                .unwrap_err()
                .contains("corrupt")
        );
        let mut portable = imported_pack(true);
        portable.profile = VoiceProfile::Portable;
        portable.reference_audio = Some(vec![0x42; 256]);
        let mut corrupt_recording = serialize_voice_pack(&portable).unwrap();
        *corrupt_recording.last_mut().unwrap() ^= 1;
        for profile in ["private", "minimal"] {
            assert!(
                export_voice_profile_bytes(&corrupt_recording, profile)
                    .unwrap_err()
                    .contains("corrupt"),
                "even a recording being removed must pass native verification"
            );
        }
        let mut future = bytes;
        future[8..12].copy_from_slice(&3_u32.to_le_bytes());
        assert!(
            export_voice_profile_bytes(&future, "private")
                .unwrap_err()
                .contains("version")
        );
    }
}

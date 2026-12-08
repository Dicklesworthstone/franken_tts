//! The optional v2 section stores the complete single-reference QUICK packs in
//! contribution order. Each record is a little-endian u32 size and that many
//! v1 bytes; member profiles and source identities are checked before use.

use super::{
    EMBEDDING_BYTES, FtVoiceError, Provenance, SPEAKER_EMBEDDING_LEN, VOICE_MAGIC, VoicePack,
    read_voice_pack, serialize_voice_pack,
};

const MAX_MEMBERS: usize = 3;
// More than the maximum 30 s mono f32 24 kHz audition recording, with room
// for its recipe. Bound the aggregate before hashing or allocating members.
const MAX_MEMBER_BYTES: usize = 4 * 1024 * 1024;
pub(super) const MAX_PAYLOAD_BYTES: usize = MAX_MEMBERS * (MAX_MEMBER_BYTES + 4);

fn invalid(reason: impl Into<String>) -> FtVoiceError {
    FtVoiceError::Field {
        path: "mean_members".into(),
        expected: reason.into(),
    }
}

/// Component-wise equal-weight mean, summed in f64 in the supplied order.
/// A cancelled-to-zero vector cannot condition speech.
pub fn mean_embedding(vectors: &[&[f32]], width: usize) -> Result<Vec<f32>, &'static str> {
    if !(2..=MAX_MEMBERS).contains(&vectors.len()) {
        return Err("expected one selected embedding from each of two or three sources");
    }
    let mut sums = vec![0.0_f64; width];
    for &vector in vectors {
        if vector.len() != width
            || vector.iter().any(|v| !v.is_finite())
            || vector.iter().all(|&v| v == 0.0)
        {
            return Err("invalid source embedding for mean comparison");
        }
        for (sum, &value) in sums.iter_mut().zip(vector) {
            *sum += f64::from(value);
        }
    }
    let mean: Vec<_> = sums
        .into_iter()
        .map(|sum| (sum / vectors.len() as f64) as f32)
        .collect();
    if mean.iter().all(|&v| v == 0.0) {
        return Err("mean speaker embedding has zero norm");
    }
    Ok(mean)
}

impl VoicePack {
    /// Build an experimental QUICK conditioning voice and preserve the exact
    /// individual recipes for inspection and independent reuse.
    pub fn from_mean_members(members: Vec<Self>) -> Result<Self, FtVoiceError> {
        let embedding = member_mean(&members)?;
        let first = &members[0];
        Ok(Self {
            profile: first.profile,
            consent: first.consent,
            language: None,
            transcript: None,
            speech_regions: Vec::new(),
            diagnostics: None,
            preprocessing: None,
            provenance: Provenance {
                engine: first.provenance.engine.clone(),
                ..Provenance::default()
            },
            embedding,
            codec_codes: None,
            reference_audio: None,
            mean_members: members,
            section_digests: Default::default(),
        })
    }
}

fn member_mean(members: &[VoicePack]) -> Result<Vec<f32>, FtVoiceError> {
    if !(2..=MAX_MEMBERS).contains(&members.len()) {
        return Err(invalid("two or three single-reference QUICK packs"));
    }
    for (index, member) in members.iter().enumerate() {
        if !member.mean_members.is_empty()
            || member.codec_codes.is_some()
            || member.transcript.is_some()
        {
            return Err(invalid("single-reference QUICK packs"));
        }
        if member.profile != members[0].profile || member.consent != members[0].consent {
            return Err(invalid(
                "the same privacy profile and consent record on every member",
            ));
        }
        let source = member
            .provenance
            .source_audio_sha256
            .as_deref()
            .unwrap_or_default();
        if source.len() != 64
            || !source
                .bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
            || members[..index]
                .iter()
                .any(|other| other.provenance.source_audio_sha256.as_deref() == Some(source))
        {
            return Err(invalid(
                "a distinct lowercase SHA-256 recording digest on each member",
            ));
        }
    }
    let vectors: Vec<_> = members
        .iter()
        .map(|pack| pack.embedding.as_slice())
        .collect();
    mean_embedding(&vectors, SPEAKER_EMBEDDING_LEN).map_err(invalid)
}

pub(super) fn validate(pack: &VoicePack) -> Result<(), FtVoiceError> {
    let mean = member_mean(&pack.mean_members)?;
    let first = &pack.mean_members[0];
    if pack.profile != first.profile || pack.consent != first.consent {
        return Err(invalid(
            "aggregate consent and privacy matching every member",
        ));
    }
    if pack.transcript.is_some()
        || pack.codec_codes.is_some()
        || pack.reference_audio.is_some()
        || pack.preprocessing.is_some()
        || pack.diagnostics.is_some()
        || !pack.speech_regions.is_empty()
        || pack.provenance.source_audio_sha256.is_some()
        || pack.provenance.source_frames.is_some()
    {
        return Err(invalid(
            "a QUICK aggregate with source-specific fields on the individual members",
        ));
    }
    if pack.embedding.len() != mean.len()
        || pack
            .embedding
            .iter()
            .zip(mean)
            .any(|(a, b)| a.to_bits() != b.to_bits())
    {
        return Err(invalid(
            "an aggregate embedding equal to the ordered mean of its members",
        ));
    }
    Ok(())
}

pub(super) fn encode(pack: &VoicePack) -> Result<Vec<u8>, FtVoiceError> {
    validate(pack)?;
    let mut payload = Vec::new();
    for member in &pack.mean_members {
        if member
            .reference_audio
            .as_ref()
            .is_some_and(|audio| audio.len() > MAX_MEMBER_BYTES)
        {
            return Err(invalid("at most 4 MiB per member pack"));
        }
        let bytes = serialize_voice_pack(member)?;
        if bytes.len() > MAX_MEMBER_BYTES {
            return Err(invalid("at most 4 MiB per member pack"));
        }
        payload.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        payload.extend_from_slice(&bytes);
    }
    Ok(payload)
}

pub(super) fn decode(
    mut bytes: &[u8],
    retain_recordings: bool,
) -> Result<Vec<VoicePack>, FtVoiceError> {
    let mut members = Vec::new();
    while !bytes.is_empty() {
        if members.len() >= MAX_MEMBERS {
            return Err(invalid("at most three members"));
        }
        let (size, rest) = bytes
            .split_first_chunk::<4>()
            .ok_or_else(|| invalid("a complete member size"))?;
        let len = u32::from_le_bytes(*size) as usize;
        if !(EMBEDDING_BYTES..=MAX_MEMBER_BYTES).contains(&len) {
            return Err(invalid("a member pack of at most 4 MiB"));
        }
        let (member, remaining) = rest
            .split_at_checked(len)
            .ok_or_else(|| invalid("a complete member pack"))?;
        if !member.starts_with(VOICE_MAGIC) || member[8..12] != 1u32.to_le_bytes() {
            return Err(invalid("a version 1 single-reference pack in each record"));
        }
        members.push(read_voice_pack(member, retain_recordings)?);
        bytes = remaining;
    }
    Ok(members)
}

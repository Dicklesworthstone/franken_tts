//! Opt-in `say` generation receipts. Separate v1 schema; robot NDJSON stays unchanged.
//! No text, reference transcript, absolute paths, or environment dump is persisted.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use ftts_artifacts::sha256::{hex_digest, hex_digest_file};
use ftts_core::UtteranceStart;
use ftts_model_qwen::sampler::{self, SamplingMode};
use serde_json::{Value, json};

use crate::FttsError;
use crate::synth::{ModelBundle, SynthesizedAudio, VoiceConditioning};

pub(crate) struct GenerationTrace {
    path: PathBuf,
    receipt: Value,
}

fn hash_file(path: &Path) -> Result<String, FttsError> {
    hex_digest_file(path)
        .map_err(|error| FttsError::Input(format!("cannot hash generation artifact: {error}")))
}

fn voice_identity(voice: &VoiceConditioning) -> Value {
    let embedding: Vec<u8> = voice
        .embedding()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut identity = json!({"embedding_sha256": hex_digest(&embedding)});
    match voice {
        VoiceConditioning::XVector(_) => identity["route"] = json!("xvector"),
        VoiceConditioning::Icl {
            transcript,
            codec_codes,
            ..
        } => {
            let codes: Vec<u8> = codec_codes.iter().flat_map(|v| v.to_le_bytes()).collect();
            identity["route"] = json!("icl");
            identity["reference_transcript_sha256"] = json!(hex_digest(transcript.as_bytes()));
            identity["reference_codec_sha256"] = json!(hex_digest(&codes));
            identity["reference_codec_frames"] = json!(codec_codes.len() / 16);
        }
    }
    identity
}

impl GenerationTrace {
    pub(crate) fn with_document(mut self, mut document: Value, normalize: &str) -> Self {
        document["normalize"] = json!(normalize);
        self.receipt["document"] = document;
        self
    }

    /// A mixed recording needs one source fingerprint per cast entry and the ordered
    /// chunk assignments. Preset names and "default" are the only public labels.
    pub(crate) fn record_cast<'a>(
        &mut self,
        sources: impl Iterator<Item = (&'a str, &'a Path, &'a VoiceConditioning)>,
        assignments: impl Iterator<Item = &'a str>,
    ) -> Result<(), FttsError> {
        let mut voices = serde_json::Map::new();
        for (name, path, conditioning) in sources {
            let mut identity = voice_identity(conditioning);
            identity["source_sha256"] = json!(hash_file(path)?);
            voices.insert(name.into(), identity);
        }
        self.receipt["assets"]["voice_source_sha256"] = Value::Null;
        self.receipt["voice"] = json!({"route": "document_cast", "voices": voices});
        self.receipt["document"]["chunk_voices"] = json!(assignments.collect::<Vec<_>>());
        Ok(())
    }

    pub(crate) fn prepare(
        directory: &Path,
        run_id: &str,
        requested_seed: Option<u64>,
        bundle: &ModelBundle,
        voice_path: &Path,
        voice: &VoiceConditioning,
    ) -> Result<Self, FttsError> {
        fs::create_dir_all(directory)
            .map_err(|error| FttsError::Input(format!("cannot create trace directory: {error}")))?;
        let main = bundle.canonical_main.as_ref().unwrap_or(&bundle.main);
        let mut assets = json!({
            "talker_sha256": hash_file(main)?,
            "talker_format": if bundle.canonical_main.is_some() { "fttsq" } else { "safetensors" },
            "codec_sha256": hash_file(&bundle.codec)?,
            "voice_source_sha256": hash_file(voice_path)?,
        });
        for name in ["vocab.json", "merges.txt", "tokenizer_config.json"] {
            assets[name] = json!({"sha256": hash_file(&bundle.root.join(name))?});
        }
        let executable = std::env::current_exe()
            .map_err(|error| FttsError::Input(format!("cannot resolve executable: {error}")))?;
        Ok(Self {
            path: directory.join(format!("{run_id}.generation.json")),
            receipt: json!({
                "schema": "ftts.generation", "schema_version": 1, "run_id": run_id,
                "producer": {"version": env!("CARGO_PKG_VERSION"),
                    "executable_sha256": hash_file(&executable)?,
                    "arch": std::env::consts::ARCH, "os": std::env::consts::OS},
                "requested": {"seed": requested_seed},
                "assets": assets, "voice": voice_identity(voice),
                "execution": "inline", "state": "prepared",
                "claim": "generation provenance only; EOS does not prove text accuracy or voice acceptance"
            }),
        })
    }

    pub(crate) fn finish(self, audio: &SynthesizedAudio, samples: u64) -> Result<(), FttsError> {
        self.finish_output(audio, samples, None, ftts_core::audio::SAMPLE_RATE_HZ)
    }

    /// Record the actual encoded output clock. `samples` excludes terminal packet
    /// padding; model frame counts and generation provenance retain their native units.
    pub(crate) fn finish_encoded(
        self,
        audio: &SynthesizedAudio,
        samples: u64,
        format: &str,
        sample_rate_hz: u32,
    ) -> Result<(), FttsError> {
        self.finish_output(audio, samples, Some(format), sample_rate_hz)
    }

    fn finish_output(
        mut self,
        audio: &SynthesizedAudio,
        samples: u64,
        format: Option<&str>,
        sample_rate_hz: u32,
    ) -> Result<(), FttsError> {
        self.receipt["effective"] = effective(audio);
        // A document summary begins with the first chunk. In a multilingual
        // recording that chunk's prompt language cannot describe the entire output.
        if self.receipt["document"]["language_chunk_counts"]
            .as_object()
            .is_some_and(|languages| languages.len() > 1)
        {
            self.receipt["effective"]["language"] = Value::Null;
        }
        self.receipt["state"] = json!(if audio.stop_reason.is_clean_completion() {
            "completed"
        } else {
            "truncated"
        });
        self.receipt["output"] = json!({"frames": audio.frames, "samples": samples,
            "sample_rate": sample_rate_hz,
            "stop_reason": audio.stop_reason.as_str(), "frame_limit": audio.frame_limit});
        if let Some(format) = format {
            self.receipt["output"]["format"] = json!(format);
        }
        // A unique run-id file is never overwritten, including on an accidental replay.
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&self.path)
            .map_err(|error| {
                FttsError::Input(format!("cannot create generation receipt: {error}"))
            })?;
        serde_json::to_writer_pretty(&mut file, &self.receipt).map_err(|error| {
            FttsError::Generic(format!("cannot serialize generation receipt: {error}"))
        })?;
        file.write_all(b"\n")
            .and_then(|()| file.sync_all())
            .map_err(|error| FttsError::Input(format!("cannot finish generation receipt: {error}")))
    }
}

fn effective(audio: &SynthesizedAudio) -> Value {
    let normalization = audio.normalization.as_ref().map(|summary| {
        json!({
            "mode": match summary.mode {
                ftts_core::NormalizationMode::Verbatim => "verbatim",
                ftts_core::NormalizationMode::Conservative => "conservative",
                ftts_core::NormalizationMode::LocaleAware => "locale-aware",
            },
            "unicode_version": summary.unicode_version,
            "rules": summary.rules, "change_count": summary.change_count,
        })
    });
    json!({
        "language": audio.language.as_str(),
        "math_mode": crate::MathMode::active().as_str(),
        "seed": audio.seed,
        "sampling": {"mode": match audio.sampling_mode {
            SamplingMode::Production => "production", SamplingMode::CanonicalGreedy => "canonical_greedy" },
            "temperature": sampler::TEMPERATURE, "top_k": sampler::TOP_K, "top_p": 1.0,
            "talker_repetition_penalty": sampler::REPETITION_PENALTY,
            "subtalker_sampled": audio.sampling_mode == SamplingMode::Production,
            "determinism_scope": "build + ISA + sampler version + seed"},
        "utterance_start": match audio.utterance_start {
            UtteranceStart::Fresh => "fresh", UtteranceStart::Continuation => "continuation" },
        "normalization": normalization,
        "prepared_token_count": audio.prepared_token_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conditioning_identity_changes_with_reference_without_exposing_transcript() {
        let quick = VoiceConditioning::XVector(vec![0.25]);
        let quality = VoiceConditioning::Icl {
            embedding: vec![0.25],
            transcript: "private reference sentence".into(),
            codec_codes: vec![7; 16],
        };
        let x = voice_identity(&quick);
        let icl = voice_identity(&quality);
        assert_eq!(x["embedding_sha256"], icl["embedding_sha256"]);
        assert_ne!(x["route"], icl["route"]);
        assert!(icl["reference_transcript_sha256"].as_str().unwrap().len() == 64);
        assert!(!icl.to_string().contains("private reference sentence"));
        assert!(!icl.to_string().contains("/Users/"));
    }

    #[test]
    fn public_conditioning_hashes_are_standard_sha256_of_original_bytes() {
        let identity = voice_identity(&VoiceConditioning::Icl {
            embedding: vec![0.25],
            transcript: "abc".to_owned(),
            codec_codes: vec![7; 16],
        });
        // Independent SHA256 vectors pin the public receipt contract: little-endian
        // f32 embedding bytes, UTF-8 transcript bytes, and little-endian u16 codes.
        assert_eq!(
            identity["embedding_sha256"],
            "75e253f50979177eba47b2d0805ad36038789108924514d2a761a70de057d16f"
        );
        assert_eq!(
            identity["reference_transcript_sha256"],
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            identity["reference_codec_sha256"],
            "8b6309400ef308d53bd07d0375534a6962a70142afc735c6d4174ef325cd58e0"
        );
    }

    #[test]
    fn capped_receipt_is_versioned_private_and_never_overwrites_evidence() {
        let path = std::env::temp_dir().join(format!(
            "ftts-trace-test-{}-{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let audio = SynthesizedAudio {
            language: ftts_core::SynthesisLanguage::French,
            stop_reason: ftts_core::admission::StopReason::FrameCapReached,
            frame_limit: 8,
            utterance_start: UtteranceStart::Fresh,
            normalization: Some(ftts_core::NormalizationTraceSummary {
                mode: ftts_core::NormalizationMode::Verbatim,
                unicode_version: "test".into(),
                rules: vec!["unicode_nfc".into()],
                change_count: 1,
            }),
            seed: 0,
            sampling_mode: SamplingMode::Production,
            frames: 8,
            prepared_token_count: 10,
            pcm: vec![],
            ttfa: None,
            ttfa_audible: None,
        };
        let receipt = json!({"schema": "ftts.generation", "schema_version": 1,
            "requested": {"seed": null}});
        GenerationTrace {
            path: path.clone(),
            receipt: receipt.clone(),
        }
        .finish(&audio, 100)
        .unwrap();
        let first = fs::read(&path).unwrap();
        let parsed: Value = serde_json::from_slice(&first).unwrap();
        assert_eq!(parsed["state"], "truncated");
        assert_eq!(parsed["requested"]["seed"], Value::Null);
        assert_eq!(parsed["effective"]["seed"], 0);
        assert_eq!(parsed["effective"]["language"], "french");
        assert_eq!(parsed["output"]["stop_reason"], "frame_cap_reached");
        assert_eq!(parsed["output"]["sample_rate"], 24_000);
        assert!(parsed["output"].get("format").is_none());
        assert_eq!(
            parsed["effective"]["normalization"]["rules"],
            json!(["unicode_nfc"])
        );
        assert!(
            GenerationTrace {
                path: path.clone(),
                receipt
            }
            .finish(&audio, 100)
            .is_err()
        );
        assert_eq!(fs::read(&path).unwrap(), first);
    }

    #[test]
    fn encoded_receipt_records_valid_output_samples_at_the_encoded_rate() {
        let path = std::env::temp_dir().join(format!(
            "ftts-encoded-trace-test-{}-{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let audio = SynthesizedAudio {
            language: ftts_core::SynthesisLanguage::English,
            stop_reason: ftts_core::admission::StopReason::EndOfSpeech,
            frame_limit: 4,
            utterance_start: UtteranceStart::Fresh,
            normalization: None,
            seed: 7,
            sampling_mode: SamplingMode::Production,
            frames: 1,
            prepared_token_count: 1,
            pcm: vec![],
            ttfa: None,
            ttfa_audible: None,
        };
        GenerationTrace {
            path: path.clone(),
            receipt: json!({"schema": "ftts.generation", "schema_version": 1}),
        }
        .finish_encoded(&audio, 637, "mulaw-8khz", 8_000)
        .unwrap();
        let parsed: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(parsed["state"], "completed");
        assert_eq!(parsed["effective"]["seed"], 7);
        assert_eq!(
            parsed["output"],
            json!({
                "format": "mulaw-8khz", "sample_rate": 8_000, "samples": 637,
                "frames": 1, "stop_reason": "end_of_speech", "frame_limit": 4,
            }),
            "the receipt counts valid 8 kHz samples, not 24 kHz source samples or 640 padded bytes",
        );
    }
}

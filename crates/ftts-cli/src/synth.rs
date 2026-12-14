//! The `ftts say` synthesis path: text in, 24 kHz PCM out.
//!
//! This module is where the CLI stops describing the pipeline and runs it. It resolves a
//! checkpoint bundle, hydrates the talker and the codec, tokenizes and wraps the text, derives the
//! prompt header, drives [`TtsEngine::synthesize`] over the real [`QwenGenerator`], and hands the
//! generated codes to the codec decoder. What comes back is `f32` samples; the WAV writing lives
//! in `ftts-core::audio` and the sink policy in [`crate::AudioOutput`].
//!
//! # Why the text is prepared before the engine runs
//!
//! [`TtsEngine::synthesize`] owns text preparation, and normally that is where tokenization
//! happens. Here it happens once, up front, and the engine is handed a preparer that returns that
//! exact result. The reason is the cold text embedding: it is `[151936, 2048]`, and materializing
//! it whole to serve a fifteen-token utterance would cost 1.24 GB. The gather needs the token ids,
//! the generator needs the gathered table, and the generator must exist before `synthesize` is
//! called — so the ids have to be known first. The engine still receives, verbatim, the
//! `PreparedText` a fresh call would have produced; nothing is skipped, only ordered.
//!
//! # Speaker conditioning is derived, never invented
//!
//! An x-vector prompt conditions on a 1,024-wide speaker embedding. A voice source may be either
//! a precomputed raw vector (1,024 little-endian `f32`, 4,096 bytes) or reference audio decoded
//! through the pinned 24 kHz log-mel front end and ECAPA encoder. Neither path accepts a
//! fabricated vector.

mod live;
pub use live::{MAX_LIVE_TEXT_CHUNK_BYTES, QwenLiveContext, QwenLiveSession};

use crate::error::FttsError;
use ftts_core::audio::MAX_CODEC_PACKET_FRAMES;
use ftts_core::{
    CancellationToken, EngineError, FrameGenerator, GenerationError, NormalizationOptions,
    NormalizationTrace, PreparedText, PromptGeometry, SynthesisObserver, SynthesisRequest,
    TextPreparationError, TextPreparer, TtsEngine, UtteranceStart,
};
use ftts_model_qwen::checkpoint::{
    CheckpointError, CodecCheckpoint, TALKER_HIDDEN, TalkerCheckpoint, TextEmbeddingTable,
    XVectorPromptTemplate, clone_header_positions,
};
use ftts_model_qwen::generate::{
    Int8Route, QwenGenerator, QwenGeneratorConfig, ReferencePrompt, TalkerPromptPrefix,
    prepare_int8_route_with_micro_pack,
};
use ftts_model_qwen::microdecoder::MicrodecoderConfig;
use ftts_model_qwen::prompt::{CloneMode, HiddenState, PromptMode};
use ftts_model_qwen::sampler::SamplingMode;
use ftts_model_qwen::speaker::{
    Encoder as SpeakerEncoder, SPEAKER_SAMPLE_RATE_HZ, log_mel_from_24khz_pcm,
};
use ftts_model_qwen::talker::TalkerConfig;
use ftts_model_qwen::tokenizer::{QwenTokenizer, TokenizerFiles};
use std::cell::Cell;
use std::fs;
use std::fs::OpenOptions;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use symphonia::default::{get_codecs, get_probe};

/// Bytes in a speaker-vector file: 1,024 little-endian `f32`.
pub const SPEAKER_VECTOR_BYTES: usize = TALKER_HIDDEN * 4;

const CANONICAL_MODEL_BASENAME: &str = "qwen3-tts-12hz-0.6b-base.fttsq";

fn checkpoint_error(error: CheckpointError) -> FttsError {
    match error {
        CheckpointError::Interrupted(error) => engine_error(error),
        other => FttsError::ArtifactFormat(other.to_string()),
    }
}

/// Turns a scoped worker panic into the same typed error channel as every other
/// hydration/synthesis failure. A panic is still an internal bug, but a caller-side
/// `expect` used to discard the actionable worker identity and manufacture a second
/// panic in unwind-capable builds. Production builds retain the workspace's explicit
/// `panic = "abort"` policy; this helper does not pretend to catch an abort.
fn worker_panic_error(worker: &str, payload: Box<dyn std::any::Any + Send + 'static>) -> FttsError {
    let detail = payload
        .downcast_ref::<&str>()
        .map(|message| (*message).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic payload".to_owned());
    FttsError::Generic(format!("{worker} panicked: {detail}"))
}

/// The model resources `ftts say` needs, located relative to one model path.
#[derive(Clone, Debug)]
pub struct ModelBundle {
    /// Directory holding the artifact sidecars and tokenizer files.
    pub root: PathBuf,
    /// The raw main checkpoint, retained for enrollment-only components that have not yet gained
    /// a canonical-artifact accessor.
    pub main: PathBuf,
    /// The portable main-weight artifact selected for synthesis, when present.
    pub canonical_main: Option<PathBuf>,
    /// The codec checkpoint: embedded in the main artifact, a canonical sidecar, or safetensors.
    pub codec: PathBuf,
}

impl ModelBundle {
    /// Resolve a bundle from `--model`, which may name the directory, a `.fttsq`, or
    /// a raw safetensors checkpoint. An explicit file is always the file loaded;
    /// only directory requests choose the preferred canonical/default filename.
    ///
    /// # Errors
    ///
    /// [`FttsError::ModelNotFound`] naming the exact missing file, so a partial download is
    /// diagnosable without guessing which resource is absent.
    pub fn resolve(model: &Path) -> Result<Self, FttsError> {
        let mut bundle = Self::resolve_for_enrollment(model)?;
        bundle.codec = select_codec_source(
            &bundle.root,
            bundle.canonical_main.as_deref(),
            ftts_artifacts::fttsq::AccessClass::HotCodecDecoder,
        );
        for (label, path) in [
            ("codec checkpoint", &bundle.codec),
            ("tokenizer vocabulary", &bundle.root.join("vocab.json")),
            ("tokenizer merges", &bundle.root.join("merges.txt")),
            (
                "tokenizer config",
                &bundle.root.join("tokenizer_config.json"),
            ),
        ] {
            if !path.is_file() {
                return Err(FttsError::ModelNotFound(format!(
                    "{label} is missing at {}; `ftts say` needs a complete model directory \
                     ({CANONICAL_MODEL_BASENAME} or model.safetensors, \
                     embedded codec or speech_tokenizer/model.fttsq or speech_tokenizer/model.safetensors, \
                     vocab.json, merges.txt, tokenizer_config.json)",
                    path.display()
                )));
            }
        }
        Ok(bundle)
    }

    /// Locate the speaker weights without requiring synthesis tokenizer files or a codec.
    /// QUALITY callers must also check the codec after resolving the conditioning mode.
    pub(crate) fn resolve_for_enrollment(model: &Path) -> Result<Self, FttsError> {
        let is_directory = model.is_dir();
        if !is_directory && !model.is_file() {
            return Err(FttsError::ModelNotFound(format!(
                "requested model {} does not exist or is not a regular file or directory; \
                 pass an existing model directory, .fttsq artifact, or safetensors checkpoint",
                model.display()
            )));
        }
        let root = if is_directory {
            model.to_path_buf()
        } else {
            model
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf()
        };
        let canonical_main = if is_directory {
            let canonical = root.join(CANONICAL_MODEL_BASENAME);
            if canonical.is_file() {
                Some(canonical)
            } else {
                None
            }
        } else if model.extension().and_then(|extension| extension.to_str()) == Some("fttsq") {
            Some(model.to_path_buf())
        } else {
            None
        };
        let main = if !is_directory && canonical_main.is_none() {
            model.to_path_buf()
        } else {
            root.join("model.safetensors")
        };
        let selected_main = canonical_main.as_deref().unwrap_or(&main);
        if !selected_main.is_file() {
            return Err(FttsError::ModelNotFound(format!(
                "model weights are missing at {}; supply {CANONICAL_MODEL_BASENAME}, model.safetensors or an explicit checkpoint",
                selected_main.display()
            )));
        }
        let codec = select_codec_source(
            &root,
            canonical_main.as_deref(),
            ftts_artifacts::fttsq::AccessClass::EnrollmentCodecEncoder,
        );
        Ok(Self {
            root,
            main,
            canonical_main,
            codec,
        })
    }

    pub(crate) fn require_enrollment_codec(&self) -> Result<(), FttsError> {
        if self.codec.is_file() {
            return Ok(());
        }
        Err(FttsError::ModelNotFound(format!(
            "QUALITY enrollment requires speech encoder weights at {}; supply the codec checkpoint or explicitly choose --mode quick",
            self.codec.display()
        )))
    }

    pub(crate) fn load_speech_encoder(
        &self,
    ) -> Result<ftts_model_qwen::speech_encoder::SpeechEncoder, CheckpointError> {
        if self
            .codec
            .extension()
            .and_then(|extension| extension.to_str())
            == Some("fttsq")
        {
            ftts_model_qwen::speech_encoder::SpeechEncoder::load_fttsq(&self.codec)
        } else {
            ftts_model_qwen::speech_encoder::SpeechEncoder::load(&self.codec)
        }
    }

    /// Extract the identity codes from the same cleaned samples as the speaker embedding.
    /// An integrated source can lend the verified mapping already used for the speaker.
    pub(crate) fn encode_reference_codes(
        &self,
        pcm: &[f32],
        mapped: Option<&ftts_artifacts::fttsq::MappedFttsq>,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<Vec<u32>, FttsError> {
        checkpoint().map_err(engine_error)?;
        let encoder = match mapped {
            Some(artifact) => ftts_model_qwen::speech_encoder::SpeechEncoder::load_fttsq_mapped(
                artifact,
                &self.codec,
            ),
            None => self.load_speech_encoder(),
        }
        .map_err(|error| {
            FttsError::Input(format!(
                "quality-mode enrollment could not load the codec encoder at {}: {error}",
                self.codec.display()
            ))
        })?;
        encoder
            .encode_24khz_pcm_with_checkpoint(pcm, checkpoint)
            .map_err(engine_error)
    }

    /// The resident protocol selects only a directory, so it cannot represent an
    /// alternative checkpoint in that directory. Such requests must run inline.
    pub(crate) fn uses_directory_default(&self) -> bool {
        let Ok(default) = Self::resolve(&self.root) else {
            return false;
        };
        // The path also selects the parser. A symlink to the same bytes with a
        // different extension must not switch between safetensors and .fttsq.
        if self.canonical_main.is_some() != default.canonical_main.is_some() {
            return false;
        }
        let selected = self.canonical_main.as_deref().unwrap_or(&self.main);
        let default_selected = default.canonical_main.as_deref().unwrap_or(&default.main);
        match (
            fs::canonicalize(selected),
            fs::canonicalize(default_selected),
        ) {
            (Ok(selected), Ok(default_selected)) => selected == default_selected,
            _ => false,
        }
    }
}

/// Directory metadata selects the codec source without hashing gigabytes during path resolution.
/// This is only a hint: both loaders verify the selected artifact's section digests before using
/// any weights. Invalid main artifacts are still selected as the main model and fail at hydration.
fn canonical_codec_presence(
    path: &Path,
    class: ftts_artifacts::fttsq::AccessClass,
) -> Option<bool> {
    let mapping = ftts_kernels::mmap::MappedFile::open(path).ok()?;
    let reader = ftts_artifacts::fttsq::FttsqReader::parse_directory(mapping.as_slice()).ok()?;
    Some(
        reader
            .sections()
            .iter()
            .any(|section| section.access_class == class),
    )
}

fn select_codec_source(
    root: &Path,
    canonical_main: Option<&Path>,
    class: ftts_artifacts::fttsq::AccessClass,
) -> PathBuf {
    if let Some(path) =
        canonical_main.filter(|path| canonical_codec_presence(path, class) == Some(true))
    {
        return path.to_path_buf();
    }
    let canonical_codec = root.join("speech_tokenizer/model.fttsq");
    let raw_codec = root.join("speech_tokenizer/model.safetensors");
    // A valid sidecar may contain only one direction. When both formats exist,
    // use the raw checkpoint for the other direction. An unreadable canonical
    // directory still goes to the normal artifact loader for an explicit error.
    if canonical_codec.is_file()
        && (!raw_codec.is_file()
            || canonical_codec_presence(&canonical_codec, class) != Some(false))
    {
        canonical_codec
    } else {
        raw_codec
    }
}

/// Every weight and table one `say` needs, hydrated once.
pub struct LoadedModel {
    /// Process-local identity for plans that borrow precomputed values derived from this exact
    /// hydration. A monotonic token remains stable if `LoadedModel` itself moves, unlike its
    /// address, and prevents a public prepared plan from being mixed with another model load.
    identity: u64,
    bundle: ModelBundle,
    talker: TalkerCheckpoint,
    codec: CodecCheckpoint,
    tokenizer: QwenTokenizer,
    /// The checkpoint's own digest-verified mapping of the canonical artifact, shared so the
    /// int8 route hydrates its Q8 tables from it (proven byte-identical to requantizing the
    /// widened f32 copies, scales included). Never re-opened: every `MappedFttsq::open`
    /// re-verifies the whole artifact's digests, ~1.3 GB of hashing.
    artifact: Option<std::sync::Arc<ftts_artifacts::fttsq::MappedFttsq>>,
    /// The fused int8 route, built once per loaded model and lent to every utterance after.
    ///
    /// Building the route is a ~0.46 GB Q8 copy of the hot weights (~146 ms measured); doing it
    /// per utterance taxed every warm synthesis — exactly what the wasm engine fixed by caching
    /// `hydrated.int8` across presses. `None` inside the lock means "the optimized route is off
    /// for this process" (`FTTS_INT8=0`), cached so the env is read once rather than re-litigated
    /// per utterance. The route borrows nothing from the artifact once built, so it outlives any
    /// one generator. Cold one-shot runs build it here exactly where they previously built it
    /// inside [`QwenGenerator::new_with_artifact`] — same inputs, same bytes, same total work.
    int8_route: std::sync::OnceLock<Option<std::sync::Arc<Int8Route>>>,
}

static NEXT_LOADED_MODEL_ID: AtomicU64 = AtomicU64::new(1);

static DIGEST_PROGRESS_USERS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
static DIGEST_PROGRESS_PERCENT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

struct DigestProgressGuard;

impl DigestProgressGuard {
    fn begin() -> Self {
        DIGEST_PROGRESS_PERCENT.store(0, std::sync::atomic::Ordering::Relaxed);
        DIGEST_PROGRESS_USERS.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Self
    }
}

impl Drop for DigestProgressGuard {
    fn drop(&mut self) {
        DIGEST_PROGRESS_USERS.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

impl LoadedModel {
    /// Hydrate the bundle. This reads gigabytes and is the slow step of a cold run.
    ///
    /// # Errors
    ///
    /// If any checkpoint or tokenizer file is unreadable or not the pinned model.
    pub fn load(bundle: &ModelBundle) -> Result<Self, FttsError> {
        Self::load_with_checkpoint(bundle, &|| Ok(()))
    }

    /// Load with caller-owned cancellation or deadline checks. Artifact hashing
    /// checks at most every MiB; hydration checks around individual tensors.
    /// The callback can run concurrently on loader workers and must be thread
    /// safe. All workers quiesce before an interrupted load returns.
    pub fn load_with_checkpoint(
        bundle: &ModelBundle,
        checkpoint: &(dyn Fn() -> Result<(), EngineError> + Sync),
    ) -> Result<Self, FttsError> {
        checkpoint().map_err(engine_error)?;
        let result = Self::load_inner(bundle, checkpoint);
        checkpoint().map_err(engine_error)?;
        result
    }

    /// Hydrate while showing the slow digest pass on a human console.
    ///
    /// Machine-facing callers must use [`Self::load`]: arbitrary status text on
    /// stderr corrupts the strict NDJSON error channel used by `say --robot`, raw
    /// streaming, pipes, and cancellation recovery.
    pub fn load_with_human_progress(bundle: &ModelBundle) -> Result<Self, FttsError> {
        Self::load_with_human_progress_and_checkpoint(bundle, &|| Ok(()))
    }

    /// Console progress with the same cooperative lifetime contract as
    /// [`Self::load_with_checkpoint`]. Machine-facing callers use that method.
    pub fn load_with_human_progress_and_checkpoint(
        bundle: &ModelBundle,
        checkpoint: &(dyn Fn() -> Result<(), EngineError> + Sync),
    ) -> Result<Self, FttsError> {
        let _progress = DigestProgressGuard::begin();
        Self::load_with_checkpoint(bundle, checkpoint)
    }

    fn load_inner(
        bundle: &ModelBundle,
        checkpoint: &(dyn Fn() -> Result<(), EngineError> + Sync),
    ) -> Result<Self, FttsError> {
        let check = || checkpoint().map_err(engine_error);
        // Digest verification over the multi-GB artifact is the longest silent
        // stretch of a cold run; under heavy ambient load it can run for many
        // minutes (bead frankentts-9dwj). Surface per-section progress on
        // stderr — throttled to 10% steps so a normal load prints one or two
        // lines and a contended one shows the run is alive.
        ftts_artifacts::fttsq::set_digest_progress_sink(Box::new(move |progress| {
            if progress.bytes_total == 0
                || DIGEST_PROGRESS_USERS.load(std::sync::atomic::Ordering::Acquire) == 0
            {
                return;
            }
            let pct = ((progress.bytes_done as f64 / progress.bytes_total as f64) * 100.0) as u8;
            let last = DIGEST_PROGRESS_PERCENT.load(std::sync::atomic::Ordering::Relaxed);
            if pct >= last + 10 || pct == 100 {
                eprintln!(
                    "[load] verifying artifact digests: {}% ({})",
                    pct, progress.section
                );
                DIGEST_PROGRESS_PERCENT.store(pct, std::sync::atomic::Ordering::Relaxed);
            }
        }));
        let read = |name: &str| -> Result<String, FttsError> {
            check()?;
            let path = bundle.root.join(name);
            let result = fs::read_to_string(&path).map_err(|error| {
                FttsError::ArtifactFormat(format!("cannot read {}: {error}", path.display()))
            });
            check()?;
            result
        };
        let vocab = read("vocab.json")?;
        let merges = read("merges.txt")?;
        let config = read("tokenizer_config.json")?;

        // An integrated artifact is verified once. Both hydrators borrow the same mapping, so a
        // pathname replacement cannot pair one talker with another artifact's codec.
        let shared_artifact = if bundle.canonical_main.as_deref() == Some(bundle.codec.as_path()) {
            Some(std::sync::Arc::new(
                ftts_artifacts::fttsq::MappedFttsq::open_with_checkpoint(&bundle.codec, &check)?,
            ))
        } else {
            None
        };

        // The three heavyweight hydrations are independent, so the codec checkpoint and the
        // tokenizer build overlap the talker load instead of queueing behind it. Each result is
        // computed exactly as it was serially; only wall time changes.
        let hydration = std::thread::scope(|scope| -> Result<_, FttsError> {
            let codec = scope.spawn(|| -> Result<_, FttsError> {
                check()?;
                if let Some(artifact) = shared_artifact.as_deref() {
                    CodecCheckpoint::load_fttsq_mapped_with_checkpoint(
                        artifact,
                        &bundle.codec,
                        checkpoint,
                    )
                    .map_err(checkpoint_error)
                } else if bundle
                    .codec
                    .extension()
                    .and_then(|extension| extension.to_str())
                    == Some("fttsq")
                {
                    let artifact = ftts_artifacts::fttsq::MappedFttsq::open_with_checkpoint(
                        &bundle.codec,
                        &check,
                    )?;
                    CodecCheckpoint::load_fttsq_mapped_with_checkpoint(
                        &artifact,
                        &bundle.codec,
                        checkpoint,
                    )
                    .map_err(checkpoint_error)
                } else {
                    CodecCheckpoint::load_with_checkpoint(&bundle.codec, checkpoint)
                        .map_err(checkpoint_error)
                }
            });
            let tokenizer = scope.spawn(|| -> Result<_, FttsError> {
                check()?;
                let result = QwenTokenizer::from_files_using_environment(TokenizerFiles {
                    vocab_json: &vocab,
                    merges_txt: &merges,
                    tokenizer_config_json: &config,
                })
                .map_err(|error| FttsError::ArtifactFormat(format!("tokenizer unusable: {error}")));
                check()?;
                result
            });
            let talker = (|| -> Result<_, FttsError> {
                check()?;
                match bundle.canonical_main.as_deref() {
                    // The elision mirrors the generator's own hydration decision for this process:
                    // stacks that will run artifact-native int8 skip their dead f32 projections
                    // (~2.5 GB of widening nobody reads).
                    Some(path) => {
                        let artifact = match &shared_artifact {
                            Some(artifact) => std::sync::Arc::clone(artifact),
                            None => std::sync::Arc::new(
                                ftts_artifacts::fttsq::MappedFttsq::open_with_checkpoint(
                                    path, &check,
                                )?,
                            ),
                        };
                        TalkerCheckpoint::load_fttsq_mapped_with_checkpoint(
                            artifact,
                            path,
                            ftts_model_qwen::generate::hot_elision_from_environment(),
                            checkpoint,
                        )
                        .map_err(checkpoint_error)
                    }
                    None => TalkerCheckpoint::load_with_checkpoint(&bundle.main, checkpoint)
                        .map_err(checkpoint_error),
                }
            })();
            Ok((
                talker,
                codec
                    .join()
                    .map_err(|payload| worker_panic_error("codec loader", payload))?,
                tokenizer
                    .join()
                    .map_err(|payload| worker_panic_error("tokenizer builder", payload))?,
            ))
        });
        check()?;
        let (talker, codec, tokenizer) = hydration?;
        let tokenizer = tokenizer?;
        let talker = talker?;
        // Shared, not re-opened: a second MappedFttsq::open would re-verify the whole artifact's
        // digests (~1.3 GB of hashing) for a mapping the checkpoint already carries.
        let artifact = talker.artifact().cloned();
        Ok(Self {
            identity: NEXT_LOADED_MODEL_ID.fetch_add(1, Ordering::Relaxed),
            bundle: bundle.clone(),
            talker,
            codec: codec?,
            tokenizer,
            artifact,
            // Runtime-input initializer (needs the hydrated weights + artifact), so OnceLock
            // rather than LazyLock per the project's lazy-cell rule.
            int8_route: std::sync::OnceLock::new(),
        })
    }

    /// The bundle from which this model was hydrated.
    #[must_use]
    pub fn bundle(&self) -> &ModelBundle {
        &self.bundle
    }

    /// Enroll a mono 24 kHz reference against this engine's weights. Canonical
    /// bundles reuse the verified talker mapping, including if its pathname has
    /// since been replaced. Speaker weights and features live only for this call.
    ///
    /// # Errors
    ///
    /// Propagates the same cleanup, feature and encoder errors as standalone enrollment.
    pub fn speaker_from_reference_pcm(
        &self,
        pcm: Vec<f32>,
        cleanup: ReferenceCleanup<'_>,
    ) -> Result<Vec<f32>, FttsError> {
        self.speaker_from_reference_pcm_with_checkpoint(pcm, cleanup, &|| Ok(()))
    }

    /// Enroll against this loaded model while checking the caller's cancellation
    /// or deadline between cleanup, feature extraction and speaker-encoder stages.
    /// The verified artifact mapping is reused exactly as in the ordinary entrypoint.
    /// An individual cleanup operation or kernel is not forcibly interrupted.
    /// A checkpoint after encoding also rejects a late result or racing backend error.
    pub fn speaker_from_reference_pcm_with_checkpoint(
        &self,
        pcm: Vec<f32>,
        cleanup: ReferenceCleanup<'_>,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<Vec<f32>, FttsError> {
        checkpoint().map_err(engine_error)?;
        let mut enrollment = ReferenceEnrollment::new(&self.bundle);
        enrollment.artifact = self.artifact.as_deref();
        let result = enrollment.encode_with_checkpoint(pcm, cleanup, checkpoint);
        checkpoint().map_err(engine_error)?;
        result.map(|(vector, _)| vector)
    }

    /// Enroll a transcript-backed native voice from a caller-selected mono 24 kHz reference.
    /// The caller checks the words against the recording and owns consent and persistence.
    /// The transcript is locally screened against voiced duration and retained verbatim.
    /// Both encoders consume the same cleaned interval. Speaker weights are released
    /// before loading the codec encoder, and a cancelled call never returns a partial voice.
    ///
    /// # Errors
    ///
    /// Rejects unusable references, unsuitable transcripts, missing encoder weights,
    /// cancellation, and incomplete identity features.
    pub fn icl_voice_from_reference_pcm(
        &self,
        pcm: Vec<f32>,
        transcript: &str,
        cleanup: ReferenceCleanup<'_>,
        cancellation: &CancellationToken,
    ) -> Result<VoiceConditioning, FttsError> {
        use ftts_artifacts::fttsq::AccessClass;
        use ftts_core::EnrollmentResult;

        let checkpoint = || cancellation.checkpoint();
        checkpoint().map_err(engine_error)?;
        let limits = ftts_model_qwen::enrollment::limits(true);
        let mut request = checked_icl_reference(pcm, transcript)?;

        // The loaded synthesis bundle may point at a decoder-only artifact. Look for
        // enrollment tensors in the verified mapping before choosing an encoder sidecar.
        let class = AccessClass::EnrollmentCodecEncoder;
        let integrated = self
            .artifact
            .as_deref()
            .zip(self.bundle.canonical_main.as_ref())
            .filter(|(artifact, _)| {
                artifact
                    .reader()
                    .sections()
                    .iter()
                    .any(|section| section.access_class == class)
            });
        let mut bundle = self.bundle.clone();
        let mapped_codec = if let Some((artifact, path)) = integrated {
            bundle.codec = path.clone();
            Some(artifact)
        } else {
            bundle.codec = select_codec_source(&bundle.root, None, class);
            bundle.require_enrollment_codec()?;
            None
        };
        let (embedding, cleaned) = {
            let mut enrollment = ReferenceEnrollment::new(&bundle);
            enrollment.artifact = self.artifact.as_deref();
            enrollment.encode_with_checkpoint(request.pcm, cleanup, &checkpoint)?
        };
        request.pcm = cleaned;
        let codes = bundle.encode_reference_codes(&request.pcm, mapped_codec, &checkpoint)?;
        let result = EnrollmentResult {
            embedding,
            codec_codes: Some(codes),
        };
        result.validate(&limits, &request).map_err(engine_error)?;
        checkpoint().map_err(engine_error)?;
        let codes = result.codec_codes.ok_or_else(|| {
            FttsError::Input("reference encoder omitted the ICL identity codes".to_owned())
        })?;
        let codec_codes = codes
            .into_iter()
            .map(|code| code as u16) // validated against the 2,048-entry vocabulary
            .collect();
        Ok(VoiceConditioning::Icl {
            embedding: result.embedding,
            codec_codes,
            transcript: transcript.to_owned(),
        })
    }

    /// Whether the fused int8 route has been built for this loaded model.
    ///
    /// Observability for warm-start receipts: a caller that sees this flip to true knows every
    /// later utterance borrows the prepared tables instead of rebuilding them (bead
    /// frankentts-wlvg), without reaching into the route itself.
    #[must_use]
    pub fn int8_route_ready(&self) -> bool {
        self.int8_route.get().is_some()
    }
}

/// Read a precomputed 1,024-wide speaker vector.
///
/// See the module docs on why this is a raw vector rather than a `.ftvoice` pack.
///
/// # Errors
///
/// [`FttsError::Input`] when the file is unreadable or is not exactly
/// [`SPEAKER_VECTOR_BYTES`] bytes — a truncated vector would otherwise be padded with silence and
/// change the voice in a way only listening could detect.
pub fn read_speaker_vector(path: &Path) -> Result<Vec<f32>, FttsError> {
    let bytes = fs::read(path).map_err(|error| {
        FttsError::Input(format!(
            "cannot read speaker vector {}: {error}",
            path.display()
        ))
    })?;
    if bytes.len() != SPEAKER_VECTOR_BYTES {
        return Err(FttsError::Input(format!(
            "speaker vector {} is {} bytes; `ftts say --voice` expects exactly {} \
             ({TALKER_HIDDEN} little-endian f32)",
            path.display(),
            bytes.len(),
            SPEAKER_VECTOR_BYTES
        )));
    }
    let vector: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|quad| f32::from_le_bytes(*quad))
        .collect();
    if let Some(index) = vector.iter().position(|value| !value.is_finite()) {
        return Err(FttsError::Input(format!(
            "speaker vector {} holds a non-finite value at index {index}; it would poison every \
             prefill position it is summed into",
            path.display()
        )));
    }
    Ok(vector)
}

/// Derive an x-vector from an enrolled raw vector or a real reference recording.
/// What a `--denoise` enrollment measured, so the CLI can report the effect rather than assert it.
#[derive(Clone, Copy, Debug)]
pub struct DenoiseReport {
    /// The engine that actually cleaned this recording.
    pub engine: &'static str,
    /// Pause floor of the decoded reference, before denoising.
    pub before_dbfs: f32,
    /// Pause floor after denoising.
    pub after_dbfs: f32,
}

/// Which reference-cleanup stages to run, and where each reports what it measured.
///
/// Both default to off. Every stage changes the enrolled identity, so none of them is applied on
/// a user's behalf — a lever that can alter who the clone sounds like is opted into by name.
#[derive(Default)]
pub struct ReferenceCleanup<'a> {
    /// Spectral-subtract the stationary noise floor.
    pub denoise: Option<&'a mut Option<DenoiseReport>>,
    /// Remove late reverberation.
    pub dereverb: Option<&'a mut Option<DereverbReport>>,
}

/// How one synthesis run conditions on a voice.
///
/// `say` resolves a `--voice` source to this enum BEFORE synthesis so an ICL-capable pack
/// takes its quality path instead of silently degrading to embedding-only conditioning
/// (bead frankentts-6hdc).
#[derive(Clone, Debug)]
pub enum VoiceConditioning {
    /// Embedding-only conditioning (legacy `.spk`, presets, cards, audio sources, and packs
    /// without an identity block).
    XVector(Vec<f32>),
    /// Transcript-backed ICL from a QUALITY-mode pack: verbatim transcript (wrapped +
    /// tokenized at synthesis time through the loaded tokenizer — OQ-10 §0.1 wrapper) plus
    /// the codec tokens cut from the same cleaned audio as the embedding.
    Icl {
        /// The pack's transcript, byte-for-byte.
        transcript: String,
        /// 16 codes per frame, from the pack's identity block.
        codec_codes: Vec<u16>,
        /// The x-vector from the same enrollment, included in the common prompt header
        /// alongside the reference continuation (pinned source `M:2101-2104`).
        embedding: Vec<f32>,
    },
}

impl VoiceConditioning {
    /// Load all synthesis conditioning from a portable voice artifact without a model.
    ///
    /// Transcript-backed identity remains ICL; no host should silently reduce a
    /// QUALITY pack to its embedding. Packs without the identity pair stay quick voices.
    ///
    /// # Errors
    ///
    /// Refuses malformed, corrupt, or unsupported packs through the shared artifact reader.
    pub fn from_voice_pack(bytes: &[u8]) -> Result<Self, FttsError> {
        let features = ftts_artifacts::voice::parse_voice_features(bytes)
            .map_err(|error| FttsError::Input(error.to_string()))?;
        Self::from_features(features)
    }

    fn from_features(features: ftts_artifacts::voice::VoiceFeatures) -> Result<Self, FttsError> {
        let Some(codes) = features.codec_codes else {
            // QUICK packs can carry an optional transcript as provenance.
            return Ok(Self::XVector(features.embedding));
        };
        let transcript = features
            .transcript
            .filter(|text| !text.trim().is_empty())
            .ok_or_else(|| {
                FttsError::ArtifactFormat(
                    "reference codec codes require a nonempty reference transcript".to_owned(),
                )
            })?;
        let groups = ftts_model_qwen::codec::CODEC_GROUPS;
        if codes.is_empty() || !codes.len().is_multiple_of(groups) {
            return Err(FttsError::ArtifactFormat(format!(
                "reference codes must contain complete, nonempty {groups}-code frames"
            )));
        }
        if codes.len() / groups >= ftts_core::admission::MAX_CONTEXT_TOKENS as usize {
            return Err(FttsError::BudgetTimeout(
                "reference codec frames exceed the model context limit".to_owned(),
            ));
        }
        // The verified artifact reader accepts only codebook values below 2,048.
        let codec_codes = codes.into_iter().map(|code| code as u16).collect();
        Ok(Self::Icl {
            transcript,
            codec_codes,
            embedding: features.embedding,
        })
    }

    /// Tokenize the same reference wrapper for admission and synthesis.
    pub(crate) fn wrapped_reference(
        &self,
        tokenizer: &QwenTokenizer,
    ) -> Result<Option<(Vec<u32>, usize)>, FttsError> {
        let Self::Icl {
            transcript,
            codec_codes,
            ..
        } = self
        else {
            return Ok(None);
        };
        let text = ftts_model_qwen::prompt::wrap_reference_transcript(transcript);
        let ids = tokenizer.encode(&text).map_err(|error| {
            FttsError::Input(format!(
                "cannot tokenize pack transcript for ICL conditioning: {error}"
            ))
        })?;
        Ok(Some((
            ids,
            codec_codes.len() / ftts_model_qwen::codec::CODEC_GROUPS,
        )))
    }

    /// True when the voice uses only a speaker embedding.
    #[must_use]
    pub fn is_xvector(&self) -> bool {
        matches!(self, Self::XVector(_))
    }

    /// The embedding half, whichever variant holds it. ICL still enrolls through the same
    /// speaker encoder and includes this vector in its synthesis prompt header.
    #[must_use]
    pub fn embedding(&self) -> &[f32] {
        match self {
            Self::XVector(vector) => vector,
            Self::Icl { embedding, .. } => embedding,
        }
    }
}

// Reference recordings can be much larger than either an embedding or a pack.
// Only containers that need an in-memory artifact parser are read in full here.
enum VoiceSource {
    Pack(ftts_artifacts::voice::VoiceFeatures),
    Embedding(Vec<f32>),
    Audio,
}

// Match native voice import and CLI profile export. Recordings are sniffed only;
// this bound applies to the packs and image cards retained for an in-memory parser.
const MAX_VOICE_SOURCE_BYTES: usize = 64 * 1024 * 1024;

impl VoiceSource {
    fn open(
        path: &Path,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<Self, FttsError> {
        checkpoint().map_err(engine_error)?;
        let input_error = |error| {
            FttsError::Input(format!(
                "cannot read voice source {}: {error}",
                path.display()
            ))
        };
        let metadata = fs::metadata(path);
        checkpoint().map_err(engine_error)?;
        if !metadata.map_err(input_error)?.is_file() {
            return Err(FttsError::Input(format!(
                "voice source {} must be a local regular file",
                path.display()
            )));
        }
        let mut options = fs::OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            // A path replaced with a FIFO after metadata must not park in open.
            options.custom_flags(rustix::fs::OFlags::NONBLOCK.bits() as i32);
        }
        let opened = options.open(path);
        checkpoint().map_err(engine_error)?;
        let file = opened.map_err(input_error)?;
        let metadata = file.metadata();
        checkpoint().map_err(engine_error)?;
        let metadata = metadata.map_err(input_error)?;
        if !metadata.is_file() {
            return Err(FttsError::Input(format!(
                "voice source {} must be a local regular file",
                path.display()
            )));
        }
        Self::read(path, file, Some(metadata.len()), checkpoint)
    }

    fn read(
        path: &Path,
        mut reader: impl Read,
        file_bytes: Option<u64>,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<Self, FttsError> {
        let mut bytes = Vec::with_capacity(12);
        read_voice_bytes(path, &mut reader, &mut bytes, 12, checkpoint)?;
        if bytes.starts_with(ftts_artifacts::voice::VOICE_MAGIC) {
            read_voice_payload(path, &mut reader, &mut bytes, file_bytes, checkpoint)?;
            let pack = ftts_artifacts::voice::parse_voice_features(&bytes).map_err(|error| {
                FttsError::Input(format!(
                    "voice pack {} cannot be used: {error}",
                    path.display()
                ))
            })?;
            return Ok(Self::Pack(pack));
        }
        // JPEG requires the first marker following SOI. A two-byte test would
        // misclassify valid raw embeddings starting with FF D8.
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") || bytes.starts_with(&[0xff, 0xd8, 0xff]) {
            read_voice_payload(path, &mut reader, &mut bytes, file_bytes, checkpoint)?;
            return crate::card::decode_card(&bytes).map(|(_, vector)| Self::Embedding(vector));
        }
        if bytes.len() == 12
            && (bytes.starts_with(b"RIFF")
                || bytes.starts_with(b"fLaC")
                || bytes.starts_with(b"ID3")
                || bytes.starts_with(b"OggS")
                || &bytes[4..8] == b"ftyp")
        {
            return Ok(Self::Audio);
        }
        // Headerless vectors have exactly one accepted length. One lookahead
        // byte distinguishes them from larger inputs, including untagged MP3s.
        read_voice_bytes(
            path,
            &mut reader,
            &mut bytes,
            SPEAKER_VECTOR_BYTES + 1,
            checkpoint,
        )?;
        if bytes.len() == SPEAKER_VECTOR_BYTES {
            return decode_speaker_vector(path, &bytes).map(Self::Embedding);
        }
        Ok(Self::Audio)
    }

    fn into_embedding(
        self,
        bundle: &ModelBundle,
        path: &Path,
        cleanup: ReferenceCleanup<'_>,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<Vec<f32>, FttsError> {
        match self {
            Self::Pack(pack) => Ok(pack.embedding),
            Self::Embedding(vector) => Ok(vector),
            Self::Audio => {
                let pcm = decode_reference_audio_any_with_checkpoint(path, &|| {
                    checkpoint().map_err(engine_error)
                })?;
                checkpoint().map_err(engine_error)?;
                ReferenceEnrollment::new(bundle)
                    .encode_with_checkpoint(pcm, cleanup, checkpoint)
                    .map(|(vector, _)| vector)
            }
        }
    }
}

/// Read at most the requested total bytes, polling before and after each bounded read.
/// The post-read checkpoint preserves interruption even if the same read failed.
fn read_voice_bytes(
    path: &Path,
    reader: &mut impl Read,
    bytes: &mut Vec<u8>,
    limit: usize,
    checkpoint: &dyn Fn() -> Result<(), EngineError>,
) -> Result<(), FttsError> {
    let mut buffer = [0_u8; 16 * 1024];
    while bytes.len() < limit {
        checkpoint().map_err(engine_error)?;
        let capacity = buffer.len().min(limit - bytes.len());
        let read = reader.read(&mut buffer[..capacity]);
        checkpoint().map_err(engine_error)?;
        let count = match read {
            Ok(count) => count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => {
                return Err(FttsError::Input(format!(
                    "cannot read voice source {}: {error}",
                    path.display()
                )));
            }
        };
        if count == 0 {
            break;
        }
        let wanted = bytes.len() + count;
        if wanted > bytes.capacity() {
            // Cap geometric growth too: the one-byte overflow probe must not
            // double an otherwise full 64 MiB allocation.
            let capacity = bytes.capacity().saturating_mul(2).max(wanted).min(limit);
            bytes
                .try_reserve_exact(capacity - bytes.len())
                .map_err(|_| {
                    FttsError::Input(format!(
                        "cannot reserve memory for voice source {}",
                        path.display()
                    ))
                })?;
        }
        bytes.extend_from_slice(&buffer[..count]);
    }
    Ok(())
}

fn read_voice_payload(
    path: &Path,
    reader: &mut impl Read,
    bytes: &mut Vec<u8>,
    file_bytes: Option<u64>,
    checkpoint: &dyn Fn() -> Result<(), EngineError>,
) -> Result<(), FttsError> {
    let oversized = || {
        FttsError::Input(format!(
            "voice pack or card {} exceeds the 64 MiB input limit",
            path.display()
        ))
    };
    checkpoint().map_err(engine_error)?;
    if file_bytes.is_some_and(|length| length > MAX_VOICE_SOURCE_BYTES as u64) {
        return Err(oversized());
    }
    // The actual read stays bounded if the file grows after metadata was read.
    read_voice_bytes(path, reader, bytes, MAX_VOICE_SOURCE_BYTES + 1, checkpoint)?;
    if bytes.len() > MAX_VOICE_SOURCE_BYTES {
        return Err(oversized());
    }
    Ok(())
}

/// Derive a speaker vector from a voice source: a raw x-vector file, or reference audio.
///
/// Passing `Some` for a cleanup slot opts the reference into that stage and fills the slot with
/// what it measured. Dereverberation runs first: it is a linear operation on the observed signal,
/// so applying it before the noise floor is estimated keeps that estimate from being fitted to a
/// signal the next stage is about to change.
///
/// # Errors
///
/// When the source cannot be read, decoded, resampled, or encoded into a finite x-vector.
pub fn speaker_from_voice(
    bundle: &ModelBundle,
    path: &Path,
    cleanup: ReferenceCleanup<'_>,
) -> Result<Vec<f32>, FttsError> {
    speaker_from_voice_with_checkpoint(bundle, path, cleanup, &|| Ok(()))
}

pub(crate) fn speaker_from_voice_with_checkpoint(
    bundle: &ModelBundle,
    path: &Path,
    cleanup: ReferenceCleanup<'_>,
    checkpoint: &dyn Fn() -> Result<(), EngineError>,
) -> Result<Vec<f32>, FttsError> {
    checkpoint().map_err(engine_error)?;
    let result = VoiceSource::open(path, checkpoint)
        .and_then(|source| source.into_embedding(bundle, path, cleanup, checkpoint));
    checkpoint().map_err(engine_error)?;
    result
}

/// Derive a speaker vector from already-decoded mono 24 kHz reference PCM.
///
/// The PCM-level half of [`speaker_from_voice`], split out so hosts that capture audio
/// themselves (the iOS app through `ftts-ffi`) run exactly the enrollment pipeline the
/// CLI runs — same cleanup stages, same encoder, same finiteness refusal — instead of a
/// parallel one that quietly skips the denoiser.
///
/// # Errors
///
/// When feature extraction or encoding fails, or the encoder yields a non-finite vector.
pub fn speaker_from_reference_pcm(
    bundle: &ModelBundle,
    pcm: Vec<f32>,
    cleanup: ReferenceCleanup<'_>,
) -> Result<Vec<f32>, FttsError> {
    enroll_outputs_from_reference_pcm(bundle, pcm, cleanup).map(|(vector, _)| vector)
}

/// Resolves a `say`-style voice source into full synthesis conditioning: a QUALITY-mode
/// `.ftvoice` pack becomes [`VoiceConditioning::Icl`] (transcript carried verbatim; the
/// loaded tokenizer wraps and encodes it inside `synthesize`); every other source — packs
/// without an identity block, raw vectors, cards, audio — stays embedding-only. Audio
/// sources keep the automatic denoise here, exactly as the raw-vector path always did.
///
/// # Errors
///
/// Propagates read/parse failures from the underlying voice loaders; a corrupt pack is a
/// named refusal, never a silent downgrade.
pub fn say_voice_conditioning(
    bundle: &ModelBundle,
    path: &Path,
    denoise_report: Option<&mut Option<DenoiseReport>>,
) -> Result<VoiceConditioning, FttsError> {
    say_voice_conditioning_with_checkpoint(bundle, path, denoise_report, &|| Ok(()))
}

pub(crate) fn say_voice_conditioning_with_checkpoint(
    bundle: &ModelBundle,
    path: &Path,
    denoise_report: Option<&mut Option<DenoiseReport>>,
    checkpoint: &dyn Fn() -> Result<(), EngineError>,
) -> Result<VoiceConditioning, FttsError> {
    checkpoint().map_err(engine_error)?;
    let result = VoiceSource::open(path, checkpoint).and_then(|source| match source {
        VoiceSource::Pack(pack) => VoiceConditioning::from_features(pack),
        source => source
            .into_embedding(
                bundle,
                path,
                ReferenceCleanup {
                    denoise: denoise_report,
                    dereverb: None,
                },
                checkpoint,
            )
            .map(VoiceConditioning::XVector),
    });
    checkpoint().map_err(engine_error)?;
    result
}

/// The enrollment half of [`speaker_from_reference_pcm`], also returning the CLEANED pcm the
/// embedding was computed from. The ICL path (bead frankentts-p4-enrollment-en6) needs that same
/// audio for codec-token extraction: conditioning tokens cut from a different signal than the
/// embedding would enroll two slightly different voices in one pack.
///
/// # Errors
///
/// When feature extraction or encoding fails, or the encoder yields a non-finite vector.
pub fn enroll_outputs_from_reference_pcm(
    bundle: &ModelBundle,
    pcm: Vec<f32>,
    cleanup: ReferenceCleanup<'_>,
) -> Result<(Vec<f32>, Vec<f32>), FttsError> {
    ReferenceEnrollment::new(bundle).encode(pcm, cleanup)
}

/// Reuses the speaker encoder for a set of independent references to the same model.
/// Weights load on the first valid feature matrix. All audio, features, and cleanup
/// state remain per reference.
pub(crate) struct ReferenceEnrollment<'a> {
    bundle: &'a ModelBundle,
    artifact: Option<&'a ftts_artifacts::fttsq::MappedFttsq>,
    speaker: Option<SpeakerEncoder>,
}

impl<'a> ReferenceEnrollment<'a> {
    pub(crate) fn new(bundle: &'a ModelBundle) -> Self {
        Self {
            bundle,
            artifact: None,
            speaker: None,
        }
    }

    pub(crate) fn from_mapped(
        bundle: &'a ModelBundle,
        artifact: &'a ftts_artifacts::fttsq::MappedFttsq,
    ) -> Self {
        Self {
            artifact: Some(artifact),
            ..Self::new(bundle)
        }
    }

    pub(crate) fn encode(
        &mut self,
        pcm: Vec<f32>,
        cleanup: ReferenceCleanup<'_>,
    ) -> Result<(Vec<f32>, Vec<f32>), FttsError> {
        self.encode_with_checkpoint(pcm, cleanup, &|| Ok(()))
    }

    pub(crate) fn encode_with_checkpoint(
        &mut self,
        pcm: Vec<f32>,
        cleanup: ReferenceCleanup<'_>,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(Vec<f32>, Vec<f32>), FttsError> {
        checkpoint().map_err(engine_error)?;
        let ReferenceCleanup { denoise, dereverb } = cleanup;
        let pcm = match dereverb {
            Some(report) => {
                let before = reverb_time_s(&pcm);
                let dried = dereverb_reference(&pcm);
                let after = reverb_time_s(&dried);
                if let (Some(before), Some(after)) = (before, after) {
                    *report = Some(DereverbReport {
                        before_rt60_s: before,
                        after_rt60_s: after,
                    });
                }
                dried
            }
            None => pcm,
        };
        let pcm = match denoise {
            Some(report) => {
                let before = pause_floor_dbfs(&pcm);
                let (cleaned, engine) = match neural_denoise_reference(self.bundle, &pcm)? {
                    Some(cleaned) => (cleaned, "fastenhancer-s"),
                    None => (denoise_reference(&pcm), "omlsa"),
                };
                *report = Some(DenoiseReport {
                    engine,
                    before_dbfs: before,
                    after_dbfs: pause_floor_dbfs(&cleaned),
                });
                cleaned
            }
            None => pcm,
        };
        checkpoint().map_err(engine_error)?;
        let mel = log_mel_from_24khz_pcm(&pcm).map_err(|error| {
            FttsError::Input(format!("cannot extract speaker features: {error}"))
        })?;
        checkpoint().map_err(engine_error)?;
        let encoder = match &mut self.speaker {
            Some(loaded) => loaded,
            slot @ None => {
                let loaded = match (self.bundle.canonical_main.as_deref(), self.artifact) {
                    (Some(path), Some(mapped)) => SpeakerEncoder::load_fttsq_mapped(mapped, path),
                    (Some(path), None) => SpeakerEncoder::load_fttsq(path),
                    (None, _) => SpeakerEncoder::load(&self.bundle.main),
                }
                .map_err(checkpoint_error)?;
                slot.insert(loaded)
            }
        };
        let vector = ftts_model_qwen::enrollment::speaker_embedding(encoder, &mel, checkpoint)
            .map_err(engine_error)?;
        Ok((vector, pcm))
    }
}

fn checked_icl_reference(
    pcm: Vec<f32>,
    transcript: &str,
) -> Result<ftts_core::EnrollmentRequest, FttsError> {
    let request = ftts_core::EnrollmentRequest {
        pcm,
        sample_rate: SPEAKER_SAMPLE_RATE_HZ,
        include_codec_codes: true,
    };
    request
        .validate(&ftts_model_qwen::enrollment::limits(true))
        .map_err(engine_error)?;
    let speech_samples: usize = crate::diagnostics::voice_activity_regions(&request.pcm)
        .into_iter()
        .map(|(start, end)| end - start)
        .sum();
    let assessment = ftts_core::transcript::assess_transcript(
        transcript,
        speech_samples as f64 / f64::from(SPEAKER_SAMPLE_RATE_HZ),
        None,
    );
    crate::resolve_enroll_mode(crate::EnrollMode::Quality, Some(&assessment))?;
    Ok(request)
}

/// Write a raw x-vector without replacing an existing enrollment result.
pub fn write_speaker_vector_new(path: &Path, vector: &[f32]) -> Result<(), FttsError> {
    if vector.len() != TALKER_HIDDEN {
        return Err(FttsError::Input(format!(
            "cannot write {}-wide speaker vector; expected {TALKER_HIDDEN}",
            vector.len()
        )));
    }
    if let Some(index) = vector.iter().position(|value| !value.is_finite()) {
        return Err(FttsError::Input(format!(
            "cannot write speaker vector with a non-finite value at index {index}"
        )));
    }
    let mut bytes = Vec::with_capacity(SPEAKER_VECTOR_BYTES);
    for value in vector {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    use std::io::Write;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| {
            FttsError::Input(format!(
                "cannot create enrolled voice {} without overwriting an existing file: {error}",
                path.display()
            ))
        })?;
    file.write_all(&bytes).map_err(|error| {
        FttsError::Input(format!(
            "cannot write enrolled voice {}: {error}",
            path.display()
        ))
    })
}

/// Replaces an existing enrolled voice, keeping the displaced one alongside it.
///
/// Enrollment is cheap to redo but a voice is not always cheap to re-record, and the reference a
/// `.spk` came from may be long gone. The previous vector is copied to `<path>.bak` before the new
/// one lands, so a mistaken overwrite is one `mv` away from undone rather than unrecoverable.
///
/// # Errors
///
/// When the vector is malformed, the backup cannot be written, or the file cannot be replaced.
pub fn replace_speaker_vector(path: &Path, vector: &[f32]) -> Result<PathBuf, FttsError> {
    let backup = path.with_extension("spk.bak");
    fs::copy(path, &backup).map_err(|error| {
        FttsError::Input(format!(
            "cannot back up the existing voice {} to {}: {error}",
            path.display(),
            backup.display()
        ))
    })?;
    // Write the replacement to a sibling first, then rename over the target: a crash mid-write
    // must not leave a half-written vector where a valid voice used to be.
    let staging = path.with_extension("spk.incoming");
    if staging.exists() {
        fs::remove_file(&staging).map_err(|error| {
            FttsError::Input(format!(
                "cannot clear the stale staging file {}: {error}",
                staging.display()
            ))
        })?;
    }
    write_speaker_vector_new(&staging, vector)?;
    fs::rename(&staging, path).map_err(|error| {
        FttsError::Input(format!(
            "cannot replace {} with the new voice: {error}",
            path.display()
        ))
    })?;
    Ok(backup)
}

fn decode_speaker_vector(path: &Path, bytes: &[u8]) -> Result<Vec<f32>, FttsError> {
    let vector: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|quad| f32::from_le_bytes(*quad))
        .collect();
    if let Some(index) = vector.iter().position(|value| !value.is_finite()) {
        return Err(FttsError::Input(format!(
            "speaker vector {} holds a non-finite value at index {index}; it would poison every \
             prefill position it is summed into",
            path.display()
        )));
    }
    Ok(vector)
}

/// Container formats the embedded decoder does not read; these route through a system decoder,
/// mirroring how output encoding shells out — synthesis and enrollment themselves never depend
/// on one.
const SYSTEM_DECODED_EXTENSIONS: [&str; 6] = ["m4a", "mp3", "aac", "mp4", "ogg", "opus"];

/// A user-owned staging directory for temporary artifacts (transcoded references,
/// materialized preset voices).
///
/// This deliberately avoids the shared system temp dir: on Linux, `/tmp` is world-writable,
/// the staging names here are predictable (pid + stem), and the files are written by
/// external decoders that happily follow a pre-planted symlink — so another local user
/// could truncate an arbitrary victim-writable file, or swap content between our write and
/// read. A directory under the user's own cache root closes the whole class. Falls back to
/// the system temp dir only when no home directory exists at all.
pub(crate) fn private_staging_dir() -> std::io::Result<PathBuf> {
    #[allow(deprecated)] // un-deprecated in current Rust; the lint fires on older stables
    let base = std::env::home_dir()
        .map(|home| home.join(".cache/franken_tts"))
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join("staging");
    fs::create_dir_all(&dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))?;
    }
    Ok(dir)
}

/// One transcoder invocation owns this directory, including on cancellation.
struct DecodeStaging(PathBuf);

impl DecodeStaging {
    fn create() -> std::io::Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let parent = private_staging_dir()?;
        let builder = fs::DirBuilder::new();
        #[cfg(unix)]
        let builder = {
            use std::os::unix::fs::DirBuilderExt;
            let mut builder = builder;
            builder.mode(0o700);
            builder
        };
        for _ in 0..64 {
            let path = parent.join(format!(
                "ftts-decode-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        Err(std::io::ErrorKind::AlreadyExists.into())
    }
}

impl Drop for DecodeStaging {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.0.join("reference.wav"));
        let _ = fs::remove_dir(&self.0);
    }
}

fn await_decoder(
    child: std::process::Child,
    tool: &str,
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
) -> Result<std::process::ExitStatus, FttsError> {
    let mut owned = crate::enrollment_budget::EnrollmentChild(child);
    loop {
        checkpoint()?;
        let status = owned.0.try_wait().map_err(|error| {
            FttsError::Input(format!("cannot wait for reference decoder {tool}: {error}"))
        })?;
        if let Some(status) = status {
            checkpoint()?;
            return Ok(status);
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Decodes reference audio of any supported container to mono f32 PCM.
///
/// WAV and FLAC decode through the embedded pure-Rust path. Compressed containers (m4a, mp3, …)
/// are first transcoded to a temporary WAV by the first system decoder found — `afconvert` on
/// macOS, then `ffmpeg` — with a clear error naming both tools when neither exists.
pub(crate) fn decode_reference_audio_any(path: &Path) -> Result<Vec<f32>, FttsError> {
    decode_reference_audio_any_with_checkpoint(path, &|| Ok(()))
}

pub(crate) fn decode_reference_audio_any_with_checkpoint(
    path: &Path,
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
) -> Result<Vec<f32>, FttsError> {
    checkpoint()?;
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase);
    let needs_system_decoder = extension
        .as_deref()
        .is_some_and(|extension| SYSTEM_DECODED_EXTENSIONS.contains(&extension));
    if !needs_system_decoder {
        return decode_reference_audio_with_checkpoint(path, checkpoint);
    }

    let owned_dir = DecodeStaging::create().map_err(|error| {
        FttsError::Generic(format!(
            "cannot create reference staging directory: {error}"
        ))
    })?;
    let staging = owned_dir.0.join("reference.wav");
    let attempts: &[(&str, Vec<&std::ffi::OsStr>)] = &[
        // Both decoders are told to resample to the speaker encoder's pinned 24 kHz mono here
        // rather than leaving the source rate intact: phone and Mac voice memos default to
        // 44.1/48 kHz, and a transcode that preserves them would only move the failure to the
        // enrollment rate check (frankentts-gra).
        (
            "afconvert",
            vec![
                "-f".as_ref(),
                "WAVE".as_ref(),
                "-d".as_ref(),
                "LEI16@24000".as_ref(),
                "-c".as_ref(),
                "1".as_ref(),
                path.as_os_str(),
                staging.as_os_str(),
            ],
        ),
        (
            "ffmpeg",
            vec![
                "-y".as_ref(),
                "-loglevel".as_ref(),
                "error".as_ref(),
                "-i".as_ref(),
                path.as_os_str(),
                "-acodec".as_ref(),
                "pcm_s16le".as_ref(),
                "-ar".as_ref(),
                "24000".as_ref(),
                "-ac".as_ref(),
                "1".as_ref(),
                staging.as_os_str(),
            ],
        ),
    ];
    for (tool, arguments) in attempts {
        checkpoint()?;
        let child = match std::process::Command::new(tool)
            .args(arguments)
            .stdin(std::process::Stdio::null())
            .spawn()
        {
            Ok(child) => child,
            Err(_) => continue, // Unavailable decoder; try the next configured tool.
        };
        let status = await_decoder(child, tool, checkpoint)?;
        if !status.success() {
            return Err(FttsError::Input(format!(
                "{tool} failed decoding reference audio {} (exit {status})",
                path.display()
            )));
        }
        return decode_reference_audio_with_checkpoint(&staging, checkpoint);
    }
    Err(FttsError::Input(format!(
        "reference audio {} is a compressed container and no system decoder was found; \
         install afconvert (macOS) or ffmpeg, or supply WAV/FLAC",
        path.display()
    )))
}

#[cfg(test)]
pub(crate) fn decode_reference_audio(path: &Path) -> Result<Vec<f32>, FttsError> {
    decode_reference_audio_with_checkpoint(path, &|| Ok(()))
}

/// Decode only the embedded WAV/FLAC formats under the caller's active budget.
pub(crate) fn decode_reference_audio_with_checkpoint(
    path: &Path,
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
) -> Result<Vec<f32>, FttsError> {
    decode_reference_audio_with_limit(path, None, checkpoint)
}

/// Decode a file for an explicit audio conversion, bounding decoded allocation before
/// appending each packet. Unlike `decode_reference_audio_any`, this never starts a
/// system decoder. The existing enrollment path retains its original behavior.
pub(crate) fn decode_reference_audio_limited(
    path: &Path,
    max_duration_seconds: u32,
) -> Result<Vec<f32>, FttsError> {
    let pcm = decode_reference_audio_with_limit(path, Some(max_duration_seconds), &|| Ok(()))?;
    if pcm.iter().any(|sample| !sample.is_finite()) {
        return Err(FttsError::Input(format!(
            "audio {} contains non-finite samples",
            path.display()
        )));
    }
    Ok(pcm)
}

fn decode_reference_audio_with_limit(
    path: &Path,
    max_duration_seconds: Option<u32>,
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
) -> Result<Vec<f32>, FttsError> {
    checkpoint()?;
    // A duration ceiling alone allows almost a gigabyte of mono scratch at
    // 384 kHz. Keep the explicit file-conversion path bounded at every rate.
    const MAX_BOUNDED_AUDIO_FRAMES: u64 = 32 * 1024 * 1024;
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Source sniffing and decoding use separate opens. Revalidate the opened
        // file, and do not block if the path was replaced with a FIFO meanwhile.
        options.custom_flags(rustix::fs::OFlags::NONBLOCK.bits() as i32);
    }
    let opened = options.open(path);
    checkpoint()?;
    let file = opened.map_err(|error| {
        FttsError::Input(format!(
            "cannot open reference audio {}: {error}",
            path.display()
        ))
    })?;
    let metadata = file.metadata();
    checkpoint()?;
    if !metadata
        .map_err(|error| {
            FttsError::Input(format!(
                "cannot inspect reference audio {}: {error}",
                path.display()
            ))
        })?
        .is_file()
    {
        return Err(FttsError::Input(format!(
            "reference audio {} must be a local regular file",
            path.display()
        )));
    }
    let mut hint = Hint::new();
    if let Some(extension) = path.extension().and_then(|extension| extension.to_str()) {
        hint.with_extension(extension);
    }
    let stream = MediaSourceStream::new(Box::new(file), Default::default());
    let probed = get_probe()
        .format(
            &hint,
            stream,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|error| {
            FttsError::Input(format!(
                "cannot identify reference audio {}: {error}",
                path.display()
            ))
        })?;
    let mut format = probed.format;
    let track = format.default_track().ok_or_else(|| {
        FttsError::Input(format!(
            "reference audio {} has no default audio track",
            path.display()
        ))
    })?;
    let track_id = track.id;
    let expected_frames = track.codec_params.n_frames;
    if let Some(limit) = max_duration_seconds
        && let (Some(rate), Some(frames)) =
            (track.codec_params.sample_rate, track.codec_params.n_frames)
        && frames > u64::from(rate) * u64::from(limit)
    {
        return Err(FttsError::Input(format!(
            "audio {} exceeds the {limit}-second conversion limit",
            path.display()
        )));
    }
    if max_duration_seconds.is_some()
        && expected_frames.is_some_and(|frames| frames > MAX_BOUNDED_AUDIO_FRAMES)
    {
        return Err(FttsError::Input(format!(
            "audio {} exceeds the 128 MiB decoded mono conversion limit",
            path.display()
        )));
    }
    let mut decoder = get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|error| {
            FttsError::Input(format!(
                "cannot decode reference audio {}: {error}",
                path.display()
            ))
        })?;
    let mut sample_rate = None;
    let mut mono = Vec::new();
    loop {
        checkpoint()?;
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(error))
                if error.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(error) => {
                return Err(FttsError::Input(format!(
                    "cannot read reference audio {}: {error}",
                    path.display()
                )));
            }
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = decoder.decode(&packet).map_err(|error| {
            FttsError::Input(format!(
                "cannot decode reference audio {}: {error}",
                path.display()
            ))
        })?;
        let spec = *decoded.spec();
        let channels = spec.channels.count();
        if let Some(limit) = max_duration_seconds {
            if !(8_000..=384_000).contains(&spec.rate) || !(1..=8).contains(&channels) {
                return Err(FttsError::Input(format!(
                    "audio {} must have 1–8 channels at 8000–384000 Hz for conversion",
                    path.display()
                )));
            }
            let max_samples = u64::from(spec.rate) * u64::from(limit);
            let next_samples = (mono.len() as u64).saturating_add(decoded.frames() as u64);
            if next_samples > max_samples {
                return Err(FttsError::Input(format!(
                    "audio {} exceeds the {limit}-second conversion limit",
                    path.display()
                )));
            }
            if next_samples > MAX_BOUNDED_AUDIO_FRAMES {
                return Err(FttsError::Input(format!(
                    "audio {} exceeds the 128 MiB decoded mono conversion limit",
                    path.display()
                )));
            }
        }
        match sample_rate {
            Some(rate) if rate != spec.rate => {
                return Err(FttsError::Input(format!(
                    "reference audio {} changed sample rate mid-stream ({rate} to {} Hz)",
                    path.display(),
                    spec.rate
                )));
            }
            None => sample_rate = Some(spec.rate),
            Some(_) => {}
        }
        let mut samples = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        samples.copy_interleaved_ref(decoded);
        for frame in samples.samples().chunks_exact(channels) {
            mono.push(frame.iter().sum::<f32>() / channels as f32);
        }
    }
    if max_duration_seconds.is_some()
        && let Some(expected) = expected_frames
        && expected != mono.len() as u64
    {
        return Err(FttsError::Input(format!(
            "audio {} is incomplete: decoded {} frames, expected {expected}",
            path.display(),
            mono.len()
        )));
    }
    let rate = sample_rate.ok_or_else(|| {
        FttsError::Input(format!(
            "reference audio {} contains no decodable samples",
            path.display()
        ))
    })?;
    if mono.is_empty() {
        return Err(FttsError::Input(format!(
            "reference audio {} contains no PCM samples",
            path.display()
        )));
    }
    let pcm = resample_to_speaker_rate(mono, rate, checkpoint)?;
    // Downsampling shortens the signal, and a clip of a few samples at a high source rate can
    // round to nothing. The mel front end would then see an empty slice, so the emptiness check
    // has to be made against the PCM actually handed on, not only against what was decoded.
    if pcm.is_empty() {
        return Err(FttsError::Input(format!(
            "reference audio {} is too short to resample from {rate} Hz to \
             {SPEAKER_SAMPLE_RATE_HZ} Hz; supply a longer recording",
            path.display()
        )));
    }
    Ok(pcm)
}

/// Resamples decoded mono PCM to the speaker encoder's pinned rate.
///
/// Compressed references already arrive at 24 kHz because the system decoder is told to convert
/// (`frankentts-gra`), but a `.wav` or `.flac` is read directly and can be any rate — 44.1 and 48
/// kHz being what every phone, Mac voice memo, and DAW export actually produces. Refusing those
/// pushed the identical resample onto the user as an `ffmpeg` incantation, so it happens here.
///
/// Audio already at the pinned rate is returned untouched, so this cannot perturb any existing
/// enrollment: it only turns a former hard error into a working path.
///
/// Windowed-sinc (Lanczos-6) with the kernel cutoff clamped to the lower of the two rates, which
/// is what suppresses aliasing on the common downsampling direction. Taps are normalized by their
/// own sum so DC gain stays 1 even where the window runs off the ends of the signal.
fn resample_to_speaker_rate(
    mono: Vec<f32>,
    from_rate: u32,
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
) -> Result<Vec<f32>, FttsError> {
    checkpoint()?;
    if from_rate == SPEAKER_SAMPLE_RATE_HZ {
        return Ok(mono);
    }
    let to_rate = SPEAKER_SAMPLE_RATE_HZ;
    // Six lobes, not three: with the cutoff at the output Nyquist a 3-lobe kernel's transition
    // band sits inside the passband — measured -2.2 dB at 10 kHz for 48->24 kHz and only ~18 dB
    // of alias rejection, right where the speaker encoder reads sibilance. Six lobes halves the
    // transition width and pushes rejection past 40 dB for double the (still trivial) tap count.
    const LOBES: f64 = 6.0;
    let ratio = f64::from(to_rate) / f64::from(from_rate);
    let cutoff = ratio.min(1.0);
    let half = (LOBES / cutoff).ceil() as isize;
    let out_len = ((mono.len() as f64) * ratio).round() as usize;

    let mut out = Vec::with_capacity(out_len);
    for index in 0..out_len {
        if index.is_multiple_of(1024) {
            checkpoint()?;
        }
        let center = index as f64 / ratio;
        let first = center.floor() as isize - half + 1;
        let mut acc = 0.0_f64;
        let mut norm = 0.0_f64;
        for tap in first..first + 2 * half {
            if tap < 0 {
                continue;
            }
            let Some(sample) = mono.get(tap as usize) else {
                break;
            };
            let weight = lanczos_tap(center - tap as f64, cutoff, LOBES);
            acc += weight * f64::from(*sample);
            norm += weight;
        }
        out.push(if norm.abs() > 1e-12 {
            (acc / norm) as f32
        } else {
            0.0
        });
    }
    checkpoint()?;
    Ok(out)
}

/// STFT window for reference denoising: 512 samples is ~21 ms at the pinned 24 kHz, long enough
/// to resolve a noise floor between words and short enough not to smear plosives.
const DENOISE_FRAME: usize = 512;

/// Three-quarter overlap. Hann at hop `N/4` overlap-adds smoothly, which is what keeps gain
/// changes from becoming audible frame edges.
const DENOISE_HOP: usize = DENOISE_FRAME / 4;

/// Decision-directed smoothing for the a priori SNR. Ephraim and Malah's 0.98 is calmer but lags
/// onsets; 0.92 tracks a voice that starts and stops mid-recording.
const DD_ALPHA: f32 = 0.92;

/// Floor gain, −35 dB. OM-LSA never gates a bin fully closed: leaving a quiet, *stationary* bed
/// is what stops residual noise from flickering into musical tones.
///
/// This is the right knob for "deeper pauses", and the only safe one — it applies where the
/// presence probability has already decided a bin is noise, so lowering it buys silence between
/// words without touching a bin the estimator thinks holds voice. Reaching for a more aggressive
/// *noise estimate* instead is what damages speech.
const OMLSA_GAIN_FLOOR: f32 = 0.017_782_79;

/// Frames per block over which each bin's noise floor is estimated. ~1.4 s at this hop: long
/// enough that speech is sparse within a block, short enough to follow room tone that drifts.
const NOISE_BLOCK_FRAMES: usize = 256;

/// Prior probability that a bin holds no speech, used in the likelihood ratio. Slightly above a
/// half so that ambiguous bins lean toward suppression rather than passing noise through.
const SPEECH_ABSENCE_PRIOR: f32 = 0.6;

/// Bias compensation for reading a low quantile of an exponentially distributed power as its
/// mean: for `Exp(mu)` the q-quantile is `-mu ln(1-q)`, so the 10th percentile UNDERSTATES the
/// mean 9.49x. Without this factor, pure-pause frames measure a posteriori SNRs of ~7-10 against
/// the uncorrected floor, the presence estimator reads them as speech, and the gain never
/// approaches the floor (measured: 2.5 dB of pause reduction instead of ~20). This is the same
/// role IMCRA's B_min plays for its minimum statistic, recomputed for the quantile used here.
#[allow(clippy::excessive_precision)]
const NOISE_QUANTILE_BIAS: f32 = 9.491_221; // 1 / -ln(1 - NOISE_INIT_QUANTILE)

/// Quantile of each bin's power, across the whole recording, taken as its initial noise floor.
/// Speech is sparse in time, so a low quantile of a bin is the room rather than the voice.
const NOISE_INIT_QUANTILE: f32 = 0.1;

/// Single-channel speech enhancement: MMSE-LSA gains, decision-directed SNR, OM-LSA presence
/// weighting, over a noise floor initialised offline and then tracked recursively.
///
/// Enrollment noise is not cosmetic: it is encoded into the x-vector and then reproduced in every
/// utterance the cloned voice speaks (measured — cleaning a real 53 s reference dropped the
/// synthesized output's pause floor by 19.5 dB). This removes the stationary part of it.
///
/// **Why this and not spectral subtraction.** Subtracting an estimated noise magnitude minimises
/// squared error in the *spectrum*, which is the wrong objective for something a listener judges
/// and a speaker encoder reads: it punches holes in low-SNR bins, producing musical noise, and it
/// removes real signal along with the noise (measured here at 33% of peak burst energy before
/// this replaced it). Three pieces fix that, and they compose:
///
/// 1. **MMSE-LSA** (Ephraim & Malah 1985) estimates the *log* amplitude, matching how loudness is
///    perceived, and yields the gain `ξ/(1+ξ) · exp(½·E₁(ν))`. The exponential-integral term is
///    what makes it gentle where the a posteriori SNR is uncertain instead of gating hard.
/// 2. **Decision-directed a priori SNR** (same paper) smooths ξ across frames using the previous
///    frame's own estimate. This is the specific mechanism that suppresses musical noise: isolated
///    noise peaks never get a confident ξ, so they are never sharply attenuated *or* passed.
/// 3. **OM-LSA** (Cohen & Berdugo 2001) blends that gain toward the floor by the speech-presence
///    probability, `G = G_LSA^p · G_min^(1−p)`, so bins that are probably noise settle to a
///    constant bed rather than being tracked.
///
/// **Why the noise floor is initialised offline rather than by minimum statistics.** IMCRA's
/// online minimum tracking exists because a streaming denoiser cannot see the future. Enrollment
/// can: the file is already on disk, so a low quantile of each bin over the whole recording is a
/// better starting floor than any causal estimator's, with none of the convergence transient.
/// An earlier revision here did run minimum statistics, and it is instructive why that was
/// removed rather than debugged: seeded from frame 0 of a reference that opens on speech, the
/// refined minimum locked above the speech level, which drove the presence probability to zero,
/// which unfroze the noise update, which let the noise estimate absorb the voice — a positive
/// feedback that left ~10% of every burst after the first. Speech presence here instead comes
/// from the likelihood ratio in ξ and ν, which is self-correcting: it cannot conclude "no speech"
/// about a bin whose own a priori SNR is high.
///
/// Nonstationary noise is still tracked, by the recursive average that the presence probability
/// gates — the offline quantile only sets where that average starts.
///
/// This is the state of the art among methods that need no trained weights. Neural enhancers
/// (DeepFilterNet and friends) do beat it, at the cost of shipping and running another model —
/// which is not a trade this CLI should make silently for an enrollment preprocessing step.
///
/// Deliberately conservative even so: the speaker encoder reads breath, sibilance, and room as
/// part of identity, so this stays opt-in (`--denoise`) per the project's doctrine that a lever
/// which can damage speaker identity ships behind a named switch until blind listening clears it.
///
/// Phase is preserved untouched; only per-bin magnitude is scaled.
/// Where `ftts pull` lands the neural denoiser, relative to the model root.
pub const DENOISE_ARTIFACT_RELPATH: &str = "denoise/fastenhancer-s-48k.safetensors";

/// The FastEnhancer denoise path: 24 kHz reference up to the model's native 48 kHz,
/// through the ported network, back down to 24 kHz.
///
/// Returns `Ok(None)` when the neural route is unavailable (artifact not pulled) or the
/// user forced the classic engine with `FTTS_DENOISE_ENGINE=omlsa` — the caller falls back
/// to the spectral-subtraction reference. A *present but malformed* artifact is an error,
/// not a silent fallback: repairing it is one `ftts pull --force` away, and quietly handing
/// the user a different denoiser than the one they pulled would misreport what cleaned
/// their reference.
///
/// The network runs at 48 kHz because that is what its checkpoint was trained on (with
/// low-pass augmentation down to 24 kHz content, so band-limited input is in-distribution).
/// The round trip uses the same Lanczos-6 resampler enrollment already trusts, and the
/// input is zero-padded to the model's hop grid so the STFT round trip returns every
/// sample, then trimmed back to the original length.
fn neural_denoise_reference(
    bundle: &ModelBundle,
    pcm24k: &[f32],
) -> Result<Option<Vec<f32>>, FttsError> {
    let path = bundle.root.join(DENOISE_ARTIFACT_RELPATH);
    if !path.is_file() {
        return Ok(None);
    }
    static FORCE_CLASSIC_DENOISER: OnceLock<bool> = OnceLock::new();
    if *FORCE_CLASSIC_DENOISER.get_or_init(|| {
        std::env::var("FTTS_DENOISE_ENGINE").is_ok_and(|v| v.eq_ignore_ascii_case("omlsa"))
    }) {
        return Ok(None);
    }
    let enhancer = ftts_artifacts::enhance_loader::open_enhancer(&path).map_err(|error| {
        FttsError::ArtifactFormat(format!(
            "denoiser artifact {} is unreadable ({error}); re-fetch it with `ftts pull --force`",
            path.display()
        ))
    })?;
    Ok(Some(enhancer.enhance_24k(pcm24k)))
}

/// Denoise arbitrary mono 24 kHz PCM through the pulled neural denoiser, if present.
///
/// `Ok(None)` when the neural route is unavailable — the caller keeps the original.
/// Split out for hosts (the iOS app through `ftts-ffi`) that clean synthesized OUTPUT;
/// enrollment keeps its own opt-in path through [`ReferenceCleanup`].
///
/// # Errors
///
/// When the artifact is present but unreadable — a broken denoiser is repaired, not
/// silently swapped for a different one.
pub fn denoise_pcm_24k(bundle: &ModelBundle, pcm: &[f32]) -> Result<Option<Vec<f32>>, FttsError> {
    neural_denoise_reference(bundle, pcm)
}

fn denoise_reference(pcm: &[f32]) -> Vec<f32> {
    // A floor estimated from a handful of frames is just the clip's own spectrum; below ~a
    // quarter second there is nothing honest to subtract, so the clip passes through untouched
    // (a single-frame "estimate" measured as flattening the whole clip toward the gain floor).
    const DENOISE_MIN_FRAMES: usize = 32;
    if pcm.len() < DENOISE_FRAME + (DENOISE_MIN_FRAMES - 1) * DENOISE_HOP {
        return pcm.to_vec();
    }
    let mut planner = rustfft::FftPlanner::<f32>::new();
    let forward = planner.plan_fft_forward(DENOISE_FRAME);
    let inverse = planner.plan_fft_inverse(DENOISE_FRAME);

    let window: Vec<f32> = (0..DENOISE_FRAME)
        .map(|n| {
            let phase = std::f32::consts::TAU * n as f32 / DENOISE_FRAME as f32;
            0.5 - 0.5 * phase.cos()
        })
        .collect();

    let bins = DENOISE_FRAME / 2 + 1;
    let starts: Vec<usize> = (0..=pcm.len() - DENOISE_FRAME)
        .step_by(DENOISE_HOP)
        .collect();

    // Pass 1: every frame's power spectrum. Only the magnitudes are kept; retaining the complex
    // frames would save the second FFT at 8× the memory, which a several-minute reference feels.
    let mut powers: Vec<Vec<f32>> = Vec::with_capacity(starts.len());
    let mut scratch: Vec<rustfft::num_complex::Complex<f32>> =
        vec![rustfft::num_complex::Complex::new(0.0, 0.0); DENOISE_FRAME];
    for &start in &starts {
        for (slot, n) in scratch.iter_mut().zip(0..DENOISE_FRAME) {
            *slot = rustfft::num_complex::Complex::new(pcm[start + n] * window[n], 0.0);
        }
        forward.process(&mut scratch);
        powers.push((0..bins).map(|bin| scratch[bin].norm_sqr()).collect());
    }

    // Noise floor per bin: the MINIMUM over blocks of a low within-block quantile.
    //
    // There is deliberately no feedback here. A recursive noise average has to be gated by a
    // speech-presence estimate, which in turn divides by the noise — and any error in that loop
    // compounds: one speech frame admitted into the floor raises it, which lowers the presence
    // estimate, which admits more speech. Both earlier revisions of this function died that way.
    // Reading the whole file at once removes the loop rather than tuning it.
    //
    // The min-over-blocks reduction is load-bearing: a bare per-block quantile assumes speech is
    // sparse WITHIN every 1.4 s block, and a bin that stays voiced across one whole block (a held
    // vowel, a low harmonic mid-sentence) would have its own signal adopted as that block's floor
    // and be gated to the floor gain — measured at ~28 dB of deletion on a sustained tone. Taking
    // the minimum across blocks only requires the bin to be quiet somewhere in the recording,
    // which is what "noise floor" actually means.
    let blocks = powers.len().div_ceil(NOISE_BLOCK_FRAMES);
    let mut noise = vec![f32::INFINITY; bins];
    let mut column: Vec<f32> = Vec::with_capacity(NOISE_BLOCK_FRAMES);
    for block in 0..blocks {
        let span = block * NOISE_BLOCK_FRAMES..((block + 1) * NOISE_BLOCK_FRAMES).min(powers.len());
        for (bin, slot) in noise.iter_mut().enumerate() {
            column.clear();
            column.extend(powers[span.clone()].iter().map(|frame| frame[bin]));
            column.sort_by(f32::total_cmp);
            let rank = ((column.len() as f32 - 1.0) * NOISE_INIT_QUANTILE).round() as usize;
            *slot = slot.min(column[rank].max(1e-12) * NOISE_QUANTILE_BIAS);
        }
    }

    // Decision-directed state: last frame's gain and a posteriori SNR, per bin.
    let mut prev_gain = vec![1.0_f32; bins];
    let mut prev_gamma = vec![1.0_f32; bins];

    let mut out = vec![0.0_f32; pcm.len()];
    let mut weight = vec![0.0_f32; pcm.len()];

    for (index, &start) in starts.iter().enumerate() {
        let mut frame: Vec<rustfft::num_complex::Complex<f32>> = (0..DENOISE_FRAME)
            .map(|n| rustfft::num_complex::Complex::new(pcm[start + n] * window[n], 0.0))
            .collect();
        forward.process(&mut frame);
        let power = &powers[index];

        for bin in 0..bins {
            let gamma = (power[bin] / noise[bin]).min(1e6);
            let xi = (DD_ALPHA * prev_gain[bin].powi(2) * prev_gamma[bin]
                + (1.0 - DD_ALPHA) * (gamma - 1.0).max(0.0))
            .max(1e-6);

            let nu = (xi / (1.0 + xi)) * gamma;
            let lsa =
                ((xi / (1.0 + xi)) * (0.5 * exponential_integral_e1(nu)).exp()).clamp(0.0, 1.0);

            // Speech-presence probability by the likelihood ratio (Ephraim & Malah's signal
            // presence uncertainty). High ξ with a matching ν drives this to 1, so a bin that is
            // plainly speech can never be talked into being noise.
            let odds = SPEECH_ABSENCE_PRIOR / (1.0 - SPEECH_ABSENCE_PRIOR);
            let presence = 1.0 / (1.0 + odds * (1.0 + xi) * (-nu).exp());
            let presence = presence.clamp(0.0, 1.0);

            let gain = (lsa.max(OMLSA_GAIN_FLOOR).powf(presence)
                * OMLSA_GAIN_FLOOR.powf(1.0 - presence))
            .clamp(OMLSA_GAIN_FLOOR, 1.0);

            prev_gain[bin] = gain;
            prev_gamma[bin] = gamma;

            frame[bin] *= gain;
            let mirror = DENOISE_FRAME - bin;
            // DC (bin 0) has no mirror, and Nyquist (bin N/2) *is* its own mirror — scaling it
            // through this branch as well would apply `gain` twice there.
            if mirror != bin && mirror < DENOISE_FRAME {
                frame[mirror] *= gain;
            }
        }

        inverse.process(&mut frame);
        let scale = 1.0 / DENOISE_FRAME as f32;
        for n in 0..DENOISE_FRAME {
            out[start + n] += frame[n].re * scale * window[n];
            weight[start + n] += window[n] * window[n];
        }
    }

    // A sample under-covered by the window stack cannot be normalized honestly: near the edges
    // out[n] is dominated by circular-convolution leakage from the rest of the frame, and
    // dividing that by a window energy as small as ~2e-6 manufactures a spike (measured 1.5x
    // input peak with a bare non-zero guard). Anything below a tenth of the steady-state COLA
    // sum (1.5 for periodic Hann at hop N/4) keeps the original PCM instead.
    const WOLA_MIN_WEIGHT: f32 = 0.15;
    for (sample, energy) in out.iter_mut().zip(weight.iter()) {
        if *energy > WOLA_MIN_WEIGHT {
            *sample /= *energy;
        }
    }
    // The head and tail lie outside any fully-stacked window and keep their original samples
    // rather than a partially-normalized reconstruction.
    let covered =
        starts.first().copied().unwrap_or(0)..starts.last().map_or(0, |last| last + DENOISE_FRAME);
    for (index, sample) in out.iter_mut().enumerate() {
        if !covered.contains(&index) || weight[index] <= WOLA_MIN_WEIGHT {
            *sample = pcm[index];
        }
    }
    out
}

/// The exponential integral `E₁(x) = ∫ₓ^∞ e^{−t}/t dt`, for `x > 0`.
///
/// This is the term that makes MMSE-LSA gentle rather than gating: it grows without bound as the
/// a priori SNR falls, so the log-amplitude estimate backs off smoothly instead of snapping shut.
/// Abramowitz & Stegun 5.1.53 below 1 and 5.1.56 above it; both are accurate to ~2e-7, far inside
/// what a spectral gain needs.
fn exponential_integral_e1(x: f32) -> f32 {
    if x <= 0.0 {
        // ν ≤ 0 cannot arise from a non-negative SNR, but a denormal would otherwise return NaN
        // and poison the frame.
        return 0.0;
    }
    let x = f64::from(x);
    let value = if x < 1.0 {
        // A&S 5.1.53: E₁(x) + ln x = polynomial in x.
        const A: [f64; 6] = [
            -0.577_215_664_9,
            0.999_991_93,
            -0.249_910_55,
            0.055_199_68,
            -0.009_760_04,
            0.001_078_57,
        ];
        let mut acc = 0.0;
        for (power, coefficient) in A.iter().enumerate() {
            acc += coefficient * x.powi(power as i32);
        }
        acc - x.ln()
    } else {
        // A&S 5.1.56: x·e^x·E₁(x) = rational in x.
        const A: [f64; 4] = [8.573_328_74, 18.059_016_97, 8.634_760_89, 0.267_773_734];
        const B: [f64; 4] = [9.573_322_34, 25.632_956_15, 21.099_653_08, 3.958_496_93];
        let numerator = x.powi(4) + A[0] * x.powi(3) + A[1] * x * x + A[2] * x + A[3];
        let denominator = x.powi(4) + B[0] * x.powi(3) + B[1] * x * x + B[2] * x + B[3];
        (numerator / denominator) / (x * x.exp())
    };
    value as f32
}

/// Dereverberation runs its own STFT, deliberately coarser in time than the denoiser's.
///
/// The two want opposite things. Denoising wants short frames so a gain change lands inside a
/// phoneme; prediction wants each frame to cover enough of the room's tail that a tractable
/// number of taps can span it. At a 5.3 ms hop, a 24-tap filter reaches 128 ms — against an
/// 810 ms reverb that removed 0.01 s of RT60, i.e. nothing (measured). A 10.7 ms hop with 40 taps
/// reaches ~427 ms, which is the fraction of the tail single-channel prediction can model without
/// the covariance becoming both enormous and ill-conditioned.
const DEREVERB_FRAME: usize = 1024;
const DEREVERB_HOP: usize = 256;

/// Prediction taps: ~427 ms of tail at [`DEREVERB_HOP`].
const DEREVERB_TAPS: usize = 40;

/// Frames skipped before prediction starts, so the direct sound and its early reflections are
/// never predictable from the regressor and therefore never subtracted. This delay is the whole
/// reason WPE dereverberates instead of just whitening the voice.
const DEREVERB_DELAY: usize = 2;

/// Alternations between "estimate the speech variance" and "re-fit the filter". The variance
/// estimate is what makes the fit ignore loud speech frames and key on the tail; two passes are
/// enough to converge in practice, three leaves margin.
const DEREVERB_ITERATIONS: usize = 3;

/// Diagonal loading on the covariance, relative to its own trace. Silent bins are rank-deficient
/// and would otherwise produce an arbitrary filter that injects noise instead of removing tail.
const DEREVERB_LOADING: f64 = 1e-4;

/// What a `--dereverb` enrollment measured, so the CLI reports the effect rather than asserting it.
#[derive(Clone, Copy, Debug)]
pub struct DereverbReport {
    /// Reverberation time equivalent of the reference, before dereverberation.
    pub before_rt60_s: f32,
    /// The same measure afterwards.
    pub after_rt60_s: f32,
}

/// Blind single-channel dereverberation by Weighted Prediction Error (Nakatani et al., 2010).
///
/// # Why this is a separate lever from `--denoise`
///
/// Reverb is *convolutive*: the microphone hears the voice convolved with the room's impulse
/// response. Denoising subtracts an *additive* stationary floor. The two do not overlap at all,
/// which is why running the denoiser on a reverberant reference moves the noise floor by 0.0 dB
/// and leaves the wetness untouched — measured, on exactly the recording that prompted this.
///
/// # Why it matters for enrollment specifically
///
/// The speaker encoder cannot separate voice from room, so a wet reference enrolls the room as
/// part of the speaker's identity and every utterance the clone speaks is rendered in that room
/// (measured: a 0.81 s reference produced a 0.79 s clone; a 0.66 s reference produced 0.68 s).
/// Drying the reference is therefore not cosmetic — it changes who the model thinks it is
/// imitating.
///
/// # The method
///
/// Late reverberation at frame `t` is, by construction, a linear function of the *past* of the
/// same signal: it is what earlier sound has decayed into. So per frequency bin, fit a linear
/// predictor from frames `t-D-L+1 ..= t-D` and subtract what it predicts. The delay `D` is what
/// protects the direct path: the speech itself is not predictable at that lag, the room's tail is.
///
/// The weighting is the "WPE" part and the reason it beats plain linear prediction. Each frame is
/// divided by the current estimate of the speech power there, so loud vowels — where the residual
/// is dominated by speech, not tail — stop dominating the fit. Estimating that power needs the
/// dereverberated signal, which needs the filter, so the two alternate for a few iterations.
///
/// Only late reverberation is removed. Early reflections arrive inside the protected delay by
/// design, so a very close, very live room is improved less than a distant one.
fn dereverb_reference(pcm: &[f32]) -> Vec<f32> {
    if pcm.len() < DEREVERB_FRAME * 4 {
        return pcm.to_vec();
    }
    let mut planner = rustfft::FftPlanner::<f32>::new();
    let forward = planner.plan_fft_forward(DEREVERB_FRAME);
    let inverse = planner.plan_fft_inverse(DEREVERB_FRAME);

    let window: Vec<f32> = (0..DEREVERB_FRAME)
        .map(|n| {
            let phase = std::f32::consts::TAU * n as f32 / DEREVERB_FRAME as f32;
            0.5 - 0.5 * phase.cos()
        })
        .collect();

    let bins = DEREVERB_FRAME / 2 + 1;
    let starts: Vec<usize> = (0..=pcm.len() - DEREVERB_FRAME)
        .step_by(DEREVERB_HOP)
        .collect();
    let frames = starts.len();
    if frames <= DEREVERB_DELAY + DEREVERB_TAPS + 2 {
        return pcm.to_vec();
    }

    // Observed spectra, kept complex: prediction needs phase, unlike the magnitude-only denoiser.
    let mut observed: Vec<Vec<Complex64>> = Vec::with_capacity(frames);
    let mut scratch: Vec<rustfft::num_complex::Complex<f32>> =
        vec![rustfft::num_complex::Complex::new(0.0, 0.0); DEREVERB_FRAME];
    for &start in &starts {
        for (slot, n) in scratch.iter_mut().zip(0..DEREVERB_FRAME) {
            *slot = rustfft::num_complex::Complex::new(pcm[start + n] * window[n], 0.0);
        }
        forward.process(&mut scratch);
        observed.push(
            scratch[..bins]
                .iter()
                .map(|value| Complex64::new(f64::from(value.re), f64::from(value.im)))
                .collect(),
        );
    }

    let mut desired = observed.clone();
    for _ in 0..DEREVERB_ITERATIONS {
        for bin in 0..bins {
            // Speech power per frame, from the current estimate. The floor keeps a silent frame
            // from receiving unbounded weight and hijacking the fit.
            let mut power: Vec<f64> = (0..frames).map(|t| desired[t][bin].norm_sqr()).collect();
            let mean = power.iter().sum::<f64>() / frames as f64;
            let floor = (mean * 1e-6).max(1e-12);
            for value in &mut power {
                *value = value.max(floor);
            }

            let taps = DEREVERB_TAPS;
            let mut covariance = vec![Complex64::new(0.0, 0.0); taps * taps];
            let mut cross = vec![Complex64::new(0.0, 0.0); taps];
            for t in (DEREVERB_DELAY + taps)..frames {
                let weight = 1.0 / power[t];
                // Regressor: the observed signal at increasing lag past the protected delay.
                let regressor: Vec<Complex64> = (0..taps)
                    .map(|lag| observed[t - DEREVERB_DELAY - lag][bin])
                    .collect();
                for row in 0..taps {
                    let scaled = regressor[row] * weight;
                    for column in row..taps {
                        covariance[row * taps + column] += scaled * regressor[column].conj();
                    }
                    cross[row] += scaled * observed[t][bin].conj();
                }
            }
            // Hermitian: fill the lower triangle from the upper one that was accumulated.
            for row in 0..taps {
                for column in 0..row {
                    covariance[row * taps + column] = covariance[column * taps + row].conj();
                }
            }
            let trace: f64 = (0..taps).map(|i| covariance[i * taps + i].re).sum();
            if trace <= 0.0 {
                continue;
            }
            let loading = trace / taps as f64 * DEREVERB_LOADING;
            for i in 0..taps {
                covariance[i * taps + i] += Complex64::new(loading, 0.0);
            }

            let Some(filter) = solve_complex_system(&mut covariance, &mut cross, taps) else {
                continue;
            };
            for t in 0..frames {
                if t < DEREVERB_DELAY + taps {
                    desired[t][bin] = observed[t][bin];
                    continue;
                }
                let mut tail = Complex64::new(0.0, 0.0);
                for (lag, coefficient) in filter.iter().enumerate() {
                    tail += coefficient.conj() * observed[t - DEREVERB_DELAY - lag][bin];
                }
                desired[t][bin] = observed[t][bin] - tail;
            }
        }
    }

    // Overlap-add the dereverberated spectra back, mirroring the conjugate half so the inverse
    // transform yields a real signal.
    let mut out = vec![0.0_f32; pcm.len()];
    let mut weight = vec![0.0_f32; pcm.len()];
    for (index, &start) in starts.iter().enumerate() {
        let mut frame = vec![rustfft::num_complex::Complex::new(0.0_f32, 0.0); DEREVERB_FRAME];
        for bin in 0..bins {
            let value = desired[index][bin];
            #[allow(clippy::cast_possible_truncation)]
            let value = rustfft::num_complex::Complex::new(value.re as f32, value.im as f32);
            frame[bin] = value;
            let mirror = DEREVERB_FRAME - bin;
            if mirror != bin && mirror < DEREVERB_FRAME {
                frame[mirror] = value.conj();
            }
        }
        inverse.process(&mut frame);
        let scale = 1.0 / DEREVERB_FRAME as f32;
        for n in 0..DEREVERB_FRAME {
            out[start + n] += frame[n].re * scale * window[n];
            weight[start + n] += window[n] * window[n];
        }
    }
    for (sample, energy) in out.iter_mut().zip(weight.iter()) {
        if *energy > 1e-6 {
            *sample /= *energy;
        }
    }
    let covered =
        starts.first().copied().unwrap_or(0)..starts.last().map_or(0, |last| last + DEREVERB_FRAME);
    for (index, sample) in out.iter_mut().enumerate() {
        if !covered.contains(&index) || weight[index] <= 1e-6 {
            *sample = pcm[index];
        }
    }
    out
}

/// Double-precision complex scalar for the normal equations.
///
/// The covariance is accumulated over thousands of frames and then inverted; doing that in f32
/// loses conditioning on quiet bins, which is where a bad filter does the most audible damage.
type Complex64 = rustfft::num_complex::Complex<f64>;

/// Solves `a x = b` by Gaussian elimination with partial pivoting, consuming both.
///
/// Returns `None` when the system is singular to working precision, which the caller treats as
/// "leave this bin alone" rather than as a failure — a bin with no energy has no tail to remove.
fn solve_complex_system(
    a: &mut [Complex64],
    b: &mut [Complex64],
    n: usize,
) -> Option<Vec<Complex64>> {
    for column in 0..n {
        let (pivot, magnitude) = (column..n).fold((column, 0.0_f64), |best, row| {
            let candidate = a[row * n + column].norm_sqr();
            if candidate > best.1 {
                (row, candidate)
            } else {
                best
            }
        });
        if magnitude <= f64::MIN_POSITIVE {
            return None;
        }
        if pivot != column {
            for k in 0..n {
                a.swap(pivot * n + k, column * n + k);
            }
            b.swap(pivot, column);
        }
        let diagonal = a[column * n + column];
        for row in (column + 1)..n {
            let factor = a[row * n + column] / diagonal;
            if factor == Complex64::new(0.0, 0.0) {
                continue;
            }
            for k in column..n {
                let value = a[column * n + k] * factor;
                a[row * n + k] -= value;
            }
            let value = b[column] * factor;
            b[row] -= value;
        }
    }
    let mut solution = vec![Complex64::new(0.0, 0.0); n];
    for row in (0..n).rev() {
        let mut accumulator = b[row];
        for k in (row + 1)..n {
            accumulator -= a[row * n + k] * solution[k];
        }
        solution[row] = accumulator / a[row * n + row];
    }
    Some(solution)
}

/// Reverberation time equivalent, in seconds, from the decay following speech offsets.
///
/// Reverb leaves no trace in a noise floor — what it does is stretch the energy envelope after
/// every stop. Measuring the median decay slope across offsets is what separates "the room rings"
/// from "the microphone hisses", two problems whose fixes have nothing in common. Returns `None`
/// when the audio has no clear offsets to measure.
pub(crate) fn reverb_time_s(pcm: &[f32]) -> Option<f32> {
    let hop = (SPEAKER_SAMPLE_RATE_HZ as usize) / 100; // 10 ms
    if pcm.len() < hop * 32 {
        return None;
    }
    let envelope: Vec<f32> = pcm
        .chunks_exact(hop)
        .map(|chunk| {
            let energy = chunk.iter().map(|s| s * s).sum::<f32>() / chunk.len() as f32;
            10.0 * (energy + 1e-9).log10()
        })
        .collect();
    let peak = envelope.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let span = 15_usize; // 150 ms of decay
    let mut slopes: Vec<f32> = Vec::new();
    for index in 1..envelope.len().saturating_sub(span) {
        if envelope[index] < peak - 25.0 || envelope[index] <= envelope[index - 1] {
            continue;
        }
        let drop = envelope[index] - envelope[index + span - 1];
        if drop < 6.0 {
            continue;
        }
        slopes.push(drop / (span as f32 * 0.01));
    }
    if slopes.is_empty() {
        return None;
    }
    slopes.sort_by(f32::total_cmp);
    let median = slopes[slopes.len() / 2];
    (median > 0.0).then(|| 60.0 / median)
}

/// Root-mean-square of the quietest decile of 50 ms windows, in dBFS.
///
/// Whole-signal RMS hides pause noise behind the speech that dominates it, so enrollment
/// diagnostics report the floor between words — the part a denoise actually moves.
fn pause_floor_dbfs(pcm: &[f32]) -> f32 {
    let span = (SPEAKER_SAMPLE_RATE_HZ as usize) / 20;
    if pcm.len() < span {
        return f32::NEG_INFINITY;
    }
    let mut windows: Vec<f32> = pcm
        .chunks_exact(span)
        .map(|chunk| {
            (chunk
                .iter()
                .map(|s| f64::from(*s) * f64::from(*s))
                .sum::<f64>()
                / chunk.len() as f64)
                .sqrt() as f32
        })
        .filter(|rms| *rms > 0.0)
        .collect();
    if windows.is_empty() {
        return f32::NEG_INFINITY;
    }
    windows.sort_by(f32::total_cmp);
    let keep = (windows.len() / 10).max(1);
    let mean = windows[..keep].iter().sum::<f32>() / keep as f32;
    20.0 * mean.log10()
}

/// One Lanczos tap: a sinc lowpass at `cutoff`, windowed by a wider sinc over `lobes`.
fn lanczos_tap(offset: f64, cutoff: f64, lobes: f64) -> f64 {
    let scaled = cutoff * offset;
    if scaled.abs() >= lobes {
        return 0.0;
    }
    sinc(scaled) * sinc(scaled / lobes)
}

/// Normalized sinc, `sin(pi x) / (pi x)`, with the removable singularity at zero filled in.
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        return 1.0;
    }
    let scaled = std::f64::consts::PI * x;
    scaled.sin() / scaled
}

/// Hands the engine a `PreparedText` that was computed before the weights were borrowed.
struct PreparedPassThrough {
    prepared: PreparedText,
}

impl TextPreparer for PreparedPassThrough {
    fn prepare(
        &self,
        _text: &str,
        _options: &NormalizationOptions,
    ) -> Result<PreparedText, TextPreparationError> {
        Ok(PreparedText::new(
            self.prepared.token_ids.clone(),
            NormalizationTrace {
                mode: self.prepared.normalization_trace.mode,
                unicode_version: self.prepared.normalization_trace.unicode_version.clone(),
                changes: self.prepared.normalization_trace.changes.clone(),
            },
        ))
    }
}

/// Routes Voice Lab's engine begin call through the request-local projected text and causal KV.
///
/// Every later frame remains the ordinary [`QwenGenerator`] path. Only fresh-prompt setup is
/// specialized, and the generator itself validates the prefix's prompt/model/route identity.
struct VoiceBatchGenerator<'model, 'plan> {
    inner: QwenGenerator<'model>,
    plan: Option<&'plan SharedXVectorSetup>,
}

impl VoiceBatchGenerator<'_, '_> {
    fn timings(&self) -> ftts_model_qwen::generate::GenerationTimings {
        self.inner.timings()
    }
}

impl FrameGenerator for VoiceBatchGenerator<'_, '_> {
    fn validate_request_language(
        &self,
        language: ftts_core::SynthesisLanguage,
    ) -> Result<(), GenerationError> {
        self.inner.validate_request_language(language)
    }

    fn prompt_geometry(
        &self,
        prepared: &PreparedText,
        mode: UtteranceStart,
    ) -> Result<PromptGeometry, GenerationError> {
        self.inner.prompt_geometry(prepared, mode)
    }

    fn begin_utterance(
        &mut self,
        prepared: &PreparedText,
        mode: UtteranceStart,
    ) -> Result<(), GenerationError> {
        let Some(plan) = self.plan else {
            return self.inner.begin_utterance(prepared, mode);
        };
        let newly_prepared = self.inner.begin_xvector_with_shared_prefix(
            &plan.projected_target,
            mode,
            plan.header_template.speaker_independent_prefix_len(),
            plan.shared_prefix.get(),
        )?;
        if let Some(prefix) = newly_prepared {
            // A comparison is serial today, but accepting a benign racing initializer keeps
            // this seam correct if a future throughput scheduler prepares two voices at once.
            let _ = plan.shared_prefix.set(prefix);
        }
        Ok(())
    }

    fn begin_utterance_with_checkpoint(
        &mut self,
        prepared: &PreparedText,
        mode: UtteranceStart,
        checkpoint: &dyn Fn() -> Result<(), ftts_core::EngineError>,
    ) -> Result<(), ftts_core::EngineError> {
        let Some(plan) = self.plan else {
            return self
                .inner
                .begin_utterance_with_checkpoint(prepared, mode, checkpoint);
        };
        let newly_prepared = self
            .inner
            .begin_xvector_with_shared_prefix_with_checkpoint(
                &plan.projected_target,
                mode,
                plan.header_template.speaker_independent_prefix_len(),
                plan.shared_prefix.get(),
                checkpoint,
            )?;
        if let Some(prefix) = newly_prepared {
            let _ = plan.shared_prefix.set(prefix);
        }
        Ok(())
    }

    fn appended_text_tokens(&self, prepared: &PreparedText) -> Result<u64, GenerationError> {
        // Keep rolling admission on the model's target-token count: prepared chunks also
        // contain assistant wrappers, which do not add speech or consume trailing rows.
        self.inner.appended_text_tokens(prepared)
    }

    fn append_text(&mut self, prepared: &PreparedText) -> Result<(), GenerationError> {
        self.inner.append_text(prepared)
    }

    fn append_text_with_checkpoint(
        &mut self,
        prepared: &PreparedText,
        checkpoint: &dyn Fn() -> Result<(), ftts_core::EngineError>,
    ) -> Result<(), ftts_core::EngineError> {
        self.inner.append_text_with_checkpoint(prepared, checkpoint)
    }

    fn finish_text(&mut self) -> Result<(), GenerationError> {
        self.inner.finish_text()
    }

    fn next_frame(&mut self) -> Result<ftts_core::FrameStep, GenerationError> {
        self.inner.next_frame()
    }

    fn next_frame_with_checkpoint(
        &mut self,
        checkpoint: &dyn Fn() -> Result<(), ftts_core::EngineError>,
    ) -> Result<ftts_core::FrameStep, ftts_core::EngineError> {
        self.inner.next_frame_with_checkpoint(checkpoint)
    }

    fn next_frames(
        generators: &mut [&mut Self],
        outputs: &mut [Result<ftts_core::FrameStep, GenerationError>],
    ) {
        let mut rows: Vec<_> = generators.iter_mut().map(|g| &mut g.inner).collect();
        QwenGenerator::next_frames(&mut rows, outputs);
    }

    fn next_frames_with_checkpoints(
        generators: &mut [&mut Self],
        checkpoints: &[ftts_core::WorkCheckpoint<'_>],
        outputs: &mut [Result<ftts_core::FrameStep, ftts_core::EngineError>],
    ) {
        let mut rows: Vec<_> = generators.iter_mut().map(|g| &mut g.inner).collect();
        QwenGenerator::next_frames_with_checkpoints(&mut rows, checkpoints, outputs);
    }
}

impl LoadedModel {
    /// The model-owned tokenizer, for hosts that buffer and prepare continuation
    /// chunks with exactly the loaded model's vocabulary, added tokens and regex mode.
    /// Reusing this instance avoids loading a second, potentially different tokenizer.
    pub fn shared_tokenizer(&self) -> &ftts_model_qwen::tokenizer::QwenTokenizer {
        &self.tokenizer
    }
}

/// A completed synthesis: the codes the talker produced and the audio they decode to.
pub struct SynthesizedAudio {
    /// Target language that selected the common prompt header, including explicit Auto.
    pub language: ftts_core::SynthesisLanguage,
    /// Observed model termination and effective admission ceiling.
    pub stop_reason: ftts_core::admission::StopReason,
    pub frame_limit: u64,
    pub utterance_start: ftts_core::UtteranceStart,
    pub normalization: Option<ftts_core::NormalizationTraceSummary>,
    pub seed: u64,
    pub sampling_mode: SamplingMode,
    /// Codec frames generated before the stop.
    pub frames: u64,
    /// Token ids that entered the model path, including the assistant wrapper.
    pub prepared_token_count: usize,
    /// Mono 24 kHz samples, or an empty vector if the packet sink opted out of retention.
    pub pcm: Vec<f32>,
    /// Time from synthesis start (prompt work + prefill + first frames) to the first decoded
    /// packet of PCM existing — and, when a [`PcmPacketSink`] is attached, to that packet
    /// having been DELIVERED through it, so live callers get an honest delivery time. `None`
    /// when the run produced no audio. Time-to-first-audio and real-time factor are different
    /// products (doctrine: report them separately); this is the TTFA half, excluding model
    /// load, which the `load` stage event already bounds.
    pub ttfa: Option<std::time::Duration>,
    /// Time to the first AUDIBLE sample delivered: like `ttfa`, but marked at the first
    /// delivered packet containing a sample above [`AUDIBLE_FLOOR`]. Vendors get caught
    /// reporting time-to-first-byte while shipping leading silence; the product metric
    /// (`run_complete.ttfa_ms`) prefers this value and falls back to `ttfa` only for
    /// output that never crosses the floor. Measurement-only: no sample is altered.
    pub ttfa_audible: Option<std::time::Duration>,
}

impl SynthesizedAudio {
    pub(crate) fn from_pcm_result(
        language: ftts_core::SynthesisLanguage,
        seed: u64,
        result: ftts_core::SynthesisResult,
        pcm: Vec<f32>,
        ttfa: Option<Duration>,
        ttfa_audible: Option<Duration>,
    ) -> Self {
        Self {
            language,
            stop_reason: result.stop_reason,
            frame_limit: result.frame_limit,
            utterance_start: result.utterance_start,
            normalization: Some(result.normalization),
            seed,
            sampling_mode: SamplingMode::Production,
            frames: result.generated_frames,
            prepared_token_count: result.prepared_token_count,
            pcm,
            ttfa,
            ttfa_audible,
        }
    }

    /// Accept only an utterance that reached model end-of-speech. Use this after draining
    /// streaming packets and before publishing a completed take.
    ///
    /// # Errors
    ///
    /// Reports cancellation or the generation limit that cut the utterance short.
    pub fn into_complete(self) -> Result<Self, FttsError> {
        use ftts_core::admission::StopReason;

        match self.stop_reason {
            StopReason::EndOfSpeech => Ok(self),
            StopReason::Cancelled => Err(FttsError::Cancelled("synthesis cancelled".to_owned())),
            reason @ (StopReason::FrameCapReached | StopReason::DurationLimitReached) => {
                Err(FttsError::BudgetTimeout(format!(
                    "{reason} after {} frames (limit {}); {}",
                    self.frames,
                    self.frame_limit,
                    reason
                        .remedy()
                        .unwrap_or("split the text into shorter chunks"),
                )))
            }
        }
    }
}

/// Low-overhead attribution for the most recent synthesis on this thread.
///
/// `codec_active` overlaps `generation`: the codec runs concurrently on its own worker, so these
/// fields are diagnostic durations rather than values that should be summed into `call`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SynthesisProfile {
    /// Wall time inside [`synthesize`], excluding model hydration.
    pub call: Duration,
    /// Wall time occupied by the engine generation loop.
    pub generation: Duration,
    /// Text projection, prompt assembly, and talker prefill.
    pub prefill: Duration,
    /// The fifteen dependent residual-code steps for emitted frames.
    pub microdecoder: Duration,
    /// Feedback-row gathering and assembly.
    pub feedback: Duration,
    /// Single-position talker forwards after emitted frames.
    pub talker: Duration,
    /// Active codec decode time on the concurrent worker.
    pub codec_active: Duration,
    /// Time spent in synchronous channel handoff of completed frames to the codec worker.
    ///
    /// This includes the small fixed send-call overhead as well as any actual wait for queue
    /// capacity, so it is an upper bound on codec backpressure rather than a pure blocking
    /// measurement. It is included in `generation`; it is split out so a bounded-queue experiment
    /// can distinguish reduced handoff pressure from a numerics/kernel change.
    pub codec_backpressure: Duration,
    /// Unhidden codec drain after generation closed the frame channel.
    ///
    /// This is the serial tail between the last generator step and the codec worker join. It is
    /// not included in `generation`, but it is included in the whole synthesis call.
    pub codec_tail: Duration,
    /// Whether the Apple codec worker accepted the opt-in user-initiated QoS request.
    pub codec_user_initiated_qos: bool,
    /// Frames emitted during this run.
    pub frames: u64,
    /// Int8 worker partitions used for this run.
    pub team_partitions: usize,
}

impl SynthesisProfile {
    const EMPTY: Self = Self {
        call: Duration::ZERO,
        generation: Duration::ZERO,
        prefill: Duration::ZERO,
        microdecoder: Duration::ZERO,
        feedback: Duration::ZERO,
        talker: Duration::ZERO,
        codec_active: Duration::ZERO,
        codec_backpressure: Duration::ZERO,
        codec_tail: Duration::ZERO,
        codec_user_initiated_qos: false,
        frames: 0,
        team_partitions: 0,
    };
}

impl SynthesisProfile {
    /// One-line JSON (milliseconds) — the `FTTS_SYNTH_PROFILE=<path>` report line.
    #[must_use]
    pub fn to_json(&self) -> String {
        let ms = |duration: Duration| duration.as_secs_f64() * 1e3;
        serde_json::json!({
            "event": "synthesis_profile",
            "call_ms": ms(self.call),
            "generation_ms": ms(self.generation),
            "prefill_ms": ms(self.prefill),
            "talker_ms": ms(self.talker),
            "microdecoder_ms": ms(self.microdecoder),
            "feedback_ms": ms(self.feedback),
            "codec_active_ms": ms(self.codec_active),
            "codec_backpressure_ms": ms(self.codec_backpressure),
            "codec_tail_ms": ms(self.codec_tail),
            "frames": self.frames,
            "team_partitions": self.team_partitions,
            "codec_partitions": ftts_kernels::team::codec_partitions(),
        })
        .to_string()
    }
}

/// `FTTS_SYNTH_PROFILE=<path>` appends each synthesis's [`SynthesisProfile`] to `path` as one
/// JSON line — the per-stage attribution the perf work sizes the generator/codec core split from.
///
/// A file, not stderr, deliberately: this runs on the synthesis thread, and the CLI's main thread
/// can hold the stderr lock while it waits on that thread (an `eprintln!` here deadlocked a run),
/// and under `--stream raw` stderr carries the robot events. Best effort: an unwritable path never
/// fails synthesis. Read once.
fn append_synth_profile_report(profile: &SynthesisProfile) {
    static PATH: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    let Some(path) = PATH.get_or_init(|| {
        std::env::var_os("FTTS_SYNTH_PROFILE")
            .filter(|value| !value.is_empty())
            .map(std::path::PathBuf::from)
    }) else {
        return;
    };
    let line = format!("{}\n", profile.to_json());
    let _ = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| std::io::Write::write_all(&mut file, line.as_bytes()));
}

thread_local! {
    static LAST_SYNTHESIS_PROFILE: Cell<SynthesisProfile> =
        const { Cell::new(SynthesisProfile::EMPTY) };
}

/// Returns the most recent [`synthesize`] profile recorded on this thread.
#[must_use]
pub fn last_synthesis_profile() -> SynthesisProfile {
    LAST_SYNTHESIS_PROFILE.with(Cell::get)
}

/// Receives each decoded PCM packet on the codec worker thread, the moment it exists.
///
/// `samples` are one packet's mono 24 kHz samples in `[-1, 1]` — `frames` × 1,920 of them,
/// fewer never; only the final packet of an utterance may carry fewer than the configured
/// packet's frames. Delivery happens before the packet joins the whole-utterance buffer, so
/// a consumer that blocks in `deliver` backpressures the codec worker, which backpressures
/// the generator through the bounded frame channel — that chain is the intended flow
/// control for live consumers, not a hazard. A `deliver` error ends the run: the worker
/// carries it to its join exactly like a codec failure, and the engine loop aborts on the
/// closed frame channel.
///
/// After the codec worker has joined successfully, [`Self::finish`] runs on the calling
/// thread to release a stateful output stage's delayed samples. Failed or cancelled runs
/// never call it. No sink method runs concurrently with another sink method.
pub trait PcmPacketSink: Send {
    /// Whether the caller also needs a full waveform in [`SynthesizedAudio::pcm`].
    /// A streaming consumer can disable this copy and still receive every packet.
    fn retain_pcm(&self) -> bool {
        true
    }

    /// Consumes one decoded packet.
    ///
    /// # Errors
    ///
    /// Any error aborts the synthesis run; the whole-utterance buffer is not returned.
    fn deliver(&mut self, samples: &[f32], frames: usize) -> Result<(), FttsError>;

    /// Finalizes a successful stream after the codec worker has joined.
    ///
    /// The default has no delayed output. Stateful format adapters may flush their final
    /// samples here. A failed or cancelled synthesis leaves its buffered tail undelivered;
    /// callers must drop or explicitly reset that adapter before starting another utterance.
    /// This runs on the synthesis caller's thread, with cancellation checked before and
    /// after the call. A blocking consumer should also honor cancellation while it waits.
    ///
    /// # Errors
    ///
    /// A final write or encoding failure fails the synthesis instead of reporting success.
    fn finish(&mut self) -> Result<(), FttsError> {
        Ok(())
    }
}

/// Reject invalid model output before a sink can quantize it into plausible silence.
pub(crate) fn validate_pcm(samples: &[f32]) -> Result<(), FttsError> {
    if let Some(index) = samples.iter().position(|sample| !sample.is_finite()) {
        return Err(FttsError::Generic(format!(
            "synthesis produced a non-finite PCM sample at index {index}"
        )));
    }
    Ok(())
}

fn deliver_pcm_packet(
    sink: &mut Option<&mut dyn PcmPacketSink>,
    waveform: &mut Vec<f32>,
    samples: &[f32],
    frames: usize,
) -> Result<(), FttsError> {
    validate_pcm(samples)?;
    if let Some(sink) = sink {
        sink.deliver(samples, frames)?;
        if !sink.retain_pcm() {
            return Ok(());
        }
    }
    waveform.extend_from_slice(samples);
    Ok(())
}

/// The scope has joined every codec task before this final delivery decision. Keeping the
/// outcome and sink together prevents a failed worker or cancelled request flushing a tail.
fn finish_pcm_delivery<T>(
    outcome: Result<T, FttsError>,
    sink: &mut Option<&mut dyn PcmPacketSink>,
    cancellation: &CancellationToken,
) -> Result<T, FttsError> {
    let value = outcome?;
    cancellation.checkpoint().map_err(engine_error)?;
    if let Some(sink) = sink {
        sink.finish()?;
    }
    cancellation.checkpoint().map_err(engine_error)?;
    Ok(value)
}

/// Run one utterance end to end: text, codes, PCM.
///
/// `pcm_sink`, when present, receives every decoded packet during synthesis (see
/// [`PcmPacketSink`]). The result also includes the completed waveform unless the sink
/// opts out through [`PcmPacketSink::retain_pcm`]. A successful return includes the sink's
/// finalization; an error or cancellation never flushes a stateful sink's delayed tail.
///
/// `packet_frames` is the codec packet size in 80 ms frames — an execution-policy
/// parameter (profiles: interactive→1, balanced/strict→4), never silently equated with
/// the model frame. Streamed output is bit-identical to offline decode under EVERY
/// packet schedule (the standing streaming==batch gate), so this dial trades only
/// first-audio latency against per-packet overhead: 1-frame packets deliver ~240 ms
/// sooner than 4-frame ones and cost one extra `stream_push` per frame (~noise at
/// 12.5 Hz).
///
/// # Errors
///
/// Engine refusals (admission, budget, cancellation) and model refusals are mapped to their CLI
/// exit classes; a zero-frame generation is reported rather than written out as an empty file.
/// Packet cadences outside `1..=1024` are refused as usage errors; product profiles
/// use 1, 2, or 4 and the wider range exists for conformance schedules.
#[allow(clippy::too_many_arguments)]
pub fn synthesize(
    model: &LoadedModel,
    engine: &TtsEngine,
    request: &SynthesisRequest,
    voice: &VoiceConditioning,
    seed: u64,
    cancellation: &CancellationToken,
    observer: &dyn SynthesisObserver,
    packet_frames: usize,
    text_feed: Option<&ftts_core::BoundedReceiver<ftts_core::TextControl>>,
    pcm_sink: Option<&mut dyn PcmPacketSink>,
) -> Result<SynthesizedAudio, FttsError> {
    synthesize_inner(
        model,
        engine,
        request,
        voice,
        None,
        false,
        seed,
        cancellation,
        observer,
        packet_frames,
        text_feed,
        pcm_sink,
    )
}

/// Synthesizes a document chunk after the caller has normalized the whole document.
///
/// `request.text` is encoded exactly as supplied: neither NFC nor pronunciation rules
/// run again. The caller retains the document's normalization trace; this chunk reports
/// no additional changes. Both x-vector and ICL conditioning retain the ordinary prompt
/// admission, cancellation, and decoding path. Reference transcripts still receive their
/// own normal text preparation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn synthesize_normalized(
    model: &LoadedModel,
    engine: &TtsEngine,
    request: &SynthesisRequest,
    voice: &VoiceConditioning,
    seed: u64,
    cancellation: &CancellationToken,
    observer: &dyn SynthesisObserver,
    packet_frames: usize,
    pcm_sink: Option<&mut dyn PcmPacketSink>,
) -> Result<SynthesizedAudio, FttsError> {
    synthesize_inner(
        model,
        engine,
        request,
        voice,
        None,
        true,
        seed,
        cancellation,
        observer,
        packet_frames,
        None,
        pcm_sink,
    )
}

fn prepare_target_text(
    tokenizer: &QwenTokenizer,
    request: &SynthesisRequest,
    already_normalized: bool,
) -> Result<PreparedText, FttsError> {
    let raw = if already_normalized {
        let token_ids = tokenizer
            .encode_normalized(&request.text)
            .map_err(|error| FttsError::Input(format!("text preparation failed: {error}")))?;
        PreparedText::new(
            token_ids,
            NormalizationTrace {
                mode: request.normalization_options.mode,
                unicode_version: ftts_model_qwen::tokenizer::unicode_version(),
                changes: Vec::new(),
            },
        )
    } else {
        tokenizer
            .prepare(&request.text, &request.normalization_options)
            .map_err(|error| FttsError::Input(format!("text preparation failed: {error}")))?
    };
    Ok(PreparedText::new(
        TalkerCheckpoint::wrap_target_ids(&raw.token_ids),
        raw.normalization_trace,
    ))
}

/// Voice-independent work shared by a fair multi-voice comparison.
///
/// The tokenizer, assistant wrapper, sparse cold-text row gather, projected target rows,
/// constant header rows, and causal talker KV before the speaker position depend on the
/// utterance and normalization policy, not the speaker x-vector. Preparing them once prevents
/// an `N`-voice comparison from repeating that setup `N` times. The speaker still enters the
/// prompt prefill, so every autoregressive generation remains separate; sharing anything after
/// that point would silently stop comparing real voices.
pub struct PreparedXVectorSynthesis {
    model_identity: u64,
    request: SynthesisRequest,
    prepared: PreparedText,
    table: TextEmbeddingTable,
    shared: Option<SharedXVectorSetup>,
}

/// One independently configured request in a native x-vector synthesis cohort.
///
/// The plan owns this request's prepared text, normalization and target language.
/// Several rows may borrow one plan, or each row may use a different plan prepared
/// from the same [LoadedModel]. Speaker conditioning, sampler seed, cancellation
/// and packet schedule remain local to this row. Plans and speaker vectors are
/// borrowed for the duration of the blocking call and are never modified.
pub struct PreparedXVectorBatchRequest<'a> {
    /// Text plan produced by [prepare_xvector_synthesis_with_policy].
    pub plan: &'a PreparedXVectorSynthesis,
    /// A finite, 1,024-element speaker embedding.
    pub speaker: &'a [f32],
    /// Independent production-sampler seed.
    pub seed: u64,
    /// Caller-owned cancellation; cancelling it affects only rows sharing it.
    pub cancellation: &'a CancellationToken,
    /// Native PCM packet size in 1..=MAX_CODEC_PACKET_FRAMES.
    pub packet_frames: usize,
}

struct SharedXVectorSetup {
    projected_target: Vec<HiddenState>,
    header_template: XVectorPromptTemplate,
    tts_eos: HiddenState,
    shared_prefix: std::sync::OnceLock<TalkerPromptPrefix>,
}

/// Prepares the voice-independent half of an x-vector synthesis request.
///
/// # Errors
///
/// Returns the same named tokenizer or checkpoint-row failures as [`synthesize`].
pub fn prepare_xvector_synthesis(
    model: &LoadedModel,
    request: &SynthesisRequest,
) -> Result<PreparedXVectorSynthesis, FttsError> {
    prepare_xvector_synthesis_with_policy(
        model,
        request,
        ftts_core::process_engine_config().admission,
    )
}

/// Prepares shared text and prefix state under the same resource policy as the consuming engine.
///
/// # Errors
///
/// Rejects a prompt that exceeds its token or KV budget before gathering or projecting weights.
pub fn prepare_xvector_synthesis_with_policy(
    model: &LoadedModel,
    request: &SynthesisRequest,
    policy: ftts_core::admission::AdmissionPolicy,
) -> Result<PreparedXVectorSynthesis, FttsError> {
    let prepared_raw = model
        .tokenizer
        .prepare(&request.text, &request.normalization_options)
        .map_err(|error| FttsError::Input(format!("text preparation failed: {error}")))?;
    let wrapped = TalkerCheckpoint::wrap_target_ids(&prepared_raw.token_ids);
    admit_synthesis_prompt(policy, &wrapped, request.language, None, false, &|_| {})?;
    let ids = TalkerCheckpoint::utterance_text_ids(&wrapped);
    let table = model
        .talker
        .gather_text_rows(&ids)
        .map_err(checkpoint_error)?;
    static SHARED_PREFIX_ENABLED: OnceLock<bool> = OnceLock::new();
    let shared = if *SHARED_PREFIX_ENABLED
        .get_or_init(|| ftts_kernels::route::optimized_default("FTTS_VOICE_LAB_SHARED_PREFIX"))
    {
        let prompt_ids = ftts_model_qwen::prompt::extract_prompt_text_ids(&wrapped, None)
            .map_err(|error| FttsError::Input(format!("prompt text extraction failed: {error}")))?;
        Some(SharedXVectorSetup {
            projected_target: model.talker.project_text_ids(&table, &prompt_ids.target),
            header_template: model
                .talker
                .xvector_header_template(&table, request.language),
            tts_eos: model.talker.tts_eos(&table),
            shared_prefix: std::sync::OnceLock::new(),
        })
    } else {
        None
    };
    Ok(PreparedXVectorSynthesis {
        model_identity: model.identity,
        request: request.clone(),
        prepared: PreparedText::new(wrapped, prepared_raw.normalization_trace),
        table,
        shared,
    })
}

/// Synthesizes one real voice from a shared x-vector text plan.
///
/// This is the multi-voice comparison seam: callers prepare once, then invoke this
/// function serially for every speaker. Serial execution is intentional on phones—the
/// loaded weights and text plan are shared while only one KV cache and codec workspace
/// exists at a time.
///
/// # Errors
///
/// The same engine, speaker-width, cancellation, and output failures as [`synthesize`].
#[allow(clippy::too_many_arguments)]
pub fn synthesize_prepared_xvector(
    model: &LoadedModel,
    engine: &TtsEngine,
    plan: &PreparedXVectorSynthesis,
    speaker: &[f32],
    seed: u64,
    cancellation: &CancellationToken,
    observer: &dyn SynthesisObserver,
    packet_frames: usize,
    pcm_sink: Option<&mut dyn PcmPacketSink>,
) -> Result<SynthesizedAudio, FttsError> {
    ensure_prepared_model_identity(plan.model_identity, model.identity)?;
    synthesize_inner(
        model,
        engine,
        &plan.request,
        &VoiceConditioning::XVector(speaker.to_vec()),
        Some(plan),
        false,
        seed,
        cancellation,
        observer,
        packet_frames,
        None,
        pcm_sink,
    )
}

fn speaker_header(
    model: &LoadedModel,
    table: &TextEmbeddingTable,
    shared: Option<&SharedXVectorSetup>,
    speaker: &[f32],
    language: ftts_core::SynthesisLanguage,
) -> Result<ftts_model_qwen::prompt::PromptHeader, FttsError> {
    match shared {
        Some(shared) => shared.header_template.with_speaker(speaker),
        None => model.talker.xvector_header(table, speaker, language),
    }
    .map_err(checkpoint_error)
}

fn prompt_eos(
    model: &LoadedModel,
    table: &TextEmbeddingTable,
    shared: Option<&SharedXVectorSetup>,
) -> HiddenState {
    shared.map_or_else(|| model.talker.tts_eos(table), |p| p.tts_eos.clone())
}

struct PreparedVoicePrompt {
    header: ftts_model_qwen::prompt::PromptHeader,
    mode: PromptMode,
    reference: Option<ReferencePrompt>,
}

/// Both native synthesis paths use the same conditioning. Reference wrappers
/// stay intact for assembly; only the sparse-row gather slices them.
fn prepare_voice_prompt(
    model: &LoadedModel,
    table: &TextEmbeddingTable,
    voice: &VoiceConditioning,
    language: ftts_core::SynthesisLanguage,
    wrapped_reference: Option<(Vec<u32>, usize)>,
    shared: Option<&SharedXVectorSetup>,
) -> Result<PreparedVoicePrompt, FttsError> {
    match voice {
        VoiceConditioning::XVector(speaker) => Ok(PreparedVoicePrompt {
            header: speaker_header(model, table, shared, speaker, language)?,
            mode: PromptMode {
                clone_mode: CloneMode::XVector,
                non_streaming_mode: false,
            },
            reference: None,
        }),
        VoiceConditioning::Icl {
            codec_codes,
            embedding,
            ..
        } => {
            let (wrapped_ids, _) = wrapped_reference.ok_or_else(|| {
                FttsError::Input("ICL conditioning requires a tokenized transcript".to_owned())
            })?;
            Ok(PreparedVoicePrompt {
                header: model
                    .talker
                    .icl_header(table, embedding, language)
                    .map_err(checkpoint_error)?,
                mode: PromptMode {
                    clone_mode: CloneMode::Icl,
                    non_streaming_mode: false,
                },
                reference: Some(ReferencePrompt {
                    wrapped_ids,
                    codec: model
                        .talker
                        .icl_reference_codec_frames(codec_codes)
                        .map_err(checkpoint_error)?,
                }),
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn prompt_generator<'w>(
    model: &'w LoadedModel,
    table: &'w TextEmbeddingTable,
    microdecoder_weights: ftts_model_qwen::microdecoder::MicrodecoderWeights<'w>,
    prompt_mode: PromptMode,
    header: ftts_model_qwen::prompt::PromptHeader,
    tts_eos: HiddenState,
    reference: Option<ReferencePrompt>,
    seed: u64,
) -> QwenGenerator<'w> {
    // The fused int8 tables are a process asset, not an utterance one: the first utterance on
    // this LoadedModel pays the ~146 ms Q8-table build and every later one borrows the same
    // Arc (the wasm engine has cached `hydrated.int8` across presses since its first release).
    // new_with_artifact would rebuild identical tables per call from the same weights and
    // artifact; lending the prepared ones changes no bytes — the route is built from exactly
    // the config below, and assemble() is shared by both constructors.
    let generator_config = QwenGeneratorConfig {
        talker_config: TalkerConfig::default(),
        talker_weights: model
            .talker
            .talker_weights(&model.talker.talker_layer_weights()),
        text: model.talker.text_weights(table),
        cold_rows: Some(&model.talker),
        feedback: model.talker.feedback_tables(),
        microdecoder_config: MicrodecoderConfig::default(),
        microdecoder_weights,
        prompt_mode,
        header,
        tts_eos,
        reference,
        // The PRODUCT samples, exactly as the pinned upstream runtime does
        // (generation_config.json: do_sample=true, T=0.9, top_k=50, repetition_penalty=1.05,
        // subtalker likewise); canonical greedy remains the conformance decoder only. The p7r
        // forensics that certified this path: our talker draw stack matched torch's choices
        // code-for-code for seven straight frames from the same prefill, the silence defect was
        // the subtalker being forced greedy under a sampled talker (a measured silence
        // attractor the reference reproduces in that mismatched configuration), and with the
        // subtalker sampling per depth the engine's utterance envelope matches the reference's
        // sampled runs (peak frame RMS 0.086 with trailing silence). Determinism scope: build +
        // ISA + sampler version + seed, 16 draws per frame.
        sampling_mode: SamplingMode::Production,
        seed,
    };
    let int8 = model.int8_route.get_or_init(|| {
        let artifact = model.artifact.as_deref();
        let micro_pack = artifact.and_then(crate::micro_pack::load);
        prepare_int8_route_with_micro_pack(
            &generator_config.talker_config,
            &generator_config.talker_weights,
            &generator_config.microdecoder_config,
            &generator_config.microdecoder_weights,
            artifact,
            micro_pack,
        )
        .map(std::sync::Arc::new)
    });
    QwenGenerator::new_with_prepared_int8(generator_config, int8.clone())
}

/// One independent utterance in a shared-model batch.
///
/// Text, language, normalization, voice, sampling seed, cancellation, and packet
/// schedule belong to this row. QUALITY voices retain their transcript and codec
/// conditioning. All rows start fresh; use the live-session API for continuations.
pub struct BatchSynthesisRequest<'a> {
    pub request: &'a SynthesisRequest,
    pub voice: &'a VoiceConditioning,
    pub seed: u64,
    pub cancellation: CancellationToken,
    pub packet_frames: usize,
}

struct BatchTextPlan {
    prepared: PreparedText,
    wrapped_reference: Option<(Vec<u32>, usize)>,
    reference_codes: Vec<u32>,
    admission: ftts_core::admission::AdmissionPlan,
}

fn validate_batch_config(
    count: usize,
    config: ftts_core::batching::BatchSchedulerConfig,
) -> Result<(), FttsError> {
    use ftts_core::batching::BatchingPolicy;
    if config.max_admitted_streams == 0
        || matches!(
            config.policy,
            BatchingPolicy::Throughput {
                max_batch_size: 0,
                ..
            }
        )
    {
        return Err(FttsError::Usage(
            "batch limits must be greater than zero".to_owned(),
        ));
    }
    if count > config.max_admitted_streams {
        return Err(FttsError::Usage(format!(
            "batch has {count} requests, exceeding the {}-stream limit",
            config.max_admitted_streams,
        )));
    }
    Ok(())
}

fn prepare_batch_text(
    tokenizer: &QwenTokenizer,
    row: &BatchSynthesisRequest<'_>,
    policy: ftts_core::admission::AdmissionPolicy,
    codec_batch_scratch_bytes: u64,
) -> Result<BatchTextPlan, FttsError> {
    prepare_batch_text_for_start(
        tokenizer,
        row,
        policy,
        codec_batch_scratch_bytes,
        UtteranceStart::Fresh,
    )
}

fn prepare_batch_text_for_start(
    tokenizer: &QwenTokenizer,
    row: &BatchSynthesisRequest<'_>,
    mut policy: ftts_core::admission::AdmissionPolicy,
    codec_batch_scratch_bytes: u64,
    start_mode: UtteranceStart,
) -> Result<BatchTextPlan, FttsError> {
    use ftts_core::audio::SAMPLES_PER_FRAME;
    use ftts_model_qwen::codec::{CODEBOOK_SIZE, CODEC_GROUPS};
    use ftts_model_qwen::streaming::MAX_REFERENCE_FRAMES;

    row.cancellation.checkpoint().map_err(engine_error)?;
    codec_packet_code_capacity(row.packet_frames)?;
    if row.request.text.trim().is_empty() {
        return Err(FttsError::Input("batch text must not be empty".to_owned()));
    }
    let embedding = row.voice.embedding();
    if embedding.len() != TALKER_HIDDEN || embedding.iter().any(|value| !value.is_finite()) {
        return Err(FttsError::Input(format!(
            "batch voice requires {TALKER_HIDDEN} finite speaker values"
        )));
    }
    let reference_codes = match row.voice {
        VoiceConditioning::XVector(_) => Vec::new(),
        VoiceConditioning::Icl {
            transcript,
            codec_codes,
            ..
        } => {
            if transcript.trim().is_empty() {
                return Err(FttsError::Input(
                    "ICL transcript must not be empty".to_owned(),
                ));
            }
            if codec_codes.is_empty()
                || codec_codes.len() % CODEC_GROUPS != 0
                || codec_codes.len() / CODEC_GROUPS > MAX_REFERENCE_FRAMES
            {
                return Err(FttsError::Input(format!(
                    "ICL reference requires 1..={MAX_REFERENCE_FRAMES} complete {CODEC_GROUPS}-code frames"
                )));
            }
            if let Some(index) = codec_codes
                .iter()
                .position(|code| usize::from(*code) >= CODEBOOK_SIZE)
            {
                return Err(FttsError::Input(format!(
                    "ICL reference code {index} is outside the {CODEBOOK_SIZE}-entry codebook"
                )));
            }
            codec_codes.iter().map(|code| u32::from(*code)).collect()
        }
    };
    let raw = if start_mode == UtteranceStart::Continuation {
        live::prepare_continuation_chunk(
            tokenizer,
            &row.request.text,
            &row.request.normalization_options,
        )?
    } else {
        tokenizer
            .prepare(&row.request.text, &row.request.normalization_options)
            .map_err(|error| FttsError::Input(format!("text preparation failed: {error}")))?
    };
    if start_mode == UtteranceStart::Continuation && raw.token_ids.is_empty() {
        return Err(FttsError::Input(
            "an initial live continuation must contain target tokens after normalization".into(),
        ));
    }
    let prepared = PreparedText::new(
        TalkerCheckpoint::wrap_target_ids(&raw.token_ids),
        raw.normalization_trace,
    );
    let wrapped_reference = row.voice.wrapped_reference(tokenizer)?;
    // Match the concrete PCM facade's code/PCM buffers and Qwen conversion scratch.
    // Include retained cohort activations before gathering cold rows or projected
    // ICL frames. The engine repeats the exact admission at dispatch.
    let packet_codes = row.packet_frames as u64 * CODEC_GROUPS as u64;
    let packet_samples = row.packet_frames as u64 * SAMPLES_PER_FRAME as u64;
    let packet_bytes = (packet_codes + packet_samples) * size_of::<u32>() as u64;
    let conversion_bytes = packet_codes.max(reference_codes.len() as u64) * size_of::<i32>() as u64;
    policy.ring_buffer_bytes = policy
        .ring_buffer_bytes
        .checked_add(packet_bytes)
        .and_then(|bytes| bytes.checked_add(conversion_bytes))
        .and_then(|bytes| bytes.checked_add(codec_batch_scratch_bytes))
        .ok_or_else(|| {
            engine_error(EngineError::ResourceAdmission(
                ftts_core::admission::AdmissionRejection::Overflow {
                    term: "batch codec packet buffers",
                },
            ))
        })?;
    let admission = synthesis_prompt_plan(
        policy,
        &prepared.token_ids,
        row.request.language,
        wrapped_reference
            .as_ref()
            .map(|(ids, frames)| (ids.as_slice(), *frames)),
        start_mode == UtteranceStart::Continuation,
        &|_| {},
    )?;
    row.cancellation.checkpoint().map_err(engine_error)?;
    Ok(BatchTextPlan {
        prepared,
        wrapped_reference,
        reference_codes,
        admission,
    })
}

fn prepare_batch_request(
    model: &LoadedModel,
    engine: &TtsEngine,
    row: &BatchSynthesisRequest<'_>,
) -> Result<BatchTextPlan, FttsError> {
    // Reject cancellation and invalid cadence before sizing the codec workspace.
    row.cancellation.checkpoint().map_err(engine_error)?;
    codec_packet_code_capacity(row.packet_frames)?;
    prepare_batch_text(
        &model.tokenizer,
        row,
        engine.admission_policy(),
        model.codec.batch_packet_scratch_bytes(row.packet_frames),
    )
}

/// Exact per-row inference reservations, before gathering model rows or creating generators.
/// Buffered transports add their retained output to these plans and count shared weights once.
/// Dispatch repeats this preflight so cancellation and caller policy remain authoritative.
pub(crate) fn batch_admission_plans(
    model: &LoadedModel,
    engine: &TtsEngine,
    requests: &[BatchSynthesisRequest<'_>],
) -> Vec<Result<ftts_core::admission::AdmissionPlan, FttsError>> {
    requests
        .iter()
        .map(|row| prepare_batch_request(model, engine, row).map(|plan| plan.admission))
        .collect()
}

/// Reserve shared weights once plus the actual private footprint of each row.
/// Unequal utterances must not be forced into equal budget slices.
fn admit_batch_plans<'a>(
    plans: impl IntoIterator<Item = &'a ftts_core::admission::AdmissionPlan>,
    budget_bytes: u64,
) -> Result<(), FttsError> {
    let mut weights = 0;
    let mut private = 0_u64;
    let overflow = || {
        engine_error(EngineError::ResourceAdmission(
            ftts_core::admission::AdmissionRejection::Overflow {
                term: "aggregate batch reservation",
            },
        ))
    };
    for plan in plans {
        weights = weights.max(plan.weights_resident_bytes);
        private = private
            .checked_add(
                plan.predicted_peak_bytes
                    .checked_sub(plan.weights_resident_bytes)
                    .ok_or_else(overflow)?,
            )
            .ok_or_else(overflow)?;
    }
    let predicted_peak_bytes = weights.checked_add(private).ok_or_else(overflow)?;
    if predicted_peak_bytes > budget_bytes {
        return Err(engine_error(EngineError::BatchResourceAdmission {
            predicted_peak_bytes,
            budget_bytes,
        }));
    }
    Ok(())
}

/// Stream heterogeneous utterances through one shared Qwen model and engine lease.
///
/// Every callback and returned result uses the original request index, including
/// when a preceding row is invalid or cancelled. Preparation, decoder, model,
/// and callback failures affect only their own row. Successful results distinguish
/// model EOS from a reached frame cap. Previously delivered PCM remains the
/// caller's partial recording after a failure.
///
/// All valid rows' prompt KV, packet buffers, conversion scratch, and retained
/// codec batch activations are admitted together before cold-row gathers,
/// projected references, or generator construction. Shared weights count once.
/// This is the configured payload bound, not a process-RSS guarantee; caller-owned
/// inputs, allocator capacity, and other model temporaries are excluded.
///
/// PCM is finite mono 24 kHz f32, without tail trimming or resampling. Callbacks
/// supply blocking backpressure and must return or cooperate with cancellation.
/// Compatible rows share the existing talker, residual and codec execution paths;
/// this API makes no unmeasured throughput claim. Finite batches dispatch
/// immediately, so queue_delay does not impose an artificial wait.
///
/// # Errors
/// Invalid batch bounds, aggregate memory refusal, or an unavailable engine lease
/// fail the outer result. Row-local failures are returned in input order. Empty or
/// entirely refused batches do not initialize the shared int8 route.
pub fn synthesize_batch_to(
    model: &LoadedModel,
    engine: &TtsEngine,
    requests: &[BatchSynthesisRequest<'_>],
    config: ftts_core::batching::BatchSchedulerConfig,
    mut consume_pcm: impl FnMut(usize, &[f32], usize) -> Result<(), GenerationError>,
) -> Result<Vec<Result<ftts_core::PcmSynthesisResult, FttsError>>, FttsError> {
    use ftts_core::{PreparedBatchRequest, PreparedCodecBatchRequest};
    use ftts_model_qwen::streaming::{CodecConditioning, QwenStreamingDecoder};

    validate_batch_config(requests.len(), config)?;
    let mut outcomes: Vec<Option<Result<ftts_core::PcmSynthesisResult, FttsError>>> =
        (0..requests.len()).map(|_| None).collect();
    let mut text_plans = Vec::with_capacity(requests.len());
    for (index, row) in requests.iter().enumerate() {
        let plan = prepare_batch_request(model, engine, row);
        match plan {
            Ok(plan) => text_plans.push(Some(plan)),
            Err(error) => {
                text_plans.push(None);
                outcomes[index] = Some(Err(error));
            }
        }
    }
    admit_batch_plans(
        text_plans
            .iter()
            .filter_map(|plan| plan.as_ref().map(|plan| &plan.admission)),
        engine.admission_policy().budget_bytes,
    )?;
    let mut indices = Vec::new();
    let mut tables = Vec::new();
    let mut prompts = Vec::new();
    for (index, plan) in text_plans.iter_mut().enumerate() {
        let Some(plan) = plan else { continue };
        let row = &requests[index];
        let prepared = (|| {
            row.cancellation.checkpoint().map_err(engine_error)?;
            let reference_inner = plan
                .wrapped_reference
                .as_ref()
                .map(|(ids, _)| ftts_model_qwen::prompt::reference_text_ids(ids))
                .transpose()
                .map_err(|error| FttsError::Input(error.to_string()))?
                .unwrap_or_default();
            let ids = TalkerCheckpoint::utterance_text_ids_with_reference(
                &plan.prepared.token_ids,
                reference_inner,
            );
            let table = model
                .talker
                .gather_text_rows(&ids)
                .map_err(checkpoint_error)?;
            row.cancellation.checkpoint().map_err(engine_error)?;
            let prompt = prepare_voice_prompt(
                model,
                &table,
                row.voice,
                row.request.language,
                plan.wrapped_reference.take(),
                None,
            )?;
            row.cancellation.checkpoint().map_err(engine_error)?;
            Ok((table, prompt))
        })();
        match prepared {
            Ok((table, prompt)) => {
                indices.push(index);
                tables.push(table);
                prompts.push(prompt);
            }
            Err(error) => outcomes[index] = Some(Err(error)),
        }
    }
    if !indices.is_empty() {
        let layers = model.talker.microdecoder_layer_weights();
        let heads = model.talker.microdecoder_head_slices();
        let weights = model.talker.microdecoder_weights(
            &layers,
            model.talker.residual_embedding_source(),
            &heads,
        );
        let mut decoders = indices
            .iter()
            .map(|&index| {
                let plan = text_plans[index].as_ref().expect("validated batch row");
                let conditioning = if requests[index].voice.is_xvector() {
                    CodecConditioning::XVector
                } else {
                    CodecConditioning::Icl {
                        reference_codes: &plan.reference_codes,
                    }
                };
                // These bounds/codebook checks already ran before any model setup.
                QwenStreamingDecoder::new(&model.codec, conditioning).map_err(engine_error)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut rows = Vec::with_capacity(indices.len());
        let mut dispatched_indices = Vec::with_capacity(indices.len());
        for (((&index, table), prompt), decoder) in
            indices.iter().zip(&tables).zip(prompts).zip(&mut decoders)
        {
            let row = &requests[index];
            if let Err(error) = row.cancellation.checkpoint() {
                outcomes[index] = Some(Err(engine_error(error)));
                continue;
            }
            dispatched_indices.push(index);
            rows.push(PreparedCodecBatchRequest {
                request: PreparedBatchRequest {
                    prepared: text_plans[index]
                        .as_ref()
                        .expect("validated batch row")
                        .prepared
                        .clone(),
                    generator: prompt_generator(
                        model,
                        table,
                        weights.clone(),
                        prompt.mode,
                        prompt.header,
                        prompt_eos(model, table, None),
                        prompt.reference,
                        row.seed,
                    ),
                    cancellation: row.cancellation.clone(),
                },
                decoder,
                packet_frames: row.packet_frames,
            });
        }
        let completed = engine
            .synthesize_prepared_codec_batch_to(rows, config, |row, samples, frames| {
                consume_pcm(dispatched_indices[row], samples, frames)
            })
            .map_err(engine_error)?;
        for (index, result) in dispatched_indices.into_iter().zip(completed) {
            outcomes[index] = Some(result.map_err(engine_error));
        }
    }
    Ok(outcomes
        .into_iter()
        .map(|row| row.expect("every batch request has an outcome"))
        .collect())
}

/// Render the same prepared text for a bounded cohort of speakers through one loaded Qwen model.
/// Each speaker gets its own sampler at the supplied seed, causal decoder, and indexed PCM stream.
/// The callback receives native 24 kHz mono f32 samples. A per-row failure leaves peers runnable.
/// The engine accounts for private codec and generation state under its aggregate admission policy.
/// Ready codec packets keep their concrete Qwen decoder type so the engine can decode the cohort
/// through Qwen's shared codec route while preserving each speaker's independent causal history.
#[allow(clippy::too_many_arguments)]
pub fn synthesize_prepared_xvectors_to(
    model: &LoadedModel,
    engine: &TtsEngine,
    plan: &PreparedXVectorSynthesis,
    speakers: &[&[f32]],
    seed: u64,
    cancellation: &CancellationToken,
    packet_frames: usize,
    consume_pcm: impl FnMut(usize, &[f32], usize) -> Result<(), GenerationError>,
) -> Result<Vec<Result<ftts_core::PcmSynthesisResult, EngineError>>, FttsError> {
    ensure_prepared_model_identity(plan.model_identity, model.identity)?;
    codec_packet_code_capacity(packet_frames)?;
    let config = ftts_core::batching::BatchSchedulerConfig::default();
    if speakers.len() > config.max_admitted_streams {
        return Err(FttsError::Usage(format!(
            "voice batch exceeds {} streams",
            config.max_admitted_streams
        )));
    }
    cancellation.checkpoint().map_err(engine_error)?;
    let requests: Vec<_> = speakers
        .iter()
        .map(|speaker| PreparedXVectorBatchRequest {
            plan,
            speaker,
            seed,
            cancellation,
            packet_frames,
        })
        .collect();
    synthesize_prepared_xvector_requests_to(model, engine, &requests, config, consume_pcm)
}

/// Stream distinct prepared requests through one warm Qwen model and kernel route.
///
/// This path reuses prepared sparse rows, projected targets and prompt prefixes.
/// For raw text requests or QUALITY/ICL conditioning, use [synthesize_batch_to].
///
/// Every row retains its own text, target language, voice, sampler, cancellation,
/// causal histories and packet size. The callback and result vector use the
/// original request indices, including when an earlier row is invalid, cancelled
/// or fails. A callback error terminates only its row. Successful callbacks count
/// as delivered PCM; callbacks must return promptly to keep other rows runnable.
///
/// The configuration bounds admitted streams and the cohort width. This is a
/// fixed batch, so all requests are available immediately; it does not wait for
/// future arrivals. Core admission remains authoritative for shared weights plus
/// all private generation/codec state and packet scratch. An early aggregate KV
/// check refuses impossible cohorts before constructing generators. Caller-owned
/// plans, model residency and transient allocations still need an appropriate
/// measured/configured memory policy; this is not a process-RSS guarantee.
///
/// # Errors
///
/// Invalid batch configuration, aggregate resource refusal or a busy engine
/// fails the batch. Invalid individual plans, speaker vectors, packet schedules,
/// cancelled requests and synthesis failures are returned in their original row.
pub fn synthesize_prepared_xvector_requests_to(
    model: &LoadedModel,
    engine: &TtsEngine,
    requests: &[PreparedXVectorBatchRequest<'_>],
    config: ftts_core::batching::BatchSchedulerConfig,
    mut consume_pcm: impl FnMut(usize, &[f32], usize) -> Result<(), GenerationError>,
) -> Result<Vec<Result<ftts_core::PcmSynthesisResult, EngineError>>, FttsError> {
    use ftts_core::{PreparedBatchRequest, PreparedCodecBatchRequest};
    use ftts_model_qwen::streaming::{CodecConditioning, QwenStreamingDecoder};

    let admissions =
        preflight_xvector_batch(model.identity, engine.admission_policy(), requests, config)?;
    let mut headers = Vec::new();
    let mut decoders = Vec::new();
    let mut outcomes = vec![None; requests.len()];
    for (index, admitted) in admissions.into_iter().enumerate() {
        let request = &requests[index];
        let plan = request.plan;
        let setup = admitted.and_then(|_| {
            request.cancellation.checkpoint()?;
            let header = speaker_header(
                model,
                &plan.table,
                plan.shared.as_ref(),
                request.speaker,
                plan.request.language,
            )
            .map_err(|error| EngineError::Generation(generation_error(&error.to_string())))?;
            let decoder = QwenStreamingDecoder::new(&model.codec, CodecConditioning::XVector)?;
            Ok((header, decoder))
        });
        match setup {
            Ok((header, decoder)) => {
                headers.push((index, header));
                decoders.push(decoder);
            }
            Err(error) => {
                outcomes[index] = Some(Err(error));
            }
        }
    }
    let finish = |rows: Vec<Option<Result<ftts_core::PcmSynthesisResult, EngineError>>>| {
        rows.into_iter()
            .map(|row| row.expect("all prepared requests have a result"))
            .collect()
    };
    if headers.is_empty() {
        return Ok(finish(outcomes));
    }
    let layers = model.talker.microdecoder_layer_weights();
    let heads = model.talker.microdecoder_head_slices();
    let weights = model.talker.microdecoder_weights(
        &layers,
        model.talker.residual_embedding_source(),
        &heads,
    );
    let mut rows = Vec::with_capacity(headers.len());
    let mut indices = Vec::with_capacity(headers.len());
    for (decoder, (index, header)) in decoders.iter_mut().zip(headers) {
        let request = &requests[index];
        let plan = request.plan;
        if let Err(error) = request.cancellation.checkpoint() {
            outcomes[index] = Some(Err(error));
            continue;
        }
        let generator = VoiceBatchGenerator {
            inner: prompt_generator(
                model,
                &plan.table,
                weights.clone(),
                PromptMode {
                    clone_mode: CloneMode::XVector,
                    non_streaming_mode: false,
                },
                header,
                prompt_eos(model, &plan.table, plan.shared.as_ref()),
                None,
                request.seed,
            ),
            plan: plan.shared.as_ref(),
        };
        rows.push(PreparedCodecBatchRequest {
            request: PreparedBatchRequest {
                prepared: plan.prepared.clone(),
                generator,
                cancellation: request.cancellation.clone(),
            },
            decoder,
            packet_frames: request.packet_frames,
        });
        indices.push(index);
    }
    if rows.is_empty() {
        return Ok(finish(outcomes));
    }
    let completed = engine
        .synthesize_prepared_codec_batch_to(rows, config, |row, samples, frames| {
            consume_pcm(indices[row], samples, frames)
        })
        .map_err(engine_error)?;
    for (index, result) in indices.into_iter().zip(completed) {
        outcomes[index] = Some(result);
    }
    Ok(finish(outcomes))
}

/// Lower-bound admission before any generator scratch or int8 route is built.
/// The core PCM facade adds each decoder's exact packet workspace and repeats
/// aggregate admission before prefill or codec state is allocated.
fn preflight_xvector_batch(
    model_identity: u64,
    mut policy: ftts_core::admission::AdmissionPolicy,
    requests: &[PreparedXVectorBatchRequest<'_>],
    config: ftts_core::batching::BatchSchedulerConfig,
) -> Result<Vec<Result<ftts_core::admission::AdmissionPlan, EngineError>>, FttsError> {
    validate_batch_config(requests.len(), config)?;
    policy.kv_dtype = ftts_core::admission::KvDtype::F32;
    let admissions: Vec<_> = requests
        .iter()
        .map(|request| {
            request.cancellation.checkpoint().and_then(|()| {
                let plan = request.plan;
                ensure_prepared_model_identity(plan.model_identity, model_identity).map_err(
                    |error| EngineError::Generation(generation_error(&error.to_string())),
                )?;
                if !(1..=MAX_CODEC_PACKET_FRAMES).contains(&request.packet_frames) {
                    return Err(EngineError::InvalidConfiguration(
                        "PCM packet_frames must be between 1 and MAX_CODEC_PACKET_FRAMES",
                    ));
                }
                if request.speaker.len() != TALKER_HIDDEN
                    || request.speaker.iter().any(|sample| !sample.is_finite())
                {
                    return Err(EngineError::Generation(generation_error(
                        "speaker embedding must contain exactly 1,024 finite values",
                    )));
                }
                let positions = synthesis_prompt_positions(
                    &plan.prepared.token_ids,
                    plan.request.language,
                    None,
                    false,
                )
                .map_err(|error| EngineError::Generation(generation_error(&error.to_string())))?;
                policy
                    .admit_with_text_tokens(positions as u64, plan.prepared.token_ids.len() as u64)
                    .map_err(EngineError::ResourceAdmission)
            })
        })
        .collect();
    admit_batch_plans(
        admissions
            .iter()
            .filter_map(|admitted| admitted.as_ref().ok()),
        policy.budget_bytes,
    )?;
    Ok(admissions)
}

fn ensure_prepared_model_identity(
    plan_identity: u64,
    model_identity: u64,
) -> Result<(), FttsError> {
    if plan_identity == model_identity {
        Ok(())
    } else {
        Err(FttsError::Usage(
            "prepared x-vector plan belongs to a different loaded model".to_owned(),
        ))
    }
}

/// Rejects the full prompt footprint before materializing ICL frame embeddings or starting codec
/// work. The engine repeats the same check at its generator boundary for non-CLI callers.
fn admit_synthesis_prompt(
    policy: ftts_core::admission::AdmissionPolicy,
    wrapped_target: &[u32],
    language: ftts_core::SynthesisLanguage,
    reference: Option<(&[u32], usize)>,
    continuation: bool,
    observer: &dyn SynthesisObserver,
) -> Result<(), FttsError> {
    synthesis_prompt_plan(
        policy,
        wrapped_target,
        language,
        reference,
        continuation,
        observer,
    )
    .map(|_| ())
}

fn synthesis_prompt_plan(
    mut policy: ftts_core::admission::AdmissionPolicy,
    wrapped_target: &[u32],
    language: ftts_core::SynthesisLanguage,
    reference: Option<(&[u32], usize)>,
    continuation: bool,
    observer: &dyn SynthesisObserver,
) -> Result<ftts_core::admission::AdmissionPlan, FttsError> {
    let positions = synthesis_prompt_positions(wrapped_target, language, reference, continuation)?;
    policy.kv_dtype = ftts_core::admission::KvDtype::F32;
    let result = policy
        .admit_with_text_tokens(positions as u64, wrapped_target.len() as u64)
        .map_err(EngineError::ResourceAdmission);
    if let Err(EngineError::ResourceAdmission(
        ftts_core::admission::AdmissionRejection::BudgetExceeded { plan },
    )) = &result
    {
        observer.on_event(ftts_core::SynthesisEvent::ResourceAdmission {
            admitted: false,
            predicted_max_frames: plan.predicted_max_frames,
            predicted_peak_bytes: plan.predicted_peak_bytes,
            budget_bytes: plan.budget_bytes,
        });
    }
    result.map_err(engine_error)
}

fn synthesis_prompt_positions(
    wrapped_target: &[u32],
    language: ftts_core::SynthesisLanguage,
    reference: Option<(&[u32], usize)>,
    continuation: bool,
) -> Result<usize, FttsError> {
    let (target_tokens, reference_tokens) =
        ftts_model_qwen::prompt::prompt_text_lengths(wrapped_target, reference.map(|(ids, _)| ids))
            .map_err(|error| FttsError::Input(error.to_string()))?;
    let mode = PromptMode {
        clone_mode: if reference.is_some() {
            CloneMode::Icl
        } else {
            CloneMode::XVector
        },
        non_streaming_mode: false,
    };
    ftts_model_qwen::prompt::prefill_positions_for_header(
        mode,
        clone_header_positions(language),
        target_tokens,
        reference_tokens,
        reference.map(|(_, frames)| frames),
        continuation,
    )
    .map_err(|error| match error {
        ftts_model_qwen::prompt::PromptError::IclTextExceedsContext { .. } => {
            FttsError::BudgetTimeout(error.to_string())
        }
        other => FttsError::Input(other.to_string()),
    })
}

#[allow(clippy::too_many_arguments)]
fn synthesize_inner(
    model: &LoadedModel,
    engine: &TtsEngine,
    request: &SynthesisRequest,
    voice: &VoiceConditioning,
    prepared_xvector: Option<&PreparedXVectorSynthesis>,
    already_normalized: bool,
    seed: u64,
    cancellation: &CancellationToken,
    observer: &dyn SynthesisObserver,
    packet_frames: usize,
    text_feed: Option<&ftts_core::BoundedReceiver<ftts_core::TextControl>>,
    mut pcm_sink: Option<&mut dyn PcmPacketSink>,
) -> Result<SynthesizedAudio, FttsError> {
    LAST_SYNTHESIS_PROFILE.with(|slot| slot.set(SynthesisProfile::EMPTY));
    cancellation
        .checkpoint()
        .inspect_err(|_| {
            observer.on_event(ftts_core::SynthesisEvent::Health {
                event: ftts_core::HealthEvent::Cancelled,
            });
        })
        .map_err(engine_error)?;
    let call_started = Instant::now();
    let packet_code_capacity = codec_packet_code_capacity(packet_frames)?;
    // 1–2. Text and its sparse cold rows. A batch-owned x-vector plan lends both;
    // ordinary and ICL calls construct the same values locally.
    let prepared = if let Some(plan) = prepared_xvector {
        if !matches!(voice, VoiceConditioning::XVector(_)) {
            return Err(FttsError::Usage(
                "a prepared x-vector text plan cannot be used with ICL conditioning".to_owned(),
            ));
        }
        plan.prepared.clone()
    } else {
        prepare_target_text(&model.tokenizer, request, already_normalized)?
    };
    let wrapped_reference = voice.wrapped_reference(&model.tokenizer)?;
    admit_synthesis_prompt(
        engine.admission_policy(),
        &prepared.token_ids,
        request.language,
        wrapped_reference
            .as_ref()
            .map(|(ids, frames)| (ids.as_slice(), *frames)),
        text_feed.is_some(),
        observer,
    )?;

    let owned_table;
    let table = if let Some(plan) = prepared_xvector {
        &plan.table
    } else {
        let reference_inner = wrapped_reference
            .as_ref()
            .map(|(ids, _)| ftts_model_qwen::prompt::reference_text_ids(ids))
            .transpose()
            .map_err(|error| FttsError::Input(error.to_string()))?
            .unwrap_or_default();
        let ids = TalkerCheckpoint::utterance_text_ids_with_reference(
            &prepared.token_ids,
            reference_inner,
        );
        owned_table = model
            .talker
            .gather_text_rows(&ids)
            .map_err(checkpoint_error)?;
        &owned_table
    };

    // 3. The prompt header and reference block, per the resolved conditioning. Both clone
    // modes include the speaker in the same common header (OQ-10 §1; M:2101-2104).
    // ICL adds its reference continuation and uses streaming assembly. The wrapper is
    // added-token delimited, so encoding the WRAPPED transcript and using it whole is the
    // official path; `extract_prompt_text_ids` slices `[3..-2]` itself.
    let shared = prepared_xvector.and_then(|plan| plan.shared.as_ref());
    let prompt = prepare_voice_prompt(
        model,
        table,
        voice,
        request.language,
        wrapped_reference,
        shared,
    )?;
    let micro_layers = model.talker.microdecoder_layer_weights();
    let heads = model.talker.microdecoder_head_slices();
    let mut generator = VoiceBatchGenerator {
        inner: prompt_generator(
            model,
            table,
            model.talker.microdecoder_weights(
                &micro_layers,
                model.talker.residual_embedding_source(),
                &heads,
            ),
            prompt.mode,
            prompt.header,
            prompt_eos(model, table, shared),
            prompt.reference,
            seed,
        ),
        plan: shared,
    };
    // 5. The engine owns admission, the budget, cancellation, and the frame loop — and the
    // codec decodes IN PARALLEL with it: the frame sink moves every produced frame
    // through a bounded channel to a scoped codec worker driving the streaming decoder.
    // Streamed output is bit-identical to offline decode under every packet schedule (the
    // standing streaming==batch gate), so this overlap changes wall time and nothing else.
    // Deadlock shape: the worker only ever blocks on `recv` (it always drains), and the
    // generator hands every completed frame to it through a bounded channel. Shipping remains a
    // zero-capacity rendezvous until a physical-device ABBA gate proves that a small queue removes
    // codec backpressure without violating the cancellation-latency budget. The experimental
    // capacity is capped at two codec packets: even a malformed environment cannot create an
    // unbounded audio tail, and every accepted frame is still drained exactly once.
    let preparer = PreparedPassThrough { prepared };
    let frame_queue_capacity = codec_queue_capacity(packet_frames);
    // Codec spec §5.3: the reference's ICL decode runs the codec over `reference ++ generated`
    // codes and cuts the reference's samples, so generated audio is decoded from a codec state
    // conditioned on the reference (its transformer's information horizon is 568 frames).
    // Priming the streaming state with the reference codes IS that decode on this causal
    // decoder — bit-exact, pinned by the `icl_prefix_decode` conformance gate — and without it
    // every ICL utterance started from a cold codec instead of the reference voice's state.
    let icl_reference: Option<(Vec<i32>, usize)> = match voice {
        VoiceConditioning::Icl { codec_codes, .. } => Some((
            codec_codes.iter().map(|&code| i32::from(code)).collect(),
            codec_codes.len() / ftts_model_qwen::codec::CODEC_GROUPS,
        )),
        VoiceConditioning::XVector(_) => None,
    };
    let codec_user_initiated_qos = codec_user_initiated_qos_enabled();
    let (frame_tx, frame_rx) =
        std::sync::mpsc::sync_channel::<ftts_core::CodeFrame>(frame_queue_capacity);
    let codec = &model.codec;
    let synthesis_started = Instant::now();
    let outcome = std::thread::scope(
        |scope| -> Result<
            (
                ftts_core::SynthesisResult,
                DecodedAudio,
                Duration,
                Duration,
                Duration,
            ),
            FttsError,
        > {
            let pcm_sink = &mut pcm_sink;
            let worker = scope.spawn(move || -> Result<DecodedAudio, FttsError> {
                let codec_user_initiated_qos = codec_user_initiated_qos
                    && ftts_kernels::team::request_user_initiated_qos_for_current_thread();
                // Overlap for real: this thread never contends for the generator's engine team;
                // it fans out on its own codec team where spare cores exist (serially otherwise).
                ftts_kernels::team::use_codec_team_on_this_thread();
                let mut state = codec.stream_state();
                let mut codec_active = Duration::ZERO;
                // Primed here, on the codec worker, so the reference decode overlaps the
                // generator's prefill instead of delaying it.
                if let Some((codes, frames)) = icl_reference.as_ref().filter(|(_, n)| *n > 0) {
                    let priming_started = Instant::now();
                    prime_icl_codec_state(codec, &mut state, codes, *frames, cancellation)?;
                    codec_active += priming_started.elapsed();
                }
                let mut pcm = Vec::new();
                // `stream_push` REPLACES its output buffer with one packet's samples (see the
                // streaming==offline test), so packets decode into a scratch and append here.
                let mut packet_pcm = Vec::new();
                let mut packet: Vec<i32> = Vec::with_capacity(packet_code_capacity);
                let mut buffered_frames = 0_usize;
                let mut first_audio_at: Option<std::time::Duration> = None;
                let mut first_audible_at: Option<std::time::Duration> = None;
                // One decoded packet leaves the worker: live delivery first (a blocking or
                // failing sink is the flow-control/abort contract on `PcmPacketSink`), then
                // the whole-utterance buffer, then the TTFA marks — so with a sink attached
                // both `ttfa`s are DELIVERY times, not merely "the samples exist".
                let emit_packet = |sink: &mut Option<&mut dyn PcmPacketSink>,
                                   pcm: &mut Vec<f32>,
                                   packet_pcm: &[f32],
                                   frames: usize,
                                   first_audio_at: &mut Option<std::time::Duration>,
                                   first_audible_at: &mut Option<std::time::Duration>|
                 -> Result<(), FttsError> {
                    deliver_pcm_packet(sink, pcm, packet_pcm, frames)?;
                    observer.on_event(ftts_core::SynthesisEvent::PacketEmitted {
                        frame_count: frames,
                        sample_count: packet_pcm.len(),
                    });
                    first_audio_at.get_or_insert_with(|| synthesis_started.elapsed());
                    if first_audible_at.is_none()
                        && packet_pcm.iter().any(|sample| sample.abs() > AUDIBLE_FLOOR)
                    {
                        *first_audible_at = Some(synthesis_started.elapsed());
                    }
                    Ok(())
                };
                while let Ok(frame) = frame_rx.recv() {
                    // Do not discard frames merely because cancellation has landed. Every frame
                    // returned by the generator was already reported through `FrameProgress` and
                    // must reach the sink exactly once. The engine observes the shared token at
                    // its next frame boundary, closes the bounded channel, and lets the worker
                    // settle the accepted tail before returning Cancelled. Shipping capacity is
                    // zero by default; an experimental queue remains capped at two codec packets.
                    if frame.codes.len() != 16 {
                        return Err(FttsError::Generic(format!(
                            "generated frame carries {} codes, expected 16",
                            frame.codes.len()
                        )));
                    }
                    for code in &frame.codes {
                        packet.push(i32::try_from(*code).map_err(|_| {
                            FttsError::Generic(format!(
                                "generated code {code} does not fit the codec's i32"
                            ))
                        })?);
                    }
                    buffered_frames += 1;
                    if buffered_frames == packet_frames {
                        let codec_started = Instant::now();
                        let outcome = codec
                            .stream_push(&mut state, &packet, buffered_frames, &mut packet_pcm)
                            .map_err(checkpoint_error);
                        codec_active += codec_started.elapsed();
                        outcome?;
                        emit_packet(
                            pcm_sink,
                            &mut pcm,
                            &packet_pcm,
                            buffered_frames,
                            &mut first_audio_at,
                            &mut first_audible_at,
                        )?;
                        packet.clear();
                        buffered_frames = 0;
                    }
                }
                if buffered_frames > 0 {
                    let codec_started = Instant::now();
                    let outcome = codec
                        .stream_push(&mut state, &packet, buffered_frames, &mut packet_pcm)
                        .map_err(checkpoint_error);
                    codec_active += codec_started.elapsed();
                    outcome?;
                    emit_packet(
                        pcm_sink,
                        &mut pcm,
                        &packet_pcm,
                        buffered_frames,
                        &mut first_audio_at,
                        &mut first_audible_at,
                    )?;
                }
                Ok(DecodedAudio {
                    pcm,
                    ttfa: first_audio_at,
                    ttfa_audible: first_audible_at,
                    codec_active,
                    codec_user_initiated_qos,
                })
            });

            let mut printed = 0;
            let mut codec_backpressure = Duration::ZERO;
            let generation_started = Instant::now();
            let result = engine
                .synthesize_to(
                    request.clone(),
                    &preparer,
                    &mut generator,
                    cancellation,
                    observer,
                    text_feed,
                    |frame| {
                        log_debug_codes(&mut printed, &frame);
                        let started = Instant::now();
                        let sent = frame_tx.send(frame);
                        codec_backpressure += started.elapsed();
                        sent.map_err(|_| {
                            GenerationError::new(
                                "the codec worker stopped accepting frames; its error follows at join",
                            )
                        })
                    },
                )
                .map_err(engine_error);
            let generation = generation_started.elapsed();
            drop(frame_tx); // the worker drains the last packet and exits
            let codec_tail_started = Instant::now();
            let worker_outcome = worker.join();
            let codec_tail = codec_tail_started.elapsed();
            // A signal that landed mid-generation or mid-drain outranks every other
            // outcome: same terminal shape as an engine-loop cancel, keeping only the
            // audio already delivered through the sink (the CLI's cancelled disposition
            // finalizes that partial artifact).
            if cancellation.is_cancelled() {
                return Err(FttsError::Cancelled("synthesis cancelled".to_owned()));
            }
            let worker_outcome = worker_outcome
                .map_err(|payload| worker_panic_error("codec synthesis worker", payload))?;
            // Error precedence: a worker `Err` is always the ROOT cause. A worker merely
            // starved by an engine failure does not error — its recv loop ends on the
            // disconnect and it returns the partial PCM it decoded — so the only way the
            // worker carries an error is a genuine codec/format/sink failure, which is
            // also what killed the engine loop through the tee's failed send. Reporting
            // the engine's induced "worker stopped accepting frames" instead would bury
            // the sink's abort reason — the barge-in path's actual signal.
            match (result, worker_outcome) {
                (_, Err(worker_error)) => Err(worker_error),
                (Err(engine_failure), Ok(_)) => Err(engine_failure),
                (Ok(result), Ok(_)) if result.generated_frames == 0 => {
                    Err(FttsError::Generic(
                        "the talker stopped before emitting a frame; there is no audio to write. This is a \
                         model or prompt problem, not an output problem — check the speaker vector and the \
                         text"
                            .to_owned(),
                    ))
                }
                (Ok(result), Ok(decoded)) => {
                    Ok((result, decoded, generation, codec_backpressure, codec_tail))
                }
            }
        },
    );
    let (result, decoded, generation, codec_backpressure, codec_tail) =
        finish_pcm_delivery(outcome, &mut pcm_sink, cancellation)?;

    let timings = generator.timings();
    let profile = SynthesisProfile {
        call: call_started.elapsed(),
        generation,
        prefill: timings.prefill,
        microdecoder: timings.microdecoder,
        feedback: timings.feedback,
        talker: timings.talker,
        codec_active: decoded.codec_active,
        codec_backpressure,
        codec_tail,
        codec_user_initiated_qos: decoded.codec_user_initiated_qos,
        frames: timings.frames,
        team_partitions: ftts_kernels::team::partitions(),
    };
    LAST_SYNTHESIS_PROFILE.with(|slot| slot.set(profile));
    append_synth_profile_report(&profile);

    Ok(SynthesizedAudio::from_pcm_result(
        request.language,
        seed,
        result,
        decoded.pcm,
        decoded.ttfa,
        decoded.ttfa_audible,
    ))
}

/// The audibility floor for the `ttfa_audible` mark: −60 dBFS (10^(−60/20) = 0.001 in
/// the codec's `[-1, 1]` range). Rationale: −60 dBFS is far below any speech onset the
/// model produces and far above f32 noise, so the mark is insensitive to the exact
/// choice within ±20 dB; it exists to stop leading SILENCE from flattering the metric,
/// not to detect speech. Measurement-only — output samples are never altered.
pub const AUDIBLE_FLOOR: f32 = 0.001;

fn codec_packet_code_capacity(packet_frames: usize) -> Result<usize, FttsError> {
    if !(1..=MAX_CODEC_PACKET_FRAMES).contains(&packet_frames) {
        return Err(FttsError::Usage(format!(
            "packet_frames must be between 1 and {MAX_CODEC_PACKET_FRAMES} (80 ms codec frames)"
        )));
    }
    // Safe because the accepted bound is far below usize::MAX / 16 on every target.
    Ok(packet_frames * 16)
}

/// The codec stream-state ABI this build writes into `.ftvoice-cache` primed-state blobs. Bump it
/// whenever streaming-state semantics change in a way the numerics probe could miss.
const ICL_CODEC_STATE_ABI: u32 = 1;

/// The `.ftvoice-cache` blob holding an ICL voice's primed codec state.
const ICL_CODEC_STATE_BLOB: &str = "codec_primed_state";

/// Primes `state` with an ICL reference (codec spec §5.3), from the per-voice cache when valid.
///
/// Priming decodes the entire reference — seconds of codec work (≈37 s for a 17 s reference on a
/// 4-vCPU x86 host; the dominant ICL time-to-first-audio term). Its result depends only on the
/// reference codes, the codec weights, and the codec's numerics route, so it is computed once per
/// voice and kept as a derived `.ftvoice-cache` under `~/.cache/franken_tts/voice-cache/`, keyed
/// by: the reference codes' digest, a numerics fingerprint (the PCM of a fixed one-frame probe
/// decoded from a fresh state — it moves with the weights and with every route, env, and platform
/// choice that affects codec arithmetic), this build's version, and [`ICL_CODEC_STATE_ABI`]. A
/// restored state is bit-identical to a freshly primed one (`CodecStreamingState::restore`), so
/// the cache changes time, never audio. Any miss, mismatch, or I/O failure falls back to priming;
/// writes are atomic and best-effort. `FTTS_VOICE_CACHE=0` disables both reading and writing.
/// Cancellation is checked around cache work and at every reference-frame boundary; a partial
/// prime is cleared by the decoder and never published as a reusable cache.
fn prime_icl_codec_state(
    codec: &CodecCheckpoint,
    state: &mut ftts_model_qwen::codec::CodecStreamingState,
    codes: &[i32],
    frames: usize,
    cancellation: &CancellationToken,
) -> Result<(), FttsError> {
    cancellation.checkpoint().map_err(engine_error)?;
    let cache = icl_codec_cache_path(codec, codes, cancellation)?;
    cancellation.checkpoint().map_err(engine_error)?;
    if let Some((path, key)) = &cache
        && restore_icl_codec_state(path, key, state)
    {
        cancellation.checkpoint().map_err(engine_error)?;
        return Ok(());
    }
    let primed = codec
        .stream_prime_reference_interruptible(state, codes, frames, || {
            if cancellation.is_cancelled() {
                std::ops::ControlFlow::Break(())
            } else {
                std::ops::ControlFlow::Continue(())
            }
        })
        .map_err(checkpoint_error)?;
    if primed.is_break() {
        return Err(FttsError::Cancelled(
            "synthesis cancelled while preparing the reference voice".to_owned(),
        ));
    }
    cancellation.checkpoint().map_err(engine_error)?;
    if let Some((path, key)) = cache {
        store_icl_codec_state(&path, &key, state);
    }
    Ok(())
}

/// Location of the optional voice state cache for this process. A resident compares this
/// policy with the client's before using the reference.
pub(crate) fn icl_voice_cache_dir() -> Option<PathBuf> {
    if matches!(
        std::env::var("FTTS_VOICE_CACHE").as_deref(),
        Ok("0" | "off" | "false")
    ) {
        return None;
    }
    std::env::var_os("HOME")
        .filter(|home| !home.is_empty())
        .map(|home| PathBuf::from(home).join(".cache/franken_tts/voice-cache"))
}

/// The cache file and key for one reference on this codec, or `None` when caching is disabled
/// or there is no cache directory.
fn icl_codec_cache_path(
    codec: &CodecCheckpoint,
    codes: &[i32],
    cancellation: &CancellationToken,
) -> Result<Option<(PathBuf, ftts_artifacts::voice::FtVoiceCacheKey)>, FttsError> {
    use ftts_artifacts::sha256::{digest, hex_digest};
    let Some(cache_dir) = icl_voice_cache_dir() else {
        return Ok(None);
    };
    // Numerics fingerprint: one all-zero frame through a fresh state.
    let mut probe = codec.stream_state();
    let mut pcm = Vec::new();
    codec
        .stream_push_with_checkpoint(
            &mut probe,
            &[0; ftts_model_qwen::codec::CODEC_GROUPS],
            1,
            &mut pcm,
            &|| cancellation.checkpoint(),
        )
        .map_err(engine_error)?;
    let pcm_bytes: Vec<u8> = pcm.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
    let code_bytes: Vec<u8> = codes.iter().flat_map(|c| c.to_le_bytes()).collect();
    let codes_sha256 = hex_digest(&digest(&code_bytes));
    let key = ftts_artifacts::voice::FtVoiceCacheKey {
        voice_recipe_hash: codes_sha256.clone(),
        model_hash: hex_digest(&digest(&pcm_bytes)),
        prompt_builder_version: 0,
        streaming_mode: "streaming".to_owned(),
        quant_recipe: format!("codec-primed-state/ftts-{}", env!("CARGO_PKG_VERSION")),
        math_mode: if ftts_kernels::f32ref::canonical_norm_requested() {
            "canonical".to_owned()
        } else {
            "default".to_owned()
        },
        engine_abi: ICL_CODEC_STATE_ABI,
        language_id: String::new(),
        speaker_embed_sha256: String::new(),
        ref_transcript_tokens_sha256: None,
        ref_codec_codes_sha256: Some(codes_sha256),
    };
    let path = cache_dir.join(format!("{}.ftvoice-cache", key.cache_key()));
    Ok(Some((path, key)))
}

/// Restores a cached primed state; `false` (state untouched or cleared) on any mismatch.
fn restore_icl_codec_state(
    path: &Path,
    key: &ftts_artifacts::voice::FtVoiceCacheKey,
    state: &mut ftts_model_qwen::codec::CodecStreamingState,
) -> bool {
    // A primed state is a few MB; anything far larger at this path is not ours.
    const MAX_CACHE_BYTES: u64 = 64 * 1024 * 1024;
    let Ok(metadata) = fs::metadata(path) else {
        return false;
    };
    if metadata.len() > MAX_CACHE_BYTES {
        return false;
    }
    let Ok(bytes) = fs::read(path) else {
        return false;
    };
    let Ok(cache) = ftts_artifacts::voice::parse_ftvoice_cache(&bytes) else {
        return false;
    };
    if cache.key != *key {
        return false;
    }
    let Some(blob) = cache.blobs.get(ICL_CODEC_STATE_BLOB) else {
        return false;
    };
    state.restore(blob).is_ok()
}

/// Writes the primed state atomically (temp file + rename), owner-only; failures are ignored.
fn store_icl_codec_state(
    path: &Path,
    key: &ftts_artifacts::voice::FtVoiceCacheKey,
    state: &ftts_model_qwen::codec::CodecStreamingState,
) {
    let mut blobs = std::collections::BTreeMap::new();
    blobs.insert(ICL_CODEC_STATE_BLOB.to_owned(), state.save());
    let Ok(bytes) = ftts_artifacts::voice::serialize_ftvoice_cache(key, &blobs) else {
        return;
    };
    let Some(parent) = path.parent() else {
        return;
    };
    if fs::create_dir_all(parent).is_err() {
        return;
    }
    let staging = path.with_extension(format!("tmp{}", std::process::id()));
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        // Derived from the reference recording: as private as the voice pack itself.
        options.mode(0o600);
    }
    let written = options
        .open(&staging)
        .and_then(|mut file| std::io::Write::write_all(&mut file, &bytes));
    if written.is_err() || fs::rename(&staging, path).is_err() {
        let _ = fs::remove_file(&staging);
    }
}

/// Frame queue between generation and the concurrent codec worker: one codec packet by default.
///
/// With a rendezvous (zero) the two stages serialize whenever the codec is the slower one: during
/// a packet's decode the generator can hand over a single frame and then blocks, and the codec
/// then idles while the rest of the next packet is generated. On a 4-vCPU x86 host (codec ~145
/// ms/frame, generator ~126) that cost ~45% of wall time (54.6 s → 36.8 s for a 17.4 s paragraph
/// with a one-packet queue; output byte-identical — the queue moves no bits). A one-packet queue
/// lets the generator fill the next packet during the current decode. The price is bounded: on
/// cancel, generation still stops at the next frame boundary, and at most one more packet of
/// already-accepted frames is drained. `FTTS_CODEC_QUEUE_FRAMES` overrides with an absolute frame
/// count (`0` restores the rendezvous); the hard cap of two codec packets bounds post-cancel drain
/// work regardless of external input. Unparseable values fall back to the default.
fn codec_queue_capacity(packet_frames: usize) -> usize {
    static REQUESTED_FRAMES: OnceLock<Option<usize>> = OnceLock::new();
    let requested = *REQUESTED_FRAMES.get_or_init(|| {
        codec_queue_requested_frames(std::env::var("FTTS_CODEC_QUEUE_FRAMES").ok().as_deref())
    });
    requested
        .unwrap_or(packet_frames)
        .min(packet_frames.saturating_mul(2))
}

fn codec_queue_requested_frames(value: Option<&str>) -> Option<usize> {
    value.and_then(|value| value.trim().parse::<usize>().ok())
}

#[cfg(test)]
fn codec_queue_capacity_from_value(value: Option<&str>, packet_frames: usize) -> usize {
    codec_queue_requested_frames(value)
        .unwrap_or(packet_frames)
        .min(packet_frames.saturating_mul(2))
}

fn codec_user_initiated_qos_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("FTTS_CODEC_USER_INITIATED_QOS").is_ok_and(|value| value.trim() == "1")
    })
}

/// What the codec worker hands back at join.
struct DecodedAudio {
    pcm: Vec<f32>,
    ttfa: Option<std::time::Duration>,
    ttfa_audible: Option<std::time::Duration>,
    codec_active: Duration,
    codec_user_initiated_qos: bool,
}

fn log_debug_codes(printed: &mut usize, frame: &ftts_core::CodeFrame) {
    if *printed >= 3 {
        return;
    }
    let Some(requested) = std::env::var_os("FTTS_DEBUG_CODES") else {
        return;
    };
    // Match the wasm frame tap without taking the stdio lock held by streaming callers.
    let path = if requested.is_empty() || requested == "1" {
        std::env::temp_dir().join(format!("ftts-codes-{}.log", std::process::id()))
    } else {
        PathBuf::from(requested)
    };
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        use std::io::Write;
        let _ = writeln!(file, "ftts-cli codes[{}]: {:?}", *printed, frame.codes);
    }
    *printed += 1;
}

/// Map an engine refusal onto the CLI's exit-code contract.
pub(crate) fn engine_error(error: EngineError) -> FttsError {
    match error {
        // A cooperative cancellation is not a generic failure: the CLI exit-code
        // contract (and the battery's library-level assertions) need the documented
        // class, not a stringly-typed Generic.
        EngineError::Cancelled => FttsError::Cancelled("synthesis cancelled".to_owned()),
        EngineError::BudgetExceeded(_) => FttsError::BudgetTimeout(error.to_string()),
        EngineError::ResourceAdmission(_) | EngineError::BatchResourceAdmission { .. } => {
            FttsError::BudgetTimeout(error.to_string())
        }
        EngineError::TextPreparation(_) | EngineError::Enrollment(_) => {
            FttsError::Input(error.to_string())
        }
        other => FttsError::Generic(other.to_string()),
    }
}

/// A model-side failure, for callers that need the engine's own error type.
#[must_use]
pub fn generation_error(message: &str) -> GenerationError {
    GenerationError::new(message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn cold_load_honors_cancellation_and_deadlines_before_file_access() {
        let bundle = ModelBundle {
            root: PathBuf::from("/nonexistent/ftts-cancelled-load"),
            main: PathBuf::from("/nonexistent/ftts-cancelled-load/model.safetensors"),
            canonical_main: None,
            codec: PathBuf::from("/nonexistent/ftts-cancelled-load/codec.safetensors"),
        };
        for (interruption, exit_code) in [
            (EngineError::Cancelled, crate::FttsExitCode::Cancelled),
            (
                EngineError::BudgetExceeded(ftts_core::EngineStage::Synthesis),
                crate::FttsExitCode::BudgetTimeout,
            ),
        ] {
            let Err(error) =
                LoadedModel::load_with_checkpoint(&bundle, &|| Err(interruption.clone()))
            else {
                panic!("a denied model load must not publish a model");
            };
            assert_eq!(error.exit_code(), exit_code);
            let model_error = checkpoint_error(CheckpointError::Interrupted(interruption));
            assert_eq!(model_error.exit_code(), exit_code);
        }
    }

    #[test]
    fn cold_load_rejects_a_late_result_without_hiding_ordinary_errors() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let bundle = ModelBundle {
            root: PathBuf::from("/nonexistent/ftts-late-load"),
            main: PathBuf::from("/nonexistent/ftts-late-load/model.safetensors"),
            canonical_main: None,
            codec: PathBuf::from("/nonexistent/ftts-late-load/codec.safetensors"),
        };
        let calls = AtomicUsize::new(0);
        let Err(error) = LoadedModel::load_with_checkpoint(&bundle, &|| {
            // Allow entry and the first sidecar read, then cancel before its
            // failure can be returned as an artifact-format error.
            if calls.fetch_add(1, Ordering::SeqCst) < 2 {
                Ok(())
            } else {
                Err(EngineError::Cancelled)
            }
        }) else {
            panic!("cancelled loading must not return a model");
        };
        assert_eq!(error.exit_code(), crate::FttsExitCode::Cancelled);

        let Err(error) = LoadedModel::load_with_checkpoint(&bundle, &|| Ok(())) else {
            panic!("missing tokenizer files must still fail");
        };
        assert_eq!(error.exit_code(), crate::FttsExitCode::ArtifactFormat);
        assert!(error.to_string().contains("vocab.json"));
    }

    #[test]
    fn voice_source_sniff_leaves_recordings_for_the_decoder() {
        use std::io::{Cursor, Error};

        // Any read past the header fails, even if an accidental full read
        // would have appeared to work on a small fixture.
        struct UnexpectedRead;
        impl Read for UnexpectedRead {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(Error::other("voice detection read into the audio payload"))
            }
        }

        let path = Path::new("recording");
        for header in [
            b"RIFF1234WAVE",
            b"fLaC12345678",
            b"OggS12345678",
            b"1234ftypM4A ",
        ] {
            let source = Cursor::new(header).chain(UnexpectedRead);
            assert!(matches!(
                VoiceSource::read(path, source, None, &|| Ok(())),
                Ok(VoiceSource::Audio)
            ));
        }
        let unknown = vec![0u8; SPEAKER_VECTOR_BYTES + 1];
        let source = Cursor::new(unknown).chain(UnexpectedRead);
        assert!(matches!(
            VoiceSource::read(path, source, None, &|| Ok(())),
            Ok(VoiceSource::Audio)
        ));
        let raw = vec![0u8; SPEAKER_VECTOR_BYTES];
        assert!(
            matches!(VoiceSource::read(path, raw.as_slice(), None, &|| Ok(())),
            Ok(VoiceSource::Embedding(vector)) if vector.len() == TALKER_HIDDEN)
        );
        assert!(
            matches!(VoiceSource::read(path, ftts_artifacts::voice::VOICE_MAGIC.as_slice(), None, &|| Ok(())),
            Err(FttsError::Input(message)) if message.contains("voice pack"))
        );
    }

    #[test]
    fn voice_payloads_reject_oversized_metadata_before_reading_the_body() {
        struct UnexpectedRead;
        impl Read for UnexpectedRead {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                panic!("oversized voice payload must be rejected before reading its body")
            }
        }
        for prefix in [
            ftts_artifacts::voice::VOICE_MAGIC.as_slice(),
            b"\x89PNG\r\n\x1a\n".as_slice(),
            &[0xff, 0xd8, 0xff],
        ] {
            let mut header = [0_u8; 12];
            header[..prefix.len()].copy_from_slice(prefix);
            let source = std::io::Cursor::new(header).chain(UnexpectedRead);
            let result = VoiceSource::read(
                Path::new("oversized-voice"),
                source,
                Some(MAX_VOICE_SOURCE_BYTES as u64 + 1),
                &|| Ok(()),
            );
            assert!(matches!(result, Err(FttsError::Input(message))
                if message.contains("64 MiB") && message.contains("oversized-voice")));
        }
    }

    #[test]
    fn voice_reads_are_bounded_and_interruption_wins_over_a_racing_io_error() {
        use std::cell::Cell;

        struct CountingReader {
            total: usize,
            largest: usize,
        }
        impl Read for CountingReader {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                self.largest = self.largest.max(buffer.len());
                self.total += buffer.len();
                buffer.fill(7);
                Ok(buffer.len())
            }
        }
        let mut source = CountingReader {
            total: 0,
            largest: 0,
        };
        let limit = 40_003;
        let mut bytes = Vec::new();
        read_voice_bytes(
            Path::new("bounded"),
            &mut source,
            &mut bytes,
            limit,
            &|| Ok(()),
        )
        .unwrap();
        assert_eq!(bytes, vec![7; limit]);
        assert_eq!(
            source.total, limit,
            "the overflow probe must remain bounded"
        );
        assert!(source.largest <= 16 * 1024);

        struct FailingReader<'a>(&'a Cell<bool>);
        impl Read for FailingReader<'_> {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                self.0.set(true);
                Err(std::io::Error::other("the source also failed"))
            }
        }
        for expired in [false, true] {
            let interrupted = Cell::new(false);
            let mut source = FailingReader(&interrupted);
            let checkpoint = || {
                if !interrupted.get() {
                    Ok(())
                } else if expired {
                    Err(EngineError::BudgetExceeded(
                        ftts_core::EngineStage::Enrollment,
                    ))
                } else {
                    Err(EngineError::Cancelled)
                }
            };
            let mut bytes = Vec::new();
            let error = read_voice_bytes(
                Path::new("racing-error"),
                &mut source,
                &mut bytes,
                12,
                &checkpoint,
            )
            .unwrap_err();
            assert!(matches!(
                (expired, error),
                (false, FttsError::Cancelled(_)) | (true, FttsError::BudgetTimeout(_))
            ));
            assert!(bytes.is_empty());
        }
    }

    #[test]
    fn checked_voice_resolution_preserves_quality_identity_and_preempts_missing_inputs() {
        use ftts_artifacts::voice::{
            ConsentAttestation, ConsentMethod, Provenance, VoicePack, VoiceProfile,
            serialize_voice_pack,
        };
        let root = model_bundle_fixture("checked-voice-input", &["model.safetensors"]);
        let bundle = ModelBundle::resolve(&root).unwrap();
        let pack = VoicePack {
            profile: VoiceProfile::Private,
            consent: ConsentAttestation {
                attested: true,
                method: ConsentMethod::Imported,
            },
            language: Some("en".into()),
            transcript: Some("  Keep these exact reference words.\n".into()),
            speech_regions: vec![(0, 3_840)],
            diagnostics: None,
            preprocessing: None,
            provenance: Provenance::default(),
            embedding: vec![0.25; TALKER_HIDDEN],
            codec_codes: Some((0..32).collect()),
            reference_audio: None,
            mean_members: Vec::new(),
            section_digests: Default::default(),
        };
        let path = root.join("quality.ftvoice");
        fs::write(&path, serialize_voice_pack(&pack).unwrap()).unwrap();
        let mut report = None;
        let conditioning =
            say_voice_conditioning_with_checkpoint(&bundle, &path, Some(&mut report), &|| Ok(()))
                .unwrap();
        let VoiceConditioning::Icl {
            transcript,
            codec_codes,
            embedding,
        } = conditioning
        else {
            panic!("checked preparation must preserve a QUALITY pack's ICL identity");
        };
        assert_eq!(transcript, pack.transcript.unwrap());
        assert_eq!(codec_codes, (0..32).collect::<Vec<u16>>());
        assert_eq!(embedding, pack.embedding);
        assert!(
            report.is_none(),
            "a pack must not be denoised or re-enrolled"
        );
        assert_eq!(
            speaker_from_voice_with_checkpoint(
                &bundle,
                &path,
                ReferenceCleanup {
                    denoise: None,
                    dereverb: None
                },
                &|| Ok(()),
            )
            .unwrap(),
            embedding,
        );

        // The fake model files above cannot be loaded, and this source is absent.
        // Cancellation/expiry must win before either source IO or model hydration.
        let absent = root.join("missing.wav");
        for expired in [false, true] {
            let checkpoint = || {
                if expired {
                    Err(EngineError::BudgetExceeded(
                        ftts_core::EngineStage::Enrollment,
                    ))
                } else {
                    Err(EngineError::Cancelled)
                }
            };
            let results = [
                say_voice_conditioning_with_checkpoint(&bundle, &absent, None, &checkpoint)
                    .map(|_| ()),
                speaker_from_voice_with_checkpoint(
                    &bundle,
                    &absent,
                    ReferenceCleanup {
                        denoise: None,
                        dereverb: None,
                    },
                    &checkpoint,
                )
                .map(|_| ()),
            ];
            for result in results {
                assert!(matches!(
                    (expired, result),
                    (false, Err(FttsError::Cancelled(_)))
                        | (true, Err(FttsError::BudgetTimeout(_)))
                ));
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn voice_sources_reject_fifos_without_waiting_and_accept_regular_symlinks() {
        let root = model_bundle_fixture("voice-file-kinds", &[]);
        let fifo = root.join("reference.wav");
        rustix::fs::mkfifoat(
            rustix::fs::CWD,
            &fifo,
            rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
        )
        .unwrap();
        assert!(matches!(VoiceSource::open(&fifo, &|| Ok(())),
            Err(FttsError::Input(message)) if message.contains("regular file")));

        // A decoder may reopen a path after sniffing; even that open must not
        // wait for a FIFO writer. The watchdog makes a regression fail promptly.
        let (send, receive) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            send.send(decode_reference_audio_with_checkpoint(&fifo, &|| Ok(())))
                .unwrap();
        });
        let result = receive
            .recv_timeout(Duration::from_secs(5))
            .expect("reference decoder blocked opening a FIFO without a writer");
        worker.join().unwrap();
        assert!(matches!(result,
            Err(FttsError::Input(message)) if message.contains("regular file")));

        let vector_path = root.join("source.spk");
        fs::write(&vector_path, vec![0; SPEAKER_VECTOR_BYTES]).unwrap();
        let linked = root.join("linked.spk");
        std::os::unix::fs::symlink(&vector_path, &linked).unwrap();
        assert!(matches!(VoiceSource::open(&linked, &|| Ok(())),
            Ok(VoiceSource::Embedding(vector)) if vector == vec![0.0; TALKER_HIDDEN]));
    }

    // These fixtures exercise preflight geometry and refusal without model weights.
    fn xvector_batch_plan_fixture(
        identity: u64,
        language: ftts_core::SynthesisLanguage,
        target_tokens: usize,
    ) -> PreparedXVectorSynthesis {
        let mut request = SynthesisRequest::new("synthetic admission fixture");
        request.language = language;
        PreparedXVectorSynthesis {
            model_identity: identity,
            request,
            prepared: PreparedText::new(
                TalkerCheckpoint::wrap_target_ids(&vec![9707; target_tokens]),
                NormalizationTrace {
                    mode: ftts_core::NormalizationMode::Verbatim,
                    unicode_version: "fixture".to_owned(),
                    changes: Vec::new(),
                },
            ),
            table: TextEmbeddingTable::from_provided_rows(&[], &[]).unwrap(),
            shared: None,
        }
    }

    #[test]
    fn prepared_request_preflight_isolates_invalid_and_cancelled_rows() {
        use ftts_core::{SynthesisLanguage, batching::BatchSchedulerConfig};

        let plan = xvector_batch_plan_fixture(7, SynthesisLanguage::English, 2);
        let foreign = xvector_batch_plan_fixture(8, SynthesisLanguage::English, 2);
        let speaker = vec![0.25; TALKER_HIDDEN];
        let mut nonfinite = speaker.clone();
        nonfinite[17] = f32::NAN;
        let active = CancellationToken::new();
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        let choices = [
            (&plan, speaker.as_slice(), &active, 1),
            (&foreign, speaker.as_slice(), &active, 2),
            (&plan, speaker.as_slice(), &cancelled, 4),
            (&plan, &[][..], &active, 3),
            (&plan, nonfinite.as_slice(), &active, 2),
            (&plan, speaker.as_slice(), &active, 0),
            (&plan, speaker.as_slice(), &active, 4),
        ];
        let requests: Vec<_> = choices
            .iter()
            .enumerate()
            .map(|(index, &(plan, speaker, cancellation, packet_frames))| {
                PreparedXVectorBatchRequest {
                    plan,
                    speaker,
                    seed: index as u64,
                    cancellation,
                    packet_frames,
                }
            })
            .collect();
        let admitted = preflight_xvector_batch(
            7,
            Default::default(),
            &requests,
            BatchSchedulerConfig::default(),
        )
        .unwrap();
        assert_eq!(admitted.len(), requests.len());
        assert!(admitted[0].is_ok());
        assert!(matches!(&admitted[1], Err(EngineError::Generation(error))
            if error.to_string().contains("different loaded model")));
        assert_eq!(admitted[2], Err(EngineError::Cancelled));
        assert!(matches!(admitted[3], Err(EngineError::Generation(_))));
        assert!(matches!(admitted[4], Err(EngineError::Generation(_))));
        assert!(matches!(
            admitted[5],
            Err(EngineError::InvalidConfiguration(_))
        ));
        assert!(admitted[6].is_ok());
        assert!(!active.is_cancelled());
    }

    #[test]
    fn prepared_request_admission_uses_each_plans_language_and_token_count() {
        use ftts_core::{SynthesisLanguage, batching::BatchSchedulerConfig};

        let english = xvector_batch_plan_fixture(7, SynthesisLanguage::English, 2);
        let auto = xvector_batch_plan_fixture(7, SynthesisLanguage::Auto, 2);
        let longer = xvector_batch_plan_fixture(7, SynthesisLanguage::Spanish, 30);
        let speaker = vec![0.25; TALKER_HIDDEN];
        let active = CancellationToken::new();
        let requests: Vec<_> = [&english, &auto, &longer]
            .into_iter()
            .map(|plan| PreparedXVectorBatchRequest {
                plan,
                speaker: &speaker,
                seed: 7,
                cancellation: &active,
                packet_frames: 1,
            })
            .collect();
        let admitted = preflight_xvector_batch(
            7,
            Default::default(),
            &requests,
            BatchSchedulerConfig::default(),
        )
        .unwrap();
        let english = admitted[0].as_ref().unwrap();
        let auto = admitted[1].as_ref().unwrap();
        let longer = admitted[2].as_ref().unwrap();
        assert_eq!(english.predicted_max_frames, auto.predicted_max_frames);
        let header_difference = (clone_header_positions(SynthesisLanguage::English)
            - clone_header_positions(SynthesisLanguage::Auto))
            as u64;
        assert_eq!(
            english.kv_talker_bytes - auto.kv_talker_bytes,
            header_difference * ftts_core::admission::TALKER_KV_VALUES_PER_TOKEN * 4
        );
        assert!(longer.predicted_max_frames > english.predicted_max_frames);
        assert!(longer.kv_talker_bytes > english.kv_talker_bytes);
    }

    #[test]
    fn ragged_prepared_requests_share_weights_without_equal_memory_slices() {
        use ftts_core::{SynthesisLanguage, batching::BatchSchedulerConfig};

        let short = xvector_batch_plan_fixture(7, SynthesisLanguage::Auto, 1);
        let long = xvector_batch_plan_fixture(7, SynthesisLanguage::English, 250);
        let speaker = vec![0.25; TALKER_HIDDEN];
        let active = CancellationToken::new();
        let requests: Vec<_> = [&short, &long]
            .into_iter()
            .map(|plan| PreparedXVectorBatchRequest {
                plan,
                speaker: &speaker,
                seed: 7,
                cancellation: &active,
                packet_frames: 1,
            })
            .collect();
        let mut policy = ftts_core::admission::AdmissionPolicy {
            weights_resident_bytes: 64 * 1024 * 1024,
            ..Default::default()
        };
        let config = BatchSchedulerConfig::default();
        let initial = preflight_xvector_batch(7, policy, &requests, config).unwrap();
        let short_bytes = initial[0].as_ref().unwrap().predicted_peak_bytes;
        let long_bytes = initial[1].as_ref().unwrap().predicted_peak_bytes;
        let total = short_bytes + long_bytes - policy.weights_resident_bytes;
        let long_private = long_bytes - policy.weights_resident_bytes;
        assert!(long_private > (total - policy.weights_resident_bytes) / 2);
        policy.budget_bytes = total;
        assert!(
            preflight_xvector_batch(7, policy, &requests, config)
                .unwrap()
                .iter()
                .all(Result::is_ok)
        );
        policy.budget_bytes -= 1;
        assert!(matches!(
            preflight_xvector_batch(7, policy, &requests, config),
            Err(FttsError::BudgetTimeout(message)) if message.contains(&total.to_string())
        ));

        // An individually refused row contributes no reservation and cannot
        // prevent the shorter request from running.
        policy.budget_bytes = short_bytes;
        let admitted = preflight_xvector_batch(7, policy, &requests, config).unwrap();
        assert!(admitted[0].is_ok());
        assert!(matches!(
            admitted[1],
            Err(EngineError::ResourceAdmission(
                ftts_core::admission::AdmissionRejection::BudgetExceeded { .. }
            ))
        ));
    }

    #[test]
    fn prepared_request_batch_configuration_is_checked_even_without_runnable_rows() {
        use ftts_core::batching::{BatchSchedulerConfig, BatchingPolicy};

        let config = BatchSchedulerConfig {
            max_admitted_streams: 0,
            ..Default::default()
        };
        assert!(matches!(
            preflight_xvector_batch(7, Default::default(), &[], config),
            Err(FttsError::Usage(_))
        ));
        let config = BatchSchedulerConfig {
            policy: BatchingPolicy::Throughput {
                max_batch_size: 0,
                queue_delay: Duration::ZERO,
            },
            ..Default::default()
        };
        assert!(matches!(
            preflight_xvector_batch(7, Default::default(), &[], config),
            Err(FttsError::Usage(_))
        ));
        assert!(
            preflight_xvector_batch(7, Default::default(), &[], Default::default())
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn normalized_document_target_preserves_literal_replacements_through_preparation() {
        // GPT-2 byte symbols for the UTF-8 encodings of the combining accent and é
        // keep this regression on the real byte-level encoder without model weights.
        let tokenizer = QwenTokenizer::from_files(
            TokenizerFiles {
                vocab_json: r#"{"C":0,"a":1,"f":2,"e":3,"Ì":4,"ģ":5,"Ã":6,"©":7,"X":8,"Y":9}"#,
                merges_txt: "#version: 0.2\n",
                tokenizer_config_json: r#"{"added_tokens_decoder":{}}"#,
            },
            ftts_model_qwen::tokenizer::TokenizerRegex::Official,
        )
        .unwrap();
        let options = NormalizationOptions {
            mode: ftts_core::NormalizationMode::LocaleAware,
            locale: None,
            language_spans: Vec::new(),
            pronunciation_lexicon: vec![
                ftts_core::PronunciationEntry {
                    language: "und".to_owned(),
                    surface: "X".to_owned(),
                    spoken: "Cafe\u{301}".to_owned(),
                },
                ftts_core::PronunciationEntry {
                    language: "und".to_owned(),
                    surface: "Café".to_owned(),
                    spoken: "Y".to_owned(),
                },
            ],
        };
        let mut request = SynthesisRequest::new("X").with_normalization_options(options);
        let original = prepare_target_text(&tokenizer, &request, false).unwrap();
        request.text = tokenizer
            .normalize(&request.text, &request.normalization_options)
            .unwrap()
            .text;
        assert_eq!(request.text, "Cafe\u{301}");
        let normalized = prepare_target_text(&tokenizer, &request, true).unwrap();
        assert_eq!(normalized.token_ids, original.token_ids);
        assert_eq!(
            normalized.token_ids,
            TalkerCheckpoint::wrap_target_ids(&tokenizer.encode_normalized("Cafe\u{301}").unwrap())
        );
        assert!(normalized.normalization_trace.changes.is_empty());
        let normalized_again = prepare_target_text(&tokenizer, &request, false).unwrap();
        assert_eq!(
            normalized_again.token_ids,
            TalkerCheckpoint::wrap_target_ids(&tokenizer.encode("Y").unwrap())
        );
        assert_ne!(normalized.token_ids, normalized_again.token_ids);

        // Whole-document span offsets must not be revalidated against a short chunk.
        request.normalization_options.language_spans = vec![ftts_core::LanguageSpan {
            range: 100..101,
            language: "en".to_owned(),
        }];
        assert_eq!(
            prepare_target_text(&tokenizer, &request, true)
                .unwrap()
                .token_ids,
            original.token_ids
        );
        let pass_through = PreparedPassThrough {
            prepared: normalized,
        };
        assert_eq!(
            pass_through
                .prepare("X", &request.normalization_options)
                .unwrap()
                .token_ids,
            original.token_ids,
            "the engine must receive the exact prepared chunk ids"
        );
    }

    fn batch_test_tokenizer() -> QwenTokenizer {
        QwenTokenizer::from_files(
            TokenizerFiles {
                vocab_json: r#"{"a":0,"b":1,"Ġ":2,"Ċ":198}"#,
                merges_txt: "#version: 0.2\n",
                tokenizer_config_json: r#"{"added_tokens_decoder":{"151644":{"content":"<|im_start|>"},"151645":{"content":"<|im_end|>"},"77091":{"content":"assistant"}}}"#,
            },
            ftts_model_qwen::tokenizer::TokenizerRegex::Official,
        ).unwrap()
    }

    fn batch_test_policy() -> ftts_core::admission::AdmissionPolicy {
        ftts_core::admission::AdmissionPolicy {
            max_new_tokens: 8,
            heuristic_eos_backstop: false,
            weights_resident_bytes: 1_000_000,
            ..Default::default()
        }
    }

    #[test]
    fn batch_preflight_keeps_exact_target_reference_and_language_geometry() {
        let tokenizer = batch_test_tokenizer();
        let speaker = VoiceConditioning::XVector(vec![0.25; TALKER_HIDDEN]);
        let icl = VoiceConditioning::Icl {
            transcript: "ab".to_owned(),
            codec_codes: (0..48).collect(),
            embedding: vec![0.5; TALKER_HIDDEN],
        };
        let target = SynthesisRequest::new("a");
        let other = SynthesisRequest::new("aba").with_language(ftts_core::SynthesisLanguage::Auto);
        let first = prepare_batch_text(
            &tokenizer,
            &BatchSynthesisRequest {
                request: &target,
                voice: &speaker,
                seed: 7,
                cancellation: CancellationToken::new(),
                packet_frames: 1,
            },
            batch_test_policy(),
            1024,
        )
        .unwrap();
        let second = prepare_batch_text(
            &tokenizer,
            &BatchSynthesisRequest {
                request: &other,
                voice: &icl,
                seed: 91,
                cancellation: CancellationToken::new(),
                packet_frames: 4,
            },
            batch_test_policy(),
            4096,
        )
        .unwrap();
        assert_eq!(
            first.prepared.token_ids,
            TalkerCheckpoint::wrap_target_ids(&[0])
        );
        assert_eq!(
            second.prepared.token_ids,
            TalkerCheckpoint::wrap_target_ids(&[0, 1, 0])
        );
        assert!(first.wrapped_reference.is_none());
        assert!(first.reference_codes.is_empty());
        assert_eq!(
            second.wrapped_reference,
            Some((vec![151_644, 77_091, 198, 0, 1, 151_645, 198], 3))
        );
        assert_eq!(second.reference_codes, (0..48).collect::<Vec<_>>());
        assert_eq!(first.admission.predicted_max_frames, 8);
        assert_eq!(second.admission.predicted_max_frames, 8);
        let english = SynthesisRequest::new("aba");
        let english = prepare_batch_text(
            &tokenizer,
            &BatchSynthesisRequest {
                request: &english,
                voice: &icl,
                seed: 91,
                cancellation: CancellationToken::new(),
                packet_frames: 4,
            },
            batch_test_policy(),
            4096,
        )
        .unwrap();
        // Auto omits the explicit language tag; ICL reference positions remain.
        assert_eq!(
            english.admission.kv_talker_bytes - second.admission.kv_talker_bytes,
            ftts_core::admission::TALKER_KV_VALUES_PER_TOKEN * 4
        );
    }

    #[test]
    fn batch_preflight_reserves_codec_buffers_and_counts_shared_weights_once() {
        let tokenizer = batch_test_tokenizer();
        let voice = VoiceConditioning::XVector(vec![0.25; TALKER_HIDDEN]);
        let request = SynthesisRequest::new("a");
        let policy = batch_test_policy();
        let row = BatchSynthesisRequest {
            request: &request,
            voice: &voice,
            seed: 0,
            cancellation: CancellationToken::new(),
            packet_frames: 2,
        };
        let plan = prepare_batch_text(&tokenizer, &row, policy, 4096)
            .unwrap()
            .admission;
        let bare = synthesis_prompt_plan(
            policy,
            &TalkerCheckpoint::wrap_target_ids(&[0]),
            request.language,
            None,
            false,
            &|_| {},
        )
        .unwrap();
        let packet_bytes = 2 * (16 + 1920) * 4 + 2 * 16 * 4 + 4096;
        assert_eq!(
            plan.predicted_peak_bytes - bare.predicted_peak_bytes,
            packet_bytes
        );
        let total =
            plan.predicted_peak_bytes + bare.predicted_peak_bytes - policy.weights_resident_bytes;
        assert!(admit_batch_plans([&plan, &bare], total).is_ok());
        assert!(matches!(
            admit_batch_plans([&plan, &bare], total - 1),
            Err(FttsError::BudgetTimeout(_))
        ));
        assert!(admit_batch_plans([], 0).is_ok());
        assert!(matches!(
            prepare_batch_text(&tokenizer, &row, policy, u64::MAX),
            Err(FttsError::BudgetTimeout(_))
        ));
        let mut overflow = plan;
        overflow.predicted_peak_bytes = u64::MAX;
        assert!(matches!(
            admit_batch_plans([&overflow, &plan], u64::MAX),
            Err(FttsError::BudgetTimeout(_))
        ));
    }

    #[test]
    fn batch_preflight_admits_unequal_rows_without_equal_budget_slices() {
        let tokenizer = batch_test_tokenizer();
        let target = SynthesisRequest::new("a");
        let quick = VoiceConditioning::XVector(vec![0.25; TALKER_HIDDEN]);
        let long = VoiceConditioning::Icl {
            transcript: "a".repeat(300),
            codec_codes: vec![0; 320 * 16],
            embedding: vec![0.25; TALKER_HIDDEN],
        };
        let policy = batch_test_policy();
        let prepare = |voice, policy| {
            prepare_batch_text(
                &tokenizer,
                &BatchSynthesisRequest {
                    request: &target,
                    voice,
                    seed: 0,
                    cancellation: CancellationToken::new(),
                    packet_frames: 1,
                },
                policy,
                0,
            )
            .unwrap()
            .admission
        };
        let short = prepare(&quick, policy);
        let large = prepare(&long, policy);
        let exact =
            short.predicted_peak_bytes + large.predicted_peak_bytes - policy.weights_resident_bytes;
        assert!(
            large.predicted_peak_bytes
                > policy.weights_resident_bytes + (exact - policy.weights_resident_bytes) / 2
        );
        let bounded = ftts_core::admission::AdmissionPolicy {
            budget_bytes: exact,
            ..policy
        };
        assert!(
            admit_batch_plans([&prepare(&quick, bounded), &prepare(&long, bounded)], exact).is_ok()
        );
    }

    #[test]
    fn batch_preflight_rejects_invalid_voice_and_cadence_before_tokenization() {
        let tokenizer = batch_test_tokenizer();
        let target = SynthesisRequest::new("unavailable");
        let malformed = [
            VoiceConditioning::XVector(vec![0.0; TALKER_HIDDEN - 1]),
            VoiceConditioning::XVector(vec![f32::NAN; TALKER_HIDDEN]),
            VoiceConditioning::Icl {
                transcript: " ".into(),
                codec_codes: vec![0; 16],
                embedding: vec![0.0; TALKER_HIDDEN],
            },
            VoiceConditioning::Icl {
                transcript: "a".into(),
                codec_codes: vec![],
                embedding: vec![0.0; TALKER_HIDDEN],
            },
            VoiceConditioning::Icl {
                transcript: "a".into(),
                codec_codes: vec![0; 17],
                embedding: vec![0.0; TALKER_HIDDEN],
            },
            VoiceConditioning::Icl {
                transcript: "a".into(),
                codec_codes: vec![2048; 16],
                embedding: vec![0.0; TALKER_HIDDEN],
            },
            VoiceConditioning::Icl {
                transcript: "a".into(),
                codec_codes: vec![0; 376 * 16],
                embedding: vec![0.0; TALKER_HIDDEN],
            },
        ];
        for voice in &malformed {
            let error = prepare_batch_text(
                &tokenizer,
                &BatchSynthesisRequest {
                    request: &target,
                    voice,
                    seed: 0,
                    cancellation: CancellationToken::new(),
                    packet_frames: 1,
                },
                batch_test_policy(),
                0,
            )
            .err()
            .unwrap();
            assert!(matches!(error, FttsError::Input(_)));
            assert!(!error.to_string().contains("text preparation"), "{error}");
        }
        let voice = VoiceConditioning::XVector(vec![0.0; TALKER_HIDDEN]);
        for packet_frames in [0, MAX_CODEC_PACKET_FRAMES + 1, usize::MAX] {
            let error = prepare_batch_text(
                &tokenizer,
                &BatchSynthesisRequest {
                    request: &target,
                    voice: &voice,
                    seed: 0,
                    cancellation: CancellationToken::new(),
                    packet_frames,
                },
                batch_test_policy(),
                0,
            )
            .err()
            .unwrap();
            assert!(!error.to_string().contains("text preparation"), "{error}");
        }
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        let error = prepare_batch_text(
            &tokenizer,
            &BatchSynthesisRequest {
                request: &target,
                voice: &malformed[0],
                seed: 0,
                cancellation: cancelled,
                packet_frames: 0,
            },
            batch_test_policy(),
            0,
        )
        .err()
        .unwrap();
        assert!(matches!(error, FttsError::Cancelled(_)));
    }

    #[test]
    fn batch_configuration_rejects_excess_work_before_model_setup() {
        use ftts_core::batching::{BatchSchedulerConfig, BatchingPolicy};
        let config = BatchSchedulerConfig {
            max_admitted_streams: 2,
            ..Default::default()
        };
        assert!(validate_batch_config(0, config).is_ok());
        assert!(validate_batch_config(2, config).is_ok());
        assert!(validate_batch_config(3, config).is_err());
        assert!(
            validate_batch_config(
                0,
                BatchSchedulerConfig {
                    max_admitted_streams: 0,
                    ..config
                }
            )
            .is_err()
        );
        assert!(
            validate_batch_config(
                1,
                BatchSchedulerConfig {
                    policy: BatchingPolicy::Throughput {
                        max_batch_size: 0,
                        queue_delay: Duration::ZERO
                    },
                    ..config
                }
            )
            .is_err()
        );
    }

    #[test]
    fn native_icl_requires_a_usable_reference_and_matching_duration_before_encoding() {
        let mut pcm = vec![0.0; 48_000];
        assert!(checked_icl_reference(pcm.clone(), "Hello there").is_err());
        for (i, sample) in pcm[12_000..36_000].iter_mut().enumerate() {
            *sample = 0.2 * (i as f32 * 0.05).sin();
        }
        assert!(checked_icl_reference(pcm.clone(), "Hello there").is_ok());
        assert!(checked_icl_reference(pcm.clone(), "   ").is_err());
        assert!(checked_icl_reference(pcm.clone(), &"word ".repeat(100)).is_err());
        pcm[0] = f32::NAN;
        assert!(checked_icl_reference(pcm, "Hello there").is_err());
    }

    #[test]
    fn live_packets_can_be_consumed_without_allocating_a_waveform() {
        struct Sink {
            retain: bool,
            samples: usize,
        }
        impl PcmPacketSink for Sink {
            fn retain_pcm(&self) -> bool {
                self.retain
            }

            fn deliver(&mut self, samples: &[f32], _: usize) -> Result<(), FttsError> {
                self.samples += samples.len();
                Ok(())
            }
        }

        let packet = [0.25; 1920];
        for retain in [true, false] {
            let mut sink = Sink { retain, samples: 0 };
            let mut waveform = Vec::new();
            for _ in 0..128 {
                deliver_pcm_packet(&mut Some(&mut sink), &mut waveform, &packet, 1).unwrap();
            }
            assert_eq!(sink.samples, 128 * packet.len());
            if retain {
                assert_eq!(waveform.len(), sink.samples);
                assert!(waveform.iter().all(|sample| *sample == 0.25));
            } else {
                assert_eq!(waveform.capacity(), 0);
            }
        }
    }

    #[test]
    fn non_finite_pcm_never_reaches_sinks_or_replaces_the_accepted_prefix() {
        #[derive(Default)]
        struct Sink {
            samples: Vec<f32>,
            finished: bool,
        }
        impl PcmPacketSink for Sink {
            fn deliver(&mut self, samples: &[f32], _: usize) -> Result<(), FttsError> {
                self.samples.extend_from_slice(samples);
                Ok(())
            }
            fn finish(&mut self) -> Result<(), FttsError> {
                self.finished = true;
                Ok(())
            }
        }
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for with_sink in [false, true] {
                let mut sink = Sink::default();
                let mut target: Option<&mut dyn PcmPacketSink> = with_sink.then_some(&mut sink);
                let mut waveform = Vec::new();
                deliver_pcm_packet(&mut target, &mut waveform, &[0.25; 4], 1).unwrap();
                let outcome =
                    deliver_pcm_packet(&mut target, &mut waveform, &[0.5, invalid, -0.5], 1);
                let error = finish_pcm_delivery(outcome, &mut target, &CancellationToken::new())
                    .unwrap_err();
                assert!(
                    error
                        .to_string()
                        .contains("non-finite PCM sample at index 1")
                );
                assert_eq!(waveform, [0.25; 4]);
                assert_eq!(
                    sink.samples,
                    if with_sink { vec![0.25; 4] } else { Vec::new() }
                );
                assert!(!sink.finished);
            }
        }
    }

    #[test]
    fn successful_pcm_delivery_finishes_after_worker_join_on_the_calling_thread() {
        struct Sink {
            calls: Arc<std::sync::Mutex<Vec<(&'static str, std::thread::ThreadId)>>>,
        }
        impl PcmPacketSink for Sink {
            fn deliver(&mut self, _: &[f32], _: usize) -> Result<(), FttsError> {
                self.calls
                    .lock()
                    .unwrap()
                    .push(("deliver", std::thread::current().id()));
                Ok(())
            }

            fn finish(&mut self) -> Result<(), FttsError> {
                self.calls
                    .lock()
                    .unwrap()
                    .push(("finish", std::thread::current().id()));
                Ok(())
            }
        }
        let calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut sink = Sink {
            calls: Arc::clone(&calls),
        };
        let mut target: Option<&mut dyn PcmPacketSink> = Some(&mut sink);
        let outcome = std::thread::scope(|scope| {
            let target = &mut target;
            scope
                .spawn(move || target.as_mut().unwrap().deliver(&[0.25; 1920], 1))
                .join()
                .unwrap()
        });
        finish_pcm_delivery(outcome, &mut target, &CancellationToken::new()).unwrap();
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "deliver");
        assert_eq!(calls[1], ("finish", std::thread::current().id()));
        assert_ne!(calls[0].1, calls[1].1);
    }

    #[test]
    fn failed_or_cancelled_pcm_delivery_never_finalizes_a_pending_tail() {
        struct Sink(usize);
        impl PcmPacketSink for Sink {
            fn deliver(&mut self, _: &[f32], _: usize) -> Result<(), FttsError> {
                Ok(())
            }

            fn finish(&mut self) -> Result<(), FttsError> {
                self.0 += 1;
                Ok(())
            }
        }
        let cancellation = CancellationToken::new();
        let mut sink = Sink(0);
        let failure = finish_pcm_delivery::<()>(
            Err(FttsError::Generic("codec failed".to_owned())),
            &mut Some(&mut sink),
            &cancellation,
        )
        .unwrap_err();
        assert!(failure.to_string().contains("codec failed"));
        assert_eq!(sink.0, 0);
        cancellation.cancel();
        assert_eq!(
            finish_pcm_delivery(Ok(()), &mut Some(&mut sink), &cancellation)
                .unwrap_err()
                .exit_code(),
            crate::error::FttsExitCode::Cancelled,
        );
        assert_eq!(sink.0, 0);
    }

    #[test]
    fn final_pcm_sink_failure_or_cancellation_cannot_become_a_success() {
        struct Sink {
            fail: bool,
            cancel: CancellationToken,
        }
        impl PcmPacketSink for Sink {
            fn deliver(&mut self, _: &[f32], _: usize) -> Result<(), FttsError> {
                Ok(())
            }

            fn finish(&mut self) -> Result<(), FttsError> {
                if self.fail {
                    Err(FttsError::SessionTransport(
                        "final packet failed".to_owned(),
                    ))
                } else {
                    self.cancel.cancel();
                    Ok(())
                }
            }
        }
        for fail in [true, false] {
            let cancellation = CancellationToken::new();
            let mut sink = Sink {
                fail,
                cancel: cancellation.clone(),
            };
            let error =
                finish_pcm_delivery(Ok(()), &mut Some(&mut sink), &cancellation).unwrap_err();
            assert_eq!(
                error.exit_code(),
                if fail {
                    crate::error::FttsExitCode::SessionTransport
                } else {
                    crate::error::FttsExitCode::Cancelled
                },
            );
        }
    }

    #[test]
    fn icl_preflight_refuses_long_reference_before_building_code_embeddings() {
        #[derive(Default)]
        struct Observer(std::sync::Mutex<Vec<ftts_core::SynthesisEvent>>);
        impl SynthesisObserver for Observer {
            fn on_event(&self, event: ftts_core::SynthesisEvent) {
                self.0.lock().expect("events").push(event);
            }
        }
        let mut config = ftts_core::EngineConfig::default();
        config.admission.budget_bytes = 64 * 1024 * 1024;
        config.admission.max_new_tokens = 128;
        config.admission.heuristic_eos_backstop = false;
        let engine = TtsEngine::new(config).expect("engine");
        let prepared = PreparedText::new(
            TalkerCheckpoint::wrap_target_ids(&[9707]),
            NormalizationTrace {
                mode: ftts_core::NormalizationMode::Verbatim,
                unicode_version: "15.1.0".to_owned(),
                changes: Vec::new(),
            },
        );
        let observer = Observer::default();
        admit_synthesis_prompt(
            engine.admission_policy(),
            &prepared.token_ids,
            ftts_core::SynthesisLanguage::English,
            None,
            false,
            &observer,
        )
        .expect("short target alone fits");
        let reference_ids = [151_644, 77_091, 198, 9707, 151_645, 198];
        let error = admit_synthesis_prompt(
            engine.admission_policy(),
            &prepared.token_ids,
            ftts_core::SynthesisLanguage::English,
            Some((&reference_ids, 1_000)),
            false,
            &observer,
        )
        .expect_err("reference frame count must enter admission without embedding those frames");
        assert!(matches!(error, FttsError::BudgetTimeout(_)));
        assert!(
            observer
                .0
                .lock()
                .expect("events")
                .iter()
                .any(|event| matches!(
                    event,
                    ftts_core::SynthesisEvent::ResourceAdmission {
                        admitted: false,
                        ..
                    }
                ))
        );
    }

    #[test]
    fn icl_preflight_classifies_context_and_malformed_transcripts_separately() {
        let target = TalkerCheckpoint::wrap_target_ids(&[9707]);
        let check = |reference: &[u32]| {
            admit_synthesis_prompt(
                ftts_core::admission::AdmissionPolicy::default(),
                &target,
                ftts_core::SynthesisLanguage::English,
                Some((reference, 1)),
                false,
                &|_| {},
            )
        };
        let limit = ftts_core::admission::MAX_CONTEXT_TOKENS as usize;
        let mut reference = vec![151_644, 77_091, 198];
        // Nine header positions, one target token, and one EOS leave limit - 11
        // reference tokens. Repeated IDs must each count as a projected position.
        reference.resize(3 + limit - 11, 9707);
        reference.extend([151_645, 198]);
        assert!(check(&reference).is_ok());
        reference.insert(3, 9707);
        assert!(
            matches!(check(&reference), Err(FttsError::BudgetTimeout(message))
            if message.contains("ICL transcript"))
        );
        reference.pop();
        assert!(matches!(check(&reference), Err(FttsError::Input(message))
            if message.contains("reference") && message.contains("wrapper")));
    }

    #[test]
    fn only_model_eos_can_publish_a_complete_take() {
        use ftts_core::admission::StopReason;

        let result = |stop_reason| SynthesizedAudio {
            language: ftts_core::SynthesisLanguage::English,
            stop_reason,
            frame_limit: 16,
            utterance_start: ftts_core::UtteranceStart::Fresh,
            normalization: None,
            seed: 0,
            sampling_mode: SamplingMode::Production,
            frames: 16,
            prepared_token_count: 5,
            pcm: vec![0.25],
            ttfa: None,
            ttfa_audible: None,
        };
        let clean = result(StopReason::EndOfSpeech).into_complete().unwrap();
        assert_eq!(clean.pcm, [0.25]);
        for reason in [
            StopReason::FrameCapReached,
            StopReason::DurationLimitReached,
        ] {
            let Err(FttsError::BudgetTimeout(message)) = result(reason).into_complete() else {
                panic!("a truncated take was accepted or misclassified");
            };
            assert!(message.contains(reason.as_str()));
            assert!(message.contains("16 frames (limit 16)"));
        }
        assert!(matches!(
            result(StopReason::Cancelled).into_complete(),
            Err(FttsError::Cancelled(_))
        ));
    }

    #[test]
    fn codec_queue_defaults_to_one_packet_and_stays_bounded() {
        assert_eq!(codec_queue_capacity_from_value(None, 4), 4);
        assert_eq!(codec_queue_capacity_from_value(Some("not-a-number"), 4), 4);
        assert_eq!(codec_queue_capacity_from_value(Some("0"), 4), 0);
        assert_eq!(codec_queue_capacity_from_value(None, 1), 1);
        assert_eq!(codec_queue_capacity_from_value(Some(" 4 "), 4), 4);
        assert_eq!(codec_queue_capacity_from_value(Some("999"), 4), 8);
        assert_eq!(codec_queue_capacity_from_value(Some("1"), 0), 0);
    }

    #[test]
    fn codec_packet_cadence_has_a_safe_allocation_bound() {
        assert_eq!(codec_packet_code_capacity(1).expect("one frame"), 16);
        assert_eq!(
            codec_packet_code_capacity(7).expect("conformance cadence"),
            112
        );
        assert!(codec_packet_code_capacity(0).is_err());
        assert!(codec_packet_code_capacity(MAX_CODEC_PACKET_FRAMES + 1).is_err());
    }

    #[test]
    fn worker_panics_keep_the_worker_identity_in_the_error_channel() {
        let error = worker_panic_error("codec test worker", Box::new("fixture panic"));
        assert!(matches!(error, FttsError::Generic(_)));
        assert_eq!(
            error.to_string(),
            "codec test worker panicked: fixture panic"
        );

        let opaque = worker_panic_error("opaque worker", Box::new(7_u32));
        assert_eq!(
            opaque.to_string(),
            "opaque worker panicked: non-string panic payload"
        );
    }

    #[test]
    fn prepared_voice_plan_is_bound_to_its_loaded_model() {
        assert!(ensure_prepared_model_identity(17, 17).is_ok());
        let error = ensure_prepared_model_identity(17, 18)
            .expect_err("cross-model prepared embeddings and KV must be refused");
        assert!(
            error.to_string().contains("different loaded model"),
            "{error}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn stalled_reference_decoder_is_stopped_on_cancellation_and_deadline() {
        for expired in [false, true] {
            let child = std::process::Command::new("sleep")
                .arg("10")
                .spawn()
                .unwrap();
            #[cfg(target_os = "linux")]
            let process = PathBuf::from(format!("/proc/{}", child.id()));
            let polls = std::cell::Cell::new(0);
            let started = Instant::now();
            let error = await_decoder(child, "sleep", &|| {
                polls.set(polls.get() + 1);
                if polls.get() < 3 {
                    return Ok(());
                }
                if expired {
                    Err(FttsError::BudgetTimeout("enrollment deadline".into()))
                } else {
                    Err(FttsError::Cancelled("cancelled enrollment".into()))
                }
            })
            .unwrap_err();
            assert!(matches!(
                (expired, error),
                (true, FttsError::BudgetTimeout(_)) | (false, FttsError::Cancelled(_))
            ));
            assert!(started.elapsed() < Duration::from_secs(5));
            #[cfg(target_os = "linux")]
            assert!(
                !process.exists(),
                "direct child must be reaped before returning"
            );
        }
    }

    #[test]
    fn reference_decode_staging_is_isolated_and_removed_on_failure() {
        let first = DecodeStaging::create().unwrap();
        let other = DecodeStaging::create().unwrap();
        assert_ne!(first.0, other.0);
        let dir = first.0.clone();
        fs::write(dir.join("reference.wav"), b"incomplete decoder output").unwrap();
        fs::write(other.0.join("reference.wav"), b"other request").unwrap();
        drop(first);
        assert!(!dir.exists());
        assert_eq!(
            fs::read(other.0.join("reference.wav")).unwrap(),
            b"other request"
        );
    }

    #[test]
    fn native_reference_ingestion_observes_packet_and_resampling_checkpoints() {
        let staging = DecodeStaging::create().unwrap();
        let path = staging.0.join("reference.wav");
        let pcm = vec![0.25; 96_000];
        fs::write(
            &path,
            ftts_core::audio::encode_reference_wav(&pcm, 48_000).unwrap(),
        )
        .unwrap();
        let polls = std::cell::Cell::new(0);
        let decoded = decode_reference_audio_any_with_checkpoint(&path, &|| {
            polls.set(polls.get() + 1);
            // The opened-file and regular-file checks precede packet decoding.
            if polls.get() == 6 {
                Err(FttsError::BudgetTimeout("stop during input".into()))
            } else {
                Ok(())
            }
        });
        assert!(matches!(decoded, Err(FttsError::BudgetTimeout(_))));
        assert_eq!(polls.get(), 6);

        polls.set(0);
        let converted = resample_to_speaker_rate(pcm, 48_000, &|| {
            polls.set(polls.get() + 1);
            if polls.get() == 4 {
                Err(FttsError::Cancelled("stop during resampling".into()))
            } else {
                Ok(())
            }
        });
        assert!(matches!(converted, Err(FttsError::Cancelled(_))));
        assert_eq!(polls.get(), 4);
        let decoded = decode_reference_audio_any(&path).unwrap();
        assert_eq!(decoded.len(), 48_000);
        assert!(decoded.iter().all(|sample| (*sample - 0.25).abs() < 1e-6));
    }

    /// Audio already at the pinned rate must come back untouched — the resample path is additive
    /// and may not perturb any enrollment that worked before it existed.
    #[test]
    fn audio_at_the_pinned_rate_is_returned_bit_for_bit() {
        let pcm: Vec<f32> = (0..4_096)
            .map(|n| (n as f32 * 0.017).sin() * 0.4 + (n as f32 * 0.31).sin() * 0.05)
            .collect();
        let out =
            resample_to_speaker_rate(pcm.clone(), SPEAKER_SAMPLE_RATE_HZ, &|| Ok(())).unwrap();
        assert_eq!(out.len(), pcm.len());
        for (index, (a, b)) in out.iter().zip(pcm.iter()).enumerate() {
            assert!(
                a.to_bits() == b.to_bits(),
                "sample {index} was altered at the pinned rate"
            );
        }
    }

    /// `E₁` sets the MMSE-LSA gain at every bin of every frame, so a mistyped coefficient would
    /// quietly bias the whole denoiser instead of failing. References computed from the
    /// convergent series `−γ − ln x + Σ (−1)^{k+1} x^k /(k·k!)`, a different algorithm from the
    /// rational fits under test.
    ///
    /// The tolerance is tight on purpose: a single-digit slip in the fifth-order coefficient
    /// perturbs `E₁(0.9)` by ~7.6e-7, which a looser bound would wave through.
    #[test]
    fn the_exponential_integral_matches_its_series_expansion() {
        // (x, E₁(x)) — the series branch, x < 1.
        for (x, expected) in [
            (0.1_f32, 1.822_923_9_f32),
            (0.5, 0.559_773_6),
            (0.9, 0.260_183_94),
        ] {
            let actual = exponential_integral_e1(x);
            let relative = ((actual - expected) / expected).abs();
            assert!(
                relative < 1e-6,
                "E1({x}) = {actual} but the series gives {expected} (relative {relative:e})"
            );
        }

        // E₁ is positive and strictly decreasing; the two branches must agree where they meet.
        let below = exponential_integral_e1(0.999_9);
        let above = exponential_integral_e1(1.000_1);
        assert!(
            below > above && (below - above).abs() < 1e-4,
            "the series and rational branches disagree across x = 1: {below} vs {above}"
        );
        assert_eq!(
            exponential_integral_e1(0.0),
            0.0,
            "a non-positive argument must not produce NaN"
        );
    }

    /// The denoiser has to do both halves of its job: drop the noise floor between bursts, and
    /// leave the signal itself standing. A filter that achieves the first by attenuating
    /// everything would pass a floor-only check while destroying the voice it was meant to clean.
    #[test]
    fn denoise_lowers_the_floor_between_bursts_without_eating_the_signal() {
        const TONE_HZ: f64 = 700.0;
        let samples = SPEAKER_SAMPLE_RATE_HZ as usize * 2;
        // Deterministic hiss, so the assertion cannot flake on a lucky seed.
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut noise = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / 16_777_216.0) - 0.5
        };

        // Half-second bursts of tone alternating with silence, all of it under hiss.
        let clean: Vec<f32> = (0..samples)
            .map(|n| {
                let t = n as f64 / f64::from(SPEAKER_SAMPLE_RATE_HZ);
                let speaking = (n / (SPEAKER_SAMPLE_RATE_HZ as usize / 2)).is_multiple_of(2);
                if speaking {
                    (std::f64::consts::TAU * TONE_HZ * t).sin() as f32 * 0.35
                } else {
                    0.0
                }
            })
            .collect();
        // Hiss at ~-26 dBFS against a 0.35 tone (~17 dB SNR): the audible-voice-memo regime
        // this lever exists for. (An earlier revision's generator bug made the "hiss" 4000x
        // louder than the signal, and the assertions below were calibrated against artifacts.)
        let noisy: Vec<f32> = clean.iter().map(|s| s + noise() * 0.1).collect();

        let cleaned = denoise_reference(&noisy);
        assert_eq!(cleaned.len(), noisy.len(), "denoise must preserve length");
        assert!(
            cleaned.iter().all(|s| s.is_finite()),
            "denoise produced a non-finite sample"
        );

        let before = pause_floor_dbfs(&noisy);
        let after = pause_floor_dbfs(&cleaned);
        assert!(
            after < before - 3.0,
            "expected the pause floor to drop by >3 dB, got {before:.1} -> {after:.1} dBFS"
        );

        // Energy inside a burst must survive. Compare the loudest quarter-second of each.
        let span = SPEAKER_SAMPLE_RATE_HZ as usize / 4;
        let peak_rms = |pcm: &[f32]| {
            pcm.chunks_exact(span)
                .map(|c| (c.iter().map(|s| s * s).sum::<f32>() / c.len() as f32).sqrt())
                .fold(0.0_f32, f32::max)
        };
        let kept = peak_rms(&cleaned) / peak_rms(&noisy);
        assert!(
            kept > 0.7,
            "denoise removed too much of the signal: peak RMS kept {kept:.3} of the original"
        );
    }

    /// A reference that opens on speech, with no leading room tone to learn from, must keep that
    /// opening — most voice memos start the moment recording does.
    ///
    /// The probe is deliberately voice-*like*: a harmonic stack with vibrato and an amplitude
    /// envelope. That matters, because a steady unvarying partial is spectrally what a hum is,
    /// and suppressing it is correct behaviour rather than a bug — an earlier version of this
    /// test used a bare sine and was measuring the denoiser doing its job.
    #[test]
    fn denoise_keeps_a_reference_that_opens_on_speech() {
        let rate = SPEAKER_SAMPLE_RATE_HZ as usize;
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut hiss = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / 16_777_216.0) - 0.5
        };
        let burst = rate / 4;
        let noisy: Vec<f32> = (0..rate * 3)
            .map(|n| {
                let t = n as f64 / rate as f64;
                let index = n / burst;
                let voice = if index.is_multiple_of(2) {
                    // Vibrato and a syllable envelope keep the partials moving, which is what
                    // distinguishes a voice from a tone to any minimum/quantile noise estimator.
                    let vibrato = 1.0 + 0.03 * (std::f64::consts::TAU * 5.5 * t).sin();
                    let phase = (n % burst) as f32 / burst as f32;
                    let envelope = (std::f32::consts::PI * phase).sin();
                    let f0 = 140.0 * vibrato * (1.0 + 0.15 * (index / 2) as f64);
                    (1..=10)
                        .map(|h| {
                            let a = 0.3 / h as f32;
                            (std::f64::consts::TAU * f0 * h as f64 * t).sin() as f32 * a
                        })
                        .sum::<f32>()
                        * envelope
                } else {
                    0.0
                };
                voice + hiss() * 0.02
            })
            .collect();

        let cleaned = denoise_reference(&noisy);
        let rms = |pcm: &[f32]| (pcm.iter().map(|s| s * s).sum::<f32>() / pcm.len() as f32).sqrt();
        let kept = rms(&cleaned[..burst]) / rms(&noisy[..burst]);
        assert!(
            kept > 0.7,
            "the opening burst kept only {kept:.3} of its energy; the noise floor is being \
             seeded from speech the estimator has not yet learned to exclude"
        );
    }

    /// Denoising must not buy a quiet floor by dulling the voice.
    ///
    /// High frequencies are where this fails first and where it matters most: broadband hiss
    /// overlaps sibilance almost exactly, so a suppressor tuned by overall SNR happily trades
    /// away 4–10 kHz — and the speaker encoder reads sibilance as identity, so that trade shows
    /// up as a duller *and less recognizable* clone rather than merely a duller one.
    ///
    /// The probe is broadband speech-like content: every band must survive comparably, so the
    /// assertion is on the spread across bands, not on any single band's absolute retention.
    #[test]
    fn denoise_does_not_preferentially_zap_high_frequencies() {
        let rate = SPEAKER_SAMPLE_RATE_HZ as usize;
        let mut state = 0xDEAD_BEEF_1234_5678_u64;
        let mut hiss = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / 16_777_216.0) - 0.5
        };
        // Equal-amplitude tones spanning the band, gated into syllable-like bursts so the
        // estimator treats them as speech rather than as hum.
        let probes: [f64; 5] = [300.0, 1_200.0, 3_000.0, 6_000.0, 9_000.0];
        let burst = rate / 4;
        let noisy: Vec<f32> = (0..rate * 3)
            .map(|n| {
                let t = n as f64 / rate as f64;
                let voice = if (n / burst).is_multiple_of(2) {
                    let phase = (n % burst) as f32 / burst as f32;
                    let envelope = (std::f32::consts::PI * phase).sin();
                    probes
                        .iter()
                        .map(|hz| (std::f64::consts::TAU * hz * t).sin() as f32 * 0.12)
                        .sum::<f32>()
                        * envelope
                } else {
                    0.0
                };
                voice + hiss() * 0.02
            })
            .collect();

        let cleaned = denoise_reference(&noisy);

        // Per-probe retention, measured by projecting each band onto its own tone (a one-bin
        // Goertzel-style correlation) inside a burst.
        let span = burst / 2..burst;
        let energy_at = |pcm: &[f32], hz: f64| -> f32 {
            let (mut re, mut im) = (0.0_f64, 0.0_f64);
            for (offset, sample) in pcm[span.clone()].iter().enumerate() {
                let t = (span.start + offset) as f64 / rate as f64;
                let angle = std::f64::consts::TAU * hz * t;
                re += f64::from(*sample) * angle.cos();
                im += f64::from(*sample) * angle.sin();
            }
            (re.hypot(im) / span.len() as f64) as f32
        };

        let retention: Vec<f32> = probes
            .iter()
            .map(|hz| energy_at(&cleaned, *hz) / energy_at(&noisy, *hz).max(1e-9))
            .collect();
        let low = retention[0];
        for (hz, kept) in probes.iter().zip(retention.iter()) {
            assert!(
                *kept > 0.5,
                "{hz} Hz retained only {kept:.3}; the denoiser is eating the band, not the noise \
                 (all bands: {retention:?})"
            );
            assert!(
                *kept > low * 0.6,
                "{hz} Hz retained {kept:.3} against {low:.3} at 300 Hz — high frequencies are \
                 being attenuated preferentially, which is how sibilance and speaker identity go \
                 (all bands: {retention:?})"
            );
        }
    }

    /// A clip too short to survive its own downsample must round to nothing here rather than
    /// reaching the mel front end as an empty slice — which is why `decode_reference_audio`
    /// re-checks emptiness against the resampled PCM instead of only the decoded PCM.
    #[test]
    fn a_clip_shorter_than_its_downsample_ratio_resamples_to_nothing() {
        let out = resample_to_speaker_rate(vec![0.25], 192_000, &|| Ok(())).unwrap();
        assert!(
            out.is_empty(),
            "one sample at 192 kHz is less than half an output sample at \
             {SPEAKER_SAMPLE_RATE_HZ} Hz, so it cannot produce one"
        );
    }

    /// A tone that survives the resample proves the kernel is a real lowpass and not a decimator:
    /// 48 kHz is the rate every phone and Mac voice memo records at, and a 1 kHz tone sits well
    /// inside the 12 kHz band that survives the trip to 24 kHz.
    #[test]
    fn a_48k_tone_resamples_to_24k_with_its_shape_intact() {
        const SOURCE_HZ: u32 = 48_000;
        const TONE_HZ: f64 = 1_000.0;
        let samples = SOURCE_HZ as usize; // one second
        let pcm: Vec<f32> = (0..samples)
            .map(|n| {
                let t = n as f64 / f64::from(SOURCE_HZ);
                (std::f64::consts::TAU * TONE_HZ * t).sin() as f32
            })
            .collect();

        let out = resample_to_speaker_rate(pcm, SOURCE_HZ, &|| Ok(())).unwrap();

        let expected_len = SPEAKER_SAMPLE_RATE_HZ as usize;
        assert!(
            out.len().abs_diff(expected_len) <= 1,
            "expected ~{expected_len} samples at {SPEAKER_SAMPLE_RATE_HZ} Hz, got {}",
            out.len()
        );

        // Compare against the tone sampled directly at the target rate, ignoring the window's
        // run-up at each end where the kernel is truncated by the signal boundary.
        let skip = 64;
        let interior = out.len() - skip;
        let mut worst = 0.0_f32;
        for (index, sample) in out.iter().enumerate().take(interior).skip(skip) {
            let t = index as f64 / f64::from(SPEAKER_SAMPLE_RATE_HZ);
            let ideal = (std::f64::consts::TAU * TONE_HZ * t).sin() as f32;
            worst = worst.max((sample - ideal).abs());
        }
        assert!(
            worst < 0.02,
            "resampled tone drifted from the analytic reference by {worst}"
        );
    }

    #[test]
    fn a_short_speaker_vector_is_refused_rather_than_padded() {
        let dir = std::env::temp_dir().join("ftts-synth-tests");
        fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("short.spk");
        fs::write(&path, vec![0u8; 64]).expect("write");
        let error = read_speaker_vector(&path).expect_err("a short vector must be refused");
        let message = error.to_string();
        assert!(message.contains("64 bytes"), "{message}");
        assert!(message.contains("4096"), "{message}");
    }

    #[test]
    fn a_non_finite_speaker_vector_is_refused() {
        let dir = std::env::temp_dir().join("ftts-synth-tests");
        fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("nan.spk");
        let mut bytes = vec![0u8; SPEAKER_VECTOR_BYTES];
        bytes[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        fs::write(&path, &bytes).expect("write");
        let error = read_speaker_vector(&path).expect_err("NaN must be refused");
        assert!(error.to_string().contains("index 0"), "{error}");
    }

    #[test]
    fn a_well_formed_speaker_vector_reads_back_exactly() {
        let dir = std::env::temp_dir().join("ftts-synth-tests");
        fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("good.spk");
        let expected: Vec<f32> = (0..TALKER_HIDDEN).map(|i| i as f32 * 0.001).collect();
        let mut bytes = Vec::with_capacity(SPEAKER_VECTOR_BYTES);
        for value in &expected {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        fs::write(&path, &bytes).expect("write");
        assert_eq!(read_speaker_vector(&path).expect("read"), expected);
    }

    #[test]
    #[ignore = "requires the real speaker encoder; set FTTS_MODEL_DIR"]
    fn audition_reused_encoder_matches_fresh_enrollment() {
        let model = std::env::var_os("FTTS_MODEL_DIR").expect("set FTTS_MODEL_DIR for this test");
        let bundle = ModelBundle::resolve(Path::new(&model)).unwrap();
        let mut enrollment = ReferenceEnrollment::new(&bundle);
        let signal = |step: f32| {
            (0..2_048)
                .map(|n| (n as f32 * step).sin() * 0.25)
                .collect::<Vec<_>>()
        };
        let a = signal(0.03);
        let b = signal(0.12);
        let (first, _) = enrollment
            .encode(a.clone(), ReferenceCleanup::default())
            .unwrap();
        let (second, cleaned) = enrollment
            .encode(b.clone(), ReferenceCleanup::default())
            .unwrap();
        assert_eq!(cleaned, b);
        assert_ne!(first, second);
        let (again, _) = enrollment.encode(a, ReferenceCleanup::default()).unwrap();
        assert_eq!(first, again);
        drop(enrollment);
        let (fresh, _) =
            enroll_outputs_from_reference_pcm(&bundle, b, ReferenceCleanup::default()).unwrap();
        assert_eq!(second, fresh);
    }

    #[test]
    fn quick_enrollment_interrupts_preparation_before_opening_speaker_weights() {
        let root = model_bundle_fixture("quick-enrollment-cancel", &["model.safetensors"]);
        let bundle = ModelBundle::resolve(&root).unwrap();
        for cancel_at in 1..=3 {
            let mut enrollment = ReferenceEnrollment::new(&bundle);
            let checkpoints = Cell::new(0);
            let checkpoint = || {
                let count = checkpoints.get() + 1;
                checkpoints.set(count);
                if count == cancel_at {
                    Err(EngineError::Cancelled)
                } else {
                    Ok(())
                }
            };
            let pcm = (0..2_048)
                .map(|index| (index as f32 * 0.03).sin() * 0.25)
                .collect();
            let result =
                enrollment.encode_with_checkpoint(pcm, ReferenceCleanup::default(), &checkpoint);
            assert!(matches!(result, Err(FttsError::Cancelled(_))));
            assert_eq!(checkpoints.get(), cancel_at);
            assert!(enrollment.speaker.is_none());
        }
    }

    #[test]
    fn enrollment_writer_refuses_overwrite_and_preserves_the_vector() {
        let path = std::env::temp_dir().join(format!(
            "ftts-enroll-{}-{}.spk",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        let expected: Vec<f32> = (0..TALKER_HIDDEN)
            .map(|index| index as f32 * 0.125)
            .collect();
        write_speaker_vector_new(&path, &expected).expect("initial enrollment write");
        assert_eq!(
            read_speaker_vector(&path).expect("read enrolled vector"),
            expected
        );
        let error = write_speaker_vector_new(&path, &[0.0; TALKER_HIDDEN])
            .expect_err("an enrollment must never replace an existing voice");
        assert!(error.to_string().contains("without overwriting"), "{error}");
    }

    #[test]
    fn wav_reference_decodes_to_mono_24khz_pcm() {
        let path = std::env::temp_dir().join(format!(
            "ftts-reference-{}-{}.wav",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        let pcm: Vec<f32> = (0..1_920)
            .map(|index| (index as f32 / 1_920.0 * std::f32::consts::TAU).sin() * 0.25)
            .collect();
        fs::write(
            &path,
            ftts_core::audio::encode_wav(&pcm, SPEAKER_SAMPLE_RATE_HZ),
        )
        .expect("write reference WAV");
        let decoded = decode_reference_audio(&path).expect("decode reference WAV");
        assert_eq!(decoded.len(), pcm.len());
        assert!(decoded.iter().all(|sample| sample.is_finite()));
    }

    #[test]
    fn a_bundle_names_the_file_that_is_actually_missing() {
        // An agent that gets "model not found" for a directory holding three of four files cannot
        // act on it; the message must name the one that is absent.
        let dir = std::env::temp_dir().join("ftts-bundle-tests-empty");
        fs::create_dir_all(&dir).expect("temp dir");
        let error = ModelBundle::resolve(&dir).expect_err("an empty directory is not a bundle");
        assert!(error.to_string().contains("model.safetensors"), "{error}");
    }

    fn model_bundle_fixture(label: &str, main_files: &[&str]) -> PathBuf {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ftts-bundle-{label}-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(dir.join("speech_tokenizer")).expect("bundle sidecar directory");
        for name in [
            "speech_tokenizer/model.safetensors",
            "vocab.json",
            "merges.txt",
            "tokenizer_config.json",
        ]
        .into_iter()
        .chain(main_files.iter().copied())
        {
            // Resolution checks filenames only; parsing these empty placeholders would fail.
            fs::write(dir.join(name), []).expect("bundle fixture file");
        }
        dir
    }

    #[test]
    fn canonical_codec_sidecars_and_integrated_artifacts_replace_the_raw_codec() {
        use ftts_artifacts::fttsq::{AccessClass, FttsqWriter, StoredDtype, TensorEntry};
        let dir = model_bundle_fixture("canonical-codec", &["model.safetensors"]);
        let write_codec = |path: &Path| {
            FttsqWriter::new("qwen3-tts-12hz-0.6b-base", crate::codec_conversion::SHA256)
                .license_notice("Apache-2.0; synthetic path-selection fixture")
                .section(
                    "decoder",
                    AccessClass::HotCodecDecoder,
                    1.0_f32.to_le_bytes().to_vec(),
                )
                .tensor(TensorEntry {
                    name: "decoder.fixture.weight".to_owned(),
                    section: "decoder".to_owned(),
                    dtype: StoredDtype::F32,
                    shape: vec![1],
                    offset: 0,
                    length: 4,
                    scales: None,
                })
                .write_to_path(path)
                .unwrap();
        };
        let sidecar = dir.join("speech_tokenizer/model.fttsq");
        write_codec(&sidecar);
        let bundle = ModelBundle::resolve(&dir).unwrap();
        assert!(bundle.canonical_main.is_none());
        assert_eq!(bundle.codec, sidecar);
        assert!(
            matches!(
                bundle.load_speech_encoder(),
                Err(CheckpointError::MissingTensor { .. })
            ),
            "canonical codec is parsed as an artifact, not as safetensors"
        );

        let integrated = dir.join(CANONICAL_MODEL_BASENAME);
        write_codec(&integrated);
        let bundle = ModelBundle::resolve(&dir).unwrap();
        assert_eq!(bundle.canonical_main.as_deref(), Some(integrated.as_path()));
        assert_eq!(bundle.codec, integrated);
        assert_eq!(ModelBundle::resolve(&integrated).unwrap().codec, integrated);
        assert!(bundle.uses_directory_default());
        assert_eq!(
            ModelBundle::resolve(&dir.join("model.safetensors"))
                .unwrap()
                .codec,
            sidecar,
            "an explicitly selected raw model retains its sidecar codec"
        );
    }

    #[test]
    fn canonical_codec_selection_requires_the_requested_direction() {
        use ftts_artifacts::fttsq::{AccessClass, FttsqWriter, StoredDtype, TensorEntry};

        let write_codec = |path: &Path, sections: &[(&str, AccessClass)]| {
            let mut writer =
                FttsqWriter::new("qwen3-tts-12hz-0.6b-base", crate::codec_conversion::SHA256)
                    .license_notice("Apache-2.0; synthetic codec direction fixture");
            for &(name, class) in sections {
                writer = writer
                    .section(name, class, 1.0_f32.to_le_bytes().to_vec())
                    .tensor(TensorEntry {
                        name: format!("{name}.fixture.weight"),
                        section: name.to_owned(),
                        dtype: StoredDtype::F32,
                        shape: vec![1],
                        offset: 0,
                        length: 4,
                        scales: None,
                    });
            }
            writer.write_to_path(path).unwrap();
        };

        for (label, name, class) in [
            ("sidecar-decoder", "decoder", AccessClass::HotCodecDecoder),
            (
                "sidecar-encoder",
                "encoder",
                AccessClass::EnrollmentCodecEncoder,
            ),
        ] {
            let dir = model_bundle_fixture(label, &["model.safetensors"]);
            let sidecar = dir.join("speech_tokenizer/model.fttsq");
            let raw = dir.join("speech_tokenizer/model.safetensors");
            write_codec(&sidecar, &[(name, class)]);
            let synthesis = ModelBundle::resolve(&dir).unwrap();
            let enrollment = ModelBundle::resolve_for_enrollment(&dir).unwrap();
            if class == AccessClass::HotCodecDecoder {
                assert_eq!(synthesis.codec, sidecar);
                assert_eq!(enrollment.codec, raw);
            } else {
                assert_eq!(synthesis.codec, raw);
                assert_eq!(enrollment.codec, sidecar);
            }
            fs::write(&sidecar, b"bad directory").unwrap();
            assert_eq!(ModelBundle::resolve(&dir).unwrap().codec, sidecar);
            assert_eq!(
                ModelBundle::resolve_for_enrollment(&dir).unwrap().codec,
                sidecar
            );
        }

        for (label, embedded_section, embedded_class) in [
            ("decoder-only-main", "decoder", AccessClass::HotCodecDecoder),
            (
                "encoder-only-main",
                "encoder",
                AccessClass::EnrollmentCodecEncoder,
            ),
        ] {
            let dir = model_bundle_fixture(label, &["model.safetensors"]);
            let sidecar = dir.join("speech_tokenizer/model.fttsq");
            write_codec(
                &sidecar,
                &[
                    ("decoder", AccessClass::HotCodecDecoder),
                    ("encoder", AccessClass::EnrollmentCodecEncoder),
                ],
            );
            let integrated = dir.join(CANONICAL_MODEL_BASENAME);
            write_codec(&integrated, &[(embedded_section, embedded_class)]);

            // Both directory and explicit-file selection preserve the chosen
            // main model while finding the codec direction this operation needs.
            for requested in [&dir, &integrated] {
                let synthesis = ModelBundle::resolve(requested).unwrap();
                let enrollment = ModelBundle::resolve_for_enrollment(requested).unwrap();
                assert_eq!(synthesis.canonical_main.as_ref(), Some(&integrated));
                assert_eq!(enrollment.canonical_main.as_ref(), Some(&integrated));
                enrollment.require_enrollment_codec().unwrap();
                if embedded_class == AccessClass::HotCodecDecoder {
                    assert_eq!(synthesis.codec, integrated, "{label}: embedded decoder");
                    assert_eq!(
                        enrollment.codec, sidecar,
                        "{label}: QUALITY needs the sidecar encoder"
                    );
                } else {
                    assert_eq!(enrollment.codec, integrated, "{label}: embedded encoder");
                    assert_eq!(
                        synthesis.codec, sidecar,
                        "{label}: synthesis needs the sidecar decoder"
                    );
                }
            }
        }
    }

    #[test]
    fn encoder_only_installations_resolve_by_conditioning_mode() {
        let dir = std::env::temp_dir().join(format!(
            "ftts-encoder-only-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        assert!(ModelBundle::resolve_for_enrollment(&dir).is_err());
        let raw = dir.join("model.safetensors");
        fs::write(&raw, []).unwrap();
        let quick = ModelBundle::resolve_for_enrollment(&dir).unwrap();
        assert_eq!(quick.main, raw);
        assert!(quick.canonical_main.is_none());
        let missing = quick.require_enrollment_codec().unwrap_err();
        assert!(matches!(missing, FttsError::ModelNotFound(_)));
        assert!(
            missing
                .to_string()
                .contains("speech_tokenizer/model.safetensors")
        );

        let artifact = dir.join(CANONICAL_MODEL_BASENAME);
        fs::write(&artifact, []).unwrap();
        let quality = ModelBundle::resolve_for_enrollment(&dir).unwrap();
        assert_eq!(quality.canonical_main.as_ref(), Some(&artifact));
        assert!(
            ModelBundle::resolve_for_enrollment(&raw)
                .unwrap()
                .canonical_main
                .is_none()
        );
        fs::create_dir(dir.join("speech_tokenizer")).unwrap();
        fs::write(&quality.codec, []).unwrap();
        quality.require_enrollment_codec().unwrap();
        // Synthesis and audition still need the text tokenizer even when both encoders exist.
        let missing = ModelBundle::resolve(&dir).unwrap_err();
        assert!(missing.to_string().contains("vocab.json"));
    }

    #[test]
    fn an_explicit_checkpoint_keeps_its_filename_without_a_default_checkpoint() {
        let dir = model_bundle_fixture("custom-only", &["custom.safetensors"]);
        let requested = dir.join("custom.safetensors");
        let bundle = ModelBundle::resolve(&requested).expect("named raw checkpoint resolves");
        assert_eq!(bundle.main, requested);
        assert_eq!(bundle.root, dir);
        assert!(bundle.canonical_main.is_none());
        assert!(!dir.join("model.safetensors").exists());
        assert!(!bundle.uses_directory_default());
    }

    #[test]
    fn an_explicit_checkpoint_is_never_replaced_by_its_siblings() {
        let dir = model_bundle_fixture(
            "explicit-selection",
            &[
                "model.safetensors",
                "custom.safetensors",
                CANONICAL_MODEL_BASENAME,
                "custom.fttsq",
            ],
        );
        for filename in ["model.safetensors", "custom.safetensors"] {
            let requested = dir.join(filename);
            let bundle = ModelBundle::resolve(&requested).expect("explicit raw checkpoint");
            assert_eq!(bundle.main, requested);
            assert!(bundle.canonical_main.is_none());
            assert!(
                !bundle.uses_directory_default(),
                "the directory daemon would load the canonical sibling, not this raw checkpoint"
            );
        }
        let requested = dir.join("custom.fttsq");
        let explicit = ModelBundle::resolve(&requested).expect("explicit canonical artifact");
        assert_eq!(explicit.canonical_main.as_ref(), Some(&requested));
        assert!(!explicit.uses_directory_default());
        let directory = ModelBundle::resolve(&dir).expect("directory chooses preferred artifact");
        assert_eq!(
            directory.canonical_main,
            Some(dir.join(CANONICAL_MODEL_BASENAME))
        );
        assert!(directory.uses_directory_default());
    }

    #[test]
    fn the_default_raw_checkpoint_can_use_its_directory_resident() {
        let dir = model_bundle_fixture("default-raw", &["model.safetensors"]);
        for requested in [&dir, &dir.join("model.safetensors")] {
            let bundle = ModelBundle::resolve(requested).expect("default raw checkpoint");
            assert!(bundle.canonical_main.is_none());
            assert!(bundle.uses_directory_default());
        }
    }

    #[cfg(unix)]
    #[test]
    fn same_file_with_a_different_model_format_cannot_reuse_the_resident() {
        for (label, default_name, alias_name) in [
            (
                "canonical-link",
                CANONICAL_MODEL_BASENAME,
                "custom.safetensors",
            ),
            ("raw-link", "model.safetensors", "custom.fttsq"),
        ] {
            let dir = model_bundle_fixture(label, &[default_name]);
            let alias = dir.join(alias_name);
            std::os::unix::fs::symlink(default_name, &alias).expect("model alias");
            let bundle = ModelBundle::resolve(&alias).expect("explicit model alias");
            assert_eq!(
                fs::canonicalize(&alias).expect("alias target"),
                fs::canonicalize(dir.join(default_name)).expect("default target")
            );
            assert!(
                !bundle.uses_directory_default(),
                "matching bytes cannot authorize a different model-format loader"
            );
        }
    }

    #[test]
    fn a_missing_explicit_checkpoint_cannot_resolve_to_a_complete_sibling_bundle() {
        let dir = model_bundle_fixture(
            "missing-explicit",
            &["model.safetensors", CANONICAL_MODEL_BASENAME],
        );
        for filename in ["missing.safetensors", "missing.fttsq"] {
            let requested = dir.join(filename);
            let error = ModelBundle::resolve(&requested)
                .expect_err("the requested file must exist even when a sibling model is present");
            assert!(matches!(error, FttsError::ModelNotFound(_)));
            assert!(
                error.to_string().contains(&requested.display().to_string()),
                "{error}"
            );
        }
    }

    #[test]
    fn a_complete_bundle_prefers_its_canonical_artifact_for_synthesis() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ftts-bundle-canonical-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(dir.join("speech_tokenizer")).expect("create bundle sidecar directory");
        for name in [
            CANONICAL_MODEL_BASENAME,
            "speech_tokenizer/model.safetensors",
            "vocab.json",
            "merges.txt",
            "tokenizer_config.json",
        ] {
            fs::write(dir.join(name), []).expect("write bundle fixture sidecar");
        }

        let expected_artifact = dir.join(CANONICAL_MODEL_BASENAME);
        let bundle = ModelBundle::resolve(&dir).expect("complete canonical bundle resolves");
        assert_eq!(
            bundle.canonical_main.as_deref(),
            Some(expected_artifact.as_path())
        );
        assert!(
            !bundle.main.exists(),
            "canonical synthesis must not require the raw main checkpoint"
        );
        assert!(bundle.uses_directory_default());

        let explicit = ModelBundle::resolve(&expected_artifact)
            .expect("an explicit canonical artifact resolves against its sidecars");
        assert_eq!(
            explicit.canonical_main.as_deref(),
            Some(expected_artifact.as_path())
        );
        assert!(explicit.uses_directory_default());
    }
}

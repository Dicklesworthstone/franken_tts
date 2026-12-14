//! Bounded manifest-driven synthesis through one loaded model and live request slots.
//! Each row owns its file and outcome; malformed manifests fail before output creation.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use ftts_core::admission::StopReason;
use ftts_core::audio::{SAMPLE_RATE_HZ, SAMPLES_PER_FRAME, WavWriter};
use ftts_core::batching::{BatchSchedulerConfig, BatchingPolicy, StreamId};
use ftts_core::{
    CancellationToken, GenerationError, LivePcmCompletion, PcmSynthesisResult, SynthesisLanguage,
    SynthesisRequest, TtsEngine,
};
use serde_json::{Value, json};

use crate::{CancelState, Cli, EffectiveSettings, Environment, FttsError, FttsExitCode, synth};

const SCHEMA_VERSION: u8 = 1;
const MAX_MANIFEST_BYTES: usize = 16 * 1024 * 1024;
const MAX_LINE_BYTES: usize = 512 * 1024;
const MAX_TEXT_BYTES: usize = 64 * 1024;
const MAX_JOBS: usize = 4096;
const MAX_ID_BYTES: usize = 64;

#[derive(Debug, clap::Args)]
pub(crate) struct BatchArgs {
    /// Local NDJSON file: one object per nonempty line with id, text, and optional
    /// voice, language, seed, text_locale, pronounce. Relative voice paths use the
    /// current working directory. Text overrides require --normalize locale-aware.
    #[arg(value_name = "MANIFEST")]
    manifest: PathBuf,
    /// New directory for numbered 24 kHz mono PCM WAVs. Its parent must exist.
    /// Existing destinations are never overwritten, including with --check.
    #[arg(long, value_name = "DIR")]
    output_dir: PathBuf,
    /// Explicit local model directory, .fttsq, or safetensors checkpoint.
    #[arg(long, value_name = "PATH")]
    model: Option<PathBuf>,
    /// Default voice source or built-in name for rows without their own voice.
    #[arg(long, value_name = "PATH|NAME")]
    voice: Option<PathBuf>,
    /// Maximum live requests, each with separate KV, codec state and WAV output.
    /// Finished slots accept the next job without waiting for longer peers.
    /// Jobs wait for memory released by peers when they fit individually.
    /// One model is loaded for the whole manifest even when this is one.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=64))]
    batch_size: u8,
    /// Validate manifest shape, normalization, and the new output destination.
    /// Creates no files and loads no model; does not certify model/voice availability.
    #[arg(long)]
    check: bool,
}

#[derive(Debug)]
struct Job {
    index: usize,
    id: String,
    request: SynthesisRequest,
    voice: Option<PathBuf>,
    seed: u64,
}

fn manifest_error(line: usize, message: impl std::fmt::Display) -> FttsError {
    FttsError::Input(format!("batch manifest line {line}: {message}"))
}

fn parse_manifest(
    bytes: &[u8],
    settings: &EffectiveSettings,
    default_seed: u64,
) -> Result<Vec<Job>, FttsError> {
    if bytes.len() > MAX_MANIFEST_BYTES {
        return Err(FttsError::Input(format!(
            "batch manifest exceeds {MAX_MANIFEST_BYTES} bytes; split it into smaller files"
        )));
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|_| FttsError::Input("batch manifest must contain UTF-8 NDJSON".into()))?;
    let mut jobs = Vec::new();
    let mut ids = BTreeSet::new();
    for (line, raw) in text.lines().enumerate() {
        let line = line + 1;
        if raw.len() > MAX_LINE_BYTES {
            return Err(manifest_error(line, "JSON line exceeds 512 KiB"));
        }
        if raw.trim().is_empty() {
            continue;
        }
        if jobs.len() == MAX_JOBS {
            return Err(manifest_error(line, "manifest exceeds 4096 jobs"));
        }
        let value: Value = serde_json::from_str(raw)
            .map_err(|error| manifest_error(line, format!("invalid JSON: {error}")))?;
        let object = value
            .as_object()
            .ok_or_else(|| manifest_error(line, "expected an object"))?;
        for key in object.keys() {
            if ![
                "id",
                "text",
                "voice",
                "language",
                "seed",
                "text_locale",
                "pronounce",
            ]
            .contains(&key.as_str())
            {
                return Err(manifest_error(line, format!("unknown field {key:?}")));
            }
        }
        let required_string = |field: &str| {
            object
                .get(field)
                .and_then(Value::as_str)
                .ok_or_else(|| manifest_error(line, format!("{field} must be a string")))
        };
        let id = required_string("id")?;
        if id.is_empty()
            || id.len() > MAX_ID_BYTES
            || !id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        {
            return Err(manifest_error(
                line,
                "id must be 1–64 ASCII letters, digits, hyphens or underscores",
            ));
        }
        if !ids.insert(id.to_owned()) {
            return Err(manifest_error(line, format!("duplicate job id {id:?}")));
        }
        let text = required_string("text")?;
        if text.trim().is_empty() || text.len() > MAX_TEXT_BYTES || text.contains('\0') {
            return Err(manifest_error(
                line,
                "text must contain 1–65536 UTF-8 bytes, non-whitespace content, and no NUL",
            ));
        }
        let voice =
            object
                .get("voice")
                .map(|value| {
                    let voice = value.as_str().filter(|voice| !voice.trim().is_empty()
                && voice.len() <= 4096 && !voice.contains('\0'))
                .ok_or_else(|| manifest_error(line,
                    "voice must be a nonempty path or built-in name of at most 4096 bytes"))?;
                    Ok::<_, FttsError>(PathBuf::from(voice))
                })
                .transpose()?;
        let language = object
            .get("language")
            .map(|value| {
                value
                    .as_str()
                    .ok_or_else(|| manifest_error(line, "language must be a string"))?
                    .parse::<SynthesisLanguage>()
                    .map_err(|error| manifest_error(line, error))
            })
            .transpose()?
            .unwrap_or_default();
        let seed = object
            .get("seed")
            .map(|value| {
                value
                    .as_u64()
                    .ok_or_else(|| manifest_error(line, "seed must be an unsigned 64-bit integer"))
            })
            .transpose()?
            .unwrap_or(default_seed);
        let locale = object
            .get("text_locale")
            .map(|value| {
                value.as_str().ok_or_else(|| {
                    manifest_error(line, "text_locale must be an en-US or en-GB string")
                })
            })
            .transpose()?;
        let rules = object
            .get("pronounce")
            .map(|value| {
                let rules = value
                    .as_array()
                    .ok_or_else(|| manifest_error(line, "pronounce must be an array of strings"))?;
                if rules.len() > crate::pronunciation::MAX_RULES {
                    return Err(manifest_error(
                        line,
                        "pronounce supports at most 64 SURFACE=SPOKEN rules",
                    ));
                }
                rules
                    .iter()
                    .map(|value| {
                        value
                            .as_str()
                            .ok_or_else(|| {
                                manifest_error(line, "each pronounce rule must be a string")
                            })?
                            .parse::<crate::pronunciation::PronunciationOverride>()
                            .map_err(|error| manifest_error(line, error))
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default();
        let options = crate::normalization_for_text(settings.normalize.into(), &rules, locale)
            .map_err(|error| manifest_error(line, error))?;
        let normalized =
            ftts_model_qwen::tokenizer::normalize_text_bounded(text, &options, MAX_TEXT_BYTES)
                .map_err(|error| manifest_error(line, error))?;
        if normalized.text.contains('\0') {
            return Err(manifest_error(line, "normalized text must not contain NUL"));
        }
        jobs.push(Job {
            index: jobs.len(),
            id: id.to_owned(),
            request: SynthesisRequest::new(text)
                .with_language(language)
                .with_normalization_options(options),
            voice,
            seed,
        });
    }
    if jobs.is_empty() {
        return Err(FttsError::Input("batch manifest contains no jobs".into()));
    }
    Ok(jobs)
}

fn read_manifest(
    path: &Path,
    settings: &EffectiveSettings,
    seed: u64,
) -> Result<Vec<Job>, FttsError> {
    if !path.is_file() {
        return Err(FttsError::Input(format!(
            "batch manifest {} is not a regular file; pass a local NDJSON file",
            path.display()
        )));
    }
    let file = File::open(path).map_err(|error| {
        FttsError::Input(format!(
            "cannot read batch manifest {}: {error}",
            path.display()
        ))
    })?;
    let mut bytes = Vec::new();
    file.take(MAX_MANIFEST_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| FttsError::Input(format!("cannot read batch manifest: {error}")))?;
    parse_manifest(&bytes, settings, seed)
}

fn require_destination(path: &Path) -> Result<(), FttsError> {
    match fs::symlink_metadata(path) {
        Ok(_) => {
            return Err(FttsError::Input(format!(
                "batch destination {} already exists; choose a new directory",
                path.display()
            )));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(FttsError::Input(format!(
                "cannot inspect batch destination {}: {error}",
                path.display()
            )));
        }
    }
    let parent = path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if !parent.is_dir() {
        return Err(FttsError::Input(format!(
            "batch destination parent {} must already exist",
            parent.display()
        )));
    }
    Ok(())
}

fn create_destination(path: &Path) -> Result<(), FttsError> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path).map_err(|error| {
        FttsError::Input(format!(
            "cannot create new batch destination {}: {error}",
            path.display()
        ))
    })
}

fn event(name: &str) -> Value {
    json!({"schema_version": SCHEMA_VERSION, "contract": "batch", "event": name})
}

/// All batch lifecycle output is NDJSON, including preflight/model-load failures.
pub(crate) fn run(
    cli: &Cli,
    args: &BatchArgs,
    environment: &Environment,
    stdout: &mut dyn Write,
) -> Result<(), FttsError> {
    let cancellation = Arc::new(CancelState::new());
    let mut terminal_emitted = false;
    let result = run_inner(
        cli,
        args,
        environment,
        stdout,
        &mut terminal_emitted,
        &cancellation,
    );
    finish_run(result, terminal_emitted, &cancellation, stdout)
}

fn finish_run(
    result: Result<(), FttsError>,
    terminal_emitted: bool,
    cancellation: &CancelState,
    stdout: &mut dyn Write,
) -> Result<(), FttsError> {
    // A cancelled RawStream can abandon a full pipe before a terminal receipt is
    // written. Preserve the cancellation exit even if that final receipt also fails.
    let result = if cancellation.was_tripped() && !terminal_emitted {
        Err(FttsError::Cancelled(
            "batch cancelled; any created WAV files are retained".to_owned(),
        ))
    } else {
        result
    };
    if let Err(error) = &result
        && !terminal_emitted
    {
        let mut value = event("batch_error");
        value["error"] = failure_json(error);
        let reported = crate::write_json_line(stdout, &value);
        if error.exit_code() != FttsExitCode::Cancelled {
            // Cancellation can arrive during this final write, after the earlier
            // check. Observe live state before propagating the sink's error.
            if reported.is_err() && cancellation.was_tripped() {
                return Err(FttsError::Cancelled(
                    "batch cancelled; any created WAV files are retained".to_owned(),
                ));
            }
            reported?;
        }
    }
    result
}

fn run_inner(
    cli: &Cli,
    args: &BatchArgs,
    environment: &Environment,
    stdout: &mut dyn Write,
    terminal_emitted: &mut bool,
    cancellation: &Arc<CancelState>,
) -> Result<(), FttsError> {
    if cli.trace.is_some() {
        return Err(FttsError::Usage(
            "--trace is a one-shot say option; batch emits its own per-job receipts".into(),
        ));
    }
    let settings = EffectiveSettings::resolve(cli, environment)?;
    let jobs = read_manifest(&args.manifest, &settings, cli.seed.unwrap_or(0))?;
    require_destination(&args.output_dir)?;
    if args.check {
        let mut value = event("batch_check_complete");
        value["jobs"] = json!(jobs.len());
        value["model_loaded"] = json!(false);
        value["audio_generated"] = json!(false);
        value["checks"] = json!(["manifest", "normalization", "new_output_destination"]);
        value["output_dir"] = json!(args.output_dir);
        crate::write_json_line(stdout, &value)?;
        *terminal_emitted = true;
        return Ok(());
    }
    crate::install_cancel_handler(Arc::clone(cancellation));
    let model_path = crate::resolve_model(args.model.as_deref(), environment)?;
    let bundle = synth::ModelBundle::resolve(Path::new(&model_path))?;
    create_destination(&args.output_dir)?;
    let mut start = event("batch_start");
    start["jobs"] = json!(jobs.len());
    start["batch_size"] = json!(args.batch_size);
    start["output_dir"] = json!(args.output_dir);
    start["sample_rate_hz"] = json!(SAMPLE_RATE_HZ);
    start["packet_frames"] = json!(settings.packet_frames.frames_per_packet());
    start["math_mode"] = json!(settings.math_mode.as_str());
    crate::write_json_line(stdout, &start)?;
    cancellation
        .token
        .checkpoint()
        .map_err(synth::engine_error)?;
    let model =
        synth::LoadedModel::load_with_checkpoint(&bundle, &|| cancellation.engine_checkpoint())?;
    cancellation
        .token
        .checkpoint()
        .map_err(synth::engine_error)?;
    let engine = TtsEngine::from_process_environment()
        .map_err(|error| FttsError::Generic(format!("cannot start batch engine: {error}")))?;
    let packet_frames = usize::from(settings.packet_frames.frames_per_packet());
    let config = BatchSchedulerConfig {
        policy: BatchingPolicy::Throughput {
            max_batch_size: usize::from(args.batch_size),
            queue_delay: Duration::ZERO,
        },
        max_admitted_streams: usize::from(args.batch_size),
        ..BatchSchedulerConfig::default()
    };
    let context = synth::QwenLiveContext::new(&model);
    let mut session = NativeBatchSession {
        inner: context.session(&engine, config)?,
        environment,
        bundle: &bundle,
        default_voice: args.voice.as_deref(),
        packet_frames,
        pending_voice: None,
    };
    render_jobs(
        &jobs,
        &args.output_dir,
        usize::from(args.batch_size),
        &cancellation.token,
        stdout,
        terminal_emitted,
        &mut session,
    )
}

type PcmConsumer<'a> = dyn FnMut(StreamId, &[f32], usize) -> Result<(), GenerationError> + 'a;

/// The driver owns files and receipts; the session owns every admitted model state.
/// `None` defers a valid arrival until an active request retires. An admission
/// error affects only that row. A failed session step terminates the driver,
/// which retires every remaining stream before returning its error.
trait BatchSession {
    fn admit(
        &mut self,
        job: &Job,
        cancellation: &CancellationToken,
    ) -> Result<Option<StreamId>, FttsError>;
    fn step(&mut self, consume: &mut PcmConsumer<'_>) -> Result<Vec<LivePcmCompletion>, FttsError>;
    fn cancel(&mut self, id: StreamId);
}

struct NativeBatchSession<'inputs, 'context, 'model> {
    inner: synth::QwenLiveSession<'context, 'model>,
    environment: &'inputs Environment,
    bundle: &'inputs synth::ModelBundle,
    default_voice: Option<&'inputs Path>,
    packet_frames: usize,
    // A deferred arrival keeps its exact voice; retrying cannot repeat audio
    // enrollment or observe replacement files while its peers are speaking.
    pending_voice: Option<(usize, synth::VoiceConditioning)>,
}

impl BatchSession for NativeBatchSession<'_, '_, '_> {
    fn admit(
        &mut self,
        job: &Job,
        cancellation: &CancellationToken,
    ) -> Result<Option<StreamId>, FttsError> {
        cancellation.checkpoint().map_err(synth::engine_error)?;
        let voice = match self.pending_voice.take() {
            Some((index, voice)) if index == job.index => voice,
            _ => load_voice(
                job.voice.as_deref().or(self.default_voice),
                self.environment,
                self.bundle,
                cancellation,
            )?,
        };
        let result = self.inner.try_admit(&synth::BatchSynthesisRequest {
            request: &job.request,
            voice: &voice,
            seed: job.seed,
            cancellation: cancellation.clone(),
            packet_frames: self.packet_frames,
        });
        if matches!(result, Ok(None)) {
            self.pending_voice = Some((job.index, voice));
        }
        result
    }

    fn step(&mut self, consume: &mut PcmConsumer<'_>) -> Result<Vec<LivePcmCompletion>, FttsError> {
        self.inner.step(consume)
    }

    fn cancel(&mut self, id: StreamId) {
        let _ = self.inner.cancel(id);
    }
}

fn load_voice(
    explicit: Option<&Path>,
    environment: &Environment,
    bundle: &synth::ModelBundle,
    cancellation: &CancellationToken,
) -> Result<synth::VoiceConditioning, FttsError> {
    let cancelled = || cancellation.is_cancelled();
    let budget = crate::enrollment_budget::EnrollmentBudget::with_cancellation_check(
        crate::enrollment_budget::configured(environment),
        &cancelled,
    );
    budget.run(|| {
        let selected = crate::resolve_requested_voice(explicit, environment)?
            .map(PathBuf::from)
            .or_else(|| {
                ["default.ftvoice", "default.spk"]
                    .iter()
                    .map(|name| bundle.root.join(name))
                    .find(|path| path.is_file())
            });
        let path = match selected {
            Some(path) => path,
            None => crate::preset_voice_path(crate::DEFAULT_PRESET_VOICE)?,
        };
        let mut report = None;
        synth::say_voice_conditioning_with_checkpoint(
            bundle,
            &path,
            bundle
                .root
                .join(synth::DENOISE_ARTIFACT_RELPATH)
                .is_file()
                .then_some(&mut report),
            &|| budget.engine_checkpoint(),
        )
    })
}

fn copy_error(error: &FttsError) -> FttsError {
    match error {
        FttsError::Generic(message) => FttsError::Generic(message.clone()),
        FttsError::Usage(message) => FttsError::Usage(message.clone()),
        FttsError::ModelNotFound(message) => FttsError::ModelNotFound(message.clone()),
        FttsError::Input(message) => FttsError::Input(message.clone()),
        FttsError::BudgetTimeout(message) => FttsError::BudgetTimeout(message.clone()),
        FttsError::ArtifactFormat(message) => FttsError::ArtifactFormat(message.clone()),
        FttsError::EnrollmentQualityRefusal(message) => {
            FttsError::EnrollmentQualityRefusal(message.clone())
        }
        FttsError::Cancelled(message) => FttsError::Cancelled(message.clone()),
        FttsError::SessionTransport(message) => FttsError::SessionTransport(message.clone()),
    }
}

fn failure_json(error: &FttsError) -> Value {
    json!({"exit_code": error.exit_code().as_u8(), "kind": error.exit_code().description(),
        "message": error.to_string(), "remediation": error.remediation()})
}

struct Recording {
    path: PathBuf,
    writer: WavWriter<File>,
    packets: u64,
    frames: u64,
}

impl Recording {
    fn create(directory: &Path, index: usize) -> Result<Self, FttsError> {
        // IDs are metadata only; numeric names have no platform-specific path semantics.
        let path = directory.join(format!("{:06}.wav", index + 1));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let file = options.open(&path).map_err(|error| {
            FttsError::Input(format!(
                "cannot create batch WAV {}: {error}",
                path.display()
            ))
        })?;
        let writer = WavWriter::new(file, SAMPLE_RATE_HZ).map_err(crate::output_error)?;
        Ok(Self {
            path,
            writer,
            packets: 0,
            frames: 0,
        })
    }

    fn append(&mut self, samples: &[f32], frames: usize) -> Result<(), GenerationError> {
        if frames == 0
            || frames.checked_mul(SAMPLES_PER_FRAME) != Some(samples.len())
            || samples.iter().any(|sample| !sample.is_finite())
        {
            return Err(GenerationError::new(
                "batch decoder returned invalid PCM geometry or non-finite samples",
            ));
        }
        self.writer.write_samples(samples).map_err(|error| {
            GenerationError::new(format!(
                "cannot write batch WAV {}: {error}",
                self.path.display()
            ))
        })?;
        self.packets += 1;
        self.frames += frames as u64;
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn render_jobs(
    jobs: &[Job],
    output_dir: &Path,
    batch_size: usize,
    cancellation: &CancellationToken,
    stdout: &mut dyn Write,
    terminal_emitted: &mut bool,
    session: &mut impl BatchSession,
) -> Result<(), FttsError> {
    if batch_size == 0 {
        return Err(FttsError::Usage(
            "batch size must be greater than zero".into(),
        ));
    }
    let mut active: BTreeMap<StreamId, (usize, Recording)> = BTreeMap::new();
    let mut receipts = JobReceipts::new(jobs.len());
    let mut next_job = 0;
    let mut pending: Option<(usize, Recording, usize)> = None;
    let driven = (|| {
        while next_job < jobs.len() || pending.is_some() || !active.is_empty() {
            if cancellation.is_cancelled() {
                for (id, (index, recording)) in std::mem::take(&mut active) {
                    session.cancel(id);
                    receipts.complete(
                        &jobs[index],
                        Some(recording),
                        Err(FttsError::Cancelled("batch job cancelled".into())),
                    );
                }
                if let Some((index, recording, _)) = pending.take() {
                    receipts.complete(
                        &jobs[index],
                        Some(recording),
                        Err(FttsError::Cancelled(
                            "batch job cancelled while waiting for memory".into(),
                        )),
                    );
                }
                for job in &jobs[next_job..] {
                    receipts.complete(
                        job,
                        None,
                        Err(FttsError::Cancelled(
                            "batch job cancelled before starting".into(),
                        )),
                    );
                }
                receipts.emit_ready(stdout)?;
                break;
            }
            // Admit at most one row before the next generation quantum. Even a
            // long run of rejected arrivals must not starve a speaking peer.
            // While one row waits, its reservation can only become available
            // when a peer retires. Keep its file open and avoid re-preparing
            // text or reloading its voice on every generation quantum.
            let can_try = pending
                .as_ref()
                .map_or(next_job < jobs.len(), |(_, _, count)| active.len() < *count);
            if can_try && active.len() < batch_size {
                let candidate = if let Some((index, recording, _)) = pending.take() {
                    Some((index, recording))
                } else {
                    let index = next_job;
                    next_job += 1;
                    match Recording::create(output_dir, jobs[index].index) {
                        Ok(recording) => Some((index, recording)),
                        Err(error) => {
                            receipts.complete(&jobs[index], None, Err(error));
                            None
                        }
                    }
                };
                if let Some((index, recording)) = candidate {
                    let job = &jobs[index];
                    match session.admit(job, cancellation) {
                        Ok(Some(id)) if !active.contains_key(&id) => {
                            active.insert(id, (index, recording));
                        }
                        Ok(Some(_)) => {
                            let error = FttsError::Generic(
                                "batch session reused an active stream identifier".into(),
                            );
                            receipts.complete(job, Some(recording), Err(copy_error(&error)));
                            return Err(error);
                        }
                        Ok(None) if !active.is_empty() => {
                            pending = Some((index, recording, active.len()));
                        }
                        Ok(None) => {
                            // A valid standalone request cannot need a peer to
                            // retire from an empty session. Fail closed instead
                            // of spinning forever on a broken session contract.
                            let error = FttsError::Generic(
                                "batch session deferred admission without an active request".into(),
                            );
                            receipts.complete(job, Some(recording), Err(copy_error(&error)));
                            return Err(error);
                        }
                        Err(error) => receipts.complete(job, Some(recording), Err(error)),
                    }
                }
            }
            receipts.emit_ready(stdout)?;
            if active.is_empty() || cancellation.is_cancelled() {
                continue;
            }
            let finished = session.step(&mut |id, pcm, frames| {
                let (_, recording) = active
                    .get_mut(&id)
                    .ok_or_else(|| GenerationError::new("batch audio has no active request"))?;
                recording.append(pcm, frames)
            })?;
            for completion in finished {
                let (index, recording) = active.remove(&completion.stream_id).ok_or_else(|| {
                    FttsError::Generic("batch completion has no active request".into())
                })?;
                receipts.complete(
                    &jobs[index],
                    Some(recording),
                    completion.result.map_err(synth::engine_error),
                );
            }
            receipts.emit_ready(stdout)?;
        }
        Ok(())
    })();
    if let Err(error) = driven {
        // A failed receipt sink or session must still retire live model state
        // and explicitly finalize every partial WAV before reporting its error.
        for (id, (index, recording)) in active {
            session.cancel(id);
            receipts.complete(&jobs[index], Some(recording), Err(copy_error(&error)));
        }
        if let Some((index, recording, _)) = pending {
            receipts.complete(&jobs[index], Some(recording), Err(copy_error(&error)));
        }
        return Err(error);
    }
    let mut summary = event("batch_complete");
    summary["jobs"] = json!(jobs.len());
    summary["completed"] = json!(receipts.completed);
    summary["failed"] = json!(receipts.failed);
    summary["exit_code"] = json!(
        receipts
            .first_error
            .as_ref()
            .map_or(0, |(_, error)| error.exit_code().as_u8())
    );
    crate::write_json_line(stdout, &summary)?;
    *terminal_emitted = true;
    receipts.first_error.map_or(Ok(()), |(_, error)| Err(error))
}

/// Files close as soon as their requests finish. Only small receipt metadata is
/// retained while an earlier manifest row is still running, bounded by MAX_JOBS.
struct JobReceipts {
    ready: Vec<Option<Value>>,
    next: usize,
    completed: usize,
    failed: usize,
    first_error: Option<(usize, FttsError)>,
}

impl JobReceipts {
    fn new(count: usize) -> Self {
        Self {
            ready: vec![None; count],
            next: 0,
            completed: 0,
            failed: 0,
            first_error: None,
        }
    }

    fn complete(
        &mut self,
        job: &Job,
        recording: Option<Recording>,
        mut result: Result<PcmSynthesisResult, FttsError>,
    ) {
        let mut receipt = event("batch_job_complete");
        receipt["index"] = json!(job.index);
        receipt["id"] = json!(job.id);
        receipt["language"] = json!(job.request.language.as_str());
        receipt["seed"] = json!(job.seed);
        receipt["sample_rate_hz"] = json!(SAMPLE_RATE_HZ);
        receipt["output"] = Value::Null;
        receipt["wav_finalized"] = json!(false);
        receipt["sample_count"] = Value::Null;
        receipt["packet_count"] = json!(0);
        receipt["delivered_frames"] = json!(0);
        receipt["stop_reason"] = result.as_ref().ok().map_or(Value::Null, |result| {
            json!(result.synthesis.stop_reason.as_str())
        });
        receipt["generated_frames"] = result.as_ref().ok().map_or(Value::Null, |result| {
            json!(result.synthesis.generated_frames)
        });
        if let Some(recording) = recording {
            receipt["output"] = json!(recording.path);
            receipt["packet_count"] = json!(recording.packets);
            receipt["delivered_frames"] = json!(recording.frames);
            match recording.writer.finish_reporting() {
                Ok((_, samples)) => {
                    receipt["wav_finalized"] = json!(true);
                    receipt["sample_count"] = json!(samples);
                    if let Ok(reported) = &result
                        && (reported.sample_count != samples as u64
                            || reported.packet_count != recording.packets)
                    {
                        result = Err(FttsError::Generic(
                            "batch delivery counts disagree with the finalized WAV".into(),
                        ));
                    }
                }
                Err(error) => {
                    let detail = format!("WAV finalization failed: {error}");
                    result = Err(match result {
                        Err(error) => error.with_detail(&detail),
                        Ok(_) => FttsError::Generic(detail),
                    });
                }
            }
        }
        let mut status = "error";
        if let Ok(output) = &result {
            result = match output.synthesis.stop_reason {
                StopReason::EndOfSpeech => {
                    status = "completed";
                    result
                }
                StopReason::Cancelled => Err(FttsError::Cancelled("batch job cancelled".into())),
                reason => {
                    status = "truncated";
                    Err(FttsError::BudgetTimeout(format!(
                        "{reason}; {}",
                        reason.remedy().unwrap_or("shorten the text")
                    )))
                }
            };
        }
        match result {
            Ok(_) => {
                self.completed += 1;
                receipt["error"] = Value::Null;
            }
            Err(error) => {
                self.failed += 1;
                if error.exit_code() == FttsExitCode::Cancelled {
                    status = "cancelled";
                }
                receipt["error"] = failure_json(&error);
                if self
                    .first_error
                    .as_ref()
                    .is_none_or(|(index, _)| job.index < *index)
                {
                    self.first_error = Some((job.index, error));
                }
            }
        }
        receipt["status"] = json!(status);
        self.ready[job.index] = Some(receipt);
    }

    fn emit_ready(&mut self, stdout: &mut dyn Write) -> Result<(), FttsError> {
        while let Some(receipt) = self.ready.get_mut(self.next).and_then(Option::take) {
            crate::write_json_line(stdout, &receipt)?;
            self.next += 1;
        }
        Ok(())
    }
}

pub(crate) fn schema_document() -> Value {
    json!({
        "schema_version": SCHEMA_VERSION, "contract": "batch", "event": "schema",
        "manifest": {
            "type": "object", "additionalProperties": false, "required": ["id", "text"],
            "properties": {
                "id": {"type": "string", "pattern": "^[A-Za-z0-9_-]{1,64}$"},
                "text": {"type": "string", "max_utf8_bytes": MAX_TEXT_BYTES, "non_whitespace": true},
                "voice": {"type": "string", "max_utf8_bytes": 4096},
                "language": {"type": "string", "default": "english", "values": SynthesisLanguage::ALL.map(SynthesisLanguage::as_str), "iso_aliases": true},
                "seed": {"type": "integer", "minimum": 0, "maximum": u64::MAX},
                "text_locale": {"type": "string", "values": ["en-US", "en-GB"], "case_insensitive": true, "requires_normalize": "locale-aware", "independent_of_speech_language": true},
                "pronounce": {"type": "array", "maxItems": crate::pronunciation::MAX_RULES, "items": {"type": "string", "format": "SURFACE=SPOKEN"}, "requires_normalize": "locale-aware", "matching": "literal, longest match, unique surfaces after NFC; replacements are not rescanned"}
            },
            "max_jobs": MAX_JOBS, "max_bytes": MAX_MANIFEST_BYTES,
            "max_line_bytes": MAX_LINE_BYTES, "unique_ids": true,
            "normalized_text_max_utf8_bytes": MAX_TEXT_BYTES,
            "normalization_default": "global --normalize mode; no automatic numeric expansion without a row text_locale",
            "relative_voice_paths": "current working directory"
        },
        "events": {
            "batch_start": ["jobs", "batch_size", "output_dir", "sample_rate_hz", "packet_frames", "math_mode"],
            "batch_check_complete": ["jobs", "model_loaded", "audio_generated", "checks", "output_dir"],
            "batch_job_complete": ["index", "id", "language", "seed", "sample_rate_hz", "output", "wav_finalized", "sample_count", "packet_count", "delivered_frames", "stop_reason", "generated_frames", "status", "error"],
            "batch_complete": ["jobs", "completed", "failed", "exit_code"],
            "batch_error": ["error"]
        },
        "job_statuses": ["completed", "truncated", "cancelled", "error"],
        "error_fields": ["exit_code", "kind", "message", "remediation"],
        "scheduling": {
            "batch_size": "maximum live requests; vacated slots refill during generation",
            "admission_attempts_per_quantum": 1,
            "receipt_order": "manifest",
            "admission_refusal": "invalid or individually over-budget jobs fail; active requests continue",
            "capacity_wait": "one valid job waits for active requests to retire; its voice and WAV are retained; retries occur only after capacity is released"
        },
        "audio": {"encoding": "pcm_s16le", "sample_rate_hz": SAMPLE_RATE_HZ, "channels": 1, "tail_trimming": false},
        "output_names": "one-based zero-padded 6-digit manifest index followed by .wav; IDs never become paths",
        "exit_policy": "first failed job in manifest order, or zero if every job reached end_of_speech"
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use ftts_core::{NormalizationTrace, SynthesisResult, UtteranceStart};
    use std::sync::atomic::{AtomicU64, Ordering};

    fn settings() -> EffectiveSettings {
        EffectiveSettings {
            profile: crate::ExecutionProfile::Balanced,
            packet_frames: crate::PacketFrames::Four,
            math_mode: crate::MathMode::Fast,
            voice_pack: crate::VoicePackProfile::Private,
            normalize: crate::NormalizeMode::Verbatim,
        }
    }

    #[test]
    fn implicit_voice_preparation_observes_the_job_cancellation_before_io() {
        let bundle = synth::ModelBundle {
            root: PathBuf::from("missing-batch-model"),
            main: PathBuf::from("missing-batch-model/model.safetensors"),
            canonical_main: None,
            codec: PathBuf::from("missing-batch-model/codec.safetensors"),
        };
        let cancellation = CancellationToken::new();
        cancellation.cancel();
        let error = load_voice(
            Some(Path::new("missing-batch-voice.wav")),
            &Environment::default(),
            &bundle,
            &cancellation,
        )
        .unwrap_err();
        assert!(matches!(error, FttsError::Cancelled(_)));
        assert!(cancellation.is_cancelled());
    }

    fn scratch_directory() -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "ftts-batch-{}-{nonce}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        create_destination(&path).unwrap();
        // Retained intentionally: this repository forbids automatic file deletion.
        path
    }

    fn jobs(count: usize) -> Vec<Job> {
        let text = (0..count)
            .map(|index| {
                json!({
                    "id": format!("job-{index}"), "text": format!("private input {index}")
                })
                .to_string()
            })
            .collect::<Vec<_>>()
            .join("\n");
        parse_manifest(text.as_bytes(), &settings(), 41).unwrap()
    }

    fn result(frames: u64, stop_reason: StopReason) -> PcmSynthesisResult {
        PcmSynthesisResult {
            synthesis: SynthesisResult {
                stop_reason,
                frame_limit: if stop_reason == StopReason::FrameCapReached {
                    frames
                } else {
                    frames.saturating_add(5)
                },
                utterance_start: UtteranceStart::Fresh,
                normalization: NormalizationTrace {
                    mode: ftts_core::NormalizationMode::Verbatim,
                    unicode_version: "test".to_owned(),
                    changes: Vec::new(),
                }
                .summary(),
                generated_frames: frames,
                code_frames: Vec::new(),
                prepared_token_count: 7,
            },
            packet_count: u64::from(frames != 0),
            sample_count: frames * SAMPLES_PER_FRAME as u64,
        }
    }

    fn receipts(bytes: &[u8]) -> Vec<Value> {
        let schema = schema_document();
        std::str::from_utf8(bytes)
            .unwrap()
            .lines()
            .map(|line| {
                let value: Value = serde_json::from_str(line).unwrap();
                assert_eq!(value["schema_version"], SCHEMA_VERSION);
                assert_eq!(value["contract"], "batch");
                let fields = schema["events"][value["event"].as_str().unwrap()]
                    .as_array()
                    .unwrap();
                let keys: BTreeSet<_> = value
                    .as_object()
                    .unwrap()
                    .keys()
                    .map(String::as_str)
                    .collect();
                let expected: BTreeSet<_> = fields
                    .iter()
                    .map(|field| field.as_str().unwrap())
                    .chain(["schema_version", "contract", "event"])
                    .collect();
                assert_eq!(
                    keys, expected,
                    "receipt differs from the published batch contract"
                );
                value
            })
            .collect()
    }

    struct FakeSession {
        durations: Vec<u64>,
        active: BTreeMap<StreamId, (usize, u64)>,
        refusals: BTreeMap<usize, FttsError>,
        failures: BTreeMap<usize, ftts_core::EngineError>,
        stops: BTreeMap<usize, StopReason>,
        malformed: BTreeSet<usize>,
        trace: Vec<(&'static str, usize)>,
        steps: usize,
        max_active: usize,
        cancel_after_step: Option<(usize, CancellationToken)>,
        fail_at_step: Option<usize>,
        unknown_completion: bool,
        memory_capacity: usize,
        memory_costs: BTreeMap<usize, usize>,
        defer_without_peers: bool,
    }

    impl FakeSession {
        fn new(durations: &[u64]) -> Self {
            Self {
                durations: durations.to_vec(),
                active: BTreeMap::new(),
                refusals: BTreeMap::new(),
                failures: BTreeMap::new(),
                stops: BTreeMap::new(),
                malformed: BTreeSet::new(),
                trace: Vec::new(),
                steps: 0,
                max_active: 0,
                cancel_after_step: None,
                fail_at_step: None,
                unknown_completion: false,
                memory_capacity: usize::MAX,
                memory_costs: BTreeMap::new(),
                defer_without_peers: false,
            }
        }
    }

    impl BatchSession for FakeSession {
        fn admit(
            &mut self,
            job: &Job,
            cancellation: &CancellationToken,
        ) -> Result<Option<StreamId>, FttsError> {
            cancellation.checkpoint().map_err(synth::engine_error)?;
            self.trace.push(("admit", job.index));
            if let Some(error) = self.refusals.get(&job.index) {
                return Err(copy_error(error));
            }
            let cost = self.memory_costs.get(&job.index).copied().unwrap_or(1);
            if cost > self.memory_capacity {
                return Err(FttsError::BudgetTimeout(
                    "job exceeds standalone budget".into(),
                ));
            }
            let reserved: usize = self
                .active
                .values()
                .map(|(index, _)| self.memory_costs.get(index).copied().unwrap_or(1))
                .sum();
            if cost > self.memory_capacity - reserved || self.defer_without_peers {
                self.trace.push(("defer", job.index));
                return Ok(None);
            }
            let id = StreamId(job.index as u64 + 1);
            self.active.insert(id, (job.index, 0));
            self.max_active = self.max_active.max(self.active.len());
            Ok(Some(id))
        }

        fn step(
            &mut self,
            consume: &mut PcmConsumer<'_>,
        ) -> Result<Vec<LivePcmCompletion>, FttsError> {
            self.steps += 1;
            self.trace.push(("step", self.steps));
            if self.fail_at_step == Some(self.steps) {
                return Err(FttsError::Generic("injected session failure".into()));
            }
            let mut completed = Vec::new();
            for (&id, (index, delivered)) in &mut self.active {
                let sample = if self.malformed.contains(index) {
                    f32::NAN
                } else {
                    0.125
                };
                let outcome = match consume(id, &vec![sample; SAMPLES_PER_FRAME], 1) {
                    Err(error) => Some(Err(ftts_core::EngineError::Generation(error))),
                    Ok(()) => {
                        *delivered += 1;
                        if *delivered < self.durations[*index] {
                            None
                        } else if let Some(error) = self.failures.get(index) {
                            Some(Err(error.clone()))
                        } else {
                            let stop = self
                                .stops
                                .get(index)
                                .copied()
                                .unwrap_or(StopReason::EndOfSpeech);
                            let mut output = result(*delivered, stop);
                            output.packet_count = *delivered;
                            Some(Ok(output))
                        }
                    }
                };
                if let Some(outcome) = outcome {
                    self.trace.push(("complete", *index));
                    completed.push(LivePcmCompletion {
                        stream_id: id,
                        result: outcome,
                        packet_count: *delivered,
                        sample_count: *delivered * SAMPLES_PER_FRAME as u64,
                    });
                }
            }
            for completion in &completed {
                self.active.remove(&completion.stream_id);
            }
            if let Some((step, token)) = &self.cancel_after_step
                && *step == self.steps
            {
                token.cancel();
            }
            if self.unknown_completion {
                completed.push(LivePcmCompletion {
                    stream_id: StreamId(999),
                    result: Ok(result(0, StopReason::EndOfSpeech)),
                    packet_count: 0,
                    sample_count: 0,
                });
            }
            Ok(completed)
        }

        fn cancel(&mut self, id: StreamId) {
            if let Some((index, _)) = self.active.remove(&id) {
                self.trace.push(("cancel", index));
            }
        }
    }

    #[test]
    fn manifest_keeps_each_text_language_voice_and_seed() {
        let rows = parse_manifest(
            br#"
{"id":"first","text":"Hello","voice":"voices/a.ftvoice","seed":18446744073709551615}
{"id":"second","text":"Bonjour","language":"FR"}
"#,
            &settings(),
            9,
        )
        .unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].index, 0);
        assert_eq!(rows[0].request.text, "Hello");
        assert_eq!(rows[0].voice, Some(PathBuf::from("voices/a.ftvoice")));
        assert_eq!(rows[0].seed, u64::MAX);
        assert_eq!(rows[1].request.language, SynthesisLanguage::French);
        assert_eq!(rows[1].seed, 9);
        assert_eq!(rows[1].voice, None);
    }

    #[test]
    fn malformed_manifest_is_rejected_as_a_whole() {
        for text in [
            "",
            "[]",
            "null",
            "{\"id\":\"a\"}",
            r#"{"id":"a","text":" "}"#,
            r#"{"id":"../escape","text":"hello"}"#,
            r#"{"id":"a","text":7}"#,
            r#"{"id":"a","text":"hello","voice":null}"#,
            r#"{"id":"a","text":"hello","voice":""}"#,
            r#"{"id":"a","text":"hello","language":"unknown"}"#,
            r#"{"id":"a","text":"hello","seed":-1}"#,
            r#"{"id":"a","text":"hello","seed":1.5}"#,
            r#"{"id":"a","text":"hello","seed":"2"}"#,
            r#"{"id":"a","text":"hello","output":"overwrite.wav"}"#,
            "{\"id\":\"a\",\"text\":\"one\"}\n{\"id\":\"a\",\"text\":\"two\"}",
        ] {
            assert!(
                parse_manifest(text.as_bytes(), &settings(), 0).is_err(),
                "accepted {text}"
            );
        }
        assert!(parse_manifest(&[0xff], &settings(), 0).is_err());
        let huge = json!({"id":"a","text":"x".repeat(MAX_TEXT_BYTES + 1)}).to_string();
        assert!(parse_manifest(huge.as_bytes(), &settings(), 0).is_err());
        assert!(parse_manifest(" ".repeat(MAX_LINE_BYTES + 1).as_bytes(), &settings(), 0).is_err());
        assert!(parse_manifest(&vec![b' '; MAX_MANIFEST_BYTES + 1], &settings(), 0).is_err());
        let too_many = (0..=MAX_JOBS)
            .map(|i| format!("{{\"id\":\"{i}\",\"text\":\"x\"}}\n"))
            .collect::<String>();
        assert!(parse_manifest(too_many.as_bytes(), &settings(), 0).is_err());
    }

    #[test]
    fn manifest_text_overrides_preserve_source_and_apply_independently_per_row() {
        let settings = EffectiveSettings {
            normalize: crate::NormalizeMode::LocaleAware,
            ..settings()
        };
        let manifest = [
            json!({"id":"us", "text":"GPU costs $12.50", "language":"fr",
                "text_locale":"EN-us", "pronounce":["GPU=gee pee you"]}),
            json!({"id":"gb", "text":"101 budget", "text_locale":"en-GB",
                "pronounce":["budget=$12.50"]}),
            json!({"id":"literal", "text":"101 budget", "pronounce":[]}),
        ]
        .map(|row| row.to_string())
        .join("\n");
        let jobs = parse_manifest(manifest.as_bytes(), &settings, 17).unwrap();
        assert_eq!(jobs[0].request.text, "GPU costs $12.50");
        assert_eq!(jobs[0].request.language, SynthesisLanguage::French);
        assert_eq!(
            jobs[0].request.normalization_options.locale.as_deref(),
            Some("en-US")
        );
        assert_eq!(jobs[1].request.text, "101 budget");
        assert_eq!(
            jobs[1].request.normalization_options.locale.as_deref(),
            Some("en-GB")
        );
        assert_eq!(jobs[2].request.normalization_options.locale, None);
        for (job, expected) in jobs.iter().zip([
            "gee pee you costs twelve dollars and fifty cents",
            "one hundred and one $12.50",
            "101 budget",
        ]) {
            assert_eq!(
                ftts_model_qwen::tokenizer::normalize_text(
                    &job.request.text,
                    &job.request.normalization_options,
                )
                .unwrap()
                .text,
                expected,
                "job {} retains its own explicit text policy",
                job.id
            );
        }
        let schema = schema_document();
        assert_eq!(
            schema["manifest"]["properties"]["text_locale"]["type"],
            "string"
        );
        assert_eq!(
            schema["manifest"]["properties"]["pronounce"]["maxItems"],
            64
        );
        assert_eq!(
            schema["manifest"]["normalized_text_max_utf8_bytes"],
            MAX_TEXT_BYTES
        );
    }

    #[test]
    fn manifest_text_overrides_refuse_malformed_values_and_incompatible_modes() {
        let locale_settings = EffectiveSettings {
            normalize: crate::NormalizeMode::LocaleAware,
            ..settings()
        };
        let first = json!({"id":"first", "text":"valid earlier row"});
        let invalid = [
            json!({"text_locale":null}),
            json!({"text_locale":7}),
            json!({"text_locale":[]}),
            json!({"text_locale":"en"}),
            json!({"text_locale":"fr-FR"}),
            json!({"pronounce":null}),
            json!({"pronounce":"GPU=gee pee you"}),
            json!({"pronounce":{}}),
            json!({"pronounce":[null]}),
            json!({"pronounce":[false]}),
            json!({"pronounce":["GPU"]}),
            json!({"pronounce":["=spoken"]}),
            json!({"pronounce":["GPU="]}),
            json!({"pronounce":["GPU=gee", "GPU=other"]}),
            json!({"pronounce":["Café=coffee", "Cafe\u{301}=other"]}),
            json!({"pronounce":[format!("GPU={}", "x".repeat(1025))]}),
            json!({"pronounce":(0..65).map(|i| format!("word{i}=spoken")).collect::<Vec<_>>()}),
            json!({"pronounce":["GPU=bad\u{0}output"]}),
        ];
        for overrides in invalid {
            let mut row = json!({"id":"bad", "text":"GPU Café"});
            row.as_object_mut()
                .unwrap()
                .extend(overrides.as_object().unwrap().clone());
            let manifest = format!("{first}\n{row}");
            let error = parse_manifest(manifest.as_bytes(), &locale_settings, 0).unwrap_err();
            assert_eq!(error.exit_code(), FttsExitCode::Input, "{row}");
            assert!(error.to_string().contains("line 2:"), "{error}");
        }
        for mode in [
            crate::NormalizeMode::Verbatim,
            crate::NormalizeMode::Conservative,
        ] {
            let settings = EffectiveSettings {
                normalize: mode,
                ..settings()
            };
            for row in [
                json!({"id":"a", "text":"12", "text_locale":"en-US"}),
                json!({"id":"a", "text":"GPU", "pronounce":["GPU=gee"]}),
            ] {
                let error = parse_manifest(row.to_string().as_bytes(), &settings, 0).unwrap_err();
                assert!(error.to_string().contains("locale-aware"), "{error}");
            }
            let empty = json!({"id":"a", "text":"12", "pronounce":[]});
            assert!(parse_manifest(empty.to_string().as_bytes(), &settings, 0).is_ok());
        }
    }

    #[test]
    fn manifest_expansion_respects_the_per_job_byte_budget_before_model_or_output() {
        let settings = EffectiveSettings {
            normalize: crate::NormalizeMode::LocaleAware,
            ..settings()
        };
        let replacement = "b".repeat(1024);
        let exact = json!({"id":"exact", "text":"a".repeat(64),
            "pronounce":[format!("a={replacement}")]});
        let jobs = parse_manifest(exact.to_string().as_bytes(), &settings, 0).unwrap();
        assert_eq!(jobs[0].request.text.len(), 64);
        let oversized = json!({"id":"oversized", "text":"a".repeat(65),
            "pronounce":[format!("a={replacement}")]});
        let numeric = json!({"id":"numeric", "text":"999999999999 ".repeat(1000),
            "text_locale":"en-US"});
        for row in [&oversized, &numeric] {
            let error = parse_manifest(row.to_string().as_bytes(), &settings, 0).unwrap_err();
            assert_eq!(error.exit_code(), FttsExitCode::Input);
            assert!(error.to_string().contains("65536"), "{error}");
        }

        let directory = scratch_directory();
        let manifest = directory.join("oversized.ndjson");
        fs::write(&manifest, format!("{exact}\n{oversized}")).unwrap();
        let destination = directory.join("must-not-exist");
        let absent_model = directory.join("unavailable-model");
        let cli = Cli::try_parse_from([
            "ftts",
            "--normalize",
            "locale-aware",
            "batch",
            manifest.to_str().unwrap(),
            "--output-dir",
            destination.to_str().unwrap(),
            "--model",
            absent_model.to_str().unwrap(),
        ])
        .unwrap();
        let crate::Command::Batch(args) = &cli.command else {
            panic!("batch command")
        };
        let mut output = Vec::new();
        let error = run(&cli, args, &Environment::default(), &mut output).unwrap_err();
        assert_eq!(error.exit_code(), FttsExitCode::Input);
        assert!(error.to_string().contains("line 2:"), "{error}");
        assert!(!destination.exists());
        let values = receipts(&output);
        assert_eq!(values.len(), 1);
        assert_eq!(values[0]["event"], "batch_error");
    }

    #[test]
    fn check_creates_nothing_and_requires_no_model() {
        let directory = scratch_directory();
        let input = directory.join("jobs.ndjson");
        fs::write(
            &input,
            r#"{"id":"a","text":"This must never be generated by a check."}"#,
        )
        .unwrap();
        let destination = directory.join("rendered");
        let cli = Cli::try_parse_from([
            "ftts",
            "batch",
            input.to_str().unwrap(),
            "--output-dir",
            destination.to_str().unwrap(),
            "--check",
        ])
        .unwrap();
        let crate::Command::Batch(args) = &cli.command else {
            panic!("batch command")
        };
        let mut output = Vec::new();
        run(&cli, args, &Environment::default(), &mut output).unwrap();
        assert!(!destination.exists());
        let values = receipts(&output);
        assert_eq!(values.len(), 1);
        assert_eq!(values[0]["event"], "batch_check_complete");
        assert_eq!(values[0]["model_loaded"], false);
        assert_eq!(values[0]["audio_generated"], false);
        assert!(
            !String::from_utf8(output)
                .unwrap()
                .contains("never be generated")
        );
        for bound in ["0", "65"] {
            assert!(
                Cli::try_parse_from([
                    "ftts",
                    "batch",
                    "jobs.ndjson",
                    "--output-dir",
                    "out",
                    "--batch-size",
                    bound
                ])
                .is_err()
            );
        }
    }

    fn assert_wav(path: &Path, samples: usize) {
        let bytes = fs::read(path).unwrap();
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(
            u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
            SAMPLE_RATE_HZ
        );
        assert_eq!(
            u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize,
            samples * 2
        );
        assert_eq!(bytes.len(), 44 + samples * 2);
    }

    #[test]
    fn short_jobs_refill_vacated_slots_before_a_long_peer_finishes() {
        let directory = scratch_directory();
        let mut output = Vec::new();
        let mut terminal = false;
        let mut session = FakeSession::new(&[6, 1, 2, 1]);
        render_jobs(
            &jobs(4),
            &directory,
            2,
            &CancellationToken::new(),
            &mut output,
            &mut terminal,
            &mut session,
        )
        .unwrap();
        let position = |event| {
            session
                .trace
                .iter()
                .position(|entry| *entry == event)
                .unwrap()
        };
        assert!(position(("complete", 1)) < position(("admit", 2)));
        assert!(position(("admit", 2)) < position(("complete", 0)));
        assert!(position(("complete", 2)) < position(("admit", 3)));
        assert!(position(("admit", 3)) < position(("complete", 0)));
        assert_eq!(session.max_active, 2);
        assert!(session.active.is_empty());
        assert!(terminal);
        let values = receipts(&output);
        assert_eq!(values.len(), 5);
        for (index, frames) in [6, 1, 2, 1].into_iter().enumerate() {
            assert_eq!(values[index]["index"], index);
            assert_eq!(values[index]["status"], "completed");
            assert_eq!(values[index]["packet_count"], frames);
            assert_eq!(values[index]["delivered_frames"], frames);
            assert_wav(
                &directory.join(format!("{:06}.wav", index + 1)),
                frames * SAMPLES_PER_FRAME,
            );
        }
        assert_eq!(values[4]["completed"], 4);
        assert_eq!(values[4]["failed"], 0);
    }

    #[test]
    fn temporary_memory_pressure_retries_only_after_a_peer_retires() {
        let directory = scratch_directory();
        let mut output = Vec::new();
        let mut session = FakeSession::new(&[8, 4, 2, 1, 1]);
        session.memory_capacity = 3;
        session.memory_costs.insert(3, 2);
        render_jobs(
            &jobs(5),
            &directory,
            4,
            &CancellationToken::new(),
            &mut output,
            &mut false,
            &mut session,
        )
        .unwrap();
        let attempts: Vec<_> = session
            .trace
            .iter()
            .enumerate()
            .filter_map(|(position, entry)| (*entry == ("admit", 3)).then_some(position))
            .collect();
        assert_eq!(
            attempts.len(),
            3,
            "two capacity releases are needed to admit this row"
        );
        for pair in attempts.windows(2) {
            assert!(
                session.trace[pair[0] + 1..pair[1]]
                    .iter()
                    .any(|(kind, _)| *kind == "complete"),
                "no retries while capacity is unchanged"
            );
        }
        let last_attempt = *attempts.last().unwrap();
        let long_finished = session
            .trace
            .iter()
            .position(|entry| *entry == ("complete", 0))
            .unwrap();
        assert!(
            last_attempt < long_finished,
            "use available memory before all peers finish"
        );
        assert_eq!(
            session
                .trace
                .iter()
                .filter(|entry| **entry == ("defer", 3))
                .count(),
            2
        );
        assert!(session.active.is_empty());
        let values = receipts(&output);
        for (index, frames) in [8, 4, 2, 1, 1].into_iter().enumerate() {
            assert_eq!(values[index]["index"], index);
            assert_eq!(values[index]["status"], "completed");
            assert_wav(
                &directory.join(format!("{:06}.wav", index + 1)),
                frames * SAMPLES_PER_FRAME,
            );
        }
        assert_eq!(values[5]["failed"], 0);
        assert_eq!(
            fs::read_dir(directory).unwrap().count(),
            5,
            "reuse the pending WAV on every retry"
        );
    }

    #[test]
    fn individually_oversized_arrival_fails_without_blocking_later_jobs() {
        let directory = scratch_directory();
        let mut output = Vec::new();
        let mut session = FakeSession::new(&[4, 1, 1]);
        session.memory_capacity = 1;
        session.memory_costs.insert(1, 2);
        let error = render_jobs(
            &jobs(3),
            &directory,
            2,
            &CancellationToken::new(),
            &mut output,
            &mut false,
            &mut session,
        )
        .unwrap_err();
        assert_eq!(error.exit_code(), FttsExitCode::BudgetTimeout);
        assert!(!session.trace.contains(&("defer", 1)));
        assert!(session.trace.contains(&("defer", 2)));
        let values = receipts(&output);
        assert_eq!(values[0]["status"], "completed");
        assert_eq!(values[1]["status"], "error");
        assert_eq!(values[2]["status"], "completed");
        assert_eq!(values[3]["failed"], 1);
        assert_eq!(values[3]["completed"], 2);
        assert_wav(&directory.join("000001.wav"), 4 * SAMPLES_PER_FRAME);
        assert_wav(&directory.join("000002.wav"), 0);
        assert_wav(&directory.join("000003.wav"), SAMPLES_PER_FRAME);
    }

    #[test]
    fn cancellation_finalizes_the_waiting_wav_and_does_not_start_queued_jobs() {
        let directory = scratch_directory();
        let mut output = Vec::new();
        let cancellation = CancellationToken::new();
        let mut session = FakeSession::new(&[8, 1, 1]);
        session.memory_capacity = 1;
        session.cancel_after_step = Some((2, cancellation.clone()));
        let error = render_jobs(
            &jobs(3),
            &directory,
            2,
            &cancellation,
            &mut output,
            &mut false,
            &mut session,
        )
        .unwrap_err();
        assert_eq!(error.exit_code(), FttsExitCode::Cancelled);
        assert!(session.trace.contains(&("defer", 1)));
        assert!(!session.trace.contains(&("admit", 2)));
        assert!(session.active.is_empty());
        let values = receipts(&output);
        assert_eq!(values.len(), 4);
        for value in &values[..3] {
            assert_eq!(value["error"]["exit_code"], FttsExitCode::Cancelled.as_u8());
        }
        assert_wav(&directory.join("000001.wav"), 2 * SAMPLES_PER_FRAME);
        assert_wav(&directory.join("000002.wav"), 0);
        assert!(!directory.join("000003.wav").exists());
    }

    #[test]
    fn session_failure_finalizes_active_and_waiting_wavs() {
        let directory = scratch_directory();
        let mut session = FakeSession::new(&[8, 1, 1]);
        session.memory_capacity = 1;
        session.fail_at_step = Some(2);
        let error = render_jobs(
            &jobs(3),
            &directory,
            2,
            &CancellationToken::new(),
            &mut Vec::new(),
            &mut false,
            &mut session,
        )
        .unwrap_err();
        assert!(error.to_string().contains("injected session failure"));
        assert!(session.trace.contains(&("defer", 1)));
        assert!(session.active.is_empty());
        assert_wav(&directory.join("000001.wav"), SAMPLES_PER_FRAME);
        assert_wav(&directory.join("000002.wav"), 0);
        assert!(!directory.join("000003.wav").exists());
    }

    #[test]
    fn deferral_without_active_peers_fails_instead_of_spinning() {
        let directory = scratch_directory();
        let mut session = FakeSession::new(&[1]);
        session.defer_without_peers = true;
        let error = render_jobs(
            &jobs(1),
            &directory,
            2,
            &CancellationToken::new(),
            &mut Vec::new(),
            &mut false,
            &mut session,
        )
        .unwrap_err();
        assert!(error.to_string().contains("without an active request"));
        assert_eq!(session.steps, 0);
        assert_wav(&directory.join("000001.wav"), 0);
    }

    #[test]
    fn one_live_slot_preserves_serial_manifest_execution() {
        let directory = scratch_directory();
        let mut session = FakeSession::new(&[3, 2, 1]);
        render_jobs(
            &jobs(3),
            &directory,
            1,
            &CancellationToken::new(),
            &mut Vec::new(),
            &mut false,
            &mut session,
        )
        .unwrap();
        let lifecycle: Vec<_> = session
            .trace
            .iter()
            .copied()
            .filter(|(kind, _)| *kind != "step")
            .collect();
        assert_eq!(
            lifecycle,
            [
                ("admit", 0),
                ("complete", 0),
                ("admit", 1),
                ("complete", 1),
                ("admit", 2),
                ("complete", 2)
            ]
        );
        assert_eq!(session.max_active, 1);
    }

    #[test]
    fn refused_arrivals_do_not_starve_or_cancel_an_active_peer() {
        let directory = scratch_directory();
        let mut output = Vec::new();
        let mut session = FakeSession::new(&[6, 1, 1, 1, 1]);
        session.refusals.insert(
            1,
            FttsError::BudgetTimeout("configured aggregate memory bound".into()),
        );
        session
            .refusals
            .insert(2, FttsError::Input("invalid voice".into()));
        session
            .refusals
            .insert(3, FttsError::ArtifactFormat("corrupt voice".into()));
        let error = render_jobs(
            &jobs(5),
            &directory,
            2,
            &CancellationToken::new(),
            &mut output,
            &mut false,
            &mut session,
        )
        .unwrap_err();
        assert_eq!(error.exit_code(), FttsExitCode::BudgetTimeout);
        let arrivals: Vec<_> = session
            .trace
            .iter()
            .enumerate()
            .filter_map(|(index, (kind, _))| (*kind == "admit").then_some(index))
            .collect();
        assert_eq!(arrivals.len(), 5);
        for pair in arrivals.windows(2) {
            assert!(
                session.trace[pair[0] + 1..pair[1]]
                    .iter()
                    .any(|(kind, _)| *kind == "step"),
                "every admission attempt yields to live generation"
            );
        }
        let values = receipts(&output);
        assert_eq!(values[0]["status"], "completed");
        assert_eq!(values[4]["status"], "completed");
        assert_eq!(values[5]["failed"], 3);
        assert_eq!(values[5]["completed"], 2);
        assert_wav(&directory.join("000001.wav"), 6 * SAMPLES_PER_FRAME);
        assert!(session.active.is_empty());
    }

    #[test]
    fn an_earlier_manifest_failure_controls_exit_even_when_it_finishes_last() {
        let directory = scratch_directory();
        let mut output = Vec::new();
        let mut session = FakeSession::new(&[4, 1, 1]);
        session.failures.insert(
            0,
            ftts_core::EngineError::Generation(GenerationError::new("earliest row failed late")),
        );
        session
            .refusals
            .insert(1, FttsError::Input("later row failed first".into()));
        let error = render_jobs(
            &jobs(3),
            &directory,
            2,
            &CancellationToken::new(),
            &mut output,
            &mut false,
            &mut session,
        )
        .unwrap_err();
        assert!(error.to_string().contains("earliest row failed late"));
        let values = receipts(&output);
        assert_eq!(values[0]["index"], 0);
        assert_eq!(values[0]["error"]["exit_code"], error.exit_code().as_u8());
        assert_eq!(values[1]["error"]["exit_code"], FttsExitCode::Input.as_u8());
        assert_eq!(values[3]["exit_code"], error.exit_code().as_u8());
    }

    #[test]
    fn cancellation_retires_active_requests_and_leaves_queued_outputs_uncreated() {
        let directory = scratch_directory();
        let cancellation = CancellationToken::new();
        let mut output = Vec::new();
        let mut terminal = false;
        let mut session = FakeSession::new(&[5, 5, 1, 1]);
        session.cancel_after_step = Some((2, cancellation.clone()));
        let error = render_jobs(
            &jobs(4),
            &directory,
            2,
            &cancellation,
            &mut output,
            &mut terminal,
            &mut session,
        )
        .unwrap_err();
        assert_eq!(error.exit_code(), FttsExitCode::Cancelled);
        assert!(terminal);
        assert!(session.active.is_empty());
        assert!(session.trace.contains(&("cancel", 0)));
        assert!(session.trace.contains(&("cancel", 1)));
        assert!(!session.trace.contains(&("admit", 2)));
        assert_wav(&directory.join("000001.wav"), 2 * SAMPLES_PER_FRAME);
        assert_wav(&directory.join("000002.wav"), SAMPLES_PER_FRAME);
        assert!(!directory.join("000003.wav").exists());
        assert!(!directory.join("000004.wav").exists());
        let values = receipts(&output);
        assert_eq!(values.len(), 5);
        assert!(
            values[..4]
                .iter()
                .all(|receipt| receipt["status"] == "cancelled")
        );
        assert!(values[2]["output"].is_null());
        assert!(values[3]["output"].is_null());
        assert_eq!(values[4]["failed"], 4);
    }

    #[test]
    fn session_failure_cancels_and_finalizes_every_active_request() {
        let directory = scratch_directory();
        let mut output = Vec::new();
        let mut terminal = false;
        let mut session = FakeSession::new(&[5, 5, 1]);
        session.fail_at_step = Some(2);
        let error = render_jobs(
            &jobs(3),
            &directory,
            2,
            &CancellationToken::new(),
            &mut output,
            &mut terminal,
            &mut session,
        )
        .unwrap_err();
        assert!(error.to_string().contains("injected session failure"));
        assert!(!terminal);
        assert!(session.active.is_empty());
        assert!(session.trace.contains(&("cancel", 0)));
        assert!(session.trace.contains(&("cancel", 1)));
        assert_wav(&directory.join("000001.wav"), SAMPLES_PER_FRAME);
        assert_wav(&directory.join("000002.wav"), 0);
        assert!(!directory.join("000003.wav").exists());
    }

    #[test]
    fn unknown_completion_cannot_finish_the_batch_successfully() {
        let directory = scratch_directory();
        let mut terminal = false;
        let mut session = FakeSession::new(&[5]);
        session.unknown_completion = true;
        let error = render_jobs(
            &jobs(1),
            &directory,
            1,
            &CancellationToken::new(),
            &mut Vec::new(),
            &mut terminal,
            &mut session,
        )
        .unwrap_err();
        assert!(error.to_string().contains("no active request"));
        assert!(!terminal);
        assert!(session.active.is_empty());
        assert_wav(&directory.join("000001.wav"), SAMPLES_PER_FRAME);
    }

    #[test]
    fn live_output_preserves_partial_wavs_and_peers_after_failure_and_truncation() {
        let directory = scratch_directory();
        let mut output = Vec::new();
        let mut terminal = false;
        let mut session = FakeSession::new(&[1, 1, 1, 1]);
        session.failures.insert(
            1,
            ftts_core::EngineError::TextPreparation(ftts_core::TextPreparationError::new(
                "injected failure after one packet",
            )),
        );
        session.stops.insert(2, StopReason::FrameCapReached);
        let outcome = render_jobs(
            &jobs(4),
            &directory,
            2,
            &CancellationToken::new(),
            &mut output,
            &mut terminal,
            &mut session,
        );
        assert_eq!(outcome.unwrap_err().exit_code(), FttsExitCode::Input);
        assert!(terminal);
        assert_eq!(session.steps, 4);
        assert!(session.active.is_empty());
        let values = receipts(&output);
        assert_eq!(values.len(), 5);
        for (index, status) in ["completed", "error", "truncated", "completed"]
            .iter()
            .enumerate()
        {
            assert_eq!(values[index]["index"], index);
            assert_eq!(values[index]["status"], *status);
            assert_eq!(values[index]["wav_finalized"], true);
            assert_eq!(values[index]["sample_count"], SAMPLES_PER_FRAME);
            assert_wav(
                &directory.join(format!("{:06}.wav", index + 1)),
                SAMPLES_PER_FRAME,
            );
        }
        assert_eq!(values[1]["error"]["exit_code"], 4);
        assert_eq!(values[2]["stop_reason"], "frame_cap_reached");
        assert_eq!(values[2]["error"]["exit_code"], 5);
        assert_eq!(values[4]["completed"], 2);
        assert_eq!(values[4]["failed"], 2);
        assert!(!String::from_utf8(output).unwrap().contains("private input"));
    }

    #[test]
    fn occupied_output_is_preserved_while_healthy_peer_runs() {
        let directory = scratch_directory();
        fs::write(directory.join("000001.wav"), b"existing recording").unwrap();
        assert!(require_destination(&directory).is_err());
        let mut output = Vec::new();
        let mut session = FakeSession::new(&[1, 1]);
        let outcome = render_jobs(
            &jobs(2),
            &directory,
            2,
            &CancellationToken::new(),
            &mut output,
            &mut false,
            &mut session,
        );
        assert!(outcome.is_err());
        assert!(!session.trace.contains(&("admit", 0)));
        assert!(session.trace.contains(&("complete", 1)));
        assert_eq!(
            fs::read(directory.join("000001.wav")).unwrap(),
            b"existing recording"
        );
        assert_wav(&directory.join("000002.wav"), SAMPLES_PER_FRAME);
        let values = receipts(&output);
        assert_eq!(values[0]["output"], Value::Null);
        assert_eq!(values[0]["wav_finalized"], false);
        assert_eq!(values[1]["status"], "completed");
    }

    #[test]
    fn cancellation_reports_unstarted_jobs_without_creating_wavs() {
        let directory = scratch_directory();
        let cancellation = CancellationToken::new();
        cancellation.cancel();
        let mut output = Vec::new();
        let mut session = FakeSession::new(&[1, 1, 1]);
        let outcome = render_jobs(
            &jobs(3),
            &directory,
            2,
            &cancellation,
            &mut output,
            &mut false,
            &mut session,
        );
        assert_eq!(outcome.unwrap_err().exit_code(), FttsExitCode::Cancelled);
        assert!(session.trace.is_empty());
        assert!(!directory.join("000001.wav").exists());
        let values = receipts(&output);
        assert!(
            values[..3]
                .iter()
                .all(|value| value["status"] == "cancelled" && value["output"].is_null())
        );
        assert_eq!(values[3]["failed"], 3);
    }

    #[test]
    fn cancellation_exit_survives_failed_terminal_receipt() {
        struct FailedSink;
        impl Write for FailedSink {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("cancelled receipt pipe is full"))
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let cancellation = CancelState::new();
        cancellation.token.cancel();
        let output_error = crate::output_error(std::io::Error::other(
            "cancelled while writing job receipts",
        ));
        let outcome = finish_run(Err(output_error), false, &cancellation, &mut FailedSink);
        assert_eq!(outcome.unwrap_err().exit_code(), FttsExitCode::Cancelled);

        // Cancellation already returned by the engine also survives a broken sink.
        let outcome = finish_run(
            Err(FttsError::Cancelled("engine cancelled".into())),
            false,
            &CancelState::new(),
            &mut FailedSink,
        );
        assert_eq!(outcome.unwrap_err().exit_code(), FttsExitCode::Cancelled);

        // Ordinary output failures still surface when cancellation was not requested.
        let outcome = finish_run(
            Err(FttsError::Input("invalid request".into())),
            false,
            &CancelState::new(),
            &mut FailedSink,
        );
        assert_eq!(outcome.unwrap_err().exit_code(), FttsExitCode::Generic);

        // A completed summary has already committed the first failed job's exit code.
        let outcome = finish_run(
            Err(FttsError::Input("earlier failed job".into())),
            true,
            &cancellation,
            &mut FailedSink,
        );
        assert_eq!(outcome.unwrap_err().exit_code(), FttsExitCode::Input);
    }

    #[test]
    fn cancellation_during_terminal_receipt_preserves_cancelled_exit() {
        struct CancellingSink<'a> {
            cancellation: &'a CancelState,
            fail_write: bool,
            accepted: Vec<u8>,
        }

        impl Write for CancellingSink<'_> {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.cancellation.token.cancel();
                if self.fail_write {
                    Err(std::io::Error::other(
                        "cancelled while writing final receipt",
                    ))
                } else {
                    self.accepted.extend_from_slice(bytes);
                    Ok(bytes.len())
                }
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        for fail_write in [true, false] {
            let cancellation = CancelState::new();
            assert!(!cancellation.was_tripped());
            let mut sink = CancellingSink {
                cancellation: &cancellation,
                fail_write,
                accepted: Vec::new(),
            };
            let outcome = finish_run(
                Err(FttsError::ModelNotFound("model unavailable".into())),
                false,
                &cancellation,
                &mut sink,
            );
            assert!(cancellation.was_tripped());
            let exit_code = outcome.unwrap_err().exit_code();
            if fail_write {
                assert_eq!(exit_code, FttsExitCode::Cancelled);
                assert!(sink.accepted.is_empty());
            } else {
                let receipt: Value = serde_json::from_slice(&sink.accepted).unwrap();
                assert_eq!(exit_code, FttsExitCode::ModelNotFound);
                assert_eq!(receipt["event"], "batch_error");
                assert_eq!(receipt["error"]["exit_code"], exit_code.as_u8());
            }
        }
    }

    #[test]
    fn event_output_failure_retires_active_peers_and_finalizes_their_wavs() {
        struct FailedSink;
        impl Write for FailedSink {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "receipt reader gone",
                ))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let directory = scratch_directory();
        let mut session = FakeSession::new(&[2, 10, 1]);
        let outcome = render_jobs(
            &jobs(3),
            &directory,
            2,
            &CancellationToken::new(),
            &mut FailedSink,
            &mut false,
            &mut session,
        );
        assert!(outcome.is_err());
        assert!(session.active.is_empty());
        assert!(session.trace.contains(&("cancel", 1)));
        assert_wav(&directory.join("000001.wav"), 2 * SAMPLES_PER_FRAME);
        assert_wav(&directory.join("000002.wav"), SAMPLES_PER_FRAME);
        assert!(!directory.join("000003.wav").exists());
    }

    #[test]
    fn malformed_pcm_fails_only_its_job_without_escaping_the_wav_writer() {
        let directory = scratch_directory();
        let mut output = Vec::new();
        let mut session = FakeSession::new(&[1, 1, 1]);
        session.malformed.extend([0, 1]);
        let outcome = render_jobs(
            &jobs(3),
            &directory,
            2,
            &CancellationToken::new(),
            &mut output,
            &mut false,
            &mut session,
        );
        assert!(outcome.is_err());
        let values = receipts(&output);
        assert!(values[..2].iter().all(|value| value["status"] == "error"));
        assert_eq!(values[2]["status"], "completed");
        assert_wav(&directory.join("000001.wav"), 0);
        assert_wav(&directory.join("000002.wav"), 0);
        assert_wav(&directory.join("000003.wav"), SAMPLES_PER_FRAME);
    }
}

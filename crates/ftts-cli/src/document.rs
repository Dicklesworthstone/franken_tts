//! Bounded document narration: one model, independent admitted utterances, one audio sink.
//!
//! Splitting is explicit because independent utterances reset prosody and autoregressive state.
//! Normalization runs before partitioning so a pronunciation rule can cross a chunk boundary
//! without being lost or applied twice. The optional SubRip sidecar records each spoken chunk.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender};

use super::*;

pub(crate) const MAX_DOCUMENT_BYTES: usize = 4 * 1024 * 1024;
const MAX_DOCUMENT_CHUNKS: usize = 16_384;
const QUEUED_PACKETS: usize = 8;

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub(super) enum DocumentFormat {
    Text,
    Jsonl,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Passage {
    text: String,
    language: Option<String>,
    voice: Option<String>,
}

/// Bind user-supplied paths on the command line; passage text can select only a
/// built-in or an explicitly bound role. No document row performs a path lookup.
#[derive(Clone, Debug)]
pub(super) struct CastBinding {
    name: String,
    path: PathBuf,
}

impl std::str::FromStr for CastBinding {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let (name, path) = value.split_once('=').ok_or("--cast expects ROLE=FILE")?;
        if name.is_empty()
            || name.len() > 64
            || name == "default"
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            return Err("cast roles accept 1–64 ASCII letters, digits, underscores or hyphens; 'default' is reserved".into());
        }
        if path.is_empty() {
            return Err("--cast requires a voice file after '='".into());
        }
        Ok(Self {
            name: name.into(),
            path: path.into(),
        })
    }
}

struct DocumentChunk<'a> {
    range: Range<usize>,
    voice: Option<&'a str>,
    language: SynthesisLanguage,
}

struct Document<'a> {
    bindings: BTreeMap<&'a str, &'a Path>,
    text: String,
    chunks: Vec<DocumentChunk<'a>>,
    chunk_characters: usize,
    passages: usize,
    format: DocumentFormat,
    normalization: ftts_core::NormalizationTraceSummary,
}

impl<'a> Document<'a> {
    #[cfg(test)]
    fn prepare(
        text: &str,
        normalization: &NormalizationOptions,
        chunk_characters: usize,
    ) -> Result<Self, FttsError> {
        Self::from_input(
            text,
            normalization,
            chunk_characters,
            DocumentFormat::Text,
            SynthesisLanguage::English,
        )
    }

    #[cfg(test)]
    fn from_input(
        input: &str,
        options: &NormalizationOptions,
        chunk_characters: usize,
        format: DocumentFormat,
        default_language: SynthesisLanguage,
    ) -> Result<Self, FttsError> {
        Self::from_input_with_cast(
            input,
            options,
            chunk_characters,
            format,
            default_language,
            &[],
        )
    }

    fn from_input_with_cast(
        input: &str,
        options: &NormalizationOptions,
        chunk_characters: usize,
        format: DocumentFormat,
        default_language: SynthesisLanguage,
        cast: &'a [CastBinding],
    ) -> Result<Self, FttsError> {
        if !cast.is_empty() && !matches!(format, DocumentFormat::Jsonl) {
            return Err(FttsError::Usage("--cast requires --document=jsonl".into()));
        }
        if cast.len() > 16 {
            return Err(FttsError::Usage(
                "document narration accepts at most 16 cast bindings".into(),
            ));
        }
        let mut bindings = BTreeMap::new();
        for role in cast {
            if bindings
                .insert(role.name.as_str(), role.path.as_path())
                .is_some()
            {
                return Err(FttsError::Usage(format!(
                    "duplicate --cast role {:?}",
                    role.name
                )));
            }
        }
        if input.len() > MAX_DOCUMENT_BYTES {
            return Err(FttsError::BudgetTimeout(format!(
                "document exceeds the {MAX_DOCUMENT_BYTES}-byte input limit"
            )));
        }
        ftts_core::document::chunk_ranges("", chunk_characters)
            .map_err(|error| FttsError::Usage(error.to_string()))?;
        let mut document = Self {
            bindings,
            text: String::new(),
            chunks: Vec::new(),
            chunk_characters,
            passages: 0,
            format,
            normalization: ftts_core::NormalizationTraceSummary {
                mode: options.mode,
                unicode_version: ftts_model_qwen::tokenizer::unicode_version(),
                rules: Vec::new(),
                change_count: 0,
            },
        };
        match format {
            DocumentFormat::Text => document.add_passage(input, default_language, None, options)?,
            DocumentFormat::Jsonl => {
                for (index, line) in input.lines().enumerate() {
                    if line.trim().is_empty() {
                        continue;
                    }
                    let location = format!("document line {}", index + 1);
                    if !line.trim_start().starts_with('{') {
                        return Err(FttsError::Input(format!(
                            "{location}: expected a JSON object"
                        )));
                    }
                    let row: Passage = serde_json::from_str(line)
                        .map_err(|error| FttsError::Input(format!("{location}: {error}")))?;
                    if row.text.contains('\0') {
                        return Err(FttsError::Input(format!("{location}: text contains NUL")));
                    }
                    let language = row
                        .language
                        .as_deref()
                        .map(str::parse::<SynthesisLanguage>)
                        .transpose()
                        .map_err(|error| FttsError::Input(format!("{location}: {error}")))?
                        .unwrap_or(default_language);
                    let voice = row.voice.as_deref().map(|name| {
                        document.bindings.get_key_value(name).map(|(key, _)| *key)
                            .or_else(|| PRESET_VOICES.iter().find(|(key, _, _)| *key == name).map(|(key, _, _)| *key))
                            .ok_or_else(|| FttsError::Input(format!("{location}: unknown passage voice {name:?}; bind it with --cast ROLE=FILE or choose a built-in preset from {}", preset_names())))
                    }).transpose()?;
                    document
                        .add_passage(&row.text, language, voice, options)
                        .map_err(|error| error.with_detail(&location))?;
                }
                if document.passages == 0 {
                    return Err(FttsError::Input("document contains no passages".into()));
                }
            }
        }
        Ok(document)
    }

    fn add_passage(
        &mut self,
        input: &str,
        language: SynthesisLanguage,
        voice: Option<&'a str>,
        options: &NormalizationOptions,
    ) -> Result<(), FttsError> {
        let normalized = ftts_model_qwen::tokenizer::normalize_text_bounded(
            input,
            options,
            MAX_DOCUMENT_BYTES - self.text.len(),
        )
        .map_err(|error| match error {
            ftts_model_qwen::tokenizer::TokenizerError::NormalizedTextTooLarge { .. } => {
                FttsError::BudgetTimeout(format!("normalized document exceeds its limit: {error}"))
            }
            _ => FttsError::Input(format!("cannot normalize document: {error}")),
        })?;
        let text = normalized.text;
        if text.trim().is_empty() {
            return Err(FttsError::Input(
                "document passage has no non-whitespace text after normalization".into(),
            ));
        }
        let remaining = MAX_DOCUMENT_CHUNKS - self.chunks.len();
        let too_many_chunks = || {
            FttsError::BudgetTimeout(format!(
                "document exceeds the {MAX_DOCUMENT_CHUNKS}-chunk limit; increase --chunk-chars or split the input"
            ))
        };
        if text.chars().count() > remaining * self.chunk_characters {
            return Err(too_many_chunks());
        }
        let offset = self.text.len();
        for range in ftts_core::document::chunk_ranges(&text, self.chunk_characters)
            .map_err(|error| FttsError::Usage(error.to_string()))?
        {
            if text[range.clone()].trim().is_empty() {
                continue;
            }
            if self.chunks.len() == MAX_DOCUMENT_CHUNKS {
                return Err(too_many_chunks());
            }
            self.chunks.push(DocumentChunk {
                range: offset + range.start..offset + range.end,
                language,
                voice,
            });
        }
        if self.passages == 0 {
            self.text = text;
        } else {
            self.text.push_str(&text);
        }
        self.passages += 1;
        let summary = normalized.trace.summary();
        self.normalization.change_count += summary.change_count;
        self.normalization.rules.extend(summary.rules);
        self.normalization.rules.sort_unstable();
        self.normalization.rules.dedup();
        Ok(())
    }

    /// The resident protocol prepares supplied text. Plain verbatim preparation
    /// must preserve every chunk byte before we can reuse it for a prepared document.
    /// Literal pronunciation replacements can deliberately contain decomposed Unicode.
    fn resident_preserves_text(&self) -> Result<bool, FttsError> {
        let options = NormalizationOptions::default();
        for part in &self.chunks {
            let chunk = &self.text[part.range.clone()];
            if preview_normalized_text(chunk, &options)? != chunk {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn voice_counts(&self) -> BTreeMap<Option<&'a str>, usize> {
        let mut counts = BTreeMap::new();
        for chunk in &self.chunks {
            *counts.entry(chunk.voice).or_default() += 1;
        }
        counts
    }

    fn load_voices(
        &self,
        bundle: &synth::ModelBundle,
        default: Option<&Path>,
        environment: &Environment,
        cancel: &CancelState,
    ) -> Result<BTreeMap<Option<&'a str>, (PathBuf, synth::VoiceConditioning)>, FttsError> {
        self.voice_counts()
            .into_keys()
            .map(|preset| {
                let budget = enrollment_budget::EnrollmentBudget::new(
                    enrollment_budget::configured(environment),
                    cancel,
                );
                budget.run(|| {
                    let path = match preset {
                        Some(name) => match self.bindings.get(name) {
                            Some(&path) => {
                                resolve_existing_file(path, &format!("--cast {name} source"))?;
                                path.to_owned()
                            }
                            None => preset_voice_path(name)?,
                        },
                        None => match resolve_requested_voice(default, environment)?
                            .map(PathBuf::from)
                            .or_else(|| {
                                ["default.ftvoice", "default.spk"]
                                    .iter()
                                    .map(|name| bundle.root.join(name))
                                    .find(|path| path.is_file())
                            }) {
                            Some(path) => path,
                            None => preset_voice_path(DEFAULT_PRESET_VOICE)?,
                        },
                    };
                    let mut report = None;
                    let denoise = bundle.root.join(synth::DENOISE_ARTIFACT_RELPATH).is_file();
                    let conditioning = synth::say_voice_conditioning_with_checkpoint(
                        bundle,
                        &path,
                        denoise.then_some(&mut report),
                        &|| budget.engine_checkpoint(),
                    )?;
                    Ok((preset, (path, conditioning)))
                })
            })
            .collect()
    }

    fn description(&self) -> Value {
        let mut languages = BTreeMap::new();
        let voices: BTreeMap<_, _> = self
            .voice_counts()
            .into_iter()
            .map(|(preset, count)| (preset.unwrap_or("default"), count))
            .collect();
        for chunk in &self.chunks {
            *languages.entry(chunk.language.as_str()).or_insert(0usize) += 1;
        }
        json!({
            "format": match self.format { DocumentFormat::Text => "text", DocumentFormat::Jsonl => "jsonl" },
            "passages": self.passages,
            "voice_chunk_counts": voices,
            "language_chunk_counts": languages,
            "chunks": self.chunks.len(),
            "chunk_characters": self.chunk_characters,
            "text_bytes": self.text.len(),
            "text_characters": self.text.chars().count(),
            "normalization": "once before segmentation",
            "conditioning": "independent utterances; shared model, voice selected per passage",
            "seed_policy": "same requested seed for each chunk",
        })
    }

    fn preflight(&self, settings: &EffectiveSettings) -> Result<Value, FttsError> {
        let mut largest_peak = 0;
        let mut largest_frames = 0;
        // Keep only maxima, never a document-sized array of admission receipts.
        for (index, chunk) in self.chunks.iter().enumerate() {
            let plan = admission_plan(&self.text[chunk.range.clone()], settings)
                .map_err(|error| error.with_detail(&format!("document chunk {}", index + 1)))?;
            largest_peak = largest_peak.max(plan["predicted_peak_bytes"].as_u64().unwrap_or(0));
            largest_frames = largest_frames.max(plan["predicted_max_frames"].as_u64().unwrap_or(0));
        }
        Ok(json!({
            "status": "accepted",
            "scope": "estimated per-chunk preflight; actual tokenization and voice-conditioned admission remain authoritative",
            "peak_chunk_bytes": largest_peak,
            "max_chunk_frames": largest_frames,
            "document": self.description(),
        }))
    }
}

/// Uses the same event catalogue and output conversion as ordinary `say`.
pub(super) fn run(
    cli: &Cli,
    args: &SayArgs,
    environment: &Environment,
    stdin: &mut dyn Read,
    run: &robot::RunContext,
    output: SayEventOutput<'_>,
    emit: &mut dyn FnMut(&Value) -> Result<(), FttsError>,
) -> Result<(), FttsError> {
    let settings = EffectiveSettings::resolve(cli, environment)?;
    let normalization = normalization_for_text(
        settings.normalize.into(),
        &args.pronounce,
        args.text_locale.as_deref(),
    )?;
    let requested_output = args.output.as_ref().or(args.output_positional.as_ref());
    let plan = requested_output
        .map(|path| OutputPlan::for_path_and_format(path, args.format))
        .transpose()?;
    let format = plan
        .as_ref()
        .map_or_else(|| args.format.unwrap_or_default(), OutputPlan::audio_format);
    let raw = args.stream == Some(StreamMode::Raw);

    let mut start = run.event(robot::EventType::RunStart);
    start.insert("command".into(), json!("say"));
    start.insert("profile".into(), json!(settings.profile.as_str()));
    start.insert(
        "packet_frames".into(),
        json!(settings.packet_frames.as_str()),
    );
    start.insert("math_mode".into(), json!(settings.math_mode.as_str()));
    start.insert("stateless".into(), json!(true));
    start.insert("seed".into(), json!(cli.seed));
    start.insert("model".into(), json!(args.model));
    start.insert("voice".into(), json!(args.voice));
    emit(&Value::Object(start))?;

    if let Some(path) = &args.subtitles {
        validate_subtitle_path(path)?;
    }
    let mut seq = 0;
    emit_stage(run, emit, "document_prepare", "begin", &mut seq)?;
    let text = read_text(args, stdin)?;
    let document = Document::from_input_with_cast(
        &text,
        &normalization,
        args.chunk_characters
            .map_or(ftts_core::document::DEFAULT_CHUNK_CHARACTERS, |count| {
                count as usize
            }),
        args.document.expect("document mode selected by caller"),
        args.language,
        &args.cast,
    )?;
    drop(text);
    let admission = document.preflight(&settings)?;
    if args.check {
        for name in document.voice_counts().keys().flatten() {
            if let Some(path) = document.bindings.get(name) {
                resolve_existing_file(path, &format!("--cast {name} source"))?;
            }
        }
    }
    let model = resolve_model(args.model.as_deref(), environment)?;
    let voice = if args.check && document.chunks.iter().any(|chunk| chunk.voice.is_none()) {
        resolve_requested_voice(args.voice.as_deref(), environment)?
    } else {
        None
    };
    emit_stage(run, emit, "document_prepare", "end", &mut seq)?;

    let mut prepared = run.event(robot::EventType::TextPrepared);
    prepared.insert("normalize".into(), json!(settings.normalize.as_str()));
    prepared.insert(
        "unicode_version".into(),
        json!(ftts_model_qwen::tokenizer::unicode_version()),
    );
    prepared.insert("char_count".into(), json!(document.text.chars().count()));
    prepared.insert("trace_requested".into(), json!(cli.trace.is_some()));
    emit(&Value::Object(prepared))?;
    if args.check {
        emit(&json!({
            "schema_version": ROBOT_SCHEMA_VERSION, "event": "check_complete",
            "run_id": run.run_id(), "model": model, "voice": voice,
            "profile": settings.profile.as_str(), "packet_frames": settings.packet_frames.as_str(),
            "math_mode": settings.math_mode.as_str(), "voice_pack": settings.voice_pack.as_str(),
            "normalize": settings.normalize.as_str(), "seed": cli.seed,
            "normalization_trace_requested": cli.trace.is_some(),
            "trace": cli.trace, "output": requested_output, "admission": admission,
        }))?;
        emit_complete(run, emit, None, 0, 0, format)?;
        return Ok(());
    }

    if plan.is_none() && !raw {
        return Err(FttsError::Usage(
            "document narration needs -o PATH or --stream raw".into(),
        ));
    }

    // Resolve every used voice before opening an output that may replace existing audio.
    // Each voice keeps one budget from path selection through completed preparation.
    checkpoint(output.cancel)?;
    emit_stage(run, emit, "load", "begin", &mut seq)?;
    let bundle = synth::ModelBundle::resolve(Path::new(&model))?;
    let voices =
        document.load_voices(&bundle, args.voice.as_deref(), environment, output.cancel)?;
    checkpoint(output.cancel)?;

    let mut audio = match (&plan, raw, format) {
        (Some(plan), false, talk::TalkAudioFormat::Mulaw8Khz) => {
            AudioOutput::mulaw_file(&plan.wav_path)?
        }
        (Some(plan), false, _) => AudioOutput::wav(&plan.wav_path)?,
        (None, true, talk::TalkAudioFormat::Mulaw8Khz) => AudioOutput::raw_mulaw(),
        (None, true, _) => AudioOutput::raw(),
        (None, false, _) => unreachable!("the output destination was checked before voice loading"),
        (Some(_), true, _) => unreachable!("clap enforces the output conflict"),
    };

    // Every error after output creation passes through partial finalization. A failed middle
    // chunk never starts later chunks or produces a successful document completion receipt.
    let mut cue_ends = args
        .subtitles
        .as_ref()
        .map(|_| Vec::with_capacity(document.chunks.len()));
    let mut source_samples = 0_u64;
    let rendered = (|| {
        checkpoint(output.cancel)?;
        let trace = cli
            .trace
            .as_deref()
            .map(|directory| {
                let (path, conditioning) = &voices[&document.chunks[0].voice];
                let mut trace = provenance::GenerationTrace::prepare(
                    directory,
                    run.run_id(),
                    cli.seed,
                    &bundle,
                    path,
                    conditioning,
                )?
                .with_document(document.description(), settings.normalize.as_str());
                if voices.len() > 1 {
                    trace.record_cast(
                        voices.iter().map(|(name, (path, voice))| {
                            (name.unwrap_or("default"), path.as_path(), voice)
                        }),
                        document
                            .chunks
                            .iter()
                            .map(|chunk| chunk.voice.unwrap_or("default")),
                    )?;
                }
                Ok::<_, FttsError>(trace)
            })
            .transpose()?;
        checkpoint(output.cancel)?;
        let mut use_resident = resident::enabled(args.no_resident)
            && trace.is_none()
            && bundle.uses_directory_default()
            && document.resident_preserves_text()?;
        let load_inline = || {
            checkpoint(output.cancel)?;
            let loaded = if output.human_progress && !args.robot && !raw {
                synth::LoadedModel::load_with_human_progress_and_checkpoint(&bundle, &|| {
                    output.cancel.engine_checkpoint()
                })?
            } else {
                synth::LoadedModel::load_with_checkpoint(&bundle, &|| {
                    output.cancel.engine_checkpoint()
                })?
            };
            let engine = ftts_core::TtsEngine::from_process_environment()
                .map_err(|error| FttsError::Generic(format!("cannot start the engine: {error}")))?;
            Ok::<_, FttsError>((loaded, engine))
        };
        // Once a resident miss requires a local model, keep that owner for all
        // remaining chunks. A later daemon restart cannot cause another load.
        let mut inline = if use_resident {
            None
        } else {
            Some(load_inline()?)
        };
        let mut resident_served = 0;
        let mut resident_attempted = 0;
        emit_stage(run, emit, "load", "end", &mut seq)?;
        emit_stage(run, emit, "synthesis", "begin", &mut seq)?;
        let summary = stream_chunks(
            &document,
            output.cancel,
            |(text, language, preset), sink, observer, interrupted| {
                let (_, conditioning) = &voices[&preset];
                // Lexicon expansion already ran on the complete document. Literal spoken
                // replacements must bypass even NFC at this already-normalized boundary.
                let request = SynthesisRequest::new(text)
                    .with_language(language)
                    .with_normalization_options(NormalizationOptions {
                        mode: settings.normalize.into(),
                        ..NormalizationOptions::default()
                    })
                    .with_normalization_trace(cli.trace.is_some());
                if use_resident {
                    resident_attempted += 1;
                    let mut frames = 0;
                    let result = resident::try_synthesize_with_reference(
                        &bundle,
                        &resident::WireRequest {
                            language: request.language,
                            text: &request.text,
                            normalize: "verbatim",
                            text_locale: None,
                            trace: false,
                            speaker: conditioning.embedding(),
                            seed: cli.seed.unwrap_or(0),
                        },
                        &[],
                        match conditioning {
                            synth::VoiceConditioning::Icl {
                                transcript,
                                codec_codes,
                                ..
                            } => Some((transcript.as_str(), codec_codes.as_slice())),
                            synth::VoiceConditioning::XVector(_) => None,
                        },
                        Some(resident::StreamOutput {
                            packet_frames: settings.packet_frames.frames_per_packet(),
                            deliver: &mut |pcm, count| {
                                sink.deliver(pcm, usize::from(count))?;
                                frames += u64::from(count);
                                observer.on_event(ftts_core::SynthesisEvent::FrameProgress {
                                    frame: frames,
                                });
                                Ok(())
                            },
                        }),
                        interrupted,
                    )?;
                    checkpoint(output.cancel)?;
                    if let Some(audio) = result {
                        resident_served += 1;
                        return Ok(audio);
                    }
                    use_resident = false;
                    inline = Some(load_inline()?);
                }
                let (loaded, engine) = inline.as_ref().expect("an inline route owns its model");
                synth::synthesize_normalized(
                    loaded,
                    engine,
                    &request,
                    conditioning,
                    cli.seed.unwrap_or(0),
                    &output.cancel.token,
                    observer,
                    usize::from(settings.packet_frames.frames_per_packet()),
                    Some(sink),
                )
            },
            |message| match message {
                Message::Begin(index, accepted) => {
                    emit_stage(
                        run,
                        emit,
                        &chunk_stage(index, document.chunks.len()),
                        "begin",
                        &mut seq,
                    )?;
                    accepted.send(()).map_err(|_| {
                        FttsError::Generic(
                            "document producer stopped before chunk admission".into(),
                        )
                    })
                }
                Message::Packet(pcm, frames) => {
                    audio.deliver_live(
                        &pcm,
                        u8::try_from(frames).unwrap_or(u8::MAX),
                        AudioDelivery {
                            raw: output.raw_audio,
                            run,
                            emit,
                            seq: &mut seq,
                            cancel: output.cancel,
                        },
                    )?;
                    source_samples += pcm.len() as u64;
                    Ok(())
                }
                Message::End(index, accepted) => {
                    // The existing utterance-tail rule must run at every independent EOS,
                    // otherwise the intermediate utterances retain their end-noise bursts.
                    let end = finish_chunk_output(&mut audio, source_samples)?;
                    if let Some(ends) = &mut cue_ends {
                        ends.push(end);
                    }
                    emit_stage(
                        run,
                        emit,
                        &chunk_stage(index, document.chunks.len()),
                        "end",
                        &mut seq,
                    )?;
                    accepted.send(()).map_err(|_| {
                        FttsError::Generic(
                            "document producer stopped before chunk acknowledgement".into(),
                        )
                    })
                }
                Message::Progress(frame) => {
                    let mut event = run.event(robot::EventType::Frame);
                    event.insert("index".into(), json!(frame));
                    event.insert("total_estimate".into(), Value::Null);
                    event.insert("elapsed_ms".into(), json!(run.elapsed_ms()));
                    emit(&Value::Object(event))
                }
            },
        )?;
        for (observed, name) in [
            (resident_served > 0, "resident-hit"),
            (resident_attempted > resident_served, "resident-miss"),
        ] {
            if observed {
                emit_stage(run, emit, name, "begin", &mut seq)?;
                emit_stage(run, emit, name, "end", &mut seq)?;
            }
        }
        checkpoint(output.cancel)?;
        emit_stage(run, emit, "synthesis", "end", &mut seq)?;
        audio.finish_live(AudioDelivery {
            raw: output.raw_audio,
            run,
            emit,
            seq: &mut seq,
            cancel: output.cancel,
        })?;
        Ok((summary, trace))
    })();
    let (mut summary, trace) = match rendered {
        Ok(result) if !output.cancel.was_tripped() => result,
        _ if output.cancel.was_tripped() => {
            return Err(cancelled_run_disposition(audio, plan.as_ref()));
        }
        Err(error) => return Err(finalize_partial_on_failure(audio, plan.as_ref(), error)),
        Ok(_) => unreachable!("untripped success handled above"),
    };
    summary.normalization = cli.trace.as_ref().map(|_| document.normalization.clone());
    let streamed_bytes = audio.byte_offset();
    let sample_rate = audio.sample_rate_hz();
    let mulaw = audio.is_mulaw();
    if streamed_bytes == 0 {
        emit_stage(run, emit, "output", "begin", &mut seq)?;
    }
    let samples = audio.finish_recording(true)?;
    checkpoint(output.cancel).map_err(|error| match &plan {
        Some(plan) => error.with_detail(&plan.partial_location()),
        None => error,
    })?;
    if let Some(plan) = &plan {
        plan.finalize(output.cancel)?;
    }
    checkpoint(output.cancel)?;
    if let (Some(path), Some(ends)) = (&args.subtitles, cue_ends) {
        publish_subtitles(path, &document, &ends, &|| checkpoint(output.cancel))?;
    }
    emit_stage(run, emit, "output", "end", &mut seq)?;
    if let Some(trace) = trace {
        if mulaw {
            trace.finish_encoded(&summary, samples, "mulaw-8khz", sample_rate)?;
        } else {
            trace.finish(&summary, samples)?;
        }
    }
    let bytes = if raw || mulaw {
        streamed_bytes
    } else {
        samples * 2
    };
    checkpoint(output.cancel)?;
    emit_complete(run, emit, Some(&summary), samples, bytes, format)
}

fn checkpoint(cancel: &CancelState) -> Result<(), FttsError> {
    if cancel.was_tripped() {
        Err(FttsError::Cancelled("document narration cancelled".into()))
    } else {
        Ok(())
    }
}

fn chunk_stage(index: usize, total: usize) -> String {
    format!("document_chunk_{}/{total}", index + 1)
}

/// Physical PCM endpoint on the 24 kHz source clock. Raw streams preserve every
/// source sample. A WAV (including an encoder's staging WAV) trims each tail.
fn finish_chunk_output(audio: &mut AudioOutput, source_samples: u64) -> Result<u64, FttsError> {
    if let AudioSink::Wav(writer) = &mut audio.sink {
        return writer
            .finish_utterance()
            .map(|n| n as u64)
            .map_err(output_error);
    }
    Ok(source_samples)
}

fn validate_subtitle_path(path: &Path) -> Result<(), FttsError> {
    if !path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("srt"))
    {
        return Err(FttsError::Usage(
            "--subtitles expects an .srt output path".into(),
        ));
    }
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        && !parent.is_dir()
    {
        return Err(FttsError::Input(format!(
            "subtitle output directory {} is unavailable",
            parent.display()
        )));
    }
    match std::fs::symlink_metadata(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Ok(_) => Err(FttsError::Input(format!(
            "subtitle output {} already exists",
            path.display()
        ))),
        Err(error) => Err(FttsError::Input(format!(
            "cannot inspect subtitle output {}: {error}",
            path.display()
        ))),
    }
}

fn publish_subtitles(
    path: &Path,
    document: &Document<'_>,
    ends: &[u64],
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
) -> Result<(), FttsError> {
    let subtitles = render_subtitles(document, ends);
    let staged = stage_output(path, subtitles.as_bytes(), "subtitles")?;
    checkpoint()?;
    std::fs::hard_link(&staged.path, path).map_err(|error| {
        FttsError::Input(format!(
            "cannot publish subtitles {}: {error}",
            path.display()
        ))
    })
}

fn render_subtitles(document: &Document<'_>, ends: &[u64]) -> String {
    use std::fmt::Write;
    fn timestamp(ms: u64) -> String {
        format!(
            "{:02}:{:02}:{:02},{:03}",
            ms / 3_600_000,
            ms / 60_000 % 60,
            ms / 1_000 % 60,
            ms % 1_000
        )
    }

    let mut srt = String::new();
    let mut start = 0;
    let mut number = 0;
    for (chunk, &end) in document.chunks.iter().zip(ends) {
        let end = end * 1_000 / u64::from(ftts_core::audio::SAMPLE_RATE_HZ);
        if start < end {
            number += 1;
            let text = &document.text[chunk.range.clone()];
            let _ = writeln!(srt, "{number}\n{} --> {}", timestamp(start), timestamp(end));
            // Preserve a single subtitle block even when the source has blank lines.
            for (index, word) in text.split_whitespace().enumerate() {
                if index != 0 {
                    srt.push(' ');
                }
                for ch in word.chars() {
                    match ch {
                        '&' => srt.push_str("&amp;"),
                        '<' => srt.push_str("&lt;"),
                        '>' => srt.push_str("&gt;"),
                        other => srt.push(other),
                    }
                }
            }
            srt.push_str("\n\n");
        }
        start = end;
    }
    srt
}

enum Message {
    Begin(usize, SyncSender<()>),
    Packet(Vec<f32>, usize),
    End(usize, SyncSender<()>),
    Progress(u64),
}

struct ChannelSink(SyncSender<Message>);

impl synth::PcmPacketSink for ChannelSink {
    fn retain_pcm(&self) -> bool {
        false
    }

    fn deliver(&mut self, samples: &[f32], frames: usize) -> Result<(), FttsError> {
        send(&self.0, Message::Packet(samples.to_vec(), frames))
    }
}

fn send(sender: &SyncSender<Message>, message: Message) -> Result<(), FttsError> {
    sender.send(message).map_err(|_| {
        FttsError::Generic("document output stopped accepting audio or progress".into())
    })
}

fn stream_chunks<'a>(
    document: &Document<'a>,
    cancel: &CancelState,
    mut synthesize: impl FnMut(
        (&str, SynthesisLanguage, Option<&'a str>),
        &mut dyn synth::PcmPacketSink,
        &dyn ftts_core::SynthesisObserver,
        &dyn Fn() -> bool,
    ) -> Result<synth::SynthesizedAudio, FttsError>
    + Send,
    consume: impl FnMut(Message) -> Result<(), FttsError>,
) -> Result<synth::SynthesizedAudio, FttsError> {
    let (tx, rx) = mpsc::sync_channel(QUEUED_PACKETS);
    let output_stopped = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let stopped = &output_stopped;
        let producer = scope.spawn(move || {
            let interrupted = || cancel.was_tripped() || stopped.load(Ordering::Acquire);
            let mut summary: Option<synth::SynthesizedAudio> = None;
            for (index, chunk) in document.chunks.iter().enumerate() {
                checkpoint(cancel)?;
                let (accepted, acknowledgement) = mpsc::sync_channel(1);
                send(&tx, Message::Begin(index, accepted))?;
                acknowledgement.recv().map_err(|_| FttsError::Generic(
                    "document output failed before chunk admission".into(),
                ))?;
                checkpoint(cancel)?;
                let base = summary.as_ref().map_or(0, |audio| audio.frames);
                let last_progress = std::sync::Mutex::new(None::<std::time::Instant>);
                let observer = |event| {
                    if let ftts_core::SynthesisEvent::FrameProgress { frame } = event
                        && let Ok(mut last) = last_progress.lock()
                        && last.is_none_or(|at| at.elapsed() >= std::time::Duration::from_secs(1))
                    {
                        *last = Some(std::time::Instant::now());
                        let _ = tx.try_send(Message::Progress(base + frame));
                    }
                };
                let mut sink = ChannelSink(tx.clone());
                let audio = synthesize((&document.text[chunk.range.clone()], chunk.language, chunk.voice), &mut sink, &observer, &interrupted)
                    .map_err(|error| error.with_detail(&format!("document chunk {} of {}", index + 1, document.chunks.len())))?;
                checkpoint(cancel)?;
                if !audio.stop_reason.is_clean_completion() {
                    return Err(FttsError::BudgetTimeout(format!(
                        "document chunk {} of {} ended with {} after {} frames (limit {}); later chunks were not synthesized; reduce --chunk-chars or adjust the generation budget",
                        index + 1, document.chunks.len(), audio.stop_reason, audio.frames, audio.frame_limit,
                    )));
                }
                // Acknowledgement binds successful synthesis to successful delivery and
                // per-utterance tail finalization. An output failure drops this sender,
                // unblocking the producer without starting another chunk.
                let (accepted, acknowledgement) = mpsc::sync_channel(1);
                send(&tx, Message::End(index, accepted))?;
                acknowledgement.recv().map_err(|_| FttsError::Generic(
                    "document output failed before chunk acknowledgement".into(),
                ))?;
                match &mut summary {
                    None => summary = Some(audio),
                    Some(summary) => {
                        summary.frames += audio.frames;
                        summary.frame_limit += audio.frame_limit;
                        summary.prepared_token_count += audio.prepared_token_count;
                    }
                }
            }
            summary.ok_or_else(|| FttsError::Input("document has no speakable chunks".into()))
        });
        // Dropping the receiver on any output error wakes every blocked send before join.
        let delivered = consume_live_output(rx, || cancel.was_tripped(), consume);
        // The resident may already be waiting for its next packet rather than sending
        // into the closed channel. Wake that socket poll too, without turning the
        // original output failure into a user-cancellation exit.
        if delivered.is_err() {
            output_stopped.store(true, Ordering::Release);
        }
        let produced = producer.join().unwrap_or_else(|_| {
            Err(FttsError::Generic(
                "document synthesis thread panicked".into(),
            ))
        });
        delivered.and(produced)
    })
}

fn emit_complete(
    run: &robot::RunContext,
    emit: &mut dyn FnMut(&Value) -> Result<(), FttsError>,
    summary: Option<&synth::SynthesizedAudio>,
    samples: u64,
    bytes: u64,
    format: talk::TalkAudioFormat,
) -> Result<(), FttsError> {
    let rate = if format == talk::TalkAudioFormat::Mulaw8Khz {
        MULAW_SAMPLE_RATE_HZ
    } else {
        ftts_core::audio::SAMPLE_RATE_HZ
    };
    let mut event = run.event(robot::EventType::RunComplete);
    event.insert("exit_code".into(), json!(0));
    event.insert("elapsed_ms".into(), json!(run.elapsed_ms()));
    event.insert(
        "frames".into(),
        json!(summary.map_or(0, |audio| audio.frames)),
    );
    event.insert("audio_bytes".into(), json!(bytes));
    event.insert("samples".into(), json!(samples));
    event.insert(
        "duration_ms".into(),
        json!(samples * 1000 / u64::from(rate)),
    );
    if let Some(summary) = summary {
        event.insert(
            "prepared_token_count".into(),
            json!(summary.prepared_token_count),
        );
        if let Some(ttfa) = summary.ttfa_audible.or(summary.ttfa) {
            event.insert(
                "ttfa_ms".into(),
                json!(u64::try_from(ttfa.as_millis()).unwrap_or(u64::MAX)),
            );
        }
    }
    if format == talk::TalkAudioFormat::Mulaw8Khz {
        event.insert("format".into(), json!("mulaw-8khz"));
        event.insert("sample_rate_hz".into(), json!(rate));
    }
    emit(&Value::Object(event))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ftts_core::admission::StopReason;
    use std::time::Duration;

    fn fake_audio(frames: u64, tokens: usize, stop_reason: StopReason) -> synth::SynthesizedAudio {
        synth::SynthesizedAudio {
            language: SynthesisLanguage::English,
            stop_reason,
            frame_limit: frames + 16,
            utterance_start: ftts_core::UtteranceStart::Fresh,
            normalization: None,
            seed: 37,
            sampling_mode: ftts_model_qwen::sampler::SamplingMode::CanonicalGreedy,
            frames,
            prepared_token_count: tokens,
            pcm: Vec::new(),
            ttfa: Some(Duration::from_millis(11)),
            ttfa_audible: Some(Duration::from_millis(13)),
        }
    }

    /// A broken channel/acknowledgement must fail this test rather than hang the
    /// workspace gate. On timeout the detached worker is intentionally not joined.
    fn bounded<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
        let (done, result) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let _ = done.send(work());
        });
        let value = result
            .recv_timeout(Duration::from_secs(10))
            .expect("document producer or chunk acknowledgement did not terminate");
        worker.join().expect("document test worker panicked");
        value
    }

    fn document() -> Document<'static> {
        Document::prepare("abcdef", &NormalizationOptions::default(), 2).unwrap()
    }

    #[test]
    fn streams_indexed_chunks_in_order_with_cumulative_counts_and_no_retained_pcm() {
        let (result, inputs, phases, packets, progress) = bounded(|| {
            let document = document();
            let cancel = CancelState::new();
            let mut inputs = Vec::new();
            let mut phases = Vec::new();
            let mut packets = Vec::new();
            let mut progress = Vec::new();
            let result = stream_chunks(
                &document,
                &cancel,
                |(text, _, _), sink, observer, _| {
                    assert!(
                        !sink.retain_pcm(),
                        "the complete document must never be retained"
                    );
                    inputs.push(text.to_owned());
                    let frames = inputs.len();
                    let samples =
                        vec![frames as f32 / 4.0; frames * ftts_core::audio::SAMPLES_PER_FRAME];
                    sink.deliver(&samples, frames)?;
                    observer.on_event(ftts_core::SynthesisEvent::FrameProgress {
                        frame: frames as u64 - 1,
                    });
                    Ok(fake_audio(
                        frames as u64,
                        text.len(),
                        StopReason::EndOfSpeech,
                    ))
                },
                |message| {
                    match message {
                        Message::Begin(index, accepted) => {
                            phases.push(("begin", index));
                            accepted.send(()).expect("producer awaits chunk admission");
                        }
                        Message::Packet(samples, frames) => packets.push((samples, frames)),
                        Message::End(index, accepted) => {
                            phases.push(("end", index));
                            accepted
                                .send(())
                                .expect("live producer awaits acknowledgement");
                        }
                        Message::Progress(frame) => progress.push(frame),
                    }
                    Ok(())
                },
            );
            (result, inputs, phases, packets, progress)
        });
        let result = result.unwrap();
        assert_eq!(inputs, ["ab", "cd", "ef"]);
        assert_eq!(
            phases,
            [
                ("begin", 0),
                ("end", 0),
                ("begin", 1),
                ("end", 1),
                ("begin", 2),
                ("end", 2)
            ]
        );
        assert_eq!(progress, [0, 2, 5]);
        assert_eq!(result.frames, 6);
        assert_eq!(result.frame_limit, 54);
        assert_eq!(result.prepared_token_count, 6);
        assert!(result.pcm.is_empty());
        assert_eq!(packets.len(), 3);
        for (index, (samples, frames)) in packets.iter().enumerate() {
            assert_eq!(*frames, index + 1);
            assert_eq!(samples.len(), *frames * ftts_core::audio::SAMPLES_PER_FRAME);
            assert!(samples.iter().all(|sample| *sample == *frames as f32 / 4.0));
        }
    }

    #[test]
    fn trimmed_document_chunks_keep_logical_offsets_and_report_physical_file_size() {
        let path = std::env::temp_dir().join(format!(
            "ftts-document-offsets-{}-{}.wav",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        let file = fs::File::create_new(&path).unwrap();
        let writer =
            ftts_core::audio::WavWriter::new_trimming_tail(file, ftts_core::audio::SAMPLE_RATE_HZ)
                .unwrap();
        let mut audio = AudioOutput {
            sink: AudioSink::Wav(Box::new(writer)),
            ..AudioOutput::none()
        };
        let mut pcm: Vec<_> = (0..24_000)
            .map(|index| 0.6 * (index as f32 * std::f32::consts::TAU * 200.0 / 24_000.0).sin())
            .collect();
        pcm.extend((0..2_400).map(|index| if index % 2 == 0 { 0.02 } else { -0.02 }));
        pcm.extend(std::iter::repeat_n(1.0e-6, 2_400));
        let mut logical_bytes = 0;
        let mut ends = Vec::new();
        for _ in 0..2 {
            for packet in pcm.chunks(ftts_core::audio::SAMPLES_PER_FRAME) {
                let event = audio
                    .write_packet(packet, &mut io::sink(), "document-offsets", 1)
                    .unwrap();
                assert_eq!(event["byte_offset"], logical_bytes);
                assert_eq!(event["bytes"], packet.len() * 2);
                assert!(robot::validate_event(&event).is_empty(), "{event}");
                logical_bytes += (packet.len() * 2) as u64;
            }
            ends.push(finish_chunk_output(&mut audio, logical_bytes / 2).unwrap());
            assert_eq!(audio.byte_offset(), logical_bytes);
            assert_eq!(audio.samples_written, logical_bytes / 2);
        }
        let samples = audio.finish_recording(true).unwrap();
        assert_eq!(samples, 2 * (pcm.len() as u64 - 2_400));
        assert_eq!(ends, [samples / 2, samples]);
        let document = Document::from_input(
            "{\"text\":\"Bonjour!\",\"language\":\"fr\"}\n{\"text\":\"Hello!\"}",
            &NormalizationOptions::default(),
            32,
            DocumentFormat::Jsonl,
            SynthesisLanguage::English,
        )
        .unwrap();
        assert_eq!(
            render_subtitles(&document, &ends),
            concat!(
                "1\n00:00:00,000 --> 00:00:01,100\nBonjour!\n\n",
                "2\n00:00:01,100 --> 00:00:02,200\nHello!\n\n",
            )
        );
        assert!(
            samples * 2 < logical_bytes,
            "the fixture must actually trim both tails"
        );
        let bytes = fs::read(&path).unwrap();
        let declared = u32::from_le_bytes(bytes[40..44].try_into().unwrap());
        assert_eq!(u64::from(declared), samples * 2);
        assert_eq!(bytes.len() as u64, 44 + samples * 2);
    }

    #[test]
    fn failed_or_truncated_middle_chunk_preserves_delivered_prefix_and_stops_later_work() {
        for truncated in [false, true] {
            let (result, inputs, completed, packets) = bounded(move || {
                let document = document();
                let cancel = CancelState::new();
                let mut inputs = Vec::new();
                let mut completed = Vec::new();
                let mut packets = 0;
                let result = stream_chunks(
                    &document,
                    &cancel,
                    |(text, _, _), sink, _, _| {
                        inputs.push(text.to_owned());
                        sink.deliver(&[0.25; ftts_core::audio::SAMPLES_PER_FRAME], 1)?;
                        if inputs.len() == 2 && !truncated {
                            return Err(FttsError::Generic("synthetic model failure".into()));
                        }
                        let reason = if inputs.len() == 2 {
                            StopReason::FrameCapReached
                        } else {
                            StopReason::EndOfSpeech
                        };
                        Ok(fake_audio(1, text.len(), reason))
                    },
                    |message| {
                        match message {
                            Message::Packet(_, _) => packets += 1,
                            Message::End(index, accepted) => {
                                completed.push(index);
                                accepted.send(()).unwrap();
                            }
                            Message::Begin(_, accepted) => {
                                accepted.send(()).unwrap();
                            }
                            Message::Progress(_) => {}
                        }
                        Ok(())
                    },
                );
                (result, inputs, completed, packets)
            });
            let error = result.err().expect("expected a document failure");
            assert!(
                error.to_string().contains("document chunk 2 of 3"),
                "{error}"
            );
            assert_eq!(inputs, ["ab", "cd"]);
            assert_eq!(
                completed,
                [0],
                "a failed chunk has no successful End acknowledgement"
            );
            assert_eq!(
                packets, 2,
                "already delivered PCM is retained before the failure"
            );
            if truncated {
                assert!(matches!(error, FttsError::BudgetTimeout(_)));
            } else {
                assert!(error.to_string().contains("synthetic model failure"));
            }
        }
    }

    #[test]
    fn rejecting_chunk_begin_stops_before_model_work_and_preserves_output_failure() {
        for timed_out in [false, true] {
            let (result, calls, tripped) = bounded(move || {
                let document = document();
                let cancel = CancelState::new();
                let mut calls = 0;
                let result = stream_chunks(
                    &document,
                    &cancel,
                    |_text, _sink, _, _| {
                        calls += 1;
                        Ok(fake_audio(1, 2, StopReason::EndOfSpeech))
                    },
                    |message| match message {
                        Message::Begin(index, _accepted) => {
                            assert_eq!(index, 0);
                            if timed_out {
                                Err(FttsError::BudgetTimeout("synthetic output stall".into()))
                            } else {
                                Err(FttsError::Generic("synthetic begin sink failure".into()))
                            }
                        }
                        _ => panic!("no model messages may precede a Begin acknowledgement"),
                    },
                );
                (result, calls, cancel.was_tripped())
            });
            assert_eq!(
                calls, 0,
                "an abandoned begin receipt must not start prefill"
            );
            assert!(
                !tripped,
                "output failure must not become signal cancellation"
            );
            let error = result.err().expect("expected a document failure");
            if timed_out {
                assert!(matches!(error, FttsError::BudgetTimeout(_)));
                assert!(error.to_string().contains("synthetic output stall"));
            } else {
                assert!(matches!(error, FttsError::Generic(_)));
                assert!(error.to_string().contains("synthetic begin sink failure"));
            }
        }
    }

    #[test]
    fn rejecting_chunk_end_releases_the_ack_waiter_and_never_starts_the_next_chunk() {
        let (result, inputs, packets) = bounded(|| {
            let document = document();
            let cancel = CancelState::new();
            let mut inputs = Vec::new();
            let mut packets = 0;
            let result = stream_chunks(
                &document,
                &cancel,
                |(text, _, _), sink, _, _| {
                    inputs.push(text.to_owned());
                    sink.deliver(&[0.5; ftts_core::audio::SAMPLES_PER_FRAME], 1)?;
                    Ok(fake_audio(1, text.len(), StopReason::EndOfSpeech))
                },
                |message| match message {
                    Message::End(index, _accepted) => {
                        assert_eq!(index, 0);
                        Err(FttsError::Generic(
                            "synthetic chunk-end sink failure".into(),
                        ))
                    }
                    Message::Packet(_, _) => {
                        packets += 1;
                        Ok(())
                    }
                    Message::Begin(_, accepted) => {
                        accepted.send(()).unwrap();
                        Ok(())
                    }
                    Message::Progress(_) => Ok(()),
                },
            );
            (result, inputs, packets)
        });
        assert_eq!(inputs, ["ab"]);
        assert_eq!(packets, 1);
        assert!(
            result
                .err()
                .expect("expected a document failure")
                .to_string()
                .contains("synthetic chunk-end sink failure")
        );
    }

    #[test]
    fn rejecting_a_packet_drops_queued_acknowledgements_and_preserves_the_sink_error() {
        let (result, inputs) = bounded(|| {
            let document = document();
            let cancel = CancelState::new();
            let mut inputs = Vec::new();
            let result = stream_chunks(
                &document,
                &cancel,
                |(text, _, _), sink, _, _| {
                    inputs.push(text.to_owned());
                    sink.deliver(&[0.5; ftts_core::audio::SAMPLES_PER_FRAME], 1)?;
                    Ok(fake_audio(1, text.len(), StopReason::EndOfSpeech))
                },
                |message| match message {
                    Message::Packet(_, _) => {
                        Err(FttsError::Generic("synthetic packet sink failure".into()))
                    }
                    Message::End(_, accepted) => {
                        accepted.send(()).unwrap();
                        Ok(())
                    }
                    Message::Begin(_, accepted) => {
                        accepted.send(()).unwrap();
                        Ok(())
                    }
                    Message::Progress(_) => Ok(()),
                },
            );
            (result, inputs)
        });
        assert_eq!(inputs, ["ab"]);
        assert!(
            result
                .err()
                .expect("expected a document failure")
                .to_string()
                .contains("synthetic packet sink failure")
        );
    }

    #[test]
    fn cancellation_after_an_acknowledged_chunk_stops_before_the_next_synthesis() {
        let (result, inputs, completed) = bounded(|| {
            let document = document();
            let cancel = CancelState::new();
            let mut inputs = Vec::new();
            let mut completed = Vec::new();
            let result = stream_chunks(
                &document,
                &cancel,
                |(text, _, _), sink, _, _| {
                    inputs.push(text.to_owned());
                    sink.deliver(&[0.5; ftts_core::audio::SAMPLES_PER_FRAME], 1)?;
                    Ok(fake_audio(1, text.len(), StopReason::EndOfSpeech))
                },
                |message| {
                    match message {
                        Message::Begin(_, accepted) => accepted.send(()).unwrap(),
                        Message::End(index, accepted) => {
                            completed.push(index);
                            cancel.token.cancel();
                            accepted.send(()).unwrap();
                        }
                        Message::Packet(_, _) | Message::Progress(_) => {}
                    }
                    Ok(())
                },
            );
            (result, inputs, completed)
        });
        assert_eq!(inputs, ["ab"]);
        assert_eq!(completed, [0]);
        assert!(matches!(result, Err(FttsError::Cancelled(_))));
    }

    fn pronunciation(rules: &[(&str, &str)]) -> NormalizationOptions {
        NormalizationOptions {
            mode: NormalizationMode::LocaleAware,
            pronunciation_lexicon: rules
                .iter()
                .map(|(surface, spoken)| ftts_core::PronunciationEntry {
                    language: "und".into(),
                    surface: (*surface).into(),
                    spoken: (*spoken).into(),
                })
                .collect(),
            ..NormalizationOptions::default()
        }
    }

    #[test]
    fn jsonl_speaks_chunked_passages_in_order_with_their_target_languages() {
        let script = r#"{"text":"abcdef","language":"FR","voice":"aria"}

{"text":"世界","language":"ja","voice":"leo"}
{"text":"hi"}"#;
        let document = Document::from_input(
            script,
            &NormalizationOptions::default(),
            3,
            DocumentFormat::Jsonl,
            SynthesisLanguage::German,
        )
        .unwrap();
        let mut spoken = Vec::new();
        let summary = stream_chunks(
            &document,
            &CancelState::new(),
            |(text, language, preset), _, _, _| {
                spoken.push((text.to_owned(), language, preset));
                Ok(fake_audio(1, 1, StopReason::EndOfSpeech))
            },
            |message| {
                if let Message::Begin(_, ack) | Message::End(_, ack) = message {
                    ack.send(()).unwrap();
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(summary.frames, 4);
        assert_eq!(
            spoken,
            [
                ("abc".into(), SynthesisLanguage::French, Some("aria")),
                ("def".into(), SynthesisLanguage::French, Some("aria")),
                ("世界".into(), SynthesisLanguage::Japanese, Some("leo")),
                ("hi".into(), SynthesisLanguage::German, None),
            ]
        );
        assert_eq!(
            document.description()["voice_chunk_counts"],
            json!({"aria": 2, "leo": 1, "default": 1})
        );
        assert_eq!(
            document.description()["language_chunk_counts"],
            json!({"french": 2, "japanese": 1, "german": 1})
        );
    }

    #[test]
    fn invalid_document_voices_preserve_existing_wav_and_mulaw_outputs() {
        use clap::Parser as _;

        let root = super::super::tests::voice_writer_test_dir("document-invalid-voice-output");
        fs::create_dir(root.join("speech_tokenizer")).unwrap();
        for name in [
            "model.safetensors",
            "speech_tokenizer/model.safetensors",
            "vocab.json",
            "merges.txt",
            "tokenizer_config.json",
        ] {
            // Bundle resolution accepts these filenames, but no model can load them.
            fs::write(root.join(name), []).unwrap();
        }
        let missing = root.join("missing.ftvoice");
        let binding = format!("narrator={}", missing.display());
        let sentinel = b"keep the existing recording unchanged";
        for cast in [false, true] {
            for extension in ["wav", "ulaw"] {
                let destination = root.join(format!("existing-{cast}.{extension}"));
                fs::write(&destination, sentinel).unwrap();
                let selector = if cast {
                    ["--cast", binding.as_str()]
                } else {
                    ["--voice", missing.to_str().unwrap()]
                };
                let cli = Cli::try_parse_from(
                    [
                        "ftts",
                        "say",
                        "--document=jsonl",
                        "--file",
                        "-",
                        "--no-resident",
                        "--model",
                        root.to_str().unwrap(),
                        "-o",
                        destination.to_str().unwrap(),
                    ]
                    .into_iter()
                    .chain(selector),
                )
                .unwrap();
                let Command::Say(args) = &cli.command else {
                    panic!("document narration arguments")
                };
                let script = if cast {
                    r#"{"text":"Hello.","voice":"narrator"}"#
                } else {
                    r#"{"text":"Hello."}"#
                };
                let cancellation = std::sync::Arc::new(CancelState::new());
                let result = run(
                    &cli,
                    args,
                    &Environment::default(),
                    &mut std::io::Cursor::new(script.as_bytes()),
                    &robot::RunContext::generate(),
                    SayEventOutput {
                        cancel: &cancellation,
                        raw_audio: &mut Vec::new(),
                        human_progress: false,
                    },
                    &mut |_| Ok(()),
                );
                assert_eq!(
                    fs::read(&destination).unwrap(),
                    sentinel,
                    "invalid voice must not replace {extension} output (cast={cast})"
                );
                let error = result.expect_err("missing document voice must be refused");
                assert!(
                    matches!(&error, FttsError::ModelNotFound(message) if message.contains(missing.to_str().unwrap())),
                    "{error}"
                );
            }
        }
    }

    #[test]
    fn cancelled_voice_loading_precedes_source_errors_without_consuming_the_token() {
        let root = std::env::temp_dir().join(format!(
            "ftts-document-cancelled-voice-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        let bundle = synth::ModelBundle {
            root: root.clone(),
            main: root.join("unused-model"),
            canonical_main: None,
            codec: root.join("unused-codec"),
        };
        let path = root.join("absent.ftvoice");
        let environment = Environment::default();
        let document = document();
        let cancel = CancelState::new();

        let source_error = document
            .load_voices(&bundle, Some(&path), &environment, &cancel)
            .expect_err("the missing voice must fail without loading a model");
        assert!(!matches!(source_error, FttsError::Cancelled(_)));
        assert!(!cancel.was_tripped());

        cancel.token.cancel();
        let cancelled = document
            .load_voices(&bundle, Some(&path), &environment, &cancel)
            .expect_err("pre-cancelled narration must not resolve the voice");
        assert!(matches!(cancelled, FttsError::Cancelled(_)));
        assert!(
            cancel.was_tripped(),
            "voice loading must preserve cancellation"
        );
    }

    #[test]
    fn cast_loads_each_used_speaker_once_and_fingerprints_the_actual_sources() {
        let root = super::super::tests::voice_writer_test_dir("document-cast");
        for name in [
            "model",
            "codec",
            "vocab.json",
            "merges.txt",
            "tokenizer_config.json",
        ] {
            fs::write(root.join(name), name.as_bytes()).unwrap();
        }
        let bundle = synth::ModelBundle {
            root: root.clone(),
            main: root.join("model"),
            canonical_main: None,
            codec: root.join("codec"),
        };
        let private_voice = root.join("private-speaker.spk");
        let matt = PRESET_VOICES.iter().find(|v| v.0 == "matt").unwrap().2;
        fs::write(&private_voice, matt).unwrap();
        let document = Document::from_input(
            "{\"text\":\"one\",\"voice\":\"aria\"}\n{\"text\":\"two\"}\n{\"text\":\"three\",\"voice\":\"aria\"}",
            &NormalizationOptions::default(), 32, DocumentFormat::Jsonl, SynthesisLanguage::English,
        ).unwrap();
        let voices = document
            .load_voices(
                &bundle,
                Some(&private_voice),
                &Environment::default(),
                &CancelState::new(),
            )
            .unwrap();
        assert_eq!(voices.len(), 2);
        assert_ne!(
            voices[&None].1.embedding(),
            voices[&Some("aria")].1.embedding()
        );
        let (path, voice) = &voices[&None];
        let mut trace =
            provenance::GenerationTrace::prepare(&root, "cast", None, &bundle, path, voice)
                .unwrap()
                .with_document(document.description(), "verbatim");
        trace
            .record_cast(
                voices.iter().map(|(name, (path, voice))| {
                    (name.unwrap_or("default"), path.as_path(), voice)
                }),
                document
                    .chunks
                    .iter()
                    .map(|chunk| chunk.voice.unwrap_or("default")),
            )
            .unwrap();
        trace
            .finish(&fake_audio(3, 3, StopReason::EndOfSpeech), 5760)
            .unwrap();
        let serialized = fs::read_to_string(root.join("cast.generation.json")).unwrap();
        assert!(!serialized.contains("private-speaker"));
        let receipt: Value = serde_json::from_str(&serialized).unwrap();
        assert_eq!(
            receipt["document"]["chunk_voices"],
            json!(["aria", "default", "aria"])
        );
        assert_eq!(
            receipt["voice"]["voices"]["default"]["source_sha256"],
            json!(ftts_artifacts::sha256::hex_digest(matt))
        );
        assert_eq!(receipt["voice"]["voices"]["aria"]["route"], "xvector");
        assert!(receipt["assets"]["voice_source_sha256"].is_null());
    }

    #[test]
    fn local_cast_roles_select_distinct_vectors_and_override_a_preset_explicitly() {
        let root = super::super::tests::voice_writer_test_dir("bound-document-voices");
        let bundle = synth::ModelBundle {
            root: root.clone(),
            main: root.join("unused"),
            canonical_main: None,
            codec: root.join("unused"),
        };
        let mut cast = Vec::new();
        for (role, preset) in [("host", "matt"), ("aria", "leo")] {
            let file = root.join(format!("{role}=local.spk"));
            let bytes = PRESET_VOICES.iter().find(|v| v.0 == preset).unwrap().2;
            fs::write(&file, bytes).unwrap();
            cast.push(
                format!("{role}={}", file.display())
                    .parse::<CastBinding>()
                    .unwrap(),
            );
        }
        let script = r#"{"text":"Hello","voice":"host"}
{"text":"Bonjour","language":"fr","voice":"aria"}
{"text":"Again","voice":"host"}"#;
        let doc = Document::from_input_with_cast(
            script,
            &NormalizationOptions::default(),
            32,
            DocumentFormat::Jsonl,
            SynthesisLanguage::English,
            &cast,
        )
        .unwrap();
        let voices = doc
            .load_voices(
                &bundle,
                Some(Path::new("unused-default.ftvoice")),
                &Environment::default(),
                &CancelState::new(),
            )
            .unwrap();
        assert_eq!(voices.len(), 2);
        for (name, role) in [("host", &cast[0]), ("aria", &cast[1])] {
            assert_eq!(voices[&Some(name)].0, role.path);
            assert_eq!(
                voices[&Some(name)].1.embedding(),
                synth::read_speaker_vector(&role.path).unwrap()
            );
        }
        assert_eq!(
            doc.description()["voice_chunk_counts"],
            json!({"host": 2, "aria": 1})
        );
        assert!(
            Document::from_input(
                script,
                &NormalizationOptions::default(),
                32,
                DocumentFormat::Jsonl,
                SynthesisLanguage::English
            )
            .is_err()
        );
    }

    #[test]
    fn custom_voice_bindings_reject_ambiguous_and_unbounded_roles() {
        for invalid in ["default=a", "=a", "host=", "path/role=a", "host"] {
            assert!(invalid.parse::<CastBinding>().is_err(), "{invalid}");
        }
        let role: CastBinding = "host=local.ftvoice".parse().unwrap();
        let validate = |format, bindings: &[CastBinding]| {
            Document::from_input_with_cast(
                "hello",
                &NormalizationOptions::default(),
                32,
                format,
                SynthesisLanguage::English,
                bindings,
            )
            .err()
            .unwrap()
            .to_string()
        };
        assert!(validate(DocumentFormat::Text, std::slice::from_ref(&role)).contains("jsonl"));
        assert!(
            validate(DocumentFormat::Jsonl, &[role.clone(), role.clone()]).contains("duplicate")
        );
        assert!(validate(DocumentFormat::Jsonl, &vec![role; 17]).contains("16"));
    }

    #[test]
    fn jsonl_normalizes_within_passages_before_splitting_and_checks_combined_size() {
        let options = pronunciation(&[("X Y", "spoken"), ("spoken", "WRONG")]);
        let document = Document::from_input(
            "{\"text\":\"X Y\"}\n{\"text\":\"X\"}\n{\"text\":\"Y\"}",
            &options,
            3,
            DocumentFormat::Jsonl,
            SynthesisLanguage::English,
        )
        .unwrap();
        assert_eq!(document.text, "spokenXY");
        assert_eq!(document.normalization.change_count, 1);
        let options = pronunciation(&[("X", &"a".repeat(MAX_DOCUMENT_BYTES / 2 + 1))]);
        let error = Document::from_input(
            "{\"text\":\"X\"}\n{\"text\":\"X\"}",
            &options,
            4_000,
            DocumentFormat::Jsonl,
            SynthesisLanguage::English,
        )
        .err()
        .unwrap();
        assert!(matches!(error, FttsError::BudgetTimeout(_)));
        assert!(error.to_string().contains("line 2"));
    }

    #[test]
    fn subtitles_publish_after_completion_and_preserve_a_concurrent_destination() {
        let dir = super::super::tests::voice_writer_test_dir("document-subtitles");
        let path = dir.join("chapter.srt");
        let document = document();
        let ends = [24_000, 48_000, 72_000];
        validate_subtitle_path(&path).unwrap();
        assert!(
            publish_subtitles(&path, &document, &ends, &|| Err(FttsError::Cancelled(
                "stop".into()
            )))
            .is_err()
        );
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        publish_subtitles(&path, &document, &ends, &|| Ok(())).unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            render_subtitles(&document, &ends)
        );
        assert!(validate_subtitle_path(&path).is_err());
        assert!(publish_subtitles(&path, &document, &[0, 0, 0], &|| Ok(())).is_err());
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            render_subtitles(&document, &ends)
        );
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    }

    #[test]
    fn exported_spoken_text_round_trips_through_captioned_voice_enrollment() {
        let spoken = "R&D says that 3 < 5, 7 > 2, and &lt; is written literally.";
        let doc = Document::from_input(
            spoken,
            &NormalizationOptions::default(),
            128,
            DocumentFormat::Text,
            SynthesisLanguage::English,
        )
        .unwrap();
        let dir = super::super::tests::voice_writer_test_dir("subtitle-enrollment-roundtrip");
        let path = dir.join("reference.srt");
        let rate = ftts_core::audio::SAMPLE_RATE_HZ as usize;
        let pcm: Vec<_> = (0..6 * rate)
            .map(|i| {
                if i % rate < rate * 4 / 5 {
                    (i as f32 * 0.04).sin() * 0.3
                } else {
                    0.0
                }
            })
            .collect();
        publish_subtitles(&path, &doc, &[pcm.len() as u64], &|| Ok(())).unwrap();
        let srt = fs::read_to_string(&path).unwrap();
        assert!(srt.contains("R&amp;D") && srt.contains("3 &lt; 5") && srt.contains("&amp;lt;"));
        let excerpts = crate::captioned_reference::ranked(&path, &pcm, None, &|| Ok(())).unwrap();
        assert_eq!(excerpts.len(), 1);
        assert_eq!(excerpts[0].transcript, spoken);
        assert_eq!(excerpts[0].segment.start_sample, 0);
        assert_eq!(excerpts[0].segment.end_sample, pcm.len() as u64);
    }

    #[test]
    fn subtitle_clock_skips_empty_cues_and_collapses_paragraph_breaks() {
        let document = Document::from_input(
            r#"{"text":"silence"}
{"text":"Hello.\n\nEncore!"}
{"text":"終わり","language":"ja"}"#,
            &NormalizationOptions::default(),
            32,
            DocumentFormat::Jsonl,
            SynthesisLanguage::English,
        )
        .unwrap();
        assert_eq!(
            render_subtitles(&document, &[0, 24_001, 24_000 * 3600 + 48]),
            concat!(
                "1\n00:00:00,000 --> 00:00:01,000\nHello. Encore!\n\n",
                "2\n00:00:01,000 --> 01:00:00,002\n終わり\n\n",
            )
        );
    }

    #[test]
    fn jsonl_rejects_invalid_rows_before_synthesis() {
        for invalid in [
            r#"{"text":"hello","language":"xx"}"#,
            r#"{"text":" "}"#,
            r#"{"language":"fr"}"#,
            r#"{"text":"ok","lang":"fr"}"#,
            r#"{"text":"ok","voice":"../other.spk"}"#,
            r#"{"text":"ok","voice":"aria","voice":"leo"}"#,
            r#"{"text":"ok","voice":42}"#,
            r#"{"text":42}"#,
            r#"{"text":"a","text":"b"}"#,
            r#"{"text":"\u0000"}"#,
            "[1]",
            r#"["valid words","fr"]"#,
            "broken",
        ] {
            let script = format!("{{\"text\":\"valid\"}}\n\n{invalid}");
            let error = Document::from_input(
                &script,
                &NormalizationOptions::default(),
                32,
                DocumentFormat::Jsonl,
                SynthesisLanguage::Auto,
            )
            .err()
            .unwrap();
            assert!(matches!(error, FttsError::Input(_)), "{invalid}");
            assert!(error.to_string().contains("line 3"), "{invalid}: {error}");
        }
    }

    #[test]
    fn whole_document_normalization_keeps_cross_boundary_pronunciations_non_cascading() {
        let options = pronunciation(&[("X Y", "spoken"), ("spoken", "WRONG")]);
        let document = Document::prepare("A X Y B", &options, 4).unwrap();
        assert_eq!(document.text, "A spoken B");
        assert!(document.chunks.len() > 1);
        let reconstructed: String = document
            .chunks
            .iter()
            .map(|chunk| &document.text[chunk.range.clone()])
            .collect();
        assert_eq!(reconstructed, "A spoken B");
        assert!(
            document
                .chunks
                .iter()
                .all(|chunk| document.text[chunk.range.clone()].chars().count() <= 4)
        );
    }

    #[test]
    fn document_partition_preserves_literal_non_nfc_pronunciation_bytes() {
        let literal = "Cafe\u{301}";
        let options = pronunciation(&[("X", literal)]);
        let document = Document::prepare("X", &options, 3).unwrap();
        assert_eq!(document.text.as_bytes(), literal.as_bytes());
        assert!(!document.resident_preserves_text().unwrap());
        assert!(
            Document::prepare("Café costs $1.05.", &NormalizationOptions::default(), 32)
                .unwrap()
                .resident_preserves_text()
                .unwrap()
        );
        let reconstructed: String = document
            .chunks
            .iter()
            .map(|chunk| &document.text[chunk.range.clone()])
            .collect();
        assert_eq!(reconstructed.as_bytes(), literal.as_bytes());
        assert_ne!(reconstructed, "Café");
    }

    #[test]
    fn document_refuses_blank_invalid_and_excessive_chunk_requests() {
        let normalization = NormalizationOptions::default();
        for blank in ["", " \t\r\n "] {
            assert!(matches!(
                Document::prepare(blank, &normalization, 4),
                Err(FttsError::Input(_))
            ));
        }
        for size in [0, ftts_core::document::MAX_CHUNK_CHARACTERS + 1] {
            assert!(matches!(
                Document::prepare("text", &normalization, size),
                Err(FttsError::Usage(_))
            ));
        }
        let excessive_chunks = "a".repeat(MAX_DOCUMENT_CHUNKS + 1);
        assert!(matches!(
            Document::prepare(&excessive_chunks, &normalization, 1),
            Err(FttsError::BudgetTimeout(_))
        ));
    }

    #[test]
    fn document_bounds_both_input_and_pronunciation_expansion() {
        let maximum = "a".repeat(MAX_DOCUMENT_BYTES);
        let document = Document::prepare(
            &maximum,
            &NormalizationOptions::default(),
            ftts_core::document::MAX_CHUNK_CHARACTERS,
        )
        .expect("the exact byte limit remains accepted");
        assert_eq!(document.text.len(), MAX_DOCUMENT_BYTES);
        drop(document);
        let mut oversized = maximum;
        oversized.push('a');
        assert!(matches!(
            Document::prepare(&oversized, &NormalizationOptions::default(), 4_000),
            Err(FttsError::BudgetTimeout(_))
        ));
        let options = pronunciation(&[("X", &oversized)]);
        assert!(matches!(
            Document::prepare("X", &options, 4_000),
            Err(FttsError::BudgetTimeout(_))
        ));
    }

    #[test]
    fn input_reader_stops_after_the_limit_probe_and_counts_utf8_bytes() {
        struct CountingInput {
            consumed: usize,
        }
        impl std::io::Read for CountingInput {
            fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
                // A producer with no EOF must still be refused at limit + 1.
                output.fill(b'a');
                self.consumed += output.len();
                Ok(output.len())
            }
        }
        for limit in [0, 1, 4, 17] {
            let mut input = CountingInput { consumed: 0 };
            let outcome = super::super::read_utf8(&mut input, "synthetic input", limit);
            assert!(matches!(outcome, Err(FttsError::BudgetTimeout(_))));
            assert_eq!(
                input.consumed,
                limit + 1,
                "the reader must not drain an unbounded producer"
            );
        }
        let mut exact = std::io::Cursor::new("é".as_bytes());
        assert_eq!(
            super::super::read_utf8(&mut exact, "UTF-8 input", 2).unwrap(),
            "é"
        );
        let mut over = std::io::Cursor::new("é".as_bytes());
        assert!(matches!(
            super::super::read_utf8(&mut over, "UTF-8 input", 1),
            Err(FttsError::BudgetTimeout(_))
        ));
        let mut invalid = std::io::Cursor::new([0xff]);
        assert!(matches!(
            super::super::read_utf8(&mut invalid, "invalid input", 1),
            Err(FttsError::Input(_))
        ));
    }
}

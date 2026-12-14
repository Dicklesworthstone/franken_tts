#![forbid(unsafe_code)]

//! Shared, stateless command-line dispatch for both FrankenTTS binaries.

mod audition;
mod batch;
mod captioned_reference;
pub(crate) mod card;
mod codec_conversion;
pub mod diagnostics;
mod diarization;
mod document;
mod enrollment_budget;
mod enrollment_selection;
mod error;
mod micro_pack;
mod pronunciation;
mod provenance;
mod pull;
#[cfg(unix)]
mod raw_output;
mod reference_source;
pub mod resident;
pub mod robot;
mod segments;
pub mod session_protocol;
pub mod style;
pub mod synth;
pub mod talk;
mod talk_transport;
pub mod telephony;
mod transcript_verifier;

pub use error::{FttsError, FttsExitCode};
pub use robot::{EventType, validate_event, validate_ndjson};
pub use segments::ranked as rank_reference_segments;

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{LazyLock, OnceLock};

#[cfg(test)]
use clap::CommandFactory;
use clap::{Parser, Subcommand, ValueEnum};
use ftts_artifacts::census::{ExpectedTensor, WeightsManifest};
use ftts_artifacts::converter::{
    SafetensorsConversionSource, StreamingConversionPlan, TensorConversion, TensorStoragePolicy,
    convert_safetensors_bundle_streaming,
};
use ftts_artifacts::fttsq::{AccessClass, MappedFttsq};
use ftts_artifacts::safetensors::Dtype;
use ftts_core::telephony::{
    MULAW_FRAME_SAMPLES, MULAW_SAMPLE_RATE_HZ, Mulaw8KhzEncoder, MulawEncodeError,
};
use ftts_core::transcript::{
    MAX_TRANSCRIPT_BYTES, TranscriptEvidence, TranscriptIssue, TranscriptIssueCode,
    TranscriptReport, VERIFIER_SCHEMA_VERSION, VerifierRequest, VerifierResponse,
    assess_transcript, assess_transcription,
};
use ftts_core::{NormalizationMode, NormalizationOptions, SynthesisLanguage, SynthesisRequest};
use ftts_kernels::mmap::MappedFile;
use pronunciation::PronunciationOverride;
use serde_json::{Value, json};

const ROBOT_SCHEMA_VERSION: u8 = 1;
const SCAFFOLD_ADMISSION_TEXT_LIMIT_BYTES: usize = 1_048_576;
const MODEL_BASENAME: &str = "qwen3-tts-12hz-0.6b-base.fttsq";

/// Built-in voices: name, one-line character, and the enrolled 1,024-float x-vector.
///
/// "matt" is the out-of-box default when no enrollment exists. Enrolling a real reference
/// always takes precedence over any of them.
const PRESET_VOICES: &[(&str, &str, &[u8])] = &[
    (
        "aria",
        "clear, warm, feminine",
        include_bytes!("../presets/aria.spk"),
    ),
    (
        "ember",
        "the same character a few semitones deeper",
        include_bytes!("../presets/ember.spk"),
    ),
    (
        "james",
        "natural, conversational, masculine",
        include_bytes!("../presets/james.spk"),
    ),
    (
        "matt",
        "warm, easy, masculine — the out-of-box default",
        include_bytes!("../presets/matt.spk"),
    ),
    (
        "leo",
        "relaxed, resonant, masculine",
        include_bytes!("../presets/leo.spk"),
    ),
    (
        "robert",
        "steady, measured, masculine",
        include_bytes!("../presets/robert.spk"),
    ),
    (
        "judy",
        "bright, articulate, feminine",
        include_bytes!("../presets/judy.spk"),
    ),
    (
        "liam",
        "thoughtful, engaging, masculine",
        include_bytes!("../presets/liam.spk"),
    ),
    (
        "anthony",
        "authoritative, articulate, masculine",
        include_bytes!("../presets/anthony.spk"),
    ),
    (
        "russell",
        "rich, warm, masculine",
        include_bytes!("../presets/russell.spk"),
    ),
    (
        "steve",
        "direct, energetic, masculine",
        include_bytes!("../presets/steve.spk"),
    ),
    (
        "daniel",
        "clear, calm, masculine",
        include_bytes!("../presets/daniel.spk"),
    ),
    (
        "meryl",
        "expressive, poised, feminine",
        include_bytes!("../presets/meryl.spk"),
    ),
    (
        "laurence",
        "deep, measured, masculine",
        include_bytes!("../presets/laurence.spk"),
    ),
    (
        "jack",
        "crisp, confident, masculine",
        include_bytes!("../presets/jack.spk"),
    ),
    (
        "michael",
        "warm, dynamic, masculine",
        include_bytes!("../presets/michael.spk"),
    ),
    (
        "jodie",
        "warm, expressive, feminine",
        include_bytes!("../presets/jodie.spk"),
    ),
    (
        "denzel",
        "commanding, charismatic, masculine",
        include_bytes!("../presets/denzel.spk"),
    ),
];

/// The preset used when `--voice`, `FTTS_DEFAULT_VOICE`, and an enrolled default voice
/// (MODEL_DIR/default.ftvoice or legacy default.spk) are all
/// absent, so a fresh install speaks out of the box.
const DEFAULT_PRESET_VOICE: &str = "matt";

/// The sentence every voice preview speaks: `ftts voices --preview`, the playground's ▶
/// controls, and the pre-rendered clips in site/assets/audio/previews. The site's copy is
/// PREVIEW_SENTENCE in site/voices.js; site/voices.test.js fails when the two differ.
const PREVIEW_SENTENCE: &str = "Now is the time for all good men to come to the aid of the agents.";

/// Names a preset resolves to a temp-materialized `.spk` path the existing voice loaders read.
///
/// Only fires when the value is NOT an existing file, so a file named like a preset still wins.
/// The file is rewritten unconditionally: 4 KB per run is cheaper than trusting stale content.
fn materialize_preset_voice(name: &str) -> Option<Result<PathBuf, FttsError>> {
    let (_, _, bytes) = PRESET_VOICES
        .iter()
        .find(|(preset, _, _)| *preset == name)?;
    let staging_dir = match synth::private_staging_dir() {
        Ok(dir) => dir,
        Err(error) => {
            return Some(Err(FttsError::Generic(format!(
                "cannot create staging directory for preset voice {name}: {error}"
            ))));
        }
    };
    let path = staging_dir.join(format!("ftts-preset-{name}-{}.spk", std::process::id()));
    Some(
        fs::write(&path, bytes)
            .map(|()| path.clone())
            .map_err(|error| {
                FttsError::Generic(format!(
                    "cannot materialize preset voice {name} at {}: {error}",
                    path.display()
                ))
            }),
    )
}

fn preset_names() -> String {
    PRESET_VOICES
        .iter()
        .map(|(name, _, _)| *name)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Materializes a built-in preset voice as an `.spk` path, so evaluation harnesses can
/// condition synthesis on a real speech x-vector without handling voice bytes themselves.
///
/// # Errors
///
/// Unknown preset name, or the staging directory/file could not be written.
pub fn preset_voice_path(name: &str) -> Result<PathBuf, FttsError> {
    match materialize_preset_voice(name) {
        Some(result) => result,
        None => Err(FttsError::Usage(format!(
            "unknown preset voice {name:?}; available presets: {}",
            preset_names()
        ))),
    }
}
const PINNED_MAIN_WEIGHTS_FILENAME: &str = "model.safetensors";
const PINNED_MAIN_WEIGHTS_SHA256: &str =
    "180b3b10eb1c9f1b4db7806d5475bae3071c0243c299d49926bab1da3b6946f6";
const PINNED_MODEL_REVISION: &str = "5d83992436eae1d760afd27aff78a71d676296fc";
const PINNED_MAIN_TENSOR_COUNT: usize = 478;
//  Crate-local pinned copies (`pinned/`): `cargo package` cannot ship files outside the crate
//  root, and these three are compile-time product surfaces (the artifact census, the model-dir
//  pin assertion, and the Apache attribution the binary prints). A unit test asserts each copy is
//  byte-identical to the truth-pack canonical whenever the truth pack is present.
const PINNED_TENSOR_INVENTORY: &str = include_str!("../pinned/TENSOR_INVENTORY.json");
const PINNED_MODEL_CONFIG: &str = include_str!("../pinned/model_config.json");
const APACHE_LICENSE: &str = include_str!("../pinned/QWEN_APACHE_LICENSE");
//  The `ftts pull` download contract: which release assets make a complete model directory, and
//  the exact digest each must carry. Embedded so a shipped binary can fetch and verify the model
//  with no network-served manifest to trust.
const PINNED_MODEL_MANIFEST: &str = include_str!("../pinned/model_manifest.json");
/// Subdirectory of `$HOME/.cache` that `ftts pull` fills and model resolution falls back to.
const DEFAULT_MODEL_CACHE_SUBDIR: &str = ".cache/franken_tts/model";
// The environment snapshot and the agent-facing contract share ONE list —
// `robot::DOCUMENTED_ENVIRONMENT` — so `doctor`, `robot schema`, and the actual readers can
// never disagree about which levers exist (they did: neither list mentioned the resident
// daemon's variables, and each had entries the other lacked).

/// Runs the shared `ftts` / `franken_tts` command-line interface.
pub fn cli_main() -> ExitCode {
    // The optimized route is the DEFAULT everywhere (library-level: see
    // `ftts_kernels::route`). `FTTS_INT8=0` selects the f32 reference route end to end;
    // DISC-003 records the decision and the evidence.

    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(error) => {
            let exit_code = match error.kind() {
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion => {
                    FttsExitCode::Success
                }
                _ => FttsExitCode::Usage,
            };
            let _ = error.print();
            return exit_code.as_exit_code();
        }
    };

    // The arithmetic contract must be selected before any model weights, rotary tables,
    // voice caches, or worker threads are initialized. Resolving it only while rendering
    // run_start used to report "strict" while every kernel still took the fast route.
    match EffectiveSettings::resolve(&cli, environment()) {
        Ok(settings) => {
            ftts_kernels::f32ref::set_canonical_norm_enabled(
                settings.math_mode == MathMode::Strict,
            );
        }
        // These commands own a structured run-error contract. Let their existing
        // dispatch wrappers report invalid settings without polluting NDJSON stderr.
        Err(_)
            if matches!(
                &cli.command,
                Command::Say(_) | Command::Batch(_) | Command::MakeVideo(_) | Command::Convert(_)
            ) => {}
        Err(error) => {
            let _ = writeln!(io::stderr().lock(), "error: {error}");
            return error.exit_code().as_exit_code();
        }
    }

    // `talk` owns the process's stdio from BACKGROUND threads (reader/writer), and the
    // std lock guards are reentrant only on their own thread: holding them here for the
    // whole dispatch would deadlock the session the moment its threads try to lock.
    // Dispatch it before any lock exists.
    if let Command::Talk(args) = &cli.command {
        return match run_talk_command(&cli, args, environment()) {
            Ok(()) => FttsExitCode::Success.as_exit_code(),
            Err(error) => {
                let mut stderr = io::stderr().lock();
                let _ = writeln!(stderr, "error: {error}");
                error.exit_code().as_exit_code()
            }
        };
    }

    use std::io::IsTerminal as _;
    let capabilities = IoCapabilities {
        human_output: io::stdout().is_terminal(),
        can_confirm: io::stdin().is_terminal() && io::stdout().is_terminal(),
    };
    // `say` reports its own failures as a `run_error` NDJSON event on stderr — that IS the
    // machine contract, and under `--stream raw` stderr carries nothing but events. The
    // plain-text duplicate below would be a non-JSON line in that same stream, so for `say`
    // it only appears when a human (a terminal) is reading stderr.
    let already_on_contract = matches!(cli.command, Command::Say(_) | Command::Batch(_));
    match dispatch_process(cli, capabilities) {
        Ok(()) => FttsExitCode::Success.as_exit_code(),
        Err(error) => {
            if !already_on_contract || io::stderr().is_terminal() {
                let _ = writeln!(io::stderr().lock(), "error: {error}");
            }
            error.exit_code().as_exit_code()
        }
    }
}

fn dispatch_process(cli: Cli, capabilities: IoCapabilities) -> Result<(), FttsError> {
    let mut stdin = io::stdin().lock();
    // Batch emits receipts between groups. An abandoned pipe must not trap the
    // process after its WAVs have already been finalized.
    #[cfg(unix)]
    if matches!(&cli.command, Command::Batch(_)) {
        let cancelled = || {
            ACTIVE_CANCEL
                .lock()
                .ok()
                .is_some_and(|state| state.as_ref().is_some_and(|state| state.was_tripped()))
        };
        let mut events =
            raw_output::RawStream::new(io::stdout(), cancelled).map_err(output_error)?;
        let mut stderr = io::stderr().lock();
        return dispatch(
            cli,
            environment(),
            &mut stdin,
            &mut events,
            &mut stderr,
            capabilities,
        );
    }
    // Every say request owns both delivery descriptors. File output still emits
    // progress on stdout and failures on stderr; either pipe can fill even before
    // model lookup or after a WAV has been finalized.
    #[cfg(unix)]
    if let Command::Say(args) = &cli.command {
        let cancelled = || {
            ACTIVE_CANCEL
                .lock()
                .ok()
                .is_some_and(|state| state.as_ref().is_some_and(|state| state.was_tripped()))
        };
        let mut output =
            raw_output::RawStream::new(io::stdout(), cancelled).map_err(output_error)?;
        let mut events =
            raw_output::RawStream::new(io::stderr(), cancelled).map_err(output_error)?;
        // A producer can keep stdin open indefinitely without sending another byte.
        let mut input;
        let reader: &mut dyn Read =
            if args.text.as_deref() == Some("-") || args.file.as_deref() == Some(Path::new("-")) {
                input = raw_output::RawStream::new(&stdin, cancelled)
                    .map_err(|error| FttsError::Input(format!("cannot open stdin: {error}")))?;
                &mut input
            } else {
                &mut stdin
            };
        return dispatch(
            cli,
            environment(),
            reader,
            &mut output,
            &mut events,
            capabilities,
        );
    }
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    dispatch(
        cli,
        environment(),
        &mut stdin,
        &mut stdout,
        &mut stderr,
        capabilities,
    )
}

#[derive(Debug, Parser)]
#[command(
    name = "ftts",
    version,
    about = "Pure-Rust Qwen3-TTS command-line interface",
    long_about = "FrankenTTS is stateless by default: synthesis history is never persisted. \
                  Use `ftts robot schema` for the versioned NDJSON contract.",
    arg_required_else_help = true
)]
struct Cli {
    /// Execution profile. The default is balanced unless FTTS_PROFILE overrides it.
    #[arg(long, global = true, value_enum)]
    profile: Option<ExecutionProfile>,

    /// Codec packet size in frames. The default is profile-dependent.
    #[arg(long, global = true, value_enum)]
    packet_frames: Option<PacketFrames>,

    /// Arithmetic contract: strict selects the canonical math route; fast uses the
    /// optimized route. Defaults to strict for --profile strict, otherwise fast.
    #[arg(long, global = true, value_enum)]
    math_mode: Option<MathMode>,

    /// Enrollment privacy: private (default, derived features), portable (includes the
    /// normalized recording), or minimal (embedding only).
    #[arg(long, global = true, value_enum)]
    voice_pack: Option<VoicePackProfile>,

    /// Text-normalization policy.
    #[arg(long, global = true, value_enum)]
    normalize: Option<NormalizeMode>,

    /// Write a versioned, text-free generation receipt for say in DIR (forces inline synthesis).
    #[arg(long, global = true, value_name = "DIR")]
    trace: Option<PathBuf>,

    /// Production sampling seed (default 0); replay requires the same build, ISA and sampler.
    #[arg(long, global = true)]
    seed: Option<u64>,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Validate or synthesize text with an optional voice pack.
    ///
    /// Signals: the first SIGINT/SIGTERM stops the run cooperatively — audio already
    /// delivered is finalized (a valid WAV of whatever landed; a compressed encoding
    /// is skipped and the partial WAV kept) — and the run ends with `run_error` kind
    /// "cancelled", exit code 6. A second signal exits immediately.
    Say(SayArgs),
    /// Render a bounded NDJSON job manifest through one loaded model. Jobs can use
    /// different texts, voices, languages and seeds. Emits per-job NDJSON receipts.
    Batch(batch::BatchArgs),
    /// Prepare a G.711 mu-law file and its decoded 8 kHz playback WAV without loading a model.
    #[command(name = "prepare-telephony")]
    PrepareTelephony(PrepareTelephonyArgs),
    /// Synthesize text and render a share-ready branded video of it.
    #[command(name = "make-video")]
    MakeVideo(MakeVideoArgs),
    /// Build a consent-bearing voice pack from reference audio.
    Enroll(EnrollArgs),
    /// Inspect a portable voice pack.
    Voice(VoiceArgs),
    /// List the built-in voices, or render one's preview sentence.
    Voices(VoicesArgs),
    /// Export or import a voice card: a picture that carries the voice itself,
    /// interchangeable with the iOS app.
    Card(CardArgs),
    /// Convert pinned source weights into a portable .fttsq artifact.
    Convert(ConvertArgs),
    /// Install the native microdecoder execution pack for a canonical .fttsq model.
    Pack {
        /// Canonical .fttsq or its directory. Defaults to the model selected by `ftts say`.
        #[arg(value_name = "MODEL")]
        model: Option<PathBuf>,
    },
    /// Download and verify the pinned model files into the model directory.
    Pull(PullArgs),
    /// Hold a live conversation session: NDJSON ops on stdin, schema-v2 events on
    /// stdout, raw s16le 24 kHz PCM on fd 3 (Unix) or --pcm-out. One warm model for
    /// the whole exchange, or opt into the shared daemon with --resident. See
    /// `ftts robot schema --contract session` for the wire contract.
    Talk(TalkArgs),
    /// Emit versioned, line-oriented robot contract data.
    Robot(RobotArgs),
    /// Report local configuration and readiness without inference.
    Doctor(DoctorArgs),
    /// Internal: run the resident engine daemon. Spawned by `ftts say`; not for direct use.
    #[command(hide = true, name = "resident-daemon")]
    ResidentDaemon(ResidentDaemonArgs),
}

#[derive(Debug, clap::Args)]
struct ResidentDaemonArgs {
    /// Model directory this daemon serves.
    #[arg(long, value_name = "PATH")]
    bundle_root: PathBuf,
}

#[derive(Debug, clap::Args)]
struct PrepareTelephonyArgs {
    /// Source PCM WAV/FLAC, or a raw mu-law capture with --input-format mulaw-8khz.
    #[arg(value_name = "INPUT")]
    input: PathBuf,

    /// Create a headerless 8 kHz G.711 mu-law file at this path.
    #[arg(long, value_name = "PATH")]
    ulaw_out: PathBuf,

    /// Create the decoded 8 kHz PCM WAV for listening to the exact mu-law bytes.
    #[arg(long, value_name = "PATH")]
    wav_out: PathBuf,

    /// Interpret INPUT as PCM audio or an existing headerless 8 kHz mu-law stream.
    #[arg(long, value_enum, default_value_t = telephony::TelephonyInputFormat::Pcm)]
    input_format: telephony::TelephonyInputFormat,
}

#[derive(Debug, clap::Args)]
struct SayArgs {
    /// Narrate a document as bounded independent utterances through one loaded model.
    /// Use --document=jsonl for ordered passages with optional target languages and voices.
    #[arg(long, value_enum, num_args = 0..=1, require_equals = true, default_missing_value = "text")]
    document: Option<document::DocumentFormat>,

    /// Bind a JSONL passage voice to a local voice pack, speaker vector, or reference recording.
    /// Repeat for each role, e.g. --cast host=host.ftvoice --cast guest=guest.ftvoice.
    #[arg(long, value_name = "ROLE=FILE", requires = "document")]
    cast: Vec<document::CastBinding>,

    /// Write a SubRip subtitle file with the spoken text and actual audio times of document chunks.
    #[arg(long, requires = "document", value_name = "FILE.srt")]
    subtitles: Option<PathBuf>,

    /// Maximum Unicode characters per document chunk (default 500).
    /// Smaller chunks reduce per-utterance memory and generation time.
    #[arg(long = "chunk-chars", value_name = "COUNT", requires = "document", value_parser = clap::value_parser!(u32).range(32..=4000))]
    chunk_characters: Option<u32>,

    /// Target speech language: auto, English, Chinese, German, Spanish, Japanese,
    /// Korean, French, Russian, Italian, or Portuguese. ISO language codes also work.
    #[arg(long, value_name = "LANGUAGE", default_value = "english")]
    language: SynthesisLanguage,

    /// Speak this literal surface as the supplied text; repeat for more rules.
    /// Requires --normalize locale-aware. Matches are case-sensitive after NFC;
    /// longest matches win and replacements never rewrite each other. Runs inline.
    #[arg(long, value_name = "SURFACE=SPOKEN")]
    pronounce: Vec<PronunciationOverride>,

    /// Expand written numbers and currency amounts using this explicit text locale.
    /// Requires --normalize locale-aware; independent of the target --language.
    #[arg(long, value_name = "LOCALE", value_parser = ["en-US", "en-GB"], ignore_case = true)]
    text_locale: Option<String>,

    /// Text to synthesize. Use `-` to read UTF-8 text from stdin.
    #[arg(value_name = "TEXT")]
    text: Option<String>,

    /// Output file (same as -o). Native formats: .wav and headerless .ulaw/.mulaw (8 kHz
    /// G.711 mu-law). .m4a, .mp3, and .flac use the first available system encoder.
    #[arg(value_name = "OUTPUT", conflicts_with_all = ["stream", "output"])]
    output_positional: Option<PathBuf>,

    /// Read UTF-8 text from PATH. Use `-` for stdin.
    #[arg(long, value_name = "PATH", conflicts_with = "text")]
    file: Option<PathBuf>,

    /// Explicit .fttsq model artifact. No network lookup is performed.
    #[arg(long, value_name = "PATH")]
    model: Option<PathBuf>,

    /// Voice source: a .spk vector, a voice-card image (PNG/JPEG), reference
    /// audio, or a built-in voice name
    /// (matt, james, leo, robert, judy, aria, ember, liam, anthony, russell, steve, daniel, meryl, laurence, jack, michael, jodie, denzel).
    /// Default: the enrolled default voice (MODEL_DIR/default.ftvoice, else legacy
    /// default.spk), else the built-in "matt".
    #[arg(long, value_name = "PATH|NAME")]
    voice: Option<PathBuf>,

    /// Write audio here; the extension selects the format. Conflicts with raw stdout streaming.
    #[arg(short = 'o', long, value_name = "PATH", conflicts_with = "stream")]
    output: Option<PathBuf>,

    /// Stream raw audio on stdout; robot events then use stderr. Packets are written live,
    /// during synthesis. The resident engine serves packets from the loaded model.
    /// On Unix, drain both pipes. Five seconds without output progress ends a stalled write.
    #[arg(long, value_enum)]
    stream: Option<StreamMode>,

    /// Output encoding: s16le (24 kHz PCM, default) or mulaw-8khz (G.711, 160-byte packets).
    /// .ulaw/.mulaw output files select mulaw-8khz automatically. A contradictory extension
    /// is an error. This conversion is native and preserves the model's original codec.
    #[arg(long, value_enum)]
    format: Option<talk::TalkAudioFormat>,

    /// Parse inputs and run the conservative admission preflight without synthesis.
    #[arg(long)]
    check: bool,

    /// Emit the NDJSON event stream even when stdout is a terminal.
    ///
    /// Piped, redirected and CI runs already get NDJSON — nothing but a terminal gets the human
    /// view — so this exists for a person who wants to watch the machine contract directly.
    #[arg(long)]
    robot: bool,

    /// Load the model in this process instead of using the resident engine.
    ///
    /// By default `ftts say` keeps the loaded model in a background process so the next
    /// invocation starts without the multi-second load, unloading itself after ten idle
    /// minutes (FTTS_RESIDENT_IDLE_SECS overrides). This flag, or FTTS_NO_RESIDENT=1,
    /// opts a run out; results are identical either way.
    #[arg(long)]
    no_resident: bool,
}

#[derive(Debug, clap::Args)]
struct MakeVideoArgs {
    /// Synthesize a long document as bounded passages through one loaded model.
    /// Use --document=jsonl to set the language and voice for each passage.
    #[arg(long, value_enum, num_args = 0..=1, require_equals = true, default_missing_value = "text", conflicts_with = "audio")]
    document: Option<document::DocumentFormat>,

    /// Bind a JSONL passage voice to a local voice pack, speaker vector, or reference recording.
    /// Repeat for each role, e.g. --cast host=host.ftvoice --cast guest=guest.ftvoice.
    #[arg(long, value_name = "ROLE=FILE", requires = "document")]
    cast: Vec<document::CastBinding>,

    /// Write a SubRip subtitle file with the spoken text and actual audio times of document chunks.
    #[arg(long, requires = "document", value_name = "FILE.srt")]
    subtitles: Option<PathBuf>,

    /// Maximum Unicode characters in each document passage (default 500).
    #[arg(long = "chunk-chars", value_name = "COUNT", requires = "document", value_parser = clap::value_parser!(u32).range(32..=4000))]
    chunk_characters: Option<u32>,

    /// Target speech language, as a supported language name, ISO code, or auto.
    #[arg(long, value_name = "LANGUAGE", default_value = "english")]
    language: SynthesisLanguage,

    /// Literal pronunciation override for synthesized speech; repeat for more rules.
    /// Requires --normalize locale-aware and cannot be used with existing --audio.
    #[arg(long, value_name = "SURFACE=SPOKEN", conflicts_with = "audio")]
    pronounce: Vec<PronunciationOverride>,

    /// Locale for number and currency expansion in synthesized text.
    /// Requires --normalize locale-aware and cannot be used with existing --audio.
    #[arg(long, value_name = "LOCALE", value_parser = ["en-US", "en-GB"], ignore_case = true, conflicts_with = "audio")]
    text_locale: Option<String>,

    /// Text to synthesize. Use `-` to read UTF-8 text from stdin.
    #[arg(value_name = "TEXT")]
    text: Option<String>,

    /// Output video. `.mp4` uses the first available system encoder (ffmpeg);
    /// `.y4m` renders natively with a `.wav` sibling and needs no encoder.
    #[arg(value_name = "OUTPUT", conflicts_with = "output")]
    output_positional: Option<PathBuf>,

    /// Read UTF-8 text from PATH. Use `-` for stdin.
    #[arg(long, value_name = "PATH", conflicts_with = "text")]
    file: Option<PathBuf>,

    /// Explicit .fttsq model artifact. No network lookup is performed.
    #[arg(long, value_name = "PATH")]
    model: Option<PathBuf>,

    /// Voice source: a .spk vector, a voice-card image (PNG/JPEG), reference
    /// audio, or a built-in voice name
    /// (matt, james, leo, robert, judy, aria, ember, liam, anthony, russell, steve, daniel, meryl, laurence, jack, michael, jodie, denzel).
    #[arg(long, value_name = "PATH|NAME")]
    voice: Option<PathBuf>,

    /// Write the video here. Same as the positional OUTPUT.
    #[arg(short = 'o', long, value_name = "PATH")]
    output: Option<PathBuf>,

    /// Skip synthesis and render this existing PCM WAV instead.
    #[arg(long, value_name = "PATH", conflicts_with_all = ["text", "file"])]
    audio: Option<PathBuf>,

    /// Voice name shown on the video. Defaults to the voice's name.
    #[arg(long, value_name = "NAME")]
    label: Option<String>,

    /// Load the model in this process instead of using the resident engine.
    #[arg(long)]
    no_resident: bool,
}

/// How enrollment chooses its conditioning path (bead frankentts-p4-enrollment-en6).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
enum EnrollMode {
    /// Transcript-backed ICL: locally checked or externally verified text plus codec tokens.
    Quality,
    /// x-vector embedding only; upstream documents possible quality reduction and this CLI
    /// says so in the enrollment output.
    Quick,
    /// QUALITY with accepted recognition-backed text, else QUICK with a loud warning.
    #[default]
    Auto,
}

/// The mode enrollment actually ran, decided from [`EnrollMode`] plus what the input allows.
#[derive(Clone, Debug, Eq, PartialEq)]
enum ResolvedEnrollMode {
    Quality,
    Quick {
        /// Why QUICK was chosen despite an AUTO/QUALITY request — printed loudly.
        reason: String,
    },
}

/// Pure mode resolution so the fallback policy is unit-testable without audio or models.
///
/// AUTO requires independent recognition; explicit QUALITY can accept a locally plausible,
/// manually checked transcript, with a warning at the call site. Neither may ignore failures.
fn resolve_enroll_mode(
    requested: EnrollMode,
    assessment: Option<&TranscriptReport>,
) -> Result<ResolvedEnrollMode, FttsError> {
    let failure = || match assessment {
        None => "no transcript supplied; use --transcript-text, --transcript-file, or \
                 --transcribe with --transcript-verifier"
            .to_owned(),
        Some(report) if !report.accepted => report
            .issues
            .iter()
            .map(|issue| issue.message.as_str())
            .collect::<Vec<_>>()
            .join("; "),
        Some(_) => "transcript passed local checks only; AUTO requires --transcript-verifier \
                    before selecting ICL (or manually check the words and explicitly use \
                    --mode quality)"
            .to_owned(),
    };
    match requested {
        EnrollMode::Quality if assessment.is_some_and(|report| report.accepted) => {
            Ok(ResolvedEnrollMode::Quality)
        }
        EnrollMode::Quality => Err(FttsError::EnrollmentQualityRefusal(format!(
            "reference transcript cannot support QUALITY: {}; correct the transcript or explicitly \
             select --mode quick. --force does not override transcript verification",
            failure()
        ))),
        EnrollMode::Auto if assessment.is_some_and(TranscriptReport::is_recognition_backed) => {
            Ok(ResolvedEnrollMode::Quality)
        }
        EnrollMode::Auto => Ok(ResolvedEnrollMode::Quick { reason: failure() }),
        EnrollMode::Quick => Ok(ResolvedEnrollMode::Quick {
            reason: "--mode quick enrolls the x-vector only".to_owned(),
        }),
    }
}

/// Privacy is a constraint on conditioning, not a label applied after expensive encoding.
fn resolve_enroll_pack_mode(
    requested: EnrollMode,
    assessment: Option<&TranscriptReport>,
    profile: VoicePackProfile,
) -> Result<ResolvedEnrollMode, FttsError> {
    if profile == VoicePackProfile::Minimal {
        if requested == EnrollMode::Quality {
            return Err(FttsError::Usage(
                "--mode quality requires transcript and codec features; use --voice-pack private \
                 or portable, or choose --mode quick for a minimal pack"
                    .to_owned(),
            ));
        }
        return Ok(ResolvedEnrollMode::Quick {
            reason: "--voice-pack minimal retains only the embedding and provenance".to_owned(),
        });
    }
    resolve_enroll_mode(requested, assessment)
}

fn read_enrollment_transcript(
    args: &EnrollArgs,
    privacy: VoicePackProfile,
) -> Result<Option<String>, FttsError> {
    if args.mode == EnrollMode::Quick || privacy == VoicePackProfile::Minimal {
        return Ok(None);
    }
    let transcript = match (&args.transcript_text, &args.transcript_file) {
        (Some(text), _) => Some(text.clone()),
        (None, Some(path)) => {
            let mut text = String::new();
            std::fs::File::open(path)
                .and_then(|file| {
                    file.take(MAX_TRANSCRIPT_BYTES as u64 + 1)
                        .read_to_string(&mut text)
                })
                .map_err(|error| {
                    FttsError::Input(format!(
                        "cannot read UTF-8 transcript {}: {error}",
                        path.display()
                    ))
                })?;
            Some(text)
        }
        (None, None) => None,
    };
    if transcript
        .as_ref()
        .is_some_and(|text| text.len() > MAX_TRANSCRIPT_BYTES)
    {
        return Err(FttsError::Input(format!(
            "reference transcript exceeds {MAX_TRANSCRIPT_BYTES} UTF-8 bytes; use a shorter reference segment"
        )));
    }
    Ok(transcript)
}

fn reference_language(args: &EnrollArgs) -> Option<String> {
    args.language
        .filter(|language| *language != SynthesisLanguage::Auto)
        .map(|language| language.as_str().to_owned())
}

fn assess_enrollment_transcript(
    args: &EnrollArgs,
    text: &str,
    sample_count: usize,
    speech_duration_s: f64,
    selected_pcm: Option<&[f32]>,
    cancelled: &dyn Fn() -> bool,
) -> TranscriptReport {
    let mut report = assess_transcript(text, speech_duration_s, None);
    if args.transcript_verifier.is_none() {
        return report;
    }
    // Empty/oversized input cannot become a useful recognition request. The local assessment
    // already carries the refusal; in particular, never invoke a companion in QUICK mode.
    if report.unit_count == 0 {
        return report;
    }
    match request_enrollment_recognition(args, text, sample_count, selected_pcm, cancelled) {
        Ok(response) => assess_transcript(text, speech_duration_s, Some(&response)),
        Err(message) => {
            report.accepted = false;
            report.evidence = TranscriptEvidence::ExternalRecognition;
            report.issues.push(TranscriptIssue {
                code: TranscriptIssueCode::VerifierFailure,
                message,
            });
            report
        }
    }
}

fn request_enrollment_recognition(
    args: &EnrollArgs,
    text: &str,
    sample_count: usize,
    selected_pcm: Option<&[f32]>,
    cancelled: &dyn Fn() -> bool,
) -> Result<VerifierResponse, String> {
    let executable = args
        .transcript_verifier
        .as_deref()
        .ok_or("transcription requires --transcript-verifier")?;
    let selected = selected_pcm
        .map(transcript_verifier::TemporaryReference::from_pcm)
        .transpose()?;
    let selected_source = selected
        .as_ref()
        .map(|reference| reference_source::ReferenceSource::capture(reference.path()))
        .transpose()
        .map_err(|error| format!("cannot fingerprint selected reference: {error}"))?;
    let audio_path = selected
        .as_ref()
        .map_or(args.reference_audio.as_path(), |reference| reference.path())
        .canonicalize()
        .map_err(|error| format!("cannot resolve reference path for verifier: {error}"))?;
    let audio_path = audio_path
        .to_str()
        .ok_or("verifier JSON requires a UTF-8 recording path")?
        .to_owned();
    let request = VerifierRequest {
        schema_version: VERIFIER_SCHEMA_VERSION,
        audio_path,
        sample_rate_hz: 24_000,
        sample_count: selected_pcm.map_or(sample_count, <[f32]>::len) as u64,
        transcript: text.to_owned(),
        language: reference_language(args),
    };
    let result = transcript_verifier::verify(
        executable,
        &request,
        std::time::Duration::from_millis(args.verifier_timeout_ms.unwrap_or(30_000)),
        cancelled,
    );
    if let Some(source) = selected_source {
        source
            .verified_digest()
            .map_err(|error| format!("selected reference changed during transcription: {error}"))?;
    }
    // The selected WAV guard stays alive until the helper has exited and its input is checked.
    result
}

fn prepare_enrollment_transcript(
    args: &EnrollArgs,
    supplied: Option<String>,
    sample_count: usize,
    speech_duration_s: f64,
    selected_pcm: Option<&[f32]>,
    cancelled: &dyn Fn() -> bool,
) -> (Option<String>, Option<TranscriptReport>) {
    if !args.transcribe {
        let assessment = supplied.as_deref().map(|text| {
            assess_enrollment_transcript(
                args,
                text,
                sample_count,
                speech_duration_s,
                selected_pcm,
                cancelled,
            )
        });
        return (supplied, assessment);
    }
    match request_enrollment_recognition(args, "", sample_count, selected_pcm, cancelled) {
        Ok(response) => {
            let report = assess_transcription(&response, speech_duration_s);
            (Some(response.recognized_transcript), Some(report))
        }
        Err(message) => {
            let mut report = assess_transcript("", speech_duration_s, None);
            report.evidence = TranscriptEvidence::ExternalTranscription;
            report.issues.push(TranscriptIssue {
                code: TranscriptIssueCode::VerifierFailure,
                message,
            });
            (None, Some(report))
        }
    }
}

#[derive(Debug, clap::Args)]
struct EnrollArgs {
    #[command(flatten)]
    speaker_selection: diarization::SpeakerSelection,

    /// Language spoken in the reference: a supported name, ISO code, or auto.
    /// Passed to the verifier and retained as reference metadata; choose the target
    /// speech language separately with `say --language` for cross-language cloning.
    #[arg(long, value_name = "LANGUAGE")]
    language: Option<SynthesisLanguage>,

    /// Reference audio: WAV/FLAC decode natively; m4a/mp3/aac/ogg/opus route through the first
    /// system decoder found (afconvert on macOS, ffmpeg).
    #[arg(value_name = "REFERENCE_AUDIO")]
    reference_audio: PathBuf,

    /// Explicit model directory or .fttsq model artifact. No network lookup is performed.
    #[arg(long, value_name = "PATH")]
    model: Option<PathBuf>,

    /// Write the enrolled portable `.ftvoice` pack here. Refuses to overwrite an existing file.
    #[arg(short = 'o', long, value_name = "PATH", conflicts_with = "default")]
    output: Option<PathBuf>,

    /// Write MODEL_DIR/default.ftvoice — the enrolled default `ftts say` uses when
    /// `--voice` is absent.
    #[arg(long, conflicts_with = "output")]
    default: bool,

    /// Proceed past a REFUSED enrollment: a reference diagnosed as structurally unusable
    /// (no speech, wall-to-wall clipping) otherwise exits 8 (`enrollment-quality
    /// refusal`). Mere quality WARNINGS never refuse on their own.
    #[arg(long)]
    force: bool,

    /// Replace an existing voice at the destination without asking.
    ///
    /// Interactive runs are asked to confirm instead; this is how a script or an agent gives that
    /// consent up front. The displaced voice is copied to `<path>.bak` either way.
    #[arg(long)]
    overwrite: bool,

    /// Remove late reverberation from the reference before enrolling.
    ///
    /// A room is convolutive, so `--denoise` cannot touch it; this is the lever for a reference
    /// that sounds "wet". It matters because the speaker encoder cannot separate voice from room,
    /// so a reverberant reference enrolls the room as part of the speaker and every utterance the
    /// clone speaks is rendered in it. Off by default: it changes the enrolled identity.
    #[arg(long)]
    dereverb: bool,

    /// Clean stationary noise from the reference before enrolling.
    ///
    /// This is the default whenever the neural denoiser's weights are present (`ftts pull`
    /// fetches them; measured on a static-hiss reference, the cleaned enrollment lands
    /// closer to a clean-source enrollment than the raw recording does). Passing the flag
    /// explicitly additionally engages the classic no-weights spectral subtraction when the
    /// weights are absent, where the automatic path would skip cleanup rather than swap in
    /// a different engine unannounced.
    #[arg(long, overrides_with = "no_denoise")]
    denoise: bool,

    /// Enroll the recording exactly as given, with no noise cleanup.
    #[arg(long, overrides_with = "denoise")]
    no_denoise: bool,
    /// Conditioning path: quality (transcript-backed ICL), quick (x-vector only), or auto
    /// (quality only after successful external recognition, else quick with a loud warning).
    /// The modes are NOT interchangeable equals: continuation-style cloning reproduces
    /// prompt-recording defects, so the quick path says what it skipped.
    #[arg(long, value_enum, default_value_t = EnrollMode::Auto)]
    mode: EnrollMode,

    /// Prefer a six-second excerpt or a complete clean short take. Try a
    /// three-second excerpt if the short take is severely clipped or no
    /// six-second window qualifies. Otherwise fall back to the full recording.
    /// With --transcribe, try up to three ranked excerpts until recognition passes;
    /// AUTO uses the original best-signal clip for QUICK only if every excerpt's text fails.
    /// Preview the candidates with `ftts voice segments REFERENCE_AUDIO`.
    #[arg(long, conflicts_with_all = ["transcript_text", "transcript_file"])]
    select_segment: bool,

    /// Enroll one specific excerpt from the ordered `ftts voice segments` list (1–3).
    /// Supply the words of this excerpt with --transcript-text or --transcript-file,
    /// or use --transcribe. An unavailable rank is an error.
    #[arg(long, conflicts_with = "select_segment", value_name = "RANK",
          value_parser = clap::value_parser!(u8).range(1..=3))]
    segment_rank: Option<u8>,

    /// Select a complete passage from a timed SubRip transcript for this recording.
    /// Preview the ordered passages with `ftts voice segments AUDIO --reference-srt FILE`;
    /// --segment-rank selects one, defaulting to the first. Supplies the passage's exact words.
    #[arg(long, value_name = "FILE", conflicts_with_all = ["select_segment", "transcribe", "transcript_text", "transcript_file"])]
    reference_srt: Option<PathBuf>,

    /// Reference transcript text, verbatim (quality path / AUTO input). The ICL prompt
    /// conditions on exactly these words, so they must match the recording word for word.
    #[arg(long, conflicts_with = "transcript_file", value_name = "TEXT")]
    transcript_text: Option<String>,

    /// Read the reference transcript from a UTF-8 file (one alternative to --transcript-text).
    #[arg(long, value_name = "PATH")]
    transcript_file: Option<PathBuf>,

    /// Obtain the reference words from the selected local recognizer. Accepted text
    /// supplies QUALITY/AUTO conditioning and is stored verbatim in the voice pack.
    /// Requires --transcript-verifier; supports its v1 request with an empty transcript.
    #[arg(long, requires = "transcript_verifier", conflicts_with_all = ["transcript_text", "transcript_file"])]
    transcribe: bool,

    /// Local executable that verifies the reference transcript over versioned JSON stdin/stdout.
    /// It receives the recording path (a private temporary WAV for a selected excerpt);
    /// no shell or network service is invoked by ftts.
    #[arg(long, value_name = "PATH")]
    transcript_verifier: Option<PathBuf>,

    /// Maximum verifier runtime, including input/output (default 30000 ms).
    #[arg(long, value_name = "MILLISECONDS", requires = "transcript_verifier",
          value_parser = clap::value_parser!(u64).range(1..=300_000))]
    verifier_timeout_ms: Option<u64>,

    /// Affirm recording consent non-interactively; interactive runs are asked instead. The
    /// answer — yes or no — is recorded in the pack either way, because a pack that cannot
    /// state its own consent status is worse than one that states `false`.
    #[arg(long)]
    consent_attest: bool,
}

#[derive(Debug, clap::Args)]
struct VoiceArgs {
    #[command(subcommand)]
    command: VoiceCommand,
}

#[derive(Debug, Subcommand)]
enum VoiceCommand {
    /// Inspect a .ftvoice header without synthesizing.
    Inspect {
        path: PathBuf,
        /// Emit only one JSON record, including when stdout is a terminal.
        /// Redirected output is always JSON.
        #[arg(long, alias = "robot")]
        json: bool,
    },
    /// Export an enrolled .ftvoice using --voice-pack private (default), minimal, or portable.
    /// Private retains ICL features; minimal keeps embeddings and source provenance.
    Export {
        path: PathBuf,
        /// New destination. The complete export is published atomically.
        #[arg(short, long, value_name = "PATH")]
        output: PathBuf,
    },
    /// Recover a contributing QUICK voice from a multi-reference mean pack.
    ExtractMember {
        /// Self-contained .ftvoice created by voice audition --compare-mean.
        path: PathBuf,
        /// Member number in input recording order, starting at 1.
        #[arg(value_parser = clap::value_parser!(u8).range(1..=3))]
        member: u8,
        /// New output file for the original single-reference pack.
        #[arg(short, long, value_name = "PATH")]
        output: PathBuf,
    },
    /// Rank reference excerpts by signal quality without loading a model. Prints JSON.
    Segments {
        path: PathBuf,
        #[command(flatten)]
        speaker_selection: diarization::SpeakerSelection,
        /// Show the complete passages and spoken text available from a matching SubRip file.
        #[arg(long, value_name = "FILE")]
        reference_srt: Option<PathBuf>,
    },
    /// Enroll candidate excerpts and compare them with the same fixed English speech probe.
    /// Writes independent QUICK or QUALITY packs and generated WAVs; listen to choose a voice.
    Audition(audition::AuditionArgs),
}

#[derive(Debug, clap::Args)]
struct VoicesArgs {
    /// Instead of listing, synthesize the preview sentence in this built-in voice — the
    /// same sentence the playground's ▶ controls play, so a voice sounds the same on both.
    #[arg(long, value_name = "NAME")]
    preview: Option<String>,

    /// Where `--preview` writes its audio. The format follows the extension exactly as in
    /// `say`. Default: ./ftts-preview-<NAME>.wav
    #[arg(short = 'o', long, value_name = "PATH", requires = "preview")]
    output: Option<PathBuf>,

    /// Explicit .fttsq model artifact for `--preview`. No network lookup is performed.
    #[arg(long, value_name = "PATH", requires = "preview")]
    model: Option<PathBuf>,

    /// Load the model in this process instead of using the resident engine.
    #[arg(long, requires = "preview")]
    no_resident: bool,
}

#[derive(Debug, clap::Args)]
struct ConvertArgs {
    /// Pinned source-weight directory or file.
    #[arg(value_name = "SOURCE")]
    source: PathBuf,

    /// Destination .fttsq path. Refuses to overwrite an existing artifact.
    #[arg(short = 'o', long, value_name = "PATH")]
    output: PathBuf,

    /// Include the pinned speech codec in the same artifact. Accepts its file or model directory.
    #[arg(long, value_name = "SOURCE", conflicts_with = "codec_only")]
    codec: Option<PathBuf>,

    /// Convert SOURCE as a standalone speech codec, preserving every F32 weight exactly.
    #[arg(long, conflicts_with_all = ["codec", "embed_q8", "micro_q8"])]
    codec_only: bool,

    /// EXPERIMENTAL: store the 622 MB cold text embedding as Q8 (group-64 scales) instead of
    /// bf16, roughly halving it. The loader already reads both forms; bf16 remains the default
    /// until the artifact-v2 gates pass (teacher-forced logit parity on the conformance corpus
    /// plus the equivalence-bound listening protocol — frankentts-6ea1). The browser can read
    /// the selected Q8 rows and scales directly from a staged artifact.
    #[arg(long)]
    embed_q8: bool,

    /// EXPERIMENTAL: store the microdecoder's per-depth residual embedding tables and
    /// scoring heads (~126 MB of bf16 across thirty tensors) as per-row Q8 instead,
    /// roughly halving that block. The loader dequantizes both forms; bf16 stays the
    /// default until the artifact-v2 gates pass (per-depth teacher-forced logit KL/top-k
    /// plus the equivalence-bound listening protocol — frankentts-x7bt, following the
    /// --embed-q8 precedent of frankentts-6ea1/NE-008).
    #[arg(long)]
    micro_q8: bool,
}

#[derive(Debug, clap::Args)]
struct PullArgs {
    /// Destination model directory. Defaults to FTTS_MODEL_DIR, then ~/.cache/franken_tts/model.
    #[arg(long, value_name = "PATH")]
    model: Option<PathBuf>,

    /// Re-download every file even when it is already present and verified.
    #[arg(long)]
    force: bool,
}

#[derive(Debug, clap::Args)]
struct RobotArgs {
    #[command(subcommand)]
    command: RobotCommand,
}

#[derive(Clone, Debug, Subcommand)]
enum RobotCommand {
    /// Print the versioned NDJSON event schema.
    Schema {
        /// Which contract to print: the one-shot run contract (v1, the default and the shape
        /// every existing consumer validates), the talk-session contract (v2),
        /// or the manifest-driven batch contract (v1, identified by contract=batch).
        #[arg(default_value = "run")]
        contract: SchemaContract,
    },
    /// Print a versioned machine-readable readiness event.
    Health,
    /// Print available backend routes without probing model weights.
    Backends,
    /// Print the self-test state; no unavailable kernel is reported as passing.
    Selftest,
}

/// Which wire contract `ftts robot schema` prints.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum SchemaContract {
    /// The one-shot run contract (schema v1), frozen by the conformance fixture.
    Run,
    /// The talk-session contract (schema v2).
    Session,
    /// The manifest-driven batch contract (v1, identified by contract=batch).
    Batch,
}

#[derive(Debug, clap::Args)]
struct DoctorArgs {
    /// Emit one JSON object on stdout instead of a human-readable report.
    #[arg(long)]
    json: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum ExecutionProfile {
    Interactive,
    Balanced,
    Throughput,
    Strict,
}

impl ExecutionProfile {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Interactive => "interactive",
            Self::Balanced => "balanced",
            Self::Throughput => "throughput",
            Self::Strict => "strict",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum PacketFrames {
    #[value(name = "1")]
    One,
    #[value(name = "2")]
    Two,
    #[value(name = "4")]
    Four,
    Auto,
}

impl PacketFrames {
    const fn as_str(self) -> &'static str {
        match self {
            Self::One => "1",
            Self::Two => "2",
            Self::Four => "4",
            Self::Auto => "auto",
        }
    }

    /// Codec frames carried by one PCM packet.
    ///
    /// `auto` resolves to 4 here. The autotuner that will choose it per machine is
    /// `frankentts-k-packet-tuning-28u`; until it exists, `auto` means "the balanced default"
    /// rather than a number this call site invented on the spot.
    const fn frames_per_packet(self) -> u8 {
        match self {
            Self::One => 1,
            Self::Two => 2,
            Self::Four | Self::Auto => 4,
        }
    }

    const fn default_for(profile: ExecutionProfile) -> Self {
        match profile {
            ExecutionProfile::Interactive => Self::One,
            ExecutionProfile::Balanced => Self::Four,
            ExecutionProfile::Throughput => Self::Auto,
            ExecutionProfile::Strict => Self::Four,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum MathMode {
    Strict,
    Fast,
}

impl MathMode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Fast => "fast",
        }
    }

    fn active() -> Self {
        if ftts_kernels::f32ref::canonical_norm_requested() {
            Self::Strict
        } else {
            Self::Fast
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum VoicePackProfile {
    Portable,
    Private,
    Minimal,
}

impl VoicePackProfile {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Private => "private",
            Self::Minimal => "minimal",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum NormalizeMode {
    Verbatim,
    Conservative,
    LocaleAware,
}

impl NormalizeMode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Verbatim => "verbatim",
            Self::Conservative => "conservative",
            Self::LocaleAware => "locale-aware",
        }
    }
}

impl From<NormalizeMode> for NormalizationMode {
    fn from(mode: NormalizeMode) -> Self {
        match mode {
            NormalizeMode::Verbatim => Self::Verbatim,
            NormalizeMode::Conservative => Self::Conservative,
            NormalizeMode::LocaleAware => Self::LocaleAware,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum StreamMode {
    Raw,
}

#[derive(Debug, Default)]
struct Environment {
    values: BTreeMap<&'static str, Option<OsString>>,
    stage_budget_values: BTreeMap<OsString, OsString>,
    // Legacy restoration switch: the kernels intentionally interpret presence as on.
    // Keep this developer switch out of the frozen user-facing environment catalogue.
    canonical_norm: bool,
}

impl Environment {
    fn from_process() -> Self {
        let values = robot::DOCUMENTED_ENVIRONMENT
            .iter()
            .map(|&name| (name, std::env::var_os(name)))
            .collect();
        let stage_budget_values = std::env::vars_os()
            .filter(|(name, _)| {
                name.to_str().is_some_and(|name| {
                    name.starts_with("FTTS_STAGE_BUDGET_") && name.ends_with("_MS")
                })
            })
            .collect();
        Self {
            values,
            stage_budget_values,
            canonical_norm: std::env::var_os("FTTS_CANONICAL_NORM").is_some(),
        }
    }

    fn value(&self, name: &'static str) -> Option<&str> {
        self.values.get(name)?.as_deref()?.to_str()
    }

    fn documented_values(&self) -> BTreeMap<String, Option<String>> {
        let mut values = self
            .values
            .iter()
            .map(|(name, value)| {
                (
                    (*name).to_owned(),
                    value
                        .as_ref()
                        .map(|value| value.to_string_lossy().into_owned()),
                )
            })
            .collect::<BTreeMap<_, _>>();
        values.insert("FTTS_STAGE_BUDGET_*_MS".to_owned(), None);
        values.extend(self.stage_budget_values.iter().map(|(name, value)| {
            (
                name.to_string_lossy().into_owned(),
                Some(value.to_string_lossy().into_owned()),
            )
        }));
        values
    }
}

fn environment() -> &'static Environment {
    static ENVIRONMENT: OnceLock<Environment> = OnceLock::new();
    ENVIRONMENT.get_or_init(Environment::from_process)
}

#[derive(Debug)]
struct EffectiveSettings {
    profile: ExecutionProfile,
    packet_frames: PacketFrames,
    math_mode: MathMode,
    voice_pack: VoicePackProfile,
    normalize: NormalizeMode,
}

impl EffectiveSettings {
    fn resolve(cli: &Cli, environment: &Environment) -> Result<Self, FttsError> {
        let profile = cli
            .profile
            .or(parse_env_value(
                environment.value("FTTS_PROFILE"),
                "FTTS_PROFILE",
                ExecutionProfile::value_variants(),
            )?)
            .unwrap_or(ExecutionProfile::Balanced);
        let packet_frames = cli
            .packet_frames
            .or(parse_env_value(
                environment.value("FTTS_PACKET_FRAMES"),
                "FTTS_PACKET_FRAMES",
                PacketFrames::value_variants(),
            )?)
            .unwrap_or_else(|| PacketFrames::default_for(profile));
        let math_mode = match cli.math_mode {
            Some(mode) => mode,
            None => parse_env_value(
                environment.value("FTTS_MATH_MODE"),
                "FTTS_MATH_MODE",
                MathMode::value_variants(),
            )?
            .unwrap_or(if profile == ExecutionProfile::Strict {
                MathMode::Strict
            } else {
                MathMode::Fast
            }),
        };
        // This restoration switch already forces canonical arithmetic inside the
        // kernels, even with a fast profile. Report the contract that will actually run.
        let math_mode = if environment.canonical_norm {
            MathMode::Strict
        } else {
            math_mode
        };
        let voice_pack = cli.voice_pack.unwrap_or(VoicePackProfile::Private);
        let normalize = cli.normalize.unwrap_or(NormalizeMode::Verbatim);
        Ok(Self {
            profile,
            packet_frames,
            math_mode,
            voice_pack,
            normalize,
        })
    }
}

/// Validate after clap has propagated global options to the parsed command. A
/// child argument's requirement cannot reliably see a global option supplied
/// before its subcommand, although that spelling is otherwise valid.
fn validate_pronunciation_mode(
    mode: NormalizationMode,
    rules: &[PronunciationOverride],
) -> Result<(), FttsError> {
    if !rules.is_empty() && mode != NormalizationMode::LocaleAware {
        return Err(FttsError::Usage(
            "--pronounce requires --normalize locale-aware".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
fn normalization_for_say(
    mode: NormalizationMode,
    rules: &[PronunciationOverride],
) -> Result<NormalizationOptions, FttsError> {
    normalization_for_text(mode, rules, None)
}

fn normalization_for_text(
    mode: NormalizationMode,
    rules: &[PronunciationOverride],
    locale: Option<&str>,
) -> Result<NormalizationOptions, FttsError> {
    validate_pronunciation_mode(mode, rules)?;
    if locale.is_some() && mode != NormalizationMode::LocaleAware {
        return Err(FttsError::Usage(
            "--text-locale requires --normalize locale-aware".to_owned(),
        ));
    }
    let locale = locale
        .map(|locale| {
            ["en-US", "en-GB"]
                .into_iter()
                .find(|supported| supported.eq_ignore_ascii_case(locale))
                .map(str::to_owned)
                .ok_or_else(|| FttsError::Usage("--text-locale expects en-US or en-GB".to_owned()))
        })
        .transpose()?;
    let mut options = NormalizationOptions {
        mode,
        locale,
        ..NormalizationOptions::default()
    };
    if rules.is_empty() {
        return Ok(options);
    }
    pronunciation::validate_rules(rules).map_err(|error| FttsError::Usage(error.to_string()))?;
    let mut normalized = rules.to_vec();
    for rule in &mut normalized {
        rule.surface = ftts_model_qwen::tokenizer::normalize_text(
            &rule.surface,
            &NormalizationOptions::default(),
        )
        .map_err(|error| FttsError::Usage(format!("cannot normalize pronunciation: {error}")))?
        .text;
    }
    pronunciation::validate_rules(&normalized)
        .map_err(|error| FttsError::Usage(error.to_string()))?;
    options.pronunciation_lexicon = normalized
        .into_iter()
        .map(|rule| ftts_core::PronunciationEntry {
            // Target speech language is separate from explicit lexicon span matching.
            language: "und".to_owned(),
            surface: rule.surface,
            spoken: rule.spoken,
        })
        .collect();
    Ok(options)
}

fn preview_normalized_text(
    text: &str,
    options: &NormalizationOptions,
) -> Result<String, FttsError> {
    if text.len() > SCAFFOLD_ADMISSION_TEXT_LIMIT_BYTES {
        return Err(FttsError::BudgetTimeout(format!(
            "input exceeds the {}-byte text limit; split the utterance",
            SCAFFOLD_ADMISSION_TEXT_LIMIT_BYTES
        )));
    }
    ftts_model_qwen::tokenizer::normalize_text_bounded(
        text,
        options,
        SCAFFOLD_ADMISSION_TEXT_LIMIT_BYTES,
    )
    .map(|normalized| normalized.text)
    .map_err(|error| match error {
        ftts_model_qwen::tokenizer::TokenizerError::NormalizedTextTooLarge { .. } => {
            FttsError::BudgetTimeout(format!("normalized text exceeds the byte limit: {error}"))
        }
        _ => FttsError::Input(format!("cannot normalize text: {error}")),
    })
}

fn parse_env_value<T>(
    value: Option<&str>,
    name: &str,
    variants: &'static [T],
) -> Result<Option<T>, FttsError>
where
    T: ValueEnum + Copy,
{
    match value {
        None => Ok(None),
        Some(value) => T::from_str(value, true).map(Some).map_err(|_| {
            let choices = variants
                .iter()
                .filter_map(|variant| variant.to_possible_value())
                .map(|variant| variant.get_name().to_owned())
                .collect::<Vec<_>>()
                .join(", ");
            FttsError::Usage(format!("invalid {name}={value:?}; use one of: {choices}"))
        }),
    }
}

/// Capabilities of the concrete I/O handles owned by the process entry point.
///
/// Sink-agnostic command functions cannot infer these from `&mut dyn Write`. Keeping them
/// explicit prevents a library call that writes to a buffer from inheriting the parent process's
/// TTY state and accidentally emitting prose, blocking for input, or corrupting NDJSON.
#[derive(Clone, Copy, Debug, Default)]
struct IoCapabilities {
    human_output: bool,
    can_confirm: bool,
}

fn dispatch(
    cli: Cli,
    environment: &Environment,
    stdin: &mut dyn Read,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
    capabilities: IoCapabilities,
) -> Result<(), FttsError> {
    let pronunciation_rules = match &cli.command {
        Command::MakeVideo(args) => Some((args.pronounce.as_slice(), args.text_locale.as_deref())),
        Command::Talk(args) => Some((args.pronounce.as_slice(), args.text_locale.as_deref())),
        // Say validates inside its run wrapper, before input/model/output access,
        // so a refusal still emits the promised run_error event on stderr.
        _ => None,
    };
    if let Some((rules, locale)) = pronunciation_rules {
        // Missing or incompatible normalization is still a usage error, before
        // reading text, resolving a video label/model, or opening output artifacts.
        normalization_for_text(
            cli.normalize.unwrap_or(NormalizeMode::Verbatim).into(),
            rules,
            locale,
        )?;
    }
    match &cli.command {
        Command::Say(args) => run_say(&cli, args, environment, stdin, stdout, stderr, capabilities),
        Command::Batch(args) => batch::run(&cli, args, environment, stdout),
        Command::PrepareTelephony(args) => write_json_line(
            stdout,
            &telephony::prepare_telephony(
                &args.input,
                &args.ulaw_out,
                &args.wav_out,
                args.input_format,
            )?,
        ),
        Command::MakeVideo(args) => {
            run_make_video(&cli, args, environment, stdin, stdout, stderr, capabilities)
        }
        Command::Enroll(args) => run_enroll(
            args,
            cli.voice_pack.unwrap_or(VoicePackProfile::Private),
            environment,
            stdin,
            stdout,
            capabilities,
        ),
        Command::Voice(VoiceArgs {
            command: VoiceCommand::Inspect { path, json },
        }) => run_voice_inspect(path, stdout, capabilities.human_output && !*json),
        Command::Voice(VoiceArgs {
            command: VoiceCommand::Export { path, output },
        }) => run_voice_export(
            path,
            output,
            cli.voice_pack.unwrap_or(VoicePackProfile::Private),
            stdout,
        ),
        Command::Voice(VoiceArgs {
            command:
                VoiceCommand::ExtractMember {
                    path,
                    member,
                    output,
                },
        }) => run_voice_extract_member(path, *member, output, stdout),
        Command::Voice(VoiceArgs {
            command:
                VoiceCommand::Segments {
                    path,
                    reference_srt,
                    speaker_selection,
                },
        }) => {
            let pcm = synth::decode_reference_audio_any(path)?;
            let ranges = speaker_selection.ranges(pcm.len(), &|| Ok(()))?;
            let (version, selection, candidates) = if let Some(path) = reference_srt {
                let excerpts =
                    captioned_reference::ranked(path, &pcm, ranges.as_deref(), &|| Ok(()))?;
                let candidates = excerpts
                    .iter()
                    .map(|excerpt| {
                        let mut segment = excerpt.segment.to_json();
                        segment["transcript"] = json!(excerpt.transcript);
                        segment
                    })
                    .collect::<Vec<_>>();
                (2, "caption_aligned", candidates)
            } else {
                let (selection, candidates) = if let Some(ranges) = &ranges {
                    (
                        "speaker_turns",
                        diarization::ranked(&pcm, ranges, &|| Ok(()))?,
                    )
                } else {
                    let candidates = segments::ranked(&pcm);
                    (
                        if candidates.is_empty() {
                            "whole_file"
                        } else {
                            "ranked"
                        },
                        candidates,
                    )
                };
                (
                    1,
                    selection,
                    candidates.iter().map(|c| c.to_json()).collect(),
                )
            };
            let mut report = json!({
                "schema_version": version,
                "sample_rate_hz": ftts_model_qwen::speaker::SPEAKER_SAMPLE_RATE_HZ,
                "source_samples": pcm.len(),
                "selection": selection,
                "reference_segments": candidates,
            });
            if let Some(speaker) = &speaker_selection.reference_speaker {
                report["schema_version"] = json!(3);
                report["reference_speaker"] = json!(speaker);
            }
            write_json_line(stdout, &report)
        }
        Command::Voice(VoiceArgs {
            command: VoiceCommand::Audition(args),
        }) => {
            args.validate()?;
            let settings = EffectiveSettings::resolve(&cli, environment)?;
            args.validate_profile(settings.voice_pack)?;
            let model = resolve_model(args.model.as_deref(), environment)?;
            audition::run(
                args,
                Path::new(&model),
                &settings,
                cli.seed.unwrap_or(0),
                enrollment_budget::configured(environment),
                stdout,
            )
        }
        Command::Voices(args) => {
            run_voices(&cli, args, environment, stdin, stdout, stderr, capabilities)
        }
        Command::Card(args) => run_card(args, stdout),
        Command::Convert(args) => run_convert(&cli, args, environment, stdout, stderr),
        Command::Pack { model } => {
            let selected = match model {
                Some(path) => path.clone(),
                None => PathBuf::from(resolve_model(None, environment)?),
            };
            let artifact = if selected.is_dir() {
                synth::ModelBundle::resolve_for_enrollment(&selected)?
                    .canonical_main
                    .ok_or_else(|| FttsError::ArtifactFormat(format!(
                        "{} contains raw weights; run `ftts convert` and pass its .fttsq to `ftts pack`",
                        selected.display()
                    )))?
            } else {
                selected
            };
            write_json_line(stdout, &micro_pack::install(&artifact)?)
        }
        Command::Pull(args) => run_pull(args, environment, stdout),
        // Talk is dispatched in `cli_main` BEFORE the stdio locks exist (see there); by
        // this point it has already run and returned.
        Command::Talk(_) => unreachable!("talk dispatches before the stdio locks are taken"),
        Command::Robot(args) => run_robot(args.command.clone(), environment, stdout),
        Command::Doctor(args) => run_doctor(args, environment, stdout),
        Command::ResidentDaemon(args) => resident::run_daemon(&args.bundle_root),
    }
}

/// `ftts talk`: the live conversation session (bead frankentts-edz0). Model resolution
/// and voice naming reuse `say`'s exact surfaces; transport rules live in `talk`.
fn run_talk_command(
    cli: &Cli,
    args: &TalkArgs,
    environment: &Environment,
) -> Result<(), FttsError> {
    let settings = EffectiveSettings::resolve(cli, environment)?;
    let normalization = normalization_for_text(
        settings.normalize.into(),
        &args.pronounce,
        args.text_locale.as_deref(),
    )?;
    install_talk_signal_handler();
    let model = resolve_model(args.model.as_deref(), environment)?;
    let bundle = synth::ModelBundle::resolve(Path::new(&model))?;
    let voices = |name: &str,
                  cancellation: &ftts_core::CancellationToken|
     -> Result<synth::VoiceConditioning, FttsError> {
        let cancelled = || {
            cancellation.is_cancelled()
                || TALK_STRIKES.load(std::sync::atomic::Ordering::Acquire) > 0
        };
        let budget = enrollment_budget::EnrollmentBudget::with_cancellation_check(
            enrollment_budget::configured(environment),
            &cancelled,
        );
        budget.run(|| {
            let path = match materialize_preset_voice(name) {
                Some(result) => result?,
                None => PathBuf::from(name),
            };
            if args.icl {
                return synth::say_voice_conditioning_with_checkpoint(
                    &bundle,
                    &path,
                    None,
                    &|| budget.engine_checkpoint(),
                );
            }
            synth::speaker_from_voice_with_checkpoint(
                &bundle,
                &path,
                synth::ReferenceCleanup {
                    denoise: None,
                    dereverb: None,
                },
                &|| budget.engine_checkpoint(),
            )
            .map(synth::VoiceConditioning::XVector)
        })
    };
    talk::run_talk_with_conditioning(
        &bundle,
        args.pcm_out.as_ref(),
        &voices,
        normalization,
        cli.seed.unwrap_or(0),
        args.language,
        args.icl,
        args.format,
        args.resident,
    )
}

#[derive(Debug, clap::Args)]
struct TalkArgs {
    /// Share the resident daemon's model with other clients instead of loading
    /// private weights. Connection failures fail the utterance without replay.
    #[arg(long)]
    resident: bool,

    /// Use the transcript and codec frames from QUALITY .ftvoice packs. With
    /// continue:true, synthesis starts once enough target text has arrived to align
    /// with the reference. A final say or flush also starts a shorter turn.
    #[arg(long)]
    icl: bool,

    /// Target speech language for this session, as a supported name, ISO code, or auto.
    #[arg(long, value_name = "LANGUAGE", default_value = "english")]
    language: SynthesisLanguage,

    /// Literal pronunciation override for every utterance in this session (repeatable).
    /// Requires --normalize locale-aware. Incomplete phrases wait for more text or flush.
    #[arg(long, value_name = "SURFACE=SPOKEN")]
    pronounce: Vec<PronunciationOverride>,

    /// Locale for number and currency expansion in every utterance.
    /// Requires --normalize locale-aware. Partial numeric tokens wait for more text or flush.
    #[arg(long, value_name = "LOCALE", value_parser = ["en-US", "en-GB"], ignore_case = true)]
    text_locale: Option<String>,

    /// Model directory (defaults to the standard cache location).
    #[arg(long, value_name = "DIR")]
    model: Option<PathBuf>,
    /// Audio encoding: native 24 kHz PCM or 8 kHz G.711 mu-law in 160-byte packets.
    #[arg(long, value_enum, default_value_t = talk::TalkAudioFormat::S16le)]
    format: talk::TalkAudioFormat,

    /// Write session audio here (file or FIFO). Default on Unix: inherited fd 3.
    /// Required on Windows, where fd inheritance does not exist.
    #[arg(long, value_name = "PATH")]
    pcm_out: Option<PathBuf>,
}

/// A source tensor pinned by the truth-pack inventory and its reviewed storage policy.
#[derive(Clone, Debug)]
struct PinnedMainTensor {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    access_class: AccessClass,
    storage: TensorStoragePolicy,
}

fn run_convert(
    cli: &Cli,
    args: &ConvertArgs,
    environment: &Environment,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> Result<(), FttsError> {
    let run = robot::RunContext::generate();
    let outcome = run_convert_events(cli, args, environment, &run, &mut |event| {
        write_json_line(stdout, event)
    });

    if let Err(error) = &outcome {
        let mut event = run.event(robot::EventType::RunError);
        event.insert("exit_code".to_owned(), json!(error.exit_code().as_u8()));
        event.insert("kind".to_owned(), json!(error.exit_code().description()));
        event.insert("message".to_owned(), json!(error.to_string()));
        event.insert("remediation".to_owned(), json!(error.remediation()));
        event.insert("elapsed_ms".to_owned(), json!(run.elapsed_ms()));
        write_json_line(stderr, &Value::Object(event))?;
    }

    outcome
}

/// Converts the pinned main checkpoint and emits the normal run lifecycle receipt.
///
/// The source mapping owns no writable state. The destination is first created under a unique
/// sibling name with `create_new`, then atomically renamed only after the streaming writer, an
/// `fsync`, and a digest-validating mapped re-read all succeed. We deliberately leave a failed
/// staging file in place for diagnosis rather than deleting data behind the caller's back.
fn run_convert_events(
    cli: &Cli,
    args: &ConvertArgs,
    environment: &Environment,
    run: &robot::RunContext,
    emit: &mut dyn FnMut(&Value) -> Result<(), FttsError>,
) -> Result<(), FttsError> {
    let settings = EffectiveSettings::resolve(cli, environment)?;
    let mut start = run.event(robot::EventType::RunStart);
    start.insert("command".to_owned(), json!("convert"));
    start.insert("profile".to_owned(), json!(settings.profile.as_str()));
    start.insert(
        "packet_frames".to_owned(),
        json!(settings.packet_frames.as_str()),
    );
    start.insert("math_mode".to_owned(), json!(settings.math_mode.as_str()));
    start.insert("stateless".to_owned(), json!(true));
    start.insert("seed".to_owned(), json!(cli.seed));
    start.insert("model".to_owned(), Value::Null);
    start.insert("voice".to_owned(), Value::Null);
    emit(&Value::Object(start))?;
    let mut seq = 0_u64;

    emit_stage(run, emit, "source_preflight", "begin", &mut seq)?;
    let source = if args.codec_only {
        codec_conversion::resolve_source(&args.source)?
    } else {
        resolve_pinned_main_source(&args.source)?
    };
    let mapping = MappedFile::open(&source).map_err(|error| {
        FttsError::Input(format!(
            "cannot memory-map pinned source checkpoint {}: {error}",
            source.display()
        ))
    })?;
    let (manifest, plan) = if args.codec_only {
        codec_conversion::standalone_plan()?
    } else {
        pinned_main_conversion_plan(args.embed_q8, args.micro_q8, args.codec.is_some())?
    };
    let codec_mapping = args
        .codec
        .as_deref()
        .map(|source| {
            let path = codec_conversion::resolve_source(source)?;
            MappedFile::open(&path).map_err(|error| {
                FttsError::Input(format!(
                    "cannot memory-map codec source {}: {error}",
                    path.display()
                ))
            })
        })
        .transpose()?;
    let codec_manifest = if codec_mapping.is_some() {
        let (manifest, _) = codec_conversion::manifest_and_policies()?;
        Some(manifest)
    } else {
        None
    };
    let source_sha256 = if args.codec_only {
        codec_conversion::SHA256
    } else {
        PINNED_MAIN_WEIGHTS_SHA256
    };
    let staging = conversion_staging_path(&args.output)?;
    emit_stage(run, emit, "source_preflight", "end", &mut seq)?;

    emit_stage(run, emit, "convert", "begin", &mut seq)?;
    let destination = std::fs::File::options()
        .write(true)
        .create_new(true)
        .open(&staging)
        .map_err(|error| {
            FttsError::Input(format!(
                "cannot create conversion staging artifact {}: {error}; the output path is never overwritten",
                staging.display()
            ))
        })?;
    let mut sources = vec![SafetensorsConversionSource {
        bytes: mapping.as_slice(),
        manifest: &manifest,
        expected_sha256: source_sha256,
    }];
    if let (Some(mapping), Some(manifest)) = (&codec_mapping, &codec_manifest) {
        sources.push(SafetensorsConversionSource {
            bytes: mapping.as_slice(),
            manifest,
            expected_sha256: codec_conversion::SHA256,
        });
    }
    let destination =
        convert_safetensors_bundle_streaming(&sources, &plan, destination).map_err(|error| {
            FttsError::ArtifactFormat(format!(
                "conversion failed before publication: {error}; staging artifact retained at {}",
                staging.display()
            ))
        })?;
    destination.sync_all().map_err(|error| {
        FttsError::ArtifactFormat(format!(
            "cannot sync converted artifact at {}: {error}; staging artifact retained",
            staging.display()
        ))
    })?;
    drop(destination);
    emit_stage(run, emit, "convert", "end", &mut seq)?;

    emit_stage(run, emit, "verify", "begin", &mut seq)?;
    let verified = MappedFttsq::open(&staging).map_err(|error| {
        FttsError::ArtifactFormat(format!(
            "converted staging artifact did not pass digest re-read: {error}; retained at {}",
            staging.display()
        ))
    })?;
    if verified.reader().source_sha256() != source_sha256 {
        return Err(FttsError::ArtifactFormat(format!(
            "converted staging artifact recorded an unexpected source digest {}; retained at {}",
            verified.reader().source_sha256(),
            staging.display()
        )));
    }
    drop(verified);
    std::fs::rename(&staging, &args.output).map_err(|error| {
        FttsError::ArtifactFormat(format!(
            "converted artifact verified but could not be published from {} to {}: {error}; staging artifact retained",
            staging.display(),
            args.output.display()
        ))
    })?;
    emit_stage(run, emit, "verify", "end", &mut seq)?;

    let mut complete = run.event(robot::EventType::RunComplete);
    complete.insert("exit_code".to_owned(), json!(FttsExitCode::Success.as_u8()));
    complete.insert("elapsed_ms".to_owned(), json!(run.elapsed_ms()));
    complete.insert("frames".to_owned(), json!(0));
    complete.insert("audio_bytes".to_owned(), json!(0));
    emit(&Value::Object(complete))
}

fn resolve_pinned_main_source(source: &Path) -> Result<PathBuf, FttsError> {
    let source = if source.is_dir() {
        source.join(PINNED_MAIN_WEIGHTS_FILENAME)
    } else {
        source.to_owned()
    };
    if !source.is_file() {
        return Err(FttsError::Input(format!(
            "pinned main checkpoint {} does not exist or is not a file; pass model.safetensors or its containing directory",
            source.display()
        )));
    }
    if source.file_name().and_then(|name| name.to_str()) != Some(PINNED_MAIN_WEIGHTS_FILENAME) {
        return Err(FttsError::Input(format!(
            "this converter accepts the pinned main checkpoint named {PINNED_MAIN_WEIGHTS_FILENAME}, not {}",
            source.display()
        )));
    }
    Ok(source)
}

fn conversion_staging_path(output: &Path) -> Result<PathBuf, FttsError> {
    if output.exists() {
        return Err(FttsError::Input(format!(
            "refusing to overwrite existing output {}; choose a new -o path",
            output.display()
        )));
    }
    let parent = output.parent().unwrap_or_else(|| Path::new("."));
    let file_name = output
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            FttsError::Usage("conversion output must name a file, not a directory".to_owned())
        })?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|error| FttsError::Generic(format!("system clock is before UNIX_EPOCH: {error}")))?
        .as_nanos();
    let staging = parent.join(format!(
        ".{file_name}.fttsq-converting-{}-{nonce}",
        std::process::id()
    ));
    Ok(staging)
}

fn pinned_main_conversion_plan(
    embed_q8: bool,
    micro_q8: bool,
    include_codec: bool,
) -> Result<(WeightsManifest, StreamingConversionPlan), FttsError> {
    let specs = pinned_main_tensor_specs(embed_q8, micro_q8)?;
    let codec_policies = if include_codec {
        codec_conversion::manifest_and_policies()?.1
    } else {
        Vec::new()
    };
    let manifest = WeightsManifest::from_expectations(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base main checkpoint",
        specs
            .iter()
            .map(|spec| ExpectedTensor::new(&spec.name, spec.shape.clone(), spec.dtype)),
    );
    let model_config = serde_json::from_str(PINNED_MODEL_CONFIG).map_err(|error| {
        FttsError::Generic(format!(
            "checked-in pinned model config is invalid JSON: {error}"
        ))
    })?;
    let q8_count = specs
        .iter()
        .filter(|spec| spec.storage == TensorStoragePolicy::Q8PerOutputChannel)
        .count();
    let mut quantization_manifest = json!({
        "source": {
            "repository": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            "revision": PINNED_MODEL_REVISION,
            "file": PINNED_MAIN_WEIGHTS_FILENAME,
            "sha256": PINNED_MAIN_WEIGHTS_SHA256,
        },
        "q8_recipe": "symmetric per-output-channel int8; zero_point=0; scale=max_abs(row)/127",
        "q8_tensor_count": q8_count,
        "verbatim_tensor_count": specs.len() - q8_count + codec_policies.len(),
        "q8_scope": match (embed_q8, micro_q8) {
            (true, true) => "talker and residual-code-microdecoder attention/MLP projection matrices, plus the cold text embedding (per-64-element-group scales; --embed-q8) and the microdecoder per-depth embedding/head tables (--micro-q8)",
            (true, false) => "talker and residual-code-microdecoder attention/MLP projection matrices, plus the cold text embedding (per-64-element-group scales; --embed-q8)",
            (false, true) => "talker and residual-code-microdecoder attention/MLP projection matrices, plus the microdecoder per-depth embedding/head tables (--micro-q8)",
            (false, false) => "talker and residual-code-microdecoder attention/MLP projection matrices only",
        },
        "verbatim_scope": if embed_q8 || micro_q8 {
            "norms, non-Q8 embeddings and heads, speaker path, and every tensor outside the reviewed Q8 set"
        } else {
            "norms, heads, embeddings, speaker path, and every tensor outside the reviewed Q8 projection set"
        },
        "embedding_q8": embed_q8,
        "micro_tables_q8": micro_q8,
    });
    if include_codec {
        quantization_manifest["codec_source"] = codec_conversion::provenance();
    }
    let mut plan =
        StreamingConversionPlan::new("qwen3-tts-12hz-0.6b-base", PINNED_MAIN_WEIGHTS_SHA256)
            .license_notice(pinned_license_notice())
            .model_config(model_config)
            .quantization_manifest(quantization_manifest);
    // The browser hydrates and releases the talker prefix before streaming codec tensors.
    // Keep the codec after the main recipe's cold text table so all three deferred classes
    // form a trailing suffix. Putting codec first retains a second, unused codec copy while
    // the talker builds its execution weights. Native mappings accept either section order.
    for spec in specs {
        let conversion = match spec.storage {
            TensorStoragePolicy::Verbatim => {
                TensorConversion::verbatim(&spec.name, &spec.name, spec.access_class)
            }
            TensorStoragePolicy::Q8PerOutputChannel => {
                TensorConversion::q8_per_output_channel(&spec.name, &spec.name, spec.access_class)
            }
            TensorStoragePolicy::Q8PerGroup64 => {
                TensorConversion::q8_per_group_64(&spec.name, &spec.name, spec.access_class)
            }
        };
        plan = plan.tensor(conversion);
    }
    for policy in codec_policies {
        plan = plan.tensor(policy);
    }
    Ok((manifest, plan))
}

fn pinned_main_tensor_specs(
    embed_q8: bool,
    micro_q8: bool,
) -> Result<Vec<PinnedMainTensor>, FttsError> {
    let inventory: Value = serde_json::from_str(PINNED_TENSOR_INVENTORY).map_err(|error| {
        FttsError::Generic(format!(
            "checked-in tensor inventory is invalid JSON: {error}"
        ))
    })?;
    if inventory.get("source_pin").and_then(Value::as_str)
        != Some(&format!(
            "Qwen/Qwen3-TTS-12Hz-0.6B-Base@{PINNED_MODEL_REVISION}"
        ))
    {
        return Err(FttsError::Generic(
            "checked-in tensor inventory does not name the pinned Qwen3-TTS revision".to_owned(),
        ));
    }
    let records = inventory
        .get("tensors")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            FttsError::Generic("checked-in tensor inventory lacks tensors[]".to_owned())
        })?;
    let mut specs = Vec::new();
    for record in records {
        if record.get("source").and_then(Value::as_str) != Some(PINNED_MAIN_WEIGHTS_FILENAME) {
            continue;
        }
        let name = required_inventory_string(record, "name")?.to_owned();
        let dtype = match required_inventory_string(record, "dtype")? {
            "BF16" => Dtype::Bf16,
            "F32" => Dtype::F32,
            other => {
                return Err(FttsError::Generic(format!(
                    "pinned main inventory has unsupported dtype {other:?} for {name}"
                )));
            }
        };
        let shape = record
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                FttsError::Generic(format!("pinned inventory tensor {name} lacks shape[]"))
            })?
            .iter()
            .map(|dimension| {
                dimension
                    .as_u64()
                    .and_then(|dimension| usize::try_from(dimension).ok())
                    .ok_or_else(|| {
                        FttsError::Generic(format!(
                            "pinned inventory tensor {name} has a non-usize shape dimension"
                        ))
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        // The cold text embedding joins the Q8 set only on explicit request: 47.4% of the
        // artifact (census, frankentts-o461), halved by Q8, but it ships as default only
        // after the artifact-v2 gates (frankentts-6ea1). GROUPED scales, not per-row: the
        // most common tokens' rows measured 23.8 dB SQNR under one row scale (their energy
        // is uneven across the row) and 35.0 dB under 64-element groups, for ~19 MB of
        // scales. The loader reads grouped and per-row forms alike.
        let storage = if is_q8_projection(&name) {
            TensorStoragePolicy::Q8PerOutputChannel
        } else if embed_q8 && name == "talker.model.text_embedding.weight" {
            TensorStoragePolicy::Q8PerGroup64
        } else if micro_q8 && is_micro_table(&name) {
            TensorStoragePolicy::Q8PerOutputChannel
        } else {
            TensorStoragePolicy::Verbatim
        };
        specs.push(PinnedMainTensor {
            access_class: main_access_class(&name)?,
            name,
            dtype,
            shape,
            storage,
        });
    }
    if specs.len() != PINNED_MAIN_TENSOR_COUNT {
        return Err(FttsError::Generic(format!(
            "pinned main inventory contains {} tensors, expected {PINNED_MAIN_TENSOR_COUNT}",
            specs.len()
        )));
    }
    Ok(specs)
}

fn required_inventory_string<'a>(record: &'a Value, field: &str) -> Result<&'a str, FttsError> {
    record.get(field).and_then(Value::as_str).ok_or_else(|| {
        FttsError::Generic(format!(
            "checked-in tensor inventory record lacks string {field:?}"
        ))
    })
}

fn is_q8_projection(name: &str) -> bool {
    (name.starts_with("talker.model.layers.")
        || name.starts_with("talker.code_predictor.model.layers."))
        && [
            ".self_attn.q_proj.weight",
            ".self_attn.k_proj.weight",
            ".self_attn.v_proj.weight",
            ".self_attn.o_proj.weight",
            ".mlp.gate_proj.weight",
            ".mlp.up_proj.weight",
            ".mlp.down_proj.weight",
        ]
        .iter()
        .any(|suffix| name.ends_with(suffix))
}

/// The microdecoder's per-depth residual embedding tables and scoring heads: the ~126 MB
/// bf16 block the census flagged as the second-largest wide surface after the cold text
/// embedding (frankentts-o461). Fifteen `[2048, 1024]` tables each side; `--micro-q8`
/// stores them per-row Q8, which halves them and which [`crate::synth`] consumes
/// natively — heads feed the int8 refine path's coarse pass directly, and the embedding
/// gather dequantizes one row at a time (bead frankentts-x7bt).
fn is_micro_table(name: &str) -> bool {
    (name.starts_with("talker.code_predictor.model.codec_embedding.")
        || name.starts_with("talker.code_predictor.lm_head."))
        && name.ends_with(".weight")
}

fn main_access_class(name: &str) -> Result<AccessClass, FttsError> {
    if name == "talker.model.text_embedding.weight" {
        Ok(AccessClass::ColdTextEmbedding)
    } else if name.starts_with("speaker_encoder.") {
        Ok(AccessClass::EnrollmentSpeakerEncoder)
    } else if name.starts_with("talker.code_predictor.")
        || name == "talker.model.codec_embedding.weight"
    {
        Ok(AccessClass::HotRecurrentMicrodecoder)
    } else if name.starts_with("talker.model.")
        || name.starts_with("talker.codec_head.")
        || name.starts_with("talker.text_projection.")
    {
        Ok(AccessClass::HotRecurrentTalker)
    } else {
        Err(FttsError::Generic(format!(
            "pinned main tensor {name} has no reviewed access-class assignment"
        )))
    }
}

fn pinned_license_notice() -> String {
    format!(
        "This artifact contains model weights derived from\n\
         Qwen3-TTS-12Hz-0.6B-Base (https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base)\n\
         and code derived from QwenLM/Qwen3-TTS (https://github.com/QwenLM/Qwen3-TTS).\n\n\
         Copyright 2026 Alibaba Cloud\n\n\
         Licensed under the Apache License, Version 2.0.\n\
         http://www.apache.org/licenses/LICENSE-2.0\n\n\
         CHANGES: the original bfloat16 weights were converted to franken_tts's\n\
         quantized .fttsq container. Tensors were requantized according to the\n\
         artifact's quantization manifest; protected tensors remain verbatim.\n\
         The model graph is re-implemented in Rust.\n\n\
         Apache License, Version 2.0:\n\n{APACHE_LICENSE}"
    )
}

/// The SIGINT/SIGTERM bridge for one `say` run (bead frankentts-astz).
///
/// `ctrlc` delivers signals on its own thread, so the registered closure is ordinary
/// code, not an async-signal handler: the first strike records [`CancelState::tripped`]
/// and trips the engine token (the frame loop notices within one 80 ms frame); any
/// later strike exits immediately with the cancelled code — the behavioral equivalent
/// of restoring the default disposition, so a wedged process can still be killed. The
/// OS hook is installed once per process and each run swaps in its own state; a failed
/// install degrades to the default disposition rather than failing the run.
struct CancelState {
    /// Signal strikes seen so far: first vs force-exit.
    signals: std::sync::atomic::AtomicU32,
    /// Set by the first signal; polled where the token cannot reach — the resident
    /// daemon round-trip, whose wire protocol has no cancel operation.
    tripped: std::sync::atomic::AtomicBool,
    /// Tripped by the first signal; aborts the in-process engine loop.
    token: ftts_core::CancellationToken,
}

impl CancelState {
    fn new() -> Self {
        Self {
            signals: std::sync::atomic::AtomicU32::new(0),
            tripped: std::sync::atomic::AtomicBool::new(false),
            token: ftts_core::CancellationToken::new(),
        }
    }

    /// Whether any cancellation request has landed, by either route.
    fn was_tripped(&self) -> bool {
        self.tripped.load(std::sync::atomic::Ordering::Relaxed) || self.token.is_cancelled()
    }

    fn engine_checkpoint(&self) -> Result<(), ftts_core::EngineError> {
        if self.was_tripped() {
            Err(ftts_core::EngineError::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// What one delivered signal means for the run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StrikeAction {
    /// First signal: cancel cooperatively.
    Trip,
    /// Any later signal: stop now.
    ForceExit,
}

/// The pure two-strike decision, unit-tested here; real delivery timing belongs to
/// the cancellation e2e battery (`frankentts-9t5v`).
fn next_strike_action(signals_seen: u32) -> StrikeAction {
    if signals_seen <= 1 {
        StrikeAction::Trip
    } else {
        StrikeAction::ForceExit
    }
}

/// The ctrlc hook itself, installed on first force. It reads [`ACTIVE_CANCEL`] on
/// every delivery, so later runs replace the served state without touching the OS
/// handler again.
static SIGNAL_HOOK: std::sync::LazyLock<()> = std::sync::LazyLock::new(|| {
    // Best effort by design: if the hook cannot be installed (exotic platform,
    // sandbox), Ctrl-C keeps its default killing disposition instead.
    let _ = ctrlc::set_handler(|| {
        let Ok(guard) = ACTIVE_CANCEL.lock() else {
            return;
        };
        let Some(state) = guard.as_ref().cloned() else {
            drop(guard);
            // No `say` run is served: the strike belongs to a live `ftts talk`
            // session. Strike one cancels cooperatively through the router; any
            // later strike force-exits with the cancelled code.
            let seen = TALK_STRIKES.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1;
            if next_strike_action(seen) == StrikeAction::ForceExit {
                std::process::exit(i32::from(FttsExitCode::Cancelled.as_u8()));
            }
            let talk_inbox = TALK_SIGNAL_INBOX
                .lock()
                .ok()
                .and_then(|armed| armed.clone());
            match talk_inbox {
                Some(inbox) => {
                    // TALK_STRIKES preserves a pending first cancellation when full.
                    // Never park ctrlc's handler: the next strike must still force-exit.
                    match inbox.try_send(crate::talk::RouterIn::Sigint) {
                        Ok(()) | Err(std::sync::mpsc::TrySendError::Full(_)) => {}
                        Err(std::sync::mpsc::TrySendError::Disconnected(_)) => {
                            std::process::exit(i32::from(FttsExitCode::Cancelled.as_u8()));
                        }
                    }
                }
                // The bridge is armed but the router is gone; honour the strike.
                None => std::process::exit(i32::from(FttsExitCode::Cancelled.as_u8())),
            }
            return;
        };
        let seen = state
            .signals
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        drop(guard);
        match next_strike_action(seen) {
            // SAFETY: trip the exact run observed above. Re-reading ACTIVE_CANCEL
            // here would let a completed run A be replaced by run B between the
            // lookup and the trip, incorrectly delivering A's signal to B.
            StrikeAction::Trip => trip_cancel_state(&state),
            StrikeAction::ForceExit => {
                std::process::exit(i32::from(FttsExitCode::Cancelled.as_u8()));
            }
        }
    });
});

static ACTIVE_CANCEL: std::sync::Mutex<Option<std::sync::Arc<CancelState>>> =
    std::sync::Mutex::new(None);

/// Armed by a live `ftts talk` session so SIGINT strikes reach its router
/// ([`crate::talk::RouterIn::Sigint`]: cancel the current utterance, settle its
/// receipt, exit 6). Disarmed when the session ends; strikes with no live session
/// force-exit with the cancelled code, matching the two-strike contract.
static TALK_SIGNAL_INBOX: std::sync::Mutex<
    Option<std::sync::mpsc::SyncSender<crate::talk::RouterIn>>,
> = std::sync::Mutex::new(None);

/// SIGINT strikes seen while no `say` run is served (i.e. during `ftts talk`).
static TALK_STRIKES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Make `state` the run the signal bridge serves.
fn install_cancel_handler(state: std::sync::Arc<CancelState>) {
    LazyLock::force(&SIGNAL_HOOK);
    *ACTIVE_CANCEL.lock().expect("cancel-state mutex poisoned") = Some(state);
}

/// Arm the process-wide signal hook for a `talk` session.
///
/// Unlike one-shot `say`, talk has no [`CancelState`] to install: its first strike travels through
/// [`TALK_SIGNAL_INBOX`] to the session router. The hook still has to be forced before model load,
/// otherwise the operating system retains its default SIGINT disposition and kills the process
/// before the router can settle `speak_cancelled` and `session_end` receipts.
fn install_talk_signal_handler() {
    TALK_STRIKES.store(0, std::sync::atomic::Ordering::Relaxed);
    LazyLock::force(&SIGNAL_HOOK);
}

/// Record cancellation on the exact run selected by the signal handler.
fn trip_cancel_state(state: &CancelState) {
    state
        .tripped
        .store(true, std::sync::atomic::Ordering::Relaxed);
    state.token.cancel();
}

/// Finalize what a cancelled run already delivered and word the disposition for the
/// terminal event's message field — the existing `run_error` shape carries it, no new
/// fields anywhere.
///
/// File sinks get their header patched to exactly the samples that landed: a parseable
/// partial artifact beats a torn file. Compressed targets keep that partial WAV at its
/// staging path and skip the system encoder entirely — handing a truncated file to the
/// encoder would produce garbage or nothing, never a valid `.m4a`, and the event says
/// so. Raw streams count every accepted byte, including any prefix of the final packet.
fn cancelled_run_disposition(audio: AudioOutput, plan: Option<&OutputPlan>) -> FttsError {
    let streamed_bytes = audio.byte_offset();
    let encoding = if audio.is_mulaw() { "mu-law" } else { "PCM" };
    let samples = match audio.finish_recording(false) {
        Ok(samples) => samples,
        Err(error) => {
            return FttsError::Cancelled(format!(
                "cancelled by signal; the partial WAV could not be finalized: {error}"
            ));
        }
    };
    let message = match plan {
        None => {
            format!("cancelled by signal after streaming {streamed_bytes} raw {encoding} bytes")
        }
        Some(plan) => format!(
            "cancelled after {samples} samples; {}",
            plan.partial_location()
        ),
    };
    FttsError::Cancelled(message)
}

/// A transport or synthesis failure after delivery must keep the complete packets already
/// accepted by a file sink, under the original error's exit code.
fn finalize_partial_on_failure(
    audio: AudioOutput,
    plan: Option<&OutputPlan>,
    error: FttsError,
) -> FttsError {
    let Some(plan) = plan else { return error };
    if audio.byte_offset() == 0 {
        return error;
    }
    match audio.finish_recording(false) {
        Ok(samples) => {
            error.with_detail(&format!("{samples} samples; {}", plan.partial_location()))
        }
        Err(finalize_error) => error.with_detail(&format!(
            "could not finalize partial WAV at {}: {finalize_error}",
            plan.wav_path.display()
        )),
    }
}

fn run_say(
    cli: &Cli,
    args: &SayArgs,
    environment: &Environment,
    stdin: &mut dyn Read,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
    capabilities: IoCapabilities,
) -> Result<(), FttsError> {
    let run = robot::RunContext::generate();
    let cancel = std::sync::Arc::new(CancelState::new());
    // File and raw runs can both wait on stdin or an initial lifecycle receipt
    // before model lookup. Install their cancellation state before any such IO.
    install_cancel_handler(cancel.clone());
    // `--stream raw` puts PCM on stdout, so events move to stderr. One contract, chosen once here
    // so no later emission can pick the other stream and interleave NDJSON with audio bytes. The
    // two branches also settle the borrows: in raw mode audio owns `stdout` and events own
    // `stderr`; otherwise events own `stdout` and the raw sink is a discard that never runs.
    let outcome = if args.stream == Some(StreamMode::Raw) {
        run_say_events(
            cli,
            args,
            environment,
            stdin,
            &run,
            SayEventOutput {
                cancel: &cancel,
                raw_audio: stdout,
                human_progress: false,
            },
            &mut |event| write_json_line(stderr, event),
        )
    } else if args.robot || !capabilities.human_output {
        let mut discard = io::sink();
        run_say_events(
            cli,
            args,
            environment,
            stdin,
            &run,
            SayEventOutput {
                cancel: &cancel,
                raw_audio: &mut discard,
                human_progress: false,
            },
            &mut |event| write_json_line(stdout, event),
        )
    } else {
        // A terminal gets the human view of the same lifecycle. The NDJSON contract is untouched:
        // it is what every pipe, file, CI job and agent still receives, because none of them is a
        // terminal. `--robot` forces it back on for a human debugging the stream itself.
        let mut discard = io::sink();
        let destination = args
            .output
            .as_deref()
            .or(args.output_positional.as_deref())
            .map(|path| path.display().to_string());
        let mut presenter = style::SayPresenter::writing_to(destination);
        run_say_events(
            cli,
            args,
            environment,
            stdin,
            &run,
            SayEventOutput {
                cancel: &cancel,
                raw_audio: &mut discard,
                human_progress: true,
            },
            &mut |event| {
                presenter
                    .event(event, stdout)
                    .map_err(|error| FttsError::Generic(format!("cannot write progress: {error}")))
            },
        )
    };

    finish_say_run(outcome, &run, &cancel, stderr)
}

fn finish_say_run(
    outcome: Result<(), FttsError>,
    run: &robot::RunContext,
    cancel: &CancelState,
    stderr: &mut dyn Write,
) -> Result<(), FttsError> {
    let outcome = match outcome {
        Err(error) if cancel.was_tripped() && !matches!(error, FttsError::Cancelled(_)) => {
            Err(FttsError::Cancelled("cancelled by signal".into()))
        }
        result => result,
    };
    if let Err(error) = &outcome {
        // The error is reported on the machine contract, not only as a human line: run_error is a
        // stderr event by definition (see the catalogue), so it goes to stderr on both stream
        // shapes.
        let mut event = run.event(robot::EventType::RunError);
        event.insert("exit_code".to_owned(), json!(error.exit_code().as_u8()));
        event.insert("kind".to_owned(), json!(error.exit_code().description()));
        event.insert("message".to_owned(), json!(error.to_string()));
        event.insert("remediation".to_owned(), json!(error.remediation()));
        event.insert("elapsed_ms".to_owned(), json!(run.elapsed_ms()));
        let reported = write_json_line(stderr, &Value::Object(event));
        if !matches!(error, FttsError::Cancelled(_)) {
            // SIGINT may arrive while the terminal receipt is blocked on a full
            // pipe, after the first cancellation check above. The sink's generic
            // write error must not replace that cancellation with exit code one.
            if reported.is_err() && cancel.was_tripped() {
                return Err(FttsError::Cancelled("cancelled by signal".into()));
            }
            reported?;
        }
    }

    outcome
}

/// `ftts make-video`: synthesize (or take a WAV) and render the branded
/// share video. Frames, waveform, and text are pure Rust (`ftts-video`);
/// `.mp4` goes through the same first-available-system-encoder contract as
/// `ftts say`'s `.m4a` path, and `.y4m` + `.wav` is the native no-encoder
/// output.
fn run_make_video(
    cli: &Cli,
    args: &MakeVideoArgs,
    environment: &Environment,
    stdin: &mut dyn Read,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
    capabilities: IoCapabilities,
) -> Result<(), FttsError> {
    let output = args
        .output
        .clone()
        .or_else(|| args.output_positional.clone())
        .ok_or_else(|| {
            FttsError::Usage(
                "`ftts make-video` needs an output path (`ftts make-video \"text\" out.mp4`)"
                    .to_owned(),
            )
        })?;
    let extension = output
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase);
    let is_mp4 = match extension.as_deref() {
        Some("mp4") => true,
        Some("y4m") => false,
        other => {
            return Err(FttsError::Usage(format!(
                "unsupported video extension `.{}`; use .mp4 (system encoder) or .y4m (native)",
                other.unwrap_or("<none>")
            )));
        }
    };

    // The voice pill needs a human name: an explicit --label wins, a preset
    // keeps its capitalized name, a custom voice shows its file stem. With
    // no voice given, the label follows the same default chain `say` uses
    // (FTTS_DEFAULT_VOICE, then an enrolled default voice, then built-in matt)
    // rather than claiming "Matt" over someone's enrolled voice.
    let capitalize = |raw: &str| {
        let mut chars = raw.chars();
        chars
            .next()
            .map(|first| first.to_uppercase().collect::<String>() + chars.as_str())
            .unwrap_or_else(|| raw.to_owned())
    };
    let stem_of = |path: &Path| {
        path.file_stem()
            .and_then(|stem| stem.to_str())
            .map(str::to_owned)
    };
    let label = args.label.clone().unwrap_or_else(|| {
        if let Some(voice) = &args.voice {
            return stem_of(voice)
                .map(|stem| capitalize(&stem))
                .unwrap_or_else(|| "Voice".to_owned());
        }
        if let Some(audio) = &args.audio {
            // Rendering someone's own recording: name it after the file.
            return stem_of(audio)
                .map(|stem| capitalize(&stem))
                .unwrap_or_else(|| "Voice".to_owned());
        }
        if let Some(default_voice) = environment.value("FTTS_DEFAULT_VOICE")
            && let Some(stem) = stem_of(Path::new(default_voice))
        {
            return capitalize(&stem);
        }
        let enrolled_default = resolve_model(args.model.as_deref(), environment)
            .ok()
            .and_then(|model| synth::ModelBundle::resolve(Path::new(&model)).ok())
            .is_some_and(|bundle| {
                bundle.root.join("default.ftvoice").is_file()
                    || bundle.root.join("default.spk").is_file()
            });
        if enrolled_default {
            "My voice".to_owned()
        } else {
            "Matt".to_owned()
        }
    });

    // Audio: either supplied, or synthesized through the full `say` pipeline
    // (same events, presenter, and resident engine). An mp4 gets a staging
    // WAV that is consumed by the encoder; a y4m synthesizes straight into
    // its `.wav` sibling, which stays as the video's audio track.
    let staging: Option<PathBuf> = if args.audio.is_none() {
        if is_mp4 {
            let mut path = output.as_os_str().to_owned();
            path.push(".ftts-staging.wav");
            Some(PathBuf::from(path))
        } else {
            Some(output.with_extension("wav"))
        }
    } else {
        None
    };
    if let Some(staging_path) = &staging {
        let say_args = SayArgs {
            document: args.document,
            cast: args.cast.clone(),
            subtitles: args.subtitles.clone(),
            chunk_characters: args.chunk_characters,
            language: args.language,
            pronounce: args.pronounce.clone(),
            text_locale: args.text_locale.clone(),
            text: args.text.clone(),
            output_positional: None,
            file: args.file.clone(),
            model: args.model.clone(),
            voice: args.voice.clone(),
            output: Some(staging_path.clone()),
            stream: None,
            format: None,
            check: false,
            robot: false,
            no_resident: args.no_resident,
        };
        run_say(
            cli,
            &say_args,
            environment,
            stdin,
            stdout,
            stderr,
            capabilities,
        )?;
    }
    let audio_path = args
        .audio
        .clone()
        .or_else(|| staging.clone())
        .unwrap_or_default();

    // The video phase reports on the same machine contract as everything else: its own
    // run (the synthesis phase above already closed a `say` run), with `stage` events
    // around rendering and a `run_complete` carrying the video frame count. A terminal
    // gets the human progress line instead; agents were previously left with silence
    // between the say run ending and the process exiting.
    let interactive = capabilities.human_output;
    let settings = EffectiveSettings::resolve(cli, environment)?;
    let run = robot::RunContext::generate();
    let mut seq = 0_u64;
    let emit = |event: &Value, stdout: &mut dyn Write| -> Result<(), FttsError> {
        if interactive {
            return Ok(());
        }
        write_json_line(stdout, event)
    };
    let mut start = run.event(robot::EventType::RunStart);
    start.insert("command".to_owned(), json!("make-video"));
    start.insert("profile".to_owned(), json!(settings.profile.as_str()));
    start.insert(
        "packet_frames".to_owned(),
        json!(settings.packet_frames.as_str()),
    );
    start.insert("math_mode".to_owned(), json!(settings.math_mode.as_str()));
    start.insert("stateless".to_owned(), json!(true));
    start.insert("seed".to_owned(), json!(cli.seed));
    start.insert("model".to_owned(), json!(args.model.as_deref()));
    start.insert("voice".to_owned(), json!(label));
    emit(&Value::Object(start), stdout)?;

    if interactive {
        writeln!(stdout, "rendering video: {}", output.display())
            .map_err(|error| FttsError::Generic(format!("cannot write progress: {error}")))?;
    }
    let request = ftts_video::VideoRequest {
        audio: &audio_path,
        output: &output,
        voice_label: &label,
    };
    emit_stage(
        &run,
        &mut |e| emit(e, stdout),
        "video_render",
        "begin",
        &mut seq,
    )?;
    let mut last_percent = 0usize;
    let mut video_frames = 0_u64;
    let render_result = ftts_video::render(&request, &mut |progress| {
        video_frames = progress.total_frames as u64;
        if !interactive {
            return;
        }
        let percent = progress.frame * 100 / progress.total_frames;
        if percent >= last_percent + 10 || progress.frame == progress.total_frames {
            last_percent = percent;
            let _ = write!(
                stdout,
                "\r  frame {}/{} ({percent}%)",
                progress.frame, progress.total_frames
            );
            let _ = stdout.flush();
        }
    });
    if interactive {
        let _ = writeln!(stdout);
    }
    match &render_result {
        Ok(()) => {
            emit_stage(
                &run,
                &mut |e| emit(e, stdout),
                "video_render",
                "end",
                &mut seq,
            )?;
        }
        Err(message) => {
            // `run_error` is a stderr event by the catalogue, on both stream shapes.
            let mut event = run.event(robot::EventType::RunError);
            let error = FttsError::Generic(message.clone());
            event.insert("exit_code".to_owned(), json!(error.exit_code().as_u8()));
            event.insert("kind".to_owned(), json!(error.exit_code().description()));
            event.insert("message".to_owned(), json!(message));
            event.insert("remediation".to_owned(), json!(error.remediation()));
            event.insert("elapsed_ms".to_owned(), json!(run.elapsed_ms()));
            if !interactive {
                write_json_line(stderr, &Value::Object(event))?;
            }
        }
    }
    render_result.map_err(FttsError::Generic)?;
    let video_bytes = fs::metadata(&output).map_or(0, |meta| meta.len());
    let mut complete = run.event(robot::EventType::RunComplete);
    complete.insert("exit_code".to_owned(), json!(FttsExitCode::Success.as_u8()));
    complete.insert("elapsed_ms".to_owned(), json!(run.elapsed_ms()));
    complete.insert("frames".to_owned(), json!(video_frames));
    // The say run above already reported the PCM bytes; this run's product is the video.
    complete.insert("audio_bytes".to_owned(), json!(0));
    complete.insert("video_bytes".to_owned(), json!(video_bytes));
    emit(&Value::Object(complete), stdout)?;

    // The staging WAV is consumed into the mp4; remove it exactly as the
    // `.m4a` OutputPlan removes its staging file. The `.y4m` path keeps its
    // audio, renamed to the output's `.wav` sibling by the renderer.
    if is_mp4 && let Some(staging_path) = &staging {
        let _ = fs::remove_file(staging_path);
    }
    if interactive {
        writeln!(stdout, "wrote {}", output.display())
            .map_err(|error| FttsError::Generic(format!("cannot write result: {error}")))?;
    }
    Ok(())
}

/// Emit one `stage` event and advance the run's stage counter.
fn emit_stage(
    run: &robot::RunContext,
    emit: &mut dyn FnMut(&Value) -> Result<(), FttsError>,
    name: &str,
    state: &str,
    seq: &mut u64,
) -> Result<(), FttsError> {
    let mut event = run.event(robot::EventType::Stage);
    event.insert("name".to_owned(), json!(name));
    event.insert("seq".to_owned(), json!(*seq));
    event.insert("state".to_owned(), json!(state));
    event.insert("elapsed_ms".to_owned(), json!(run.elapsed_ms()));
    event.insert("budget_ms".to_owned(), Value::Null);
    *seq += 1;
    emit(&Value::Object(event))
}

fn emit_frame_progress(
    run: &robot::RunContext,
    emit: &mut dyn FnMut(&Value) -> Result<(), FttsError>,
    frame: u64,
    total: Option<u64>,
    last: &mut Option<std::time::Instant>,
) -> Result<(), FttsError> {
    if last.is_none_or(|at| at.elapsed() >= std::time::Duration::from_secs(1)) {
        *last = Some(std::time::Instant::now());
        let mut event = run.event(robot::EventType::Frame);
        event.insert("index".to_owned(), json!(frame));
        event.insert("total_estimate".to_owned(), json!(total));
        event.insert("elapsed_ms".to_owned(), json!(run.elapsed_ms()));
        emit(&Value::Object(event))?;
    }
    Ok(())
}

/// The `say` pipeline proper, emitting its lifecycle through `emit`.
///
/// Split out so the caller owns stream selection and the single `run_error` emission point: a
/// pipeline that emitted its own errors would have to know which stream it was on at every `?`.
struct SayEventOutput<'a> {
    cancel: &'a std::sync::Arc<CancelState>,
    raw_audio: &'a mut dyn Write,
    human_progress: bool,
}

fn run_say_events(
    cli: &Cli,
    args: &SayArgs,
    environment: &Environment,
    stdin: &mut dyn Read,
    run: &robot::RunContext,
    output: SayEventOutput<'_>,
    emit: &mut dyn FnMut(&Value) -> Result<(), FttsError>,
) -> Result<(), FttsError> {
    if args.document.is_some() {
        return document::run(cli, args, environment, stdin, run, output, emit);
    }
    let settings = EffectiveSettings::resolve(cli, environment)?;
    let normalization = normalization_for_text(
        settings.normalize.into(),
        &args.pronounce,
        args.text_locale.as_deref(),
    )?;

    // Refuse contradictory format requests before reading text, resolving a model,
    // or creating an output. An omitted format follows the file extension.
    let requested_output = args
        .output
        .clone()
        .or_else(|| args.output_positional.clone());
    let output_plan = requested_output
        .as_deref()
        .map(|path| OutputPlan::for_path_and_format(path, args.format))
        .transpose()?;
    let audio_format = output_plan
        .as_ref()
        .map_or_else(|| args.format.unwrap_or_default(), OutputPlan::audio_format);

    let mut start = run.event(robot::EventType::RunStart);
    start.insert("command".to_owned(), json!("say"));
    start.insert("profile".to_owned(), json!(settings.profile.as_str()));
    start.insert(
        "packet_frames".to_owned(),
        json!(settings.packet_frames.as_str()),
    );
    start.insert("math_mode".to_owned(), json!(settings.math_mode.as_str()));
    start.insert("stateless".to_owned(), json!(true));
    start.insert("seed".to_owned(), json!(cli.seed));
    start.insert("model".to_owned(), json!(args.model.as_deref()));
    start.insert(
        "voice".to_owned(),
        json!(args.voice.as_ref().map(|path| path.display().to_string())),
    );
    emit(&Value::Object(start))?;

    let mut seq = 0u64;

    emit_stage(run, emit, "resolve", "begin", &mut seq)?;
    let text = read_text(args, stdin)?;
    let normalized_text = preview_normalized_text(&text, &normalization)?;
    let model = resolve_model(args.model.as_deref(), environment)?;
    let voice_budget = enrollment_budget::EnrollmentBudget::new(
        enrollment_budget::configured(environment),
        output.cancel,
    );
    let voice = voice_budget.run(|| resolve_requested_voice(args.voice.as_deref(), environment))?;
    emit_stage(run, emit, "resolve", "end", &mut seq)?;

    let request = SynthesisRequest::new(text)
        .with_language(args.language)
        .with_normalization_options(normalization)
        .with_normalization_trace(cli.trace.is_some());

    // Privacy-safe by construction: shape and rule names only, never the text itself. The CLI
    // promises no persisted synthesis history, and an event stream an agent may log is exactly
    // where that promise would leak if this carried the input.
    let mut prepared = run.event(robot::EventType::TextPrepared);
    prepared.insert("normalize".to_owned(), json!(settings.normalize.as_str()));
    prepared.insert(
        "unicode_version".to_owned(),
        json!(ftts_model_qwen::tokenizer::unicode_version()),
    );
    prepared.insert(
        "char_count".to_owned(),
        json!(normalized_text.chars().count()),
    );
    prepared.insert(
        "trace_requested".to_owned(),
        json!(request.trace_normalization),
    );
    emit(&Value::Object(prepared))?;

    emit_stage(run, emit, "admission", "begin", &mut seq)?;
    let admission = admission_plan(&normalized_text, &settings)?;
    drop(normalized_text);
    emit_stage(run, emit, "admission", "end", &mut seq)?;

    if args.check {
        let event = json!({
            "schema_version": ROBOT_SCHEMA_VERSION,
            "event": "check_complete",
            "run_id": run.run_id(),
            "model": model,
            "voice": voice,
            "profile": settings.profile.as_str(),
            "packet_frames": settings.packet_frames.as_str(),
            "math_mode": settings.math_mode.as_str(),
            "voice_pack": settings.voice_pack.as_str(),
            "normalize": settings.normalize.as_str(),
            "normalization_trace_requested": request.trace_normalization,
            "seed": cli.seed,
            "trace": cli.trace.as_ref().map(|path| path.display().to_string()),
            "output": requested_output.as_ref().map(|path| path.display().to_string()),
            "admission": admission,
        });
        emit(&event)?;
        let mut complete = run.event(robot::EventType::RunComplete);
        complete.insert("exit_code".to_owned(), json!(FttsExitCode::Success.as_u8()));
        complete.insert("elapsed_ms".to_owned(), json!(run.elapsed_ms()));
        complete.insert("frames".to_owned(), json!(0));
        complete.insert("audio_bytes".to_owned(), json!(0));
        emit(&Value::Object(complete))?;
        return Ok(());
    }

    // --- audio destination, decided before any model work ----------------------------------
    // A run that synthesizes for thirty seconds and then discovers it has nowhere to put the
    // result has wasted the user's time; the refusal belongs here, before the weights load.
    let raw_stream = args.stream == Some(StreamMode::Raw);
    voice_budget.checkpoint()?;
    let mut audio = match (&output_plan, raw_stream) {
        (Some(plan), false) if audio_format == talk::TalkAudioFormat::Mulaw8Khz => {
            AudioOutput::mulaw_file(&plan.wav_path)?
        }
        (Some(plan), false) => AudioOutput::wav(&plan.wav_path)?,
        (None, true) if audio_format == talk::TalkAudioFormat::Mulaw8Khz => {
            AudioOutput::raw_mulaw()
        }
        (None, true) => AudioOutput::raw(),
        (None, false) => {
            return Err(FttsError::Usage(
                "`ftts say` has nowhere to put the audio; add an output path (`ftts say \"text\" \
                 out.wav`, or `-o PATH`) or `--stream raw` for audio on stdout"
                    .to_owned(),
            ));
        }
        // clap declares every output form and `--stream` mutually exclusive.
        (Some(_), true) => unreachable!("clap enforces the conflict"),
    };

    // --- model load ------------------------------------------------------------------------
    emit_stage(run, emit, "load", "begin", &mut seq)?;
    let bundle = synth::ModelBundle::resolve(Path::new(&model))?;
    // An audio voice source gets the same automatic cleanup as explicit enrollment.
    // Packs already carry their cleaned-audio identity and skip that work.
    let mut say_denoise_report = None;
    let (voice_path, voice_conditioning) = voice_budget.run(|| {
        let voice_path = match voice.as_deref().map(PathBuf::from).or_else(|| {
            // Packs outrank raw vectors when both exist; a pack is what modern enrollment writes.
            ["default.ftvoice", "default.spk"]
                .iter()
                .map(|name| bundle.root.join(name))
                .find(|candidate| candidate.is_file())
        }) {
            Some(path) => path,
            // Any user enrollment or explicit voice outranks the built-in enrolled preset.
            None => materialize_preset_voice(DEFAULT_PRESET_VOICE)
                .expect("the default preset name is a member of PRESET_VOICES")?,
        };
        let denoise_ephemeral = bundle.root.join(synth::DENOISE_ARTIFACT_RELPATH).is_file();
        let conditioning = synth::say_voice_conditioning_with_checkpoint(
            &bundle,
            &voice_path,
            denoise_ephemeral.then_some(&mut say_denoise_report),
            &|| voice_budget.engine_checkpoint(),
        )?;
        Ok((voice_path, conditioning))
    })?;
    let generation_trace = cli
        .trace
        .as_deref()
        .map(|directory| {
            provenance::GenerationTrace::prepare(
                directory,
                run.run_id(),
                cli.seed,
                &bundle,
                &voice_path,
                &voice_conditioning,
            )
        })
        .transpose()?;
    // Trace files describe locally loaded weights. Ordinary requests can reuse the
    // resident model, including raw streams that deliver each codec packet immediately.
    let use_resident = resident::enabled(args.no_resident)
        && generation_trace.is_none()
        && bundle.uses_directory_default();
    let load_inline = || {
        if output.cancel.was_tripped() {
            return Err(FttsError::Cancelled(
                "cancelled before model hydration".into(),
            ));
        }
        if output.human_progress && !args.robot && !raw_stream {
            synth::LoadedModel::load_with_human_progress_and_checkpoint(&bundle, &|| {
                output.cancel.engine_checkpoint()
            })
        } else {
            synth::LoadedModel::load_with_checkpoint(&bundle, &|| output.cancel.engine_checkpoint())
        }
    };
    let loaded = if use_resident {
        None
    } else {
        Some(load_inline()?)
    };
    emit_stage(run, emit, "load", "end", &mut seq)?;

    // --- synthesis -------------------------------------------------------------------------
    // Production sampling consumes the seed today. An omitted seed resolves to zero;
    // reproducibility remains scoped to build + ISA + sampler version + seed.
    let seed = cli.seed.unwrap_or(0);

    let cancel = output.cancel;
    if cancel.was_tripped() {
        return Err(cancelled_run_disposition(audio, output_plan.as_ref()));
    }

    emit_stage(run, emit, "synthesis", "begin", &mut seq)?;
    let resident_audio = if use_resident {
        let buffered_cohort =
            !raw_stream && voice_conditioning.is_xvector() && resident::finite_cohorts();
        let packet_frames = settings.packet_frames.frames_per_packet();
        let resident_started = std::time::Instant::now();
        let mut delivered_frames = 0;
        let mut last_progress = None;
        let mut deliver = |samples: &[f32], frames: u8| {
            audio.deliver_live(
                samples,
                frames,
                AudioDelivery {
                    raw: output.raw_audio,
                    run,
                    emit,
                    seq: &mut seq,
                    cancel,
                },
            )?;
            delivered_frames += u64::from(frames);
            emit_frame_progress(run, emit, delivered_frames, None, &mut last_progress)
        };
        let result = resident::try_synthesize_with_reference(
            &bundle,
            &resident::WireRequest {
                language: request.language,
                text: &request.text,
                normalize: settings.normalize.as_str(),
                text_locale: request.normalization_options.locale.as_deref(),
                trace: request.trace_normalization,
                speaker: voice_conditioning.embedding(),
                seed,
            },
            &args.pronounce,
            match &voice_conditioning {
                synth::VoiceConditioning::Icl {
                    transcript,
                    codec_codes,
                    ..
                } => Some((transcript.as_str(), codec_codes.as_slice())),
                synth::VoiceConditioning::XVector(_) => None,
            },
            if buffered_cohort {
                None
            } else {
                Some(resident::StreamOutput {
                    packet_frames,
                    deliver: &mut deliver,
                })
            },
            // Strike-one must land while the daemon still renders: the poll slice
            // turns the consumed SIGINT into Cancelled within ~100 ms instead of
            // whenever the whole utterance happens to finish (g4zq).
            &|| cancel.was_tripped(),
        );
        let result = result.and_then(|mut rendered| {
            if buffered_cohort && let Some(audio) = rendered.as_mut() {
                // Finite cohorts return a validated complete waveform. Route it
                // through the same output/cancellation path as live packets and
                // release the client buffer before retaining its result metadata.
                let pcm = std::mem::take(&mut audio.pcm);
                let mut ttfa = None;
                let mut ttfa_audible = None;
                for packet in
                    pcm.chunks(usize::from(packet_frames) * ftts_core::audio::SAMPLES_PER_FRAME)
                {
                    if cancel.was_tripped() {
                        return Err(FttsError::Cancelled(
                            "cancelled during buffered resident audio delivery".into(),
                        ));
                    }
                    // The wire validates complete native codec frames; the final
                    // packet can contain fewer frames than the selected cadence.
                    let frames = (packet.len() / ftts_core::audio::SAMPLES_PER_FRAME) as u8;
                    deliver(packet, frames)?;
                    let delivered = resident_started.elapsed();
                    ttfa.get_or_insert(delivered);
                    if ttfa_audible.is_none()
                        && packet
                            .iter()
                            .any(|sample| sample.abs() > synth::AUDIBLE_FLOOR)
                    {
                        ttfa_audible = Some(delivered);
                    }
                }
                // A buffered cohort's generation timestamp precedes delivery.
                // Report when this caller actually received its first audio.
                audio.ttfa = ttfa;
                audio.ttfa_audible = ttfa_audible;
            }
            Ok(rendered)
        });
        if cancel.was_tripped() {
            return Err(cancelled_run_disposition(audio, output_plan.as_ref()));
        }
        match result {
            Err(error) => {
                return Err(finalize_partial_on_failure(
                    audio,
                    output_plan.as_ref(),
                    error,
                ));
            }
            Ok(result) => result,
        }
    } else {
        None
    };
    // Robot-mode resident observability (bead frankentts-xw2v): which path served the
    // request, as a stage pair so the begin/end discipline holds. The stage NAME
    // carries the state — `resident-hit` (daemon served it), `resident-miss`
    // (consulted but none served; inline fallback) — because the strict-closed stage
    // schema has no spare field and zero schema churn is the standing rule. Not
    // emitted when the resident was disabled outright: `--no-resident` runs are
    // ordinary inline runs, not resident events.
    if use_resident {
        let state = if resident_audio.is_some() {
            "hit"
        } else {
            "miss"
        };
        emit_stage(run, emit, &format!("resident-{state}"), "begin", &mut seq)?;
        emit_stage(run, emit, &format!("resident-{state}"), "end", &mut seq)?;
    }
    let audio_result = match resident_audio {
        Some(audio) => audio,
        None => {
            let loaded = match loaded {
                Some(loaded) => loaded,
                // The resident path was requested but no daemon could serve it.
                None => load_inline()?,
            };
            let engine = ftts_core::TtsEngine::from_process_environment()
                .map_err(|error| FttsError::Generic(format!("cannot start the engine: {error}")))?;
            // The engine loop aborts on the SHARED token: one SIGINT trips it through
            // the signal bridge, and `cancel.was_tripped()` is what turns whatever
            // refusal the abort produces into the cancelled disposition below.
            let cancellation = &cancel.token;

            // In-process synthesis streams for real: the engine runs on a scoped thread with
            // a channel-backed PcmPacketSink, and THIS thread — which owns `emit`, the audio
            // sink, and the raw stream — consumes packets as they are decoded, writing PCM
            // and emitting `audio_chunk` (and throttled `frame`) events while generation is
            // still running. Backpressure is the bounded channel: a stalled consumer parks
            // the codec worker, which parks the generator — synthesis slows to the consumer's
            // pace instead of buffering unboundedly. Channel disconnect is the shutdown
            // signal in both directions: the producer dropping its senders ends the consume
            // loop, and the consumer dropping the receiver aborts the producer's next send.
            // One consumer thread serves both pipes, so a stalled EVENT reader also pauses
            // synthesis — bounded and cancel-aware, and the fail-closed consumer contract
            // (drain both streams concurrently) already forbids that consumer shape; the
            // independent-queue design belongs to the talk session, not the one-shot CLI.
            enum Live {
                Packet(Vec<f32>, usize),
                Progress(u64, Option<u64>),
            }
            struct ChannelSink(std::sync::mpsc::SyncSender<Live>);
            impl synth::PcmPacketSink for ChannelSink {
                fn retain_pcm(&self) -> bool {
                    false
                }

                fn deliver(&mut self, samples: &[f32], frames: usize) -> Result<(), FttsError> {
                    self.0
                        .send(Live::Packet(samples.to_vec(), frames))
                        .map_err(|_| {
                            FttsError::Generic(
                                "the live audio consumer stopped accepting packets".to_owned(),
                            )
                        })
                }
            }
            let (live_tx, live_rx) = std::sync::mpsc::sync_channel::<Live>(64);
            let produced = std::thread::scope(|scope| {
                let handle = scope.spawn(|| {
                    // The observer lives inside this closure so that EVERY sender is owned
                    // by the producer side: when synthesis returns, sink and observer drop,
                    // the channel disconnects, and the consume loop below terminates. An
                    // observer outliving the scope would hold a sender forever and deadlock
                    // the loop. Progress sends are try_send — lossy by design (progress
                    // coalesces under pressure); audio uses blocking send and never drops.
                    let progress = std::sync::Mutex::new((live_tx.clone(), None::<u64>));
                    let observer = move |event: ftts_core::SynthesisEvent| {
                        let Ok(mut guard) = progress.lock() else {
                            return;
                        };
                        match event {
                            ftts_core::SynthesisEvent::ResourceAdmission {
                                admitted: true,
                                predicted_max_frames,
                                ..
                            } => guard.1 = Some(predicted_max_frames),
                            ftts_core::SynthesisEvent::FrameProgress { frame } => {
                                let total = guard.1;
                                let _ = guard.0.try_send(Live::Progress(frame, total));
                            }
                            _ => {}
                        }
                    };
                    let mut sink = ChannelSink(live_tx);
                    synth::synthesize(
                        &loaded,
                        &engine,
                        &request,
                        &voice_conditioning,
                        seed,
                        cancellation,
                        &observer,
                        usize::from(settings.packet_frames.frames_per_packet()),
                        None,
                        Some(&mut sink),
                    )
                });

                let mut last_frame_event: Option<std::time::Instant> = None;
                let delivered = consume_live_output(
                    live_rx,
                    || {
                        (raw_stream || audio_format == talk::TalkAudioFormat::Mulaw8Khz)
                            && cancel.was_tripped()
                    },
                    |message| match message {
                        Live::Packet(pcm, frames) => audio.deliver_live(
                            &pcm,
                            u8::try_from(frames).unwrap_or(u8::MAX),
                            AudioDelivery {
                                raw: output.raw_audio,
                                run,
                                emit,
                                seq: &mut seq,
                                cancel,
                            },
                        ),
                        Live::Progress(frame, total) => {
                            emit_frame_progress(run, emit, frame, total, &mut last_frame_event)
                        }
                    },
                );
                let produced = match handle.join() {
                    Ok(result) => result,
                    Err(_) => Err(FttsError::Generic(
                        "the synthesis thread panicked".to_owned(),
                    )),
                };
                // A broken output is the root cause of any induced producer send error.
                delivered.and(produced)
            });
            match produced {
                // The producer may have finished successfully before a signal arrived
                // during delivery of the final queued packet.
                _ if cancel.was_tripped()
                    && (raw_stream
                        || audio_format == talk::TalkAudioFormat::Mulaw8Khz
                        || produced.is_err()) =>
                {
                    return Err(cancelled_run_disposition(audio, output_plan.as_ref()));
                }
                Ok(produced) => produced,
                Err(error) => {
                    return Err(finalize_partial_on_failure(
                        audio,
                        output_plan.as_ref(),
                        error,
                    ));
                }
            }
        }
    };
    if audio.is_mulaw() && cancel.was_tripped() {
        return Err(cancelled_run_disposition(audio, output_plan.as_ref()));
    }
    emit_stage(run, emit, "synthesis", "end", &mut seq)?;

    // --- the output tail ---------------------------------------------------------------------
    let clean_completion = audio_result.stop_reason.is_clean_completion();
    if clean_completion
        && let Err(error) = audio.finish_live(AudioDelivery {
            raw: output.raw_audio,
            run,
            emit,
            seq: &mut seq,
            cancel,
        })
    {
        return Err(if cancel.was_tripped() {
            cancelled_run_disposition(audio, output_plan.as_ref())
        } else {
            finalize_partial_on_failure(audio, output_plan.as_ref(), error)
        });
    }
    if audio.is_mulaw() && cancel.was_tripped() {
        return Err(cancelled_run_disposition(audio, output_plan.as_ref()));
    }
    if audio.byte_offset() == 0 {
        emit_stage(run, emit, "output", "begin", &mut seq)?;
    }
    let streamed_bytes = audio.byte_offset();
    let output_sample_rate_hz = audio.sample_rate_hz();
    let mulaw_output = audio.is_mulaw();
    let samples = audio.finish_recording(clean_completion)?;
    // `audio_bytes` must agree with `samples`, and `samples` now reports what the file really
    // holds after tail trimming. Deriving the byte count from it keeps `run_complete` internally
    // consistent instead of pairing a trimmed sample count with an untrimmed byte count. The raw
    // stream is never trimmed. Mu-law also counts terminal silence padding as bytes,
    // while its sample count describes only valid audio; use the delivered-byte total.
    let audio_bytes = if raw_stream || mulaw_output {
        streamed_bytes
    } else {
        samples * u64::from(ftts_core::audio::BITS_PER_SAMPLE / 8)
    };
    if clean_completion && let Some(plan) = &output_plan {
        plan.finalize(cancel)?;
    }
    emit_stage(run, emit, "output", "end", &mut seq)?;

    if let Some(trace) = generation_trace {
        if mulaw_output {
            trace.finish_encoded(&audio_result, samples, "mulaw-8khz", output_sample_rate_hz)?;
        } else {
            trace.finish(&audio_result, samples)?;
        }
    }
    if !clean_completion {
        // Partial output is finalized and preserved. Keep the closed robot v1 schema:
        // terminal run_error (exit 5), never a successful run_complete on a capped take.
        let error = FttsError::BudgetTimeout(format!(
            "{} after {} frames (limit {}); partial audio preserved; {}",
            audio_result.stop_reason,
            audio_result.frames,
            audio_result.frame_limit,
            audio_result
                .stop_reason
                .remedy()
                .unwrap_or("inspect the generation receipt"),
        ));
        return Err(match &output_plan {
            Some(plan) => error.with_detail(&plan.partial_location()),
            None => error,
        });
    }

    let mut complete = run.event(robot::EventType::RunComplete);
    complete.insert("exit_code".to_owned(), json!(FttsExitCode::Success.as_u8()));
    complete.insert("elapsed_ms".to_owned(), json!(run.elapsed_ms()));
    complete.insert("frames".to_owned(), json!(audio_result.frames));
    complete.insert("audio_bytes".to_owned(), json!(audio_bytes));
    complete.insert("samples".to_owned(), json!(samples));
    if mulaw_output {
        complete.insert("format".to_owned(), json!("mulaw-8khz"));
        complete.insert("sample_rate_hz".to_owned(), json!(output_sample_rate_hz));
    }
    complete.insert(
        "duration_ms".to_owned(),
        json!(samples * 1000 / u64::from(output_sample_rate_hz)),
    );
    complete.insert(
        "prepared_token_count".to_owned(),
        json!(audio_result.prepared_token_count),
    );
    // The product TTFA is time-to-first-AUDIBLE-sample (leading silence must not flatter
    // the number); output that never crosses the audibility floor falls back to the raw
    // first-delivery mark rather than claiming nothing was delivered. One field, one
    // definition — the raw-vs-audible delta is test-receipt material, not event schema.
    if let Some(ttfa) = audio_result.ttfa_audible.or(audio_result.ttfa) {
        complete.insert(
            "ttfa_ms".to_owned(),
            json!(u64::try_from(ttfa.as_millis()).unwrap_or(u64::MAX)),
        );
    }
    emit(&Value::Object(complete))?;
    Ok(())
}

/// Drop the receiver before joining the model thread on every exit, waking any
/// producer that is blocked enqueueing output. Only delivered packets count as PCM.
fn consume_live_output<T>(
    source: std::sync::mpsc::Receiver<T>,
    interrupted: impl Fn() -> bool,
    mut deliver: impl FnMut(T) -> Result<(), FttsError>,
) -> Result<(), FttsError> {
    for message in source {
        if interrupted() {
            return Err(FttsError::Cancelled("cancelled during live output".into()));
        }
        deliver(message)?;
    }
    Ok(())
}

/// Where synthesised PCM goes, and the `audio_chunk` events that describe it.
///
/// The two destinations are mutually exclusive by contract (AGENTS.md agent ergonomics): either
/// events own stdout and audio goes to `-o PATH`, or `--stream raw` gives stdout to PCM and every
/// event goes to stderr. Raw bytes and NDJSON are never interleaved on one stream, so this type
/// owns the decision once instead of leaving it to each call site.
///
/// `audio_chunk` reports the bytes written, never the bytes themselves.
pub enum AudioSink {
    /// A WAV file. The header is finalised on [`AudioSink::finish`], so a run cut short still
    /// leaves a playable file describing the samples that landed.
    Wav(Box<ftts_core::audio::WavWriter<fs::File>>),
    /// Raw little-endian 16-bit PCM on a caller-supplied stream (`--stream raw`).
    RawPcm,
    /// Headerless G.711 mu-law bytes in a native file, without tail trimming.
    MulawFile(fs::File),
    /// Headerless G.711 mu-law on the caller-supplied stream.
    RawMulaw,
    /// `--check` and other non-synthesising paths.
    None,
}

/// Accumulating state for the `audio_chunk` event stream.
pub struct AudioOutput {
    sink: AudioSink,
    byte_offset: u64,
    samples_written: u64,
    mulaw: Option<Mulaw8KhzEncoder>,
    source_packet_frames: u8,
}

/// Handles owned by the one-shot output consumer; both resident and inline
/// synthesis use the same conversion, event emission, and cancellation checks.
struct AudioDelivery<'a> {
    raw: &'a mut dyn Write,
    run: &'a robot::RunContext,
    emit: &'a mut dyn FnMut(&Value) -> Result<(), FttsError>,
    seq: &'a mut u64,
    cancel: &'a CancelState,
}

/// Audio container selected by the output path's extension.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OutputFormat {
    /// Written natively by the pure-Rust WAV writer.
    Wav,
    /// Headerless 8 kHz G.711 mu-law, encoded natively in fixed 20 ms packets.
    Mulaw8Khz,
    /// AAC in an MPEG-4 container, encoded by `afconvert` (macOS) or `ffmpeg`.
    M4a,
    /// MP3, encoded by `lame` or `ffmpeg`.
    Mp3,
    /// FLAC, encoded by `flac` or `ffmpeg`.
    Flac,
}

/// Where native audio bytes land and what happens to them after synthesis.
///
/// WAV and mu-law outputs are written directly by pure Rust. For a compressed
/// container the WAV goes to a sibling staging file
/// and is then handed to the first available *system* encoder — an optional post-step, never a
/// runtime dependency of synthesis itself. No encoder found is a refusal with the tool list,
/// not a silent format switch.
#[derive(Clone, Debug)]
struct OutputPlan {
    /// The path the user asked for.
    final_path: PathBuf,
    /// Where the native sink writes; equals `final_path` for `.wav` or `.ulaw`/`.mulaw`.
    wav_path: PathBuf,
    format: OutputFormat,
}

impl OutputPlan {
    fn for_path(path: &Path) -> Result<Self, FttsError> {
        let extension = path
            .extension()
            .and_then(|extension| extension.to_str())
            .map(str::to_ascii_lowercase);
        let format = match extension.as_deref() {
            Some("wav") | None => OutputFormat::Wav,
            Some("ulaw" | "mulaw") => OutputFormat::Mulaw8Khz,
            Some("m4a" | "aac") => OutputFormat::M4a,
            Some("mp3") => OutputFormat::Mp3,
            Some("flac") => OutputFormat::Flac,
            Some(other) => {
                return Err(FttsError::Usage(format!(
                    "unsupported output extension `.{other}`; use .wav or .ulaw/.mulaw (native), .m4a, .mp3, or \
                     .flac (system encoder)"
                )));
            }
        };
        let wav_path = if matches!(format, OutputFormat::Wav | OutputFormat::Mulaw8Khz) {
            path.to_path_buf()
        } else {
            let mut staging = path.as_os_str().to_owned();
            staging.push(".ftts-staging.wav");
            PathBuf::from(staging)
        };
        Ok(Self {
            final_path: path.to_path_buf(),
            wav_path,
            format,
        })
    }

    fn for_path_and_format(
        path: &Path,
        requested: Option<talk::TalkAudioFormat>,
    ) -> Result<Self, FttsError> {
        let mut plan = Self::for_path(path)?;
        if path.extension().is_none() && requested == Some(talk::TalkAudioFormat::Mulaw8Khz) {
            plan.format = OutputFormat::Mulaw8Khz;
        }
        if let Some(requested) = requested
            && requested != plan.audio_format()
        {
            return Err(FttsError::Usage(format!(
                "output {} conflicts with --format {}; use .ulaw/.mulaw or an extensionless \
                 path for mulaw-8khz, and .wav/.m4a/.mp3/.flac for s16le",
                path.display(),
                match requested {
                    talk::TalkAudioFormat::S16le => "s16le",
                    talk::TalkAudioFormat::Mulaw8Khz => "mulaw-8khz",
                },
            )));
        }
        Ok(plan)
    }

    const fn audio_format(&self) -> talk::TalkAudioFormat {
        match self.format {
            OutputFormat::Mulaw8Khz => talk::TalkAudioFormat::Mulaw8Khz,
            _ => talk::TalkAudioFormat::S16le,
        }
    }

    fn partial_location(&self) -> String {
        match self.format {
            OutputFormat::Wav => format!("partial WAV kept at {}", self.wav_path.display()),
            OutputFormat::Mulaw8Khz => format!(
                "partial 8 kHz mu-law kept at {}; pending conversion audio discarded",
                self.final_path.display(),
            ),
            _ => format!(
                "encoding to {} skipped, partial WAV kept at {}",
                self.final_path.display(),
                self.wav_path.display()
            ),
        }
    }

    /// Encodes the staged WAV, preserving it if cancellation interrupts the encoder.
    fn finalize(&self, cancel: &CancelState) -> Result<(), FttsError> {
        if matches!(self.format, OutputFormat::Wav | OutputFormat::Mulaw8Khz) {
            return Ok(());
        }
        let wav = self.wav_path.as_os_str();
        let target = self.final_path.as_os_str();
        // (encoder, arguments) attempts in preference order; the first tool present decides.
        let attempts: &[(&str, Vec<&std::ffi::OsStr>)] = &match self.format {
            OutputFormat::M4a => [
                (
                    "afconvert",
                    vec![
                        "-f".as_ref(),
                        "m4af".as_ref(),
                        "-d".as_ref(),
                        "aac".as_ref(),
                        wav,
                        target,
                    ],
                ),
                (
                    "ffmpeg",
                    vec![
                        "-y".as_ref(),
                        "-loglevel".as_ref(),
                        "error".as_ref(),
                        "-i".as_ref(),
                        wav,
                        "-c:a".as_ref(),
                        "aac".as_ref(),
                        target,
                    ],
                ),
            ],
            OutputFormat::Mp3 => [
                (
                    "lame",
                    vec!["--quiet".as_ref(), "-V2".as_ref(), wav, target],
                ),
                (
                    "ffmpeg",
                    vec![
                        "-y".as_ref(),
                        "-loglevel".as_ref(),
                        "error".as_ref(),
                        "-i".as_ref(),
                        wav,
                        "-codec:a".as_ref(),
                        "libmp3lame".as_ref(),
                        "-q:a".as_ref(),
                        "2".as_ref(),
                        target,
                    ],
                ),
            ],
            OutputFormat::Flac => [
                (
                    "flac",
                    vec![
                        "--totally-silent".as_ref(),
                        "-f".as_ref(),
                        "-o".as_ref(),
                        target,
                        wav,
                    ],
                ),
                (
                    "ffmpeg",
                    vec![
                        "-y".as_ref(),
                        "-loglevel".as_ref(),
                        "error".as_ref(),
                        "-i".as_ref(),
                        wav,
                        "-c:a".as_ref(),
                        "flac".as_ref(),
                        target,
                    ],
                ),
            ],
            OutputFormat::Wav | OutputFormat::Mulaw8Khz => unreachable!("handled above"),
        };

        let mut tried = Vec::new();
        for (tool, arguments) in attempts {
            if cancel.was_tripped() {
                return Err(self.encoding_cancelled());
            }
            // `tool` is always one of the fixed string literals in `attempts` above — a
            // compile-time allowlist. User-controlled data (the two paths) enters only as argv.
            match std::process::Command::new(tool).args(arguments).spawn() {
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    tried.push(*tool);
                }
                Err(error) => {
                    return Err(FttsError::Generic(format!(
                        "audio encoder `{tool}` could not run: {error}; the synthesized WAV is \
                         preserved at {}",
                        self.wav_path.display()
                    )));
                }
                Ok(mut child) => return self.finish_encoder(tool, &mut child, cancel),
            }
        }
        if cancel.was_tripped() {
            return Err(self.encoding_cancelled());
        }
        Err(FttsError::Generic(format!(
            "no system audio encoder found for {} (tried: {}); install one or use a .wav output. \
             The synthesized WAV is preserved at {}",
            self.final_path.display(),
            tried.join(", "),
            self.wav_path.display()
        )))
    }

    fn encoding_cancelled(&self) -> FttsError {
        FttsError::Cancelled(format!(
            "cancelled during audio encoding; the synthesized WAV is preserved at {}",
            self.wav_path.display()
        ))
    }

    fn finish_encoder(
        &self,
        tool: &str,
        child: &mut std::process::Child,
        cancel: &CancelState,
    ) -> Result<(), FttsError> {
        loop {
            if cancel.was_tripped() {
                let error = self.encoding_cancelled();
                return Err(match stop_encoder(child) {
                    Some(detail) => error.with_detail(&detail),
                    None => error,
                });
            }
            match child.try_wait() {
                Ok(Some(status)) => {
                    // A signal racing the final poll still keeps the recoverable WAV.
                    if cancel.was_tripped() {
                        return Err(self.encoding_cancelled());
                    }
                    if status.success() {
                        // The requested artifact now exists; remove only this run's staging WAV.
                        let _ = fs::remove_file(&self.wav_path);
                        return Ok(());
                    }
                    return Err(FttsError::Generic(format!(
                        "audio encoder `{tool}` exited with {status}; the synthesized WAV is \
                         preserved at {}",
                        self.wav_path.display()
                    )));
                }
                Ok(None) => std::thread::sleep(std::time::Duration::from_millis(25)),
                Err(error) => {
                    let error = FttsError::Generic(format!(
                        "cannot wait for audio encoder `{tool}`: {error}; the synthesized WAV is \
                         preserved at {}",
                        self.wav_path.display()
                    ));
                    return Err(match stop_encoder(child) {
                        Some(detail) => error.with_detail(&detail),
                        None => error,
                    });
                }
            }
        }
    }
}

/// Stop only the selected encoder child and reap it before releasing the request.
fn stop_encoder(child: &mut std::process::Child) -> Option<String> {
    match child.kill() {
        Ok(()) => child
            .wait()
            .err()
            .map(|error| format!("could not reap audio encoder {}: {error}", child.id())),
        Err(kill_error) => match child.try_wait() {
            // The encoder may have exited between the cancellation check and kill.
            Ok(Some(_)) => None,
            Ok(None) => Some(format!(
                "could not stop audio encoder {}: {kill_error}",
                child.id()
            )),
            Err(wait_error) => Some(format!(
                "could not stop audio encoder {}: {kill_error}; could not reap it: {wait_error}",
                child.id()
            )),
        },
    }
}

impl AudioOutput {
    /// Open a WAV file sink.
    ///
    /// # Errors
    ///
    /// If the file cannot be created or the provisional header cannot be written.
    pub fn wav(path: &Path) -> Result<Self, FttsError> {
        let file = fs::File::create(path).map_err(|error| {
            FttsError::Generic(format!(
                "cannot create audio output {}: {error}",
                path.display()
            ))
        })?;
        // File output trims the model's end-of-utterance noise burst (DISC-005). The raw PCM
        // stream deliberately does not: trimming needs the last quarter second held back, and
        // `--stream raw` exists for latency. `FTTS_TRIM_TAIL=0` restores the untrimmed bytes.
        let trim_tail = !matches!(
            std::env::var("FTTS_TRIM_TAIL").ok().as_deref(),
            Some("0") | Some("false")
        );
        let writer = if trim_tail {
            ftts_core::audio::WavWriter::new_trimming_tail(file, ftts_core::audio::SAMPLE_RATE_HZ)
        } else {
            ftts_core::audio::WavWriter::new(file, ftts_core::audio::SAMPLE_RATE_HZ)
        }
        .map_err(|error| {
            FttsError::Generic(format!(
                "cannot write WAV header to {}: {error}",
                path.display()
            ))
        })?;
        Ok(Self {
            sink: AudioSink::Wav(Box::new(writer)),
            byte_offset: 0,
            samples_written: 0,
            mulaw: None,
            source_packet_frames: 1,
        })
    }

    fn mulaw_file(path: &Path) -> Result<Self, FttsError> {
        let file = fs::File::create(path).map_err(|error| {
            FttsError::Generic(format!(
                "cannot create audio output {}: {error}",
                path.display()
            ))
        })?;
        Ok(Self {
            sink: AudioSink::MulawFile(file),
            ..Self::raw_mulaw()
        })
    }

    const fn raw_mulaw() -> Self {
        Self {
            sink: AudioSink::RawMulaw,
            byte_offset: 0,
            samples_written: 0,
            mulaw: Some(Mulaw8KhzEncoder::new()),
            source_packet_frames: 1,
        }
    }

    /// A raw-PCM sink; the caller supplies the stream on each write.
    #[must_use]
    pub const fn raw() -> Self {
        Self {
            sink: AudioSink::RawPcm,
            byte_offset: 0,
            samples_written: 0,
            mulaw: None,
            source_packet_frames: 1,
        }
    }

    /// A sink that discards audio, for paths that synthesise nothing.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            sink: AudioSink::None,
            byte_offset: 0,
            samples_written: 0,
            mulaw: None,
            source_packet_frames: 1,
        }
    }

    /// The stable `sink` string reported in `audio_chunk`.
    #[must_use]
    pub const fn sink_name(&self) -> &'static str {
        match self.sink {
            AudioSink::Wav(_) | AudioSink::MulawFile(_) => "file",
            AudioSink::RawPcm | AudioSink::RawMulaw => "stdout",
            AudioSink::None => "none",
        }
    }

    /// Bytes of audio emitted so far.
    #[must_use]
    pub const fn byte_offset(&self) -> u64 {
        self.byte_offset
    }

    const fn is_mulaw(&self) -> bool {
        matches!(self.sink, AudioSink::MulawFile(_) | AudioSink::RawMulaw)
    }

    const fn sample_rate_hz(&self) -> u32 {
        if self.is_mulaw() {
            MULAW_SAMPLE_RATE_HZ
        } else {
            ftts_core::audio::SAMPLE_RATE_HZ
        }
    }

    fn deliver_live(
        &mut self,
        pcm: &[f32],
        frames: u8,
        mut delivery: AudioDelivery<'_>,
    ) -> Result<(), FttsError> {
        if self.is_mulaw() {
            self.source_packet_frames = frames;
            return self.convert_mulaw(Some(pcm), &mut delivery);
        }
        if self.byte_offset() == 0 {
            emit_stage(delivery.run, delivery.emit, "output", "begin", delivery.seq)?;
        }
        let event = self.write_packet(pcm, delivery.raw, delivery.run.run_id(), frames)?;
        if matches!(self.sink, AudioSink::RawPcm) {
            delivery
                .raw
                .flush()
                .map_err(|error| FttsError::Generic(format!("cannot flush raw PCM: {error}")))?;
        }
        (delivery.emit)(&event)
    }

    /// Flush delayed conversion only after a clean synthesis result. File header
    /// finalization is separate so errors and cancellation can discard this state.
    fn finish_live(&mut self, mut delivery: AudioDelivery<'_>) -> Result<(), FttsError> {
        if self.is_mulaw() {
            self.convert_mulaw(None, &mut delivery)?;
        }
        Ok(())
    }

    fn convert_mulaw(
        &mut self,
        pcm: Option<&[f32]>,
        delivery: &mut AudioDelivery<'_>,
    ) -> Result<(), FttsError> {
        if delivery.cancel.was_tripped() {
            return Err(FttsError::Cancelled(
                "cancelled before mu-law output".into(),
            ));
        }
        let Some(mut encoder) = self.mulaw.take() else {
            return Err(FttsError::Generic("mu-law output has no encoder".into()));
        };
        // Move the fixed encoder state aside while its callback borrows the writer
        // and counters. Restore it even after an error: the core then refuses reuse.
        let mut deliver = |bytes: &[u8; MULAW_FRAME_SAMPLES], valid_samples| {
            if delivery.cancel.was_tripped() {
                return Err(FttsError::Cancelled(
                    "cancelled during mu-law output".into(),
                ));
            }
            if self.byte_offset() == 0 {
                emit_stage(delivery.run, delivery.emit, "output", "begin", delivery.seq)?;
            }
            let event =
                self.write_mulaw_packet(bytes, valid_samples, delivery.raw, delivery.run.run_id())?;
            (delivery.emit)(&event)
        };
        let result = match pcm {
            Some(pcm) => encoder.push(pcm, &mut deliver),
            None => encoder.finish(&mut deliver),
        };
        self.mulaw = Some(encoder);
        result.map_err(|error| match error {
            MulawEncodeError::Sink(error) => error,
            MulawEncodeError::Closed => FttsError::Generic("mu-law output is closed".into()),
        })?;
        // A signal can arrive while the last packet or its event is being flushed.
        // Those bytes still count, but the run cannot claim successful completion.
        if delivery.cancel.was_tripped() {
            return Err(FttsError::Cancelled(
                "cancelled during mu-law output".into(),
            ));
        }
        Ok(())
    }

    fn write_mulaw_packet(
        &mut self,
        packet: &[u8; MULAW_FRAME_SAMPLES],
        valid_samples: usize,
        raw: &mut dyn Write,
        run_id: &str,
    ) -> Result<Value, FttsError> {
        let offset_before = self.byte_offset;
        let samples_before = self.samples_written;
        let writer: &mut dyn Write = match &mut self.sink {
            AudioSink::MulawFile(file) => file,
            AudioSink::RawMulaw => raw,
            _ => return Err(FttsError::Generic("mu-law packet has a PCM sink".into())),
        };
        let mut written = 0;
        while written < packet.len() {
            let count = match writer.write(&packet[written..]) {
                Ok(0) => return Err(FttsError::Generic("mu-law writer made no progress".into())),
                Ok(count) => count,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) if error.kind() == io::ErrorKind::TimedOut => {
                    return Err(FttsError::BudgetTimeout(format!(
                        "{error}; wrote {} mu-law bytes",
                        self.byte_offset,
                    )));
                }
                Err(error) => {
                    return Err(FttsError::Generic(format!("cannot write mu-law: {error}")));
                }
            };
            self.byte_offset += count as u64;
            self.samples_written +=
                ((written + count).min(valid_samples) - written.min(valid_samples)) as u64;
            written += count;
        }
        writer.flush().map_err(|error| {
            if error.kind() == io::ErrorKind::TimedOut {
                FttsError::BudgetTimeout(format!(
                    "cannot flush mu-law: {error}; wrote {} bytes",
                    self.byte_offset
                ))
            } else {
                FttsError::Generic(format!("cannot flush mu-law: {error}"))
            }
        })?;
        let mut event = robot::EventType::AudioChunk.event();
        event.insert("run_id".to_owned(), json!(run_id));
        event.insert("byte_offset".to_owned(), json!(offset_before));
        event.insert("bytes".to_owned(), json!(packet.len()));
        event.insert(
            "duration_ms".to_owned(),
            json!(valid_samples as u64 * 1000 / u64::from(MULAW_SAMPLE_RATE_HZ)),
        );
        event.insert(
            "packet_frames".to_owned(),
            json!(self.source_packet_frames.to_string()),
        );
        event.insert("sink".to_owned(), json!(self.sink_name()));
        event.insert("format".to_owned(), json!("mulaw-8khz"));
        event.insert("sample_rate_hz".to_owned(), json!(MULAW_SAMPLE_RATE_HZ));
        event.insert("samples".to_owned(), json!(valid_samples));
        event.insert("sample_index".to_owned(), json!(samples_before));
        Ok(Value::Object(event))
    }

    /// Write one packet and return its `audio_chunk` event.
    ///
    /// `raw` is where PCM goes under `--stream raw`; it is ignored by the other sinks. The event's
    /// `byte_offset` is the offset *before* this packet, so a consumer can seek with it — on the
    /// RAW stream. On a trimmed file sink the chunk events describe cumulative samples HANDED to
    /// the writer. Each utterance may omit part of its held tail, so these logical offsets stay
    /// monotonic across document chunks while `run_complete.audio_bytes` reports the physical
    /// file size.
    ///
    /// `duration_ms` is derived from the sample count rather than taken from a caller-supplied
    /// clock: it describes how much *audio* this packet holds, which is a property of the samples,
    /// not of how long the run took to produce them.
    ///
    /// # Errors
    ///
    /// If the sink rejects the write.
    pub fn write_packet(
        &mut self,
        pcm: &[f32],
        raw: &mut dyn Write,
        run_id: &str,
        frame_count: u8,
    ) -> Result<Value, FttsError> {
        let offset_before = self.byte_offset;
        let bytes = (pcm.len() * 2) as u64;

        match &mut self.sink {
            AudioSink::Wav(writer) => writer.write_samples(pcm).map_err(|error| {
                FttsError::Generic(format!("cannot write audio samples: {error}"))
            })?,
            AudioSink::RawPcm => {
                let mut buffer = Vec::with_capacity(pcm.len() * 2);
                for sample in pcm {
                    buffer
                        .extend_from_slice(&ftts_core::audio::sample_to_i16(*sample).to_le_bytes());
                }
                let mut remaining = buffer.as_slice();
                while !remaining.is_empty() {
                    let count = match raw.write(remaining) {
                        Ok(0) => {
                            return Err(FttsError::Generic(
                                "raw PCM writer made no progress".into(),
                            ));
                        }
                        Ok(count) => count,
                        Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                        Err(error) if error.kind() == io::ErrorKind::TimedOut => {
                            return Err(FttsError::BudgetTimeout(format!(
                                "{error}; streamed {} raw PCM bytes",
                                self.byte_offset
                            )));
                        }
                        Err(error) => {
                            return Err(FttsError::Generic(format!(
                                "cannot write raw PCM: {error}"
                            )));
                        }
                    };
                    self.byte_offset += count as u64;
                    remaining = &remaining[count..];
                }
            }
            AudioSink::None => {}
            AudioSink::MulawFile(_) | AudioSink::RawMulaw => {
                return Err(FttsError::Usage(
                    "mu-law output requires streaming conversion".into(),
                ));
            }
        }

        if !matches!(self.sink, AudioSink::RawPcm) {
            self.byte_offset += bytes;
        }
        self.samples_written += pcm.len() as u64;

        let mut event = robot::EventType::AudioChunk.event();
        event.insert("run_id".to_owned(), json!(run_id));
        event.insert("byte_offset".to_owned(), json!(offset_before));
        event.insert("bytes".to_owned(), json!(bytes));
        event.insert(
            "duration_ms".to_owned(),
            json!((pcm.len() as u64) * 1000 / u64::from(ftts_core::audio::SAMPLE_RATE_HZ.max(1))),
        );
        event.insert("packet_frames".to_owned(), json!(frame_count.to_string()));
        event.insert("sink".to_owned(), json!(self.sink_name()));
        Ok(Value::Object(event))
    }

    /// Finalise the sink, patching the WAV header to the real length.
    ///
    /// # Errors
    ///
    /// If the header cannot be rewritten.
    pub fn finish(self) -> Result<u64, FttsError> {
        self.finish_recording(true)
    }

    fn finish_recording(self, clean_completion: bool) -> Result<u64, FttsError> {
        let mut samples = self.samples_written;
        if let AudioSink::Wav(writer) = self.sink {
            // Report what the FILE contains, not what was handed to the sink. Tail trimming makes
            // those differ, and `run_complete.samples` claiming audio the file does not hold is a
            // false number in a machine-readable stream: a consumer that trusts it computes the
            // wrong duration. `finish_reporting` exists precisely to close that gap.
            let finished = if clean_completion {
                writer.finish_reporting()
            } else {
                writer.finish_partial_reporting()
            };
            let (_, written) = finished.map_err(|error| {
                FttsError::Generic(format!("cannot finalize the WAV header: {error}"))
            })?;
            samples = written as u64;
        }
        Ok(samples)
    }
}

fn read_text(args: &SayArgs, stdin: &mut dyn Read) -> Result<String, FttsError> {
    let limit = if args.document.is_some() {
        document::MAX_DOCUMENT_BYTES
    } else {
        SCAFFOLD_ADMISSION_TEXT_LIMIT_BYTES
    };
    let text = match (&args.text, &args.file) {
        (Some(text), None) if text == "-" => read_utf8(stdin, "stdin", limit)?,
        (Some(text), None) => {
            if text.len() > limit {
                return Err(FttsError::BudgetTimeout(format!(
                    "input exceeds the {limit}-byte text limit; use --document for bounded narration or split the input"
                )));
            }
            text.clone()
        }
        (None, Some(path)) if path == Path::new("-") => read_utf8(stdin, "stdin", limit)?,
        (None, Some(path)) => {
            let mut file = fs::File::open(path).map_err(|error| {
                FttsError::Input(format!("cannot open text file {}: {error}", path.display()))
            })?;
            read_utf8(&mut file, &path.display().to_string(), limit)?
        }
        (None, None) => {
            return Err(FttsError::Usage(
                "missing text; use `ftts say TEXT`, `ftts say --file PATH`, or `ftts say -`"
                    .to_owned(),
            ));
        }
        (Some(_), Some(_)) => unreachable!("clap enforces the conflict"),
    };

    if text.trim().is_empty() {
        return Err(FttsError::Input(
            "text is empty; provide non-whitespace UTF-8 text to `ftts say`".to_owned(),
        ));
    }
    Ok(text)
}

fn read_utf8(reader: &mut dyn Read, source: &str, limit: usize) -> Result<String, FttsError> {
    let mut bytes = Vec::new();
    reader
        .take(limit.saturating_add(1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|error| {
            FttsError::Input(format!(
                "cannot read {source}: {error}; retry with readable UTF-8 input"
            ))
        })?;
    if bytes.len() > limit {
        return Err(FttsError::BudgetTimeout(format!(
            "{source} exceeds the {limit}-byte text limit; use --document for bounded narration or split the input"
        )));
    }
    String::from_utf8(bytes).map_err(|error| {
        FttsError::Input(format!(
            "{source} is not valid UTF-8: {error}; transcode it before `ftts say`"
        ))
    })
}

fn resolve_model(explicit: Option<&Path>, environment: &Environment) -> Result<String, FttsError> {
    resolve_model_from(
        explicit,
        &model_search_paths(environment),
        default_pull_model_dir(environment).as_deref(),
    )
}

/// The full resolution order — `--model`, then the searched artifact paths (`FTTS_MODEL_DIR`,
/// then the home cache), then the `ftts pull` destination directory, accepted only when it holds
/// a complete bundle. Takes its inputs as data so tests can exercise the order against temp
/// directories without mutating process environment.
fn resolve_model_from(
    explicit: Option<&Path>,
    searched: &[PathBuf],
    pull_dir: Option<&Path>,
) -> Result<String, FttsError> {
    if let Some(path) = explicit {
        // A pinned checkpoint is a *directory* of five files, so `--model DIR` is the natural
        // thing to type and is accepted as such. `.fttsq` is a single file, and both forms reach
        // the same resolver rather than one being a special case documented somewhere else.
        if path.is_dir() {
            return Ok(path.display().to_string());
        }
        return resolve_existing_file(path, "model artifact")
            .map(|path| path.display().to_string());
    }

    // Search locations in order, considering both supported layouts at EACH location.
    // Scanning every canonical artifact first would silently replace an explicit raw
    // FTTS_MODEL_DIR bundle with a lower-priority cached artifact. Within one directory,
    // preserve canonical-first selection, just as ModelBundle::resolve does.
    for path in searched {
        if path.is_file() {
            return Ok(path.display().to_string());
        }
        if let Some(directory) = path.parent()
            && directory.join("model.safetensors").is_file()
        {
            return Ok(directory.display().to_string());
        }
    }

    // The `ftts pull` destination is a *bundle* directory (checkpoints + tokenizer files), not a
    // single artifact, so it counts only when the whole bundle is present — a half-finished pull
    // resolving here would fail later with a less actionable error than the one below.
    if let Some(directory) = pull_dir
        && directory.is_dir()
        && synth::ModelBundle::resolve(directory).is_ok()
    {
        return Ok(directory.display().to_string());
    }

    let searched = searched
        .iter()
        .map(|path| path.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    Err(FttsError::ModelNotFound(format!(
        "no model artifact was found; searched: [{searched}]; run `ftts pull` to fetch the model \
         (~2.0 GB), or pass --model PATH or set FTTS_MODEL_DIR"
    )))
}

fn resolve_optional_file(path: Option<&Path>, label: &str) -> Result<Option<String>, FttsError> {
    path.map(|path| resolve_existing_file(path, label).map(|path| path.display().to_string()))
        .transpose()
}

fn resolve_requested_voice(
    explicit: Option<&Path>,
    environment: &Environment,
) -> Result<Option<String>, FttsError> {
    if let Some(path) = explicit {
        // A bare preset name selects a built-in voice — but only when no such file exists, so
        // `--voice aria` in a directory containing a file named `aria` still means the file.
        if !path.exists()
            && let Some(name) = path.to_str()
            && let Some(materialized) = materialize_preset_voice(name)
        {
            return materialized.map(|path| Some(path.display().to_string()));
        }
        // A failed bare word was probably a preset-name attempt: name the built-ins in the
        // refusal so the user does not have to hunt the docs for the list.
        let looks_like_name =
            path.extension().is_none() && path.components().count() == 1 && !path.exists();
        return resolve_optional_file(Some(path), "voice source").map_err(|error| {
            if looks_like_name {
                FttsError::Input(format!(
                    "{error}; built-in voice names are: {}",
                    preset_names()
                ))
            } else {
                error
            }
        });
    }
    environment
        .value("FTTS_DEFAULT_VOICE")
        .map(Path::new)
        .map(|path| resolve_existing_file(path, "FTTS_DEFAULT_VOICE"))
        .transpose()
        .map(|path| path.map(|path| path.display().to_string()))
}

fn enrollment_segments(
    args: &EnrollArgs,
    pcm: &[f32],
    speaker_ranges: Option<&[std::ops::Range<usize>]>,
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
) -> Result<Vec<ftts_artifacts::voice::ReferenceSegment>, FttsError> {
    if !args.select_segment && args.segment_rank.is_none() && speaker_ranges.is_none() {
        return Ok(Vec::new());
    }
    let candidates = if let Some(ranges) = speaker_ranges {
        let chosen = diarization::ranked(pcm, ranges, checkpoint)?;
        if chosen.is_empty() {
            return Err(FttsError::EnrollmentQualityRefusal(
                "no usable exclusive reference excerpt of at least three seconds for the requested speaker".into(),
            ));
        }
        chosen
    } else {
        segments::ranked_with_checkpoint(pcm, checkpoint)?
    };
    let Some(rank) = args.segment_rank else {
        return Ok(candidates);
    };
    // Only the requested clip belongs in this recipe: its first interval is the
    // one encoded, and the pack format requires descending scores.
    candidates
        .get(usize::from(rank) - 1)
        .copied()
        .map(|clip| vec![clip])
        .ok_or_else(|| FttsError::Input(format!(
            "reference segment rank {rank} is unavailable ({} ranked excerpts); preview this file with `ftts voice segments`",
            candidates.len()
        )))
}

fn run_enroll(
    args: &EnrollArgs,
    privacy: VoicePackProfile,
    environment: &Environment,
    stdin: &mut dyn Read,
    stdout: &mut dyn Write,
    capabilities: IoCapabilities,
) -> Result<(), FttsError> {
    let cancellation = std::sync::Arc::new(CancelState::new());
    install_cancel_handler(std::sync::Arc::clone(&cancellation));
    run_enroll_with_cancellation(
        args,
        privacy,
        environment,
        stdin,
        stdout,
        capabilities,
        &cancellation,
    )
    .map_err(|error| {
        if cancellation.was_tripped() {
            FttsError::Cancelled("voice enrollment cancelled".to_owned())
        } else {
            error
        }
    })
}

fn run_enroll_with_cancellation(
    args: &EnrollArgs,
    privacy: VoicePackProfile,
    environment: &Environment,
    stdin: &mut dyn Read,
    stdout: &mut dyn Write,
    capabilities: IoCapabilities,
    cancellation: &CancelState,
) -> Result<(), FttsError> {
    let budget = enrollment_budget::EnrollmentBudget::new(
        enrollment_budget::configured(environment),
        cancellation,
    );
    let checkpoint = || budget.checkpoint();
    checkpoint()?;
    if args.reference_srt.is_some()
        && (args.mode == EnrollMode::Quick || privacy == VoicePackProfile::Minimal)
    {
        return Err(FttsError::Usage(
            "--reference-srt requires auto or quality mode and a private or portable voice pack"
                .into(),
        ));
    }
    if args.transcribe && (args.mode == EnrollMode::Quick || privacy == VoicePackProfile::Minimal) {
        return Err(FttsError::Usage(
            "--transcribe requires auto or quality mode and a private or portable voice pack"
                .to_owned(),
        ));
    }
    let auto_segment = args.select_segment
        || (args.speaker_selection.reference_speaker.is_some()
            && args.segment_rank.is_none()
            && args.reference_srt.is_none());
    if auto_segment && (args.transcript_text.is_some() || args.transcript_file.is_some()) {
        return Err(FttsError::Usage(
            "preview the requested speaker with ftts voice segments and choose --segment-rank when supplying excerpt text".into(),
        ));
    }
    if auto_segment
        && !args.transcribe
        && (args.mode == EnrollMode::Quality || args.transcript_verifier.is_some())
    {
        return Err(FttsError::Usage(
            "automatic segment selection requires --transcribe with --transcript-verifier to obtain words from the exact excerpt for QUALITY; use --mode quick for transcript-free enrollment".to_owned(),
        ));
    }
    let started = std::time::Instant::now();
    if privacy == VoicePackProfile::Minimal {
        resolve_enroll_pack_mode(args.mode, None, privacy)?;
    }
    let model = resolve_model(args.model.as_deref(), environment)?;
    let bundle = synth::ModelBundle::resolve_for_enrollment(Path::new(&model))?;
    let output = match (&args.output, args.default) {
        (Some(path), false) => path.clone(),
        (None, true) => bundle.root.join("default.ftvoice"),
        (None, false) => {
            return Err(FttsError::Usage(
                "`ftts enroll` needs -o PATH or --default; enrollment never overwrites a voice source"
                    .to_owned(),
            ));
        }
        (Some(_), true) => unreachable!("clap enforces the conflict"),
    };

    // QUICK/minimal never read a transcript or invoke a verifier they cannot use.
    let transcript = read_enrollment_transcript(args, privacy)?;

    let mut denoise_report = None;
    let mut dereverb_report = None;
    let denoise = if args.no_denoise {
        false
    } else {
        args.denoise || bundle.root.join(synth::DENOISE_ARTIFACT_RELPATH).is_file()
    };

    // Decode once. Diagnostics state what was measured BEFORE the user hears any defect in
    // their clone; the usability gate refuses structurally unusable input (no speech at all)
    // with exit 8 unless --force says otherwise.
    let decoded = (|| {
        let source = reference_source::ReferenceSource::capture_with_checkpoint(
            &args.reference_audio,
            &checkpoint,
        )?;
        let pcm =
            synth::decode_reference_audio_any_with_checkpoint(&args.reference_audio, &checkpoint)?;
        Ok::<_, FttsError>((source, pcm))
    })();
    checkpoint()?;
    let (source, raw_pcm) = decoded?;
    let speaker_ranges = args.speaker_selection.ranges(raw_pcm.len(), &checkpoint)?;
    let (mut candidates, transcript) = if let Some(path) = &args.reference_srt {
        let excerpts =
            captioned_reference::ranked(path, &raw_pcm, speaker_ranges.as_deref(), &checkpoint)?;
        let rank = args.segment_rank.unwrap_or(1);
        let chosen = excerpts.into_iter().nth(usize::from(rank - 1)).ok_or_else(|| {
            FttsError::EnrollmentQualityRefusal(format!(
                "no usable caption-aligned reference at rank {rank}; preview passages with ftts voice segments --reference-srt"
            ))
        })?;
        (vec![chosen.segment], Some(chosen.transcript))
    } else {
        (
            enrollment_segments(args, &raw_pcm, speaker_ranges.as_deref(), &checkpoint)?,
            transcript,
        )
    };
    checkpoint()?;
    let selected_transcription = if auto_segment && args.transcribe && !candidates.is_empty() {
        let selection = enrollment_selection::select(args, &raw_pcm, &candidates, &source, &budget);
        checkpoint()?;
        let selection = selection?;
        for rejected in &selection.rejected {
            style::warn(
                stdout,
                &format!(
                    "reference excerpt rank {} rejected for transcript-backed enrollment: {}",
                    rejected.rank, rejected.reason,
                ),
            )
            .map_err(output_error)?;
        }
        if selection.index > 0 {
            style::info(
                stdout,
                &format!(
                    "using recognition-backed reference rank {}; rejected higher-ranked excerpts are not part of this voice recipe",
                    selection.index + 1,
                ),
            )
            .map_err(output_error)?;
            // As with an explicit --segment-rank choice, only the accepted
            // interval belongs in the recipe. Its lower signal score cannot
            // precede rejected higher scores in the artifact's ranked list.
            candidates = vec![candidates[selection.index]];
        }
        Some((selection.transcript, Some(selection.assessment)))
    } else {
        None
    };
    let raw_pcm = if let Some(chosen) = candidates.first() {
        let rate = f64::from(ftts_model_qwen::speaker::SPEAKER_SAMPLE_RATE_HZ);
        style::info(
            stdout,
            &format!(
                "selected reference excerpt {:.2}–{:.2} s (signal score {}/10000)",
                chosen.start_sample as f64 / rate,
                chosen.end_sample as f64 / rate,
                chosen.score_bps
            ),
        )
        .map_err(output_error)?;
        raw_pcm[chosen.start_sample as usize..chosen.end_sample as usize].to_vec()
    } else {
        if args.select_segment {
            style::info(
                stdout,
                "using the complete reference (short recording or no suitable excerpt)",
            )
            .map_err(output_error)?;
        }
        raw_pcm
    };
    let dx = diagnostics::diagnose(&raw_pcm, synth::reverb_time_s(&raw_pcm).map(f64::from));
    checkpoint()?;
    for warning in dx.warnings() {
        style::warn(stdout, &warning)
            .map_err(|error| FttsError::Generic(format!("cannot write warning: {error}")))?;
    }
    if let Some(reason) = unusable_reference_reason(&dx, raw_pcm.len()) {
        if args.force {
            style::warn(
                stdout,
                &format!("forcing enrollment of unusable reference: {reason}"),
            )
            .map_err(|error| FttsError::Generic(format!("cannot write warning: {error}")))?;
        } else {
            return Err(FttsError::EnrollmentQualityRefusal(format!(
                "{reason}; pass --force to enroll it anyway"
            )));
        }
    }

    let speech_samples: usize = diagnostics::voice_activity_regions(&raw_pcm)
        .into_iter()
        .map(|(start, end)| end - start)
        .sum();
    checkpoint()?;
    let (transcript, assessment) = selected_transcription.unwrap_or_else(|| {
        prepare_enrollment_transcript(
            args,
            transcript,
            raw_pcm.len(),
            speech_samples as f64 / 24_000.0,
            (!candidates.is_empty()).then_some(raw_pcm.as_slice()),
            &|| budget.stop_requested(),
        )
    });
    // Cancellation and the active-work deadline are never AUTO-mode reasons to
    // proceed with a QUICK clone, even when the helper reports a generic failure.
    checkpoint()?;
    let verified = source.verified_digest();
    checkpoint()?;
    let source_hash = verified?;
    let resolved = resolve_enroll_pack_mode(args.mode, assessment.as_ref(), privacy)?;
    if matches!(resolved, ResolvedEnrollMode::Quality) {
        bundle.require_enrollment_codec()?;
    }
    match &resolved {
        ResolvedEnrollMode::Quick { reason } => style::warn(
            stdout,
            &format!("QUICK mode — x-vector only, no ICL conditioning ({reason})"),
        ),
        ResolvedEnrollMode::Quality
            if assessment.as_ref().is_some_and(|report| {
                report.evidence == TranscriptEvidence::ExternalTranscription
            }) =>
        {
            style::ok(
                stdout,
                "reference transcript supplied by the selected speech recognizer",
            )
        }
        ResolvedEnrollMode::Quality
            if assessment
                .as_ref()
                .is_some_and(TranscriptReport::is_recognition_verified) =>
        {
            style::ok(
                stdout,
                "reference transcript agrees with external recognition",
            )
        }
        ResolvedEnrollMode::Quality => style::warn(
            stdout,
            "QUALITY uses your supplied transcript after local text/duration checks only; \
             no recognizer confirmed the words. Check the transcript against the recording \
             or supply --transcript-verifier for independent recognition.",
        ),
    }
    .map_err(|error| FttsError::Generic(format!("cannot write transcript assessment: {error}")))?;

    // Keep one verified integrated artifact across both encoder stages, including any
    // interactive consent wait. A pathname replacement must not mix two models in one voice.
    let enrollment_artifact = if matches!(resolved, ResolvedEnrollMode::Quality)
        && bundle.canonical_main.as_deref() == Some(bundle.codec.as_path())
    {
        Some(MappedFttsq::open(&bundle.codec).map_err(|error| {
            FttsError::ArtifactFormat(format!("cannot open integrated enrollment model: {error}"))
        })?)
    } else {
        None
    };
    let mut enrollment = match enrollment_artifact.as_ref() {
        Some(artifact) => synth::ReferenceEnrollment::from_mapped(&bundle, artifact),
        None => synth::ReferenceEnrollment::new(&bundle),
    };
    let encoded = enrollment.encode_with_checkpoint(
        raw_pcm,
        synth::ReferenceCleanup {
            denoise: denoise.then_some(&mut denoise_report),
            dereverb: args.dereverb.then_some(&mut dereverb_report),
        },
        &|| budget.engine_checkpoint(),
    );
    checkpoint()?;
    let (speaker, cleaned_pcm) = encoded?;
    drop(enrollment);
    if let Some(report) = dereverb_report {
        style::ok(
            stdout,
            &format!(
                "dereverberated reference {}",
                style::detail(&format!(
                    "RT60-equivalent {:.2} → {:.2} s",
                    report.before_rt60_s, report.after_rt60_s
                )),
            ),
        )
        .map_err(|error| FttsError::Generic(format!("cannot write dereverb report: {error}")))?;
    }
    if let Some(report) = denoise_report {
        let moved = report.before_dbfs - report.after_dbfs;
        style::ok(
            stdout,
            &format!(
                "denoised reference {}",
                style::detail(&format!(
                    "pause floor {:.1} → {:.1} dBFS ({moved:.1} dB quieter)",
                    report.before_dbfs, report.after_dbfs
                )),
            ),
        )
        .map_err(|error| FttsError::Generic(format!("cannot write denoise report: {error}")))?;
    }

    // Consent: affirmed via flag or interactively; either way the ANSWER is what the pack
    // records. A silent default would make every pack lie by omission.
    let consent_method = if args.consent_attest {
        ftts_artifacts::voice::ConsentMethod::Flag
    } else {
        ftts_artifacts::voice::ConsentMethod::Interactive
    };
    checkpoint()?;
    let consent_attested = args.consent_attest
        || budget
            .excluding_wait(|| {
                style::confirm(
                    stdin,
                    stdout,
                    "Do you have the right to clone this voice? (recorded in the pack)",
                    capabilities.can_confirm,
                )
            })?
            .map_err(|error| FttsError::Generic(format!("cannot read a reply: {error}")))?
            .unwrap_or_default();
    if !consent_attested {
        style::warn(stdout, "pack will record consent: NOT ATTESTED")
            .map_err(|error| FttsError::Generic(format!("cannot write warning: {error}")))?;
    }
    checkpoint()?;

    // QUALITY adds the ICL identity block: codec tokens cut from the SAME cleaned audio the
    // embedding came from, so one pack conditions one voice, not two.
    let (codec_codes, pack_transcript) = match resolved {
        ResolvedEnrollMode::Quality => {
            let encoded =
                bundle.encode_reference_codes(&cleaned_pcm, enrollment_artifact.as_ref(), &|| {
                    budget.engine_checkpoint()
                });
            checkpoint()?;
            let codes = encoded?;
            (Some(codes), transcript)
        }
        ResolvedEnrollMode::Quick { .. } => (None, None),
    };

    let speech_regions = crate::diagnostics::voice_activity_regions(&cleaned_pcm)
        .into_iter()
        .map(|(start, end)| (start as u64, end as u64))
        .collect();
    let pack = assemble_enrollment_pack(AssemblePackInput {
        language: reference_language(args),
        profile: match privacy {
            VoicePackProfile::Portable => ftts_artifacts::voice::VoiceProfile::Portable,
            VoicePackProfile::Private => ftts_artifacts::voice::VoiceProfile::Private,
            VoicePackProfile::Minimal => ftts_artifacts::voice::VoiceProfile::Minimal,
        },
        consent: ftts_artifacts::voice::ConsentAttestation {
            attested: consent_attested,
            method: consent_method,
        },
        transcript: pack_transcript,
        speech_regions,
        diagnostics: mirror_diagnostics(&dx),
        preprocessing: ftts_artifacts::voice::PreprocessingRecipe {
            target_sample_rate_hz: 24_000,
            resampler: "lanczos6".to_owned(),
            reference_segments: candidates,
            denoise: denoise_report.map(|report| ftts_artifacts::voice::CleanupRecord {
                engine: report.engine.to_owned(),
                before: f64::from(report.before_dbfs),
                after: f64::from(report.after_dbfs),
            }),
            dereverb: dereverb_report.map(|report| ftts_artifacts::voice::CleanupRecord {
                engine: "spectral-dereverb".to_owned(),
                before: f64::from(report.before_rt60_s),
                after: f64::from(report.after_rt60_s),
            }),
        },
        provenance: ftts_artifacts::voice::Provenance {
            engine: format!("ftts {}", env!("CARGO_PKG_VERSION")),
            source_audio_sha256: Some(source_hash),
            source_frames: None,
        },
        embedding: speaker,
        codec_codes,
        reference_audio: if privacy == VoicePackProfile::Portable {
            Some(
                ftts_core::audio::encode_reference_wav(&cleaned_pcm, 24_000).map_err(|error| {
                    FttsError::Input(format!("cannot preserve normalized reference: {error}"))
                })?,
            )
        } else {
            None
        },
    });
    let bytes = ftts_artifacts::voice::serialize_voice_pack(&pack)
        .map_err(|error| FttsError::ArtifactFormat(error.to_string()))?;
    checkpoint()?;

    // Occupied destination asks rather than refuses — but only when somebody is there to ask
    // (same contract as the raw-vector writer always had).
    let backup = if output.exists() {
        let consented = if args.overwrite {
            true
        } else {
            style::warn(
                stdout,
                &format!(
                    "{} already holds an enrolled voice",
                    style::emphasis(&output.display().to_string())
                ),
            )
            .map_err(|error| {
                FttsError::Generic(format!("cannot write overwrite notice: {error}"))
            })?;
            checkpoint()?;
            match budget
                .excluding_wait(|| {
                    style::confirm(stdin, stdout, "Replace it?", capabilities.can_confirm)
                })?
                .map_err(|error| FttsError::Generic(format!("cannot read a reply: {error}")))?
            {
                Some(reply) => reply,
                None => {
                    return Err(FttsError::Input(format!(
                        "{} already exists; pass --overwrite to replace it (the displaced voice is \
                         kept as {}.bak)",
                        output.display(),
                        output.display()
                    )));
                }
            }
        };
        if !consented {
            style::info(stdout, "left the existing voice in place")
                .map_err(|error| FttsError::Generic(format!("cannot write result: {error}")))?;
            return Ok(());
        }
        checkpoint()?;
        Some(replace_voice_pack(&output, &bytes, &checkpoint)?)
    } else {
        write_voice_pack_new(&output, &bytes, &checkpoint)?;
        None
    };

    let elapsed_ms = started.elapsed().as_millis();
    let detail = match &pack.codec_codes {
        Some(codes) => format!(
            "{} · {} · quality · {} codec frames · consent {} · {elapsed_ms} ms",
            pack.profile.as_str(),
            style::detail("ICL"),
            codes.len() / ftts_model_qwen::codec::CODEC_GROUPS,
            if pack.consent.attested {
                "attested"
            } else {
                "NOT ATTESTED"
            },
        ),
        None => format!(
            "{} · quick · x-vector only · consent {} · {elapsed_ms} ms",
            pack.profile.as_str(),
            if pack.consent.attested {
                "attested"
            } else {
                "NOT ATTESTED"
            },
        ),
    };
    style::ok(
        stdout,
        &format!(
            "enrolled {} → {} {}",
            style::emphasis(&args.reference_audio.display().to_string()),
            style::emphasis(&output.display().to_string()),
            style::detail(&detail),
        ),
    )
    .map_err(|error| FttsError::Generic(format!("cannot write enrollment result: {error}")))?;
    if let Some(backup) = backup {
        style::info(
            stdout,
            &format!(
                "previous voice kept at {}",
                style::emphasis(&backup.display().to_string())
            ),
        )
        .map_err(|error| FttsError::Generic(format!("cannot write backup notice: {error}")))?;
    }
    if args.default {
        style::info(
            stdout,
            &format!(
                "{} will use it when --voice is absent",
                style::emphasis("ftts say")
            ),
        )
        .map_err(|error| FttsError::Generic(format!("cannot write result: {error}")))?;
    }
    Ok(())
}

/// Structurally unusable references get exit 8, not a warning: there is no voice in this
/// recording to enroll, and everything downstream of a silent pack is noise. Threshold-based
/// quality refusals stay reserved until owner-validated listening thresholds exist.
fn unusable_reference_reason(
    dx: &crate::diagnostics::AudioDiagnostics,
    pcm_len: usize,
) -> Option<String> {
    if pcm_len == 0 {
        return Some("reference decoded to zero samples".to_owned());
    }
    if dx.voice_activity_ratio <= 0.0 {
        return Some("no speech detected anywhere in the reference".to_owned());
    }
    None
}

fn mirror_diagnostics(
    dx: &crate::diagnostics::AudioDiagnostics,
) -> ftts_artifacts::voice::EnrollmentDiagnostics {
    ftts_artifacts::voice::EnrollmentDiagnostics {
        clipping_fraction: dx.clipping_fraction,
        longest_clip_run: dx.longest_clip_run,
        intersample_overshoot_db: dx.intersample_overshoot_db,
        snr_estimate_db: dx.snr_estimate_db,
        pause_floor_dbfs: dx.pause_floor_dbfs,
        reverb_time_s: dx.reverb_time_s,
        music_bed_likelihood: dx.music_bed_likelihood,
        stationarity_drift: dx.stationarity_drift,
        loudness_rms_dbfs: dx.loudness_rms_dbfs,
        voice_activity_ratio: dx.voice_activity_ratio,
    }
}

/// Everything `run_enroll` hands to pack construction; a named struct keeps the constructor
/// callable from tests without audio fixtures or a model bundle.
struct AssemblePackInput {
    language: Option<String>,
    profile: ftts_artifacts::voice::VoiceProfile,
    consent: ftts_artifacts::voice::ConsentAttestation,
    transcript: Option<String>,
    speech_regions: Vec<(u64, u64)>,
    diagnostics: ftts_artifacts::voice::EnrollmentDiagnostics,
    preprocessing: ftts_artifacts::voice::PreprocessingRecipe,
    provenance: ftts_artifacts::voice::Provenance,
    embedding: Vec<f32>,
    codec_codes: Option<Vec<u32>>,
    reference_audio: Option<Vec<u8>>,
}

fn assemble_enrollment_pack(input: AssemblePackInput) -> ftts_artifacts::voice::VoicePack {
    let minimal = input.profile == ftts_artifacts::voice::VoiceProfile::Minimal;
    ftts_artifacts::voice::VoicePack {
        profile: input.profile,
        consent: input.consent,
        language: if minimal { None } else { input.language },
        transcript: if minimal { None } else { input.transcript },
        speech_regions: if minimal {
            Vec::new()
        } else {
            input.speech_regions
        },
        diagnostics: (!minimal).then_some(input.diagnostics),
        preprocessing: (!minimal).then_some(input.preprocessing),
        provenance: input.provenance,
        embedding: input.embedding,
        codec_codes: if minimal { None } else { input.codec_codes },
        reference_audio: if input.profile == ftts_artifacts::voice::VoiceProfile::Portable {
            input.reference_audio
        } else {
            None
        },
        mean_members: Vec::new(),
        section_digests: Default::default(),
    }
}

/// A uniquely created sibling containing one complete, synced output. Cleanup touches only
/// the staging file owned by this invocation.
struct StagedOutput {
    path: PathBuf,
}

impl Drop for StagedOutput {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn stage_output(path: &Path, bytes: &[u8], artifact: &str) -> Result<StagedOutput, FttsError> {
    static SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    for _ in 0..32 {
        let mut name = path.as_os_str().to_owned();
        name.push(format!(
            ".partial.{}.{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let staged = PathBuf::from(name);
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = match options.open(&staged) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(FttsError::Input(format!(
                    "cannot stage {artifact} {}: {error}",
                    path.display()
                )));
            }
        };
        let staged = StagedOutput { path: staged };
        let result = file.write_all(bytes).and_then(|()| file.sync_all());
        // Close before cleanup or publication; Windows cannot unlink an open staging file.
        drop(file);
        result.map_err(|error| {
            FttsError::Input(format!(
                "cannot stage {artifact} {}: {error}",
                path.display()
            ))
        })?;
        return Ok(staged);
    }
    Err(FttsError::Input(format!(
        "cannot reserve a unique staging file for {artifact} {}",
        path.display()
    )))
}

/// Publish complete bytes atomically without replacing an occupied destination. A hard link
/// supplies the no-clobber operation rename lacks on Unix; staging is on the same filesystem.
fn write_voice_pack_new(
    path: &Path,
    bytes: &[u8],
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
) -> Result<(), FttsError> {
    checkpoint()?;
    let staged = stage_output(path, bytes, "enrolled voice")?;
    // Staging and fsync may outlive a cancellation. The link is the publication commit point.
    checkpoint()?;
    std::fs::hard_link(&staged.path, path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::AlreadyExists {
            FttsError::Input(format!(
                "{} already exists; choose a different output or explicitly request --overwrite",
                path.display()
            ))
        } else {
            FttsError::Input(format!(
                "cannot atomically publish enrolled voice {}: {error}; choose an output filesystem \
                 with hard-link support (the existing destination has not been replaced)",
                path.display()
            ))
        }
    })
}

/// One cooperating enrollment owns replacement of this path until its backup and
/// publication finish. An existing lease is never removed by a contender, including
/// after a crashed owner: stale leases require explicit inspection and removal.
struct VoiceOverwriteLease {
    path: PathBuf,
    file: Option<std::fs::File>,
}

impl Drop for VoiceOverwriteLease {
    fn drop(&mut self) {
        // Close first so cleanup works on platforms that cannot unlink an open file.
        drop(self.file.take());
        let _ = std::fs::remove_file(&self.path);
    }
}

fn acquire_voice_overwrite_lease(path: &Path) -> Result<VoiceOverwriteLease, FttsError> {
    let mut name = path.as_os_str().to_owned();
    name.push(".overwrite.lock");
    let lease_path = PathBuf::from(name);
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options.open(&lease_path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::AlreadyExists {
            FttsError::Input(format!(
                "an overwrite lease already exists at {}; wait for the active enrollment to \
                 finish and retry. If its process stopped, confirm no enrollment owns the \
                 lease before removing it; the existing voice and backups are unchanged",
                lease_path.display()
            ))
        } else {
            FttsError::Input(format!(
                "cannot acquire overwrite lease {}: {error}; the existing voice and backups \
                 are unchanged",
                lease_path.display()
            ))
        }
    })?;
    Ok(VoiceOverwriteLease {
        path: lease_path,
        file: Some(file),
    })
}

/// Replace an explicitly approved voice, retaining earlier backups. The first backup is
/// <path>.bak; subsequent replacements use .bak.1, .bak.2, and so on without clobbering them.
fn replace_voice_pack(
    path: &Path,
    bytes: &[u8],
    checkpoint: &dyn Fn() -> Result<(), FttsError>,
) -> Result<PathBuf, FttsError> {
    checkpoint()?;
    // Serialize source-open through rename: otherwise concurrent overwriters can
    // both back up the old inode and lose the first successfully published identity.
    let _overwrite_lease = acquire_voice_overwrite_lease(path)?;
    let staged = stage_output(path, bytes, "enrolled voice")?;
    checkpoint()?;
    let mut source = std::fs::File::open(path).map_err(|error| {
        FttsError::Input(format!(
            "cannot open displaced voice {}: {error}",
            path.display()
        ))
    })?;
    let mut backup = None;
    for index in 0..10_000 {
        checkpoint()?;
        let mut name = path.as_os_str().to_owned();
        name.push(if index == 0 {
            ".bak".to_owned()
        } else {
            format!(".bak.{index}")
        });
        let candidate = PathBuf::from(name);
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut destination = match options.open(&candidate) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(FttsError::Input(format!(
                    "cannot back up displaced voice {}: {error}",
                    path.display()
                )));
            }
        };
        std::io::copy(&mut source, &mut destination)
            .and_then(|_| destination.sync_all())
            .map_err(|error| {
                FttsError::Input(format!(
                    "cannot finish voice backup {}; original voice is unchanged: {error}",
                    candidate.display()
                ))
            })?;
        backup = Some(candidate);
        break;
    }
    let backup = backup.ok_or_else(|| {
        FttsError::Input(format!(
            "cannot reserve another backup for {}; original voice is unchanged",
            path.display()
        ))
    })?;
    drop(source);
    // Keep the complete backup on cancellation, but never replace the destination afterward.
    checkpoint()?;
    // This is the only replacing operation: the caller has already obtained overwrite consent,
    // and a complete durable copy of the displaced pack now exists at the exclusive backup path.
    std::fs::rename(&staged.path, path).map_err(|error| {
        FttsError::Input(format!(
            "cannot replace enrolled voice {}; backup is preserved at {}: {error}",
            path.display(),
            backup.display()
        ))
    })?;
    Ok(backup)
}

/// One downloadable model file from the embedded manifest.
#[derive(Clone, Debug)]
struct ModelManifestFile {
    /// The bare release-asset name on the GitHub release.
    asset: String,
    /// Relative path under the model directory the asset lands at.
    dest: String,
    /// Pinned lowercase-hex SHA-256 the downloaded bytes must carry.
    sha256: String,
    /// Pinned exact size, checked before the (much more expensive) digest.
    bytes: u64,
}

/// The embedded `ftts pull` download contract: release coordinates plus per-file pins.
#[derive(Clone, Debug)]
struct ModelManifest {
    model_id: String,
    release_tag: String,
    repo: String,
    files: Vec<ModelManifestFile>,
}

impl ModelManifest {
    /// The compiled-in manifest. Parsing it can only fail if the checked-in copy is malformed,
    /// which the unit tests catch before a binary ships.
    fn embedded() -> Result<Self, FttsError> {
        Self::parse(PINNED_MODEL_MANIFEST)
    }

    /// Parses and validates manifest text; every refusal names the offending field, because a
    /// manifest bug otherwise surfaces as a mystery mid-download.
    fn parse(text: &str) -> Result<Self, FttsError> {
        let value: Value = serde_json::from_str(text).map_err(|error| {
            FttsError::ArtifactFormat(format!("model manifest is not valid JSON: {error}"))
        })?;
        if value["schema_version"].as_u64() != Some(1) {
            return Err(FttsError::ArtifactFormat(format!(
                "model manifest schema_version {} is not the supported 1",
                value["schema_version"]
            )));
        }
        let model_id = manifest_string(&value, "model_id")?;
        let release_tag = manifest_string(&value, "release_tag")?;
        let repo = manifest_string(&value, "repo")?;
        let files = value["files"]
            .as_array()
            .filter(|files| !files.is_empty())
            .ok_or_else(|| {
                FttsError::ArtifactFormat("model manifest needs a non-empty files array".to_owned())
            })?
            .iter()
            .map(parse_manifest_file)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            model_id,
            release_tag,
            repo,
            files,
        })
    }

    /// The ordered mirror URLs for one file; the only endpoints `ftts pull` ever contacts.
    ///
    /// Hugging Face first: the GitHub release-asset limiter 503'd real users' pulls under
    /// chunked load (2026-08-12) while the same bytes served fine from the HF model repo, and
    /// every asset there carries the release-asset name byte for byte. GitHub stays as the
    /// fallback so either host failing degrades to a slower pull instead of a dead one; the
    /// digest verification after download is what actually decides acceptance, either way.
    fn download_urls(&self, file: &ModelManifestFile) -> [String; 2] {
        [
            format!(
                "https://huggingface.co/Dicklesworthstone/franken-tts-qwen3-tts-12hz-0.6b-base/resolve/main/{}",
                file.asset
            ),
            format!(
                "https://github.com/{}/releases/download/{}/{}",
                self.repo, self.release_tag, file.asset
            ),
        ]
    }

    fn total_bytes(&self) -> u64 {
        self.files
            .iter()
            .fold(0, |sum, file| sum.saturating_add(file.bytes))
    }
}

fn manifest_string(value: &Value, field: &str) -> Result<String, FttsError> {
    value[field]
        .as_str()
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| {
            FttsError::ArtifactFormat(format!(
                "model manifest field {field} must be a non-empty string"
            ))
        })
}

fn parse_manifest_file(value: &Value) -> Result<ModelManifestFile, FttsError> {
    let asset = manifest_string(value, "asset")?;
    if asset.contains('/') || asset.contains('\\') {
        return Err(FttsError::ArtifactFormat(format!(
            "manifest asset {asset:?} must be a bare release-asset name"
        )));
    }
    let dest = manifest_string(value, "dest")?;
    validate_manifest_dest(&dest)?;
    let sha256 = manifest_string(value, "sha256")?;
    if !is_sha256_hex(&sha256) {
        return Err(FttsError::ArtifactFormat(format!(
            "manifest sha256 for {asset} must be 64 lowercase hex characters"
        )));
    }
    let bytes = value["bytes"]
        .as_u64()
        .filter(|bytes| *bytes > 0)
        .ok_or_else(|| {
            FttsError::ArtifactFormat(format!(
                "manifest bytes for {asset} must be a positive integer"
            ))
        })?;
    Ok(ModelManifestFile {
        asset,
        dest,
        sha256,
        bytes,
    })
}

/// A manifest `dest` is joined under the model directory, so it must not be able to escape it:
/// no absolute paths, no `..`, no `.`, no backslash separators.
fn validate_manifest_dest(dest: &str) -> Result<(), FttsError> {
    let path = Path::new(dest);
    let traversal_free = path
        .components()
        .all(|component| matches!(component, std::path::Component::Normal(_)));
    if path.is_absolute() || dest.contains('\\') || !traversal_free {
        return Err(FttsError::ArtifactFormat(format!(
            "manifest dest {dest:?} must be a relative path with no traversal; it is joined under the model directory"
        )));
    }
    Ok(())
}

fn is_sha256_hex(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// The directory `ftts pull` fills when `--model` is absent, and the last resort model resolution
/// falls back to: the first `FTTS_MODEL_DIR` entry when set, else `$HOME/.cache/franken_tts/model`.
fn default_pull_model_dir(environment: &Environment) -> Option<PathBuf> {
    if let Some(first) = environment
        .value("FTTS_MODEL_DIR")
        .and_then(|dirs| std::env::split_paths(dirs).next())
        .filter(|path| !path.as_os_str().is_empty())
    {
        return Some(first);
    }
    std::env::var_os("HOME").map(|home| PathBuf::from(home).join(DEFAULT_MODEL_CACHE_SUBDIR))
}

/// Skip-versus-download for one manifest file, factored out so it is testable without a network.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PullDecision {
    /// The destination already carries the pinned size AND the pinned digest.
    Skip,
    /// Absent, wrong-sized, wrong-hashed, or `--force`.
    Download,
}

/// `Skip` requires both pins to hold: size alone accepts a same-length corruption, and hashing
/// alone would digest gigabytes a length check could reject for free (which is why the cheap check
/// runs first). Any mismatch re-downloads rather than erroring — repairing a bad file is exactly
/// what `pull` is for.
fn pull_decision(dest: &Path, file: &ModelManifestFile, force: bool) -> PullDecision {
    if force {
        return PullDecision::Download;
    }
    let Ok(metadata) = fs::metadata(dest) else {
        return PullDecision::Download;
    };
    if !metadata.is_file() || metadata.len() != file.bytes {
        return PullDecision::Download;
    }
    match ftts_artifacts::sha256::hex_digest_file(dest) {
        Ok(digest) if digest == file.sha256 => PullDecision::Skip,
        _ => PullDecision::Download,
    }
}

fn run_pull(
    args: &PullArgs,
    environment: &Environment,
    stdout: &mut dyn Write,
) -> Result<(), FttsError> {
    let manifest = ModelManifest::embedded()?;
    let destination = match &args.model {
        Some(path) => path.clone(),
        None => default_pull_model_dir(environment).ok_or_else(|| {
            FttsError::Usage(
                "cannot choose a model directory: pass --model PATH, or set FTTS_MODEL_DIR or HOME"
                    .to_owned(),
            )
        })?,
    };
    writeln!(
        stdout,
        "pulling {} ({} files, {} bytes) into {}",
        manifest.model_id,
        manifest.files.len(),
        manifest.total_bytes(),
        destination.display()
    )
    .map_err(output_error)?;
    let mut download_lock = None;
    for file in &manifest.files {
        let dest = destination.join(&file.dest);
        let mut decision = pull_decision(&dest, file, args.force);
        if decision == PullDecision::Download && download_lock.is_none() {
            // A verified read-only installation needs no writer lock. If another
            // pull held the lock, it may have completed this asset while we waited.
            download_lock = Some(pull::lock_directory(&destination)?);
            decision = pull_decision(&dest, file, args.force);
        }
        match decision {
            PullDecision::Skip => writeln!(
                stdout,
                "{} ({} bytes): already present, verified",
                file.dest, file.bytes
            )
            .map_err(output_error)?,
            PullDecision::Download => {
                writeln!(stdout, "{} ({} bytes): downloading", file.dest, file.bytes)
                    .map_err(output_error)?;
                pull::download(
                    file,
                    &dest,
                    &manifest.download_urls(file),
                    args.force,
                    stdout,
                )?;
                writeln!(stdout, "{} ({} bytes): verified", file.dest, file.bytes)
                    .map_err(output_error)?;
            }
        }
    }
    writeln!(stdout, "model ready at {}", destination.display()).map_err(output_error)
}

fn resolve_existing_file<'a>(path: &'a Path, label: &str) -> Result<&'a Path, FttsError> {
    if path.is_file() {
        Ok(path)
    } else {
        Err(FttsError::ModelNotFound(format!(
            "{label} {} does not exist or is not a file; use an existing PATH",
            path.display()
        )))
    }
}

/// Preflight admission for `say --check`, computed by the **engine**, not by the CLI.
///
/// This used to be a CLI-local heuristic whose own text said "model-specific KV and memory
/// admission is pending the V_REL engine". That engine now exists, so the preflight calls
/// [`ftts_core::admission`] directly. The point is not code reuse: it is that `--check` and the
/// synthesis that follows it must reach the *same* verdict for the same request. A preflight that
/// says yes and an engine that then says no is worse than no preflight, because the caller
/// budgeted on the first answer.
///
/// Prompt length is not knowable before tokenization, so `--check` reports the admission decision
/// for an *estimated* prompt length and labels it as such. The binding decision remains the
/// engine's, taken after real tokenization.
fn admission_plan(text: &str, settings: &EffectiveSettings) -> Result<Value, FttsError> {
    if text.len() > SCAFFOLD_ADMISSION_TEXT_LIMIT_BYTES {
        return Err(FttsError::BudgetTimeout(format!(
            "text is {} bytes, above the Phase-0 admission bound of {} bytes; split the document before retrying",
            text.len(),
            SCAFFOLD_ADMISSION_TEXT_LIMIT_BYTES
        )));
    }

    let characters = text.chars().count();
    // A deliberately conservative stand-in until the tokenizer is on this path: over-estimating
    // the prompt can only make the preflight refuse something the engine would admit, which is the
    // safe direction. Under-estimating would promise capacity that is not there.
    let estimated_prompt_tokens = u64::try_from(characters).unwrap_or(u64::MAX);
    // The engine's own env-resolved policy (FTTS_MEMORY_BUDGET_MB / FTTS_MAX_FRAMES), not a copy
    // of it — a second parse of the same variables is a second thing to drift.
    let policy = ftts_core::process_engine_config().admission;

    match policy.admit(estimated_prompt_tokens) {
        Ok(plan) => Ok(json!({
            "status": "accepted",
            "scope": "preflight on an ESTIMATED prompt length; the binding decision is the \
                      engine's, taken after tokenization",
            "text_bytes": text.len(),
            "text_characters": characters,
            "estimated_prompt_tokens": estimated_prompt_tokens,
            "predicted_max_frames": plan.predicted_max_frames,
            "predicted_peak_bytes": plan.predicted_peak_bytes,
            "budget_bytes": plan.budget_bytes,
            "binding_constraint": plan.binding_constraint.as_str(),
            "packet_frames": settings.packet_frames.as_str(),
            "profile": settings.profile.as_str(),
        })),
        // AdmissionRejection's Display already carries the shortfall, the binding constraint and
        // what to do about it, so it is passed through rather than re-summarised into something
        // less specific.
        Err(rejection) => Err(FttsError::BudgetTimeout(rejection.to_string())),
    }
}

#[derive(Debug, clap::Args)]
struct CardArgs {
    #[command(subcommand)]
    command: CardCommand,
}

#[derive(Debug, Subcommand)]
enum CardCommand {
    /// Render a voice as a shareable card PNG (mosaic + lossless chunk).
    Export {
        /// Voice source: a .spk vector file or a built-in voice name
        /// (matt, james, leo, robert, judy, aria, ember, liam, anthony, russell, steve, daniel, meryl, laurence, jack, michael, jodie, denzel).
        #[arg(value_name = "PATH|NAME")]
        voice: String,
        /// Name written INTO the card (shown on phones at import).
        /// Default: the preset name or the .spk file stem.
        #[arg(long, value_name = "NAME")]
        name: Option<String>,
        /// Output PNG path. Default: <name>-voice-card.png beside the source.
        #[arg(short, long, value_name = "PATH")]
        output: Option<PathBuf>,
    },
    /// Read a voice card image (PNG or JPEG) back into a .spk vector.
    Import {
        /// The card image: an original PNG, a screenshot, or a re-compressed JPEG.
        #[arg(value_name = "IMAGE")]
        image: PathBuf,
        /// Output .spk path. Default: <embedded name>.spk beside the image.
        #[arg(short, long, value_name = "PATH")]
        output: Option<PathBuf>,
    },
}

fn run_card(args: &CardArgs, stdout: &mut dyn Write) -> Result<(), FttsError> {
    match &args.command {
        CardCommand::Export {
            voice,
            name,
            output,
        } => {
            let (vector, default_name, base_dir) = if let Some((preset_name, _, bytes)) =
                PRESET_VOICES.iter().find(|(n, _, _)| n == voice)
            {
                let vector: Vec<f32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|chunk| f32::from_le_bytes(*chunk))
                    .collect();
                ((vector), (*preset_name).to_owned(), PathBuf::from("."))
            } else {
                let path = PathBuf::from(voice);
                // A bare word that is not a preset and not a file is almost always a
                // typo'd preset name; a raw file-not-found error would hide that.
                if !path.exists()
                    && !voice.contains('.')
                    && !voice.contains('/')
                    && !voice.contains('\\')
                {
                    let names: Vec<&str> = PRESET_VOICES.iter().map(|(name, _, _)| *name).collect();
                    return Err(FttsError::Input(format!(
                        "`{voice}` is not a built-in voice (those are: {}) and no such file exists",
                        names.join(", ")
                    )));
                }
                let vector = card::read_spk(&path)?;
                let stem = path
                    .file_stem()
                    .map_or_else(|| "voice".to_owned(), |s| s.to_string_lossy().into_owned());
                let dir = path
                    .parent()
                    .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
                (vector, stem, dir)
            };
            let card_name = name.clone().unwrap_or(default_name);
            let png = card::render_card_png(&card_name, &vector)?;
            let destination = output.clone().unwrap_or_else(|| {
                base_dir.join(format!(
                    "{}-voice-card.png",
                    card::safe_file_stem(&card_name)
                ))
            });
            std::fs::write(&destination, &png).map_err(|error| {
                FttsError::Generic(format!("cannot write {}: {error}", destination.display()))
            })?;
            writeln!(
                stdout,
                "wrote {} ({} KB) — the mosaic is the voice; phones import it from Photos",
                destination.display(),
                png.len() / 1024
            )
            .map_err(|error| FttsError::Generic(error.to_string()))?;
            Ok(())
        }
        CardCommand::Import { image, output } => {
            let bytes = std::fs::read(image).map_err(|error| {
                FttsError::Input(format!("cannot read {}: {error}", image.display()))
            })?;
            let (voice_name, vector) = card::decode_card(&bytes)?;
            let destination = output
                .clone()
                .unwrap_or_else(|| card::default_import_path(image, &voice_name));
            card::write_spk(&destination, &vector)?;
            writeln!(
                stdout,
                "imported \"{voice_name}\" -> {} — use it with: ftts say --voice {}",
                destination.display(),
                destination.display()
            )
            .map_err(|error| FttsError::Generic(error.to_string()))?;
            Ok(())
        }
    }
}

/// `ftts voices`: the built-in roster, or (`--preview NAME`) the preview sentence in one voice.
///
/// A terminal gets a readable table and nothing else; a pipe gets exactly one `preset_voices`
/// NDJSON event — the two views are never mixed on one stream. `--preview` is `say` with the
/// text, voice, and output fixed, so its event stream and exit codes are `say`'s own.
fn run_voices(
    cli: &Cli,
    args: &VoicesArgs,
    environment: &Environment,
    stdin: &mut dyn Read,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
    capabilities: IoCapabilities,
) -> Result<(), FttsError> {
    let Some(name) = &args.preview else {
        return list_preset_voices(stdout, capabilities.human_output);
    };
    // Refused here, by name, before any model is touched: a raw "no such file" from the voice
    // loader would hide that the problem is a typo'd preset.
    if !PRESET_VOICES.iter().any(|(preset, _, _)| preset == name) {
        return Err(FttsError::Input(format!(
            "`{name}` is not a built-in voice (those are: {})",
            preset_names()
        )));
    }
    let say = SayArgs {
        document: None,
        cast: Vec::new(),
        subtitles: None,
        chunk_characters: None,
        language: SynthesisLanguage::English,
        pronounce: Vec::new(),
        text_locale: None,
        text: Some(PREVIEW_SENTENCE.to_owned()),
        output_positional: None,
        file: None,
        model: args.model.clone(),
        voice: Some(PathBuf::from(name)),
        output: Some(
            args.output
                .clone()
                .unwrap_or_else(|| PathBuf::from(format!("ftts-preview-{name}.wav"))),
        ),
        stream: None,
        format: None,
        check: false,
        robot: false,
        no_resident: args.no_resident,
    };
    run_say(cli, &say, environment, stdin, stdout, stderr, capabilities)
}

fn list_preset_voices(stdout: &mut dyn Write, human: bool) -> Result<(), FttsError> {
    if !human {
        let mut event = robot::EventType::PresetVoices.event();
        event.insert(
            "voices".to_owned(),
            json!(
                PRESET_VOICES
                    .iter()
                    .map(|(name, character, _)| json!({
                        "name": name,
                        "character": character,
                        "default": *name == DEFAULT_PRESET_VOICE,
                    }))
                    .collect::<Vec<_>>()
            ),
        );
        event.insert("default_voice".to_owned(), json!(DEFAULT_PRESET_VOICE));
        event.insert("preview_sentence".to_owned(), json!(PREVIEW_SENTENCE));
        return write_json_line(stdout, &Value::Object(event));
    }
    let width = PRESET_VOICES
        .iter()
        .map(|(name, _, _)| name.len())
        .max()
        .unwrap_or(0);
    writeln!(
        stdout,
        "{} built-in voices (use one with --voice NAME):",
        PRESET_VOICES.len()
    )
    .map_err(output_error)?;
    for (name, character, _) in PRESET_VOICES {
        let default = if *name == DEFAULT_PRESET_VOICE {
            "  (default)"
        } else {
            ""
        };
        writeln!(stdout, "  {name:<width$}  {character}{default}").map_err(output_error)?;
    }
    writeln!(
        stdout,
        "\nhear one: ftts voices --preview NAME   (says \"{PREVIEW_SENTENCE}\")"
    )
    .map_err(output_error)
}

fn read_voice_file_bytes(path: &Path) -> Result<Vec<u8>, FttsError> {
    const MAX_INPUT: u64 = 64 * 1024 * 1024;
    let file = std::fs::File::open(path)
        .map_err(|error| FttsError::Input(format!("cannot read {}: {error}", path.display())))?;
    let too_large = || FttsError::Input("voice file exceeds the 64 MiB input limit".into());
    let metadata = file
        .metadata()
        .map_err(|error| FttsError::Input(format!("cannot inspect {}: {error}", path.display())))?;
    if metadata.len() > MAX_INPUT {
        return Err(too_large());
    }
    let mut bytes = Vec::new();
    file.take(MAX_INPUT + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| FttsError::Input(format!("cannot read {}: {error}", path.display())))?;
    if bytes.len() as u64 > MAX_INPUT {
        return Err(too_large());
    }
    Ok(bytes)
}

fn read_voice_pack(path: &Path) -> Result<ftts_artifacts::voice::VoicePack, FttsError> {
    let bytes = read_voice_file_bytes(path)?;
    ftts_artifacts::voice::parse_voice_pack(&bytes)
        .map_err(|error| FttsError::ArtifactFormat(error.to_string()))
}

fn run_voice_export(
    path: &Path,
    output: &Path,
    profile: VoicePackProfile,
    stdout: &mut dyn Write,
) -> Result<(), FttsError> {
    use ftts_artifacts::voice::{VoiceProfile, serialize_voice_pack};
    let profile = match profile {
        VoicePackProfile::Portable => VoiceProfile::Portable,
        VoicePackProfile::Private => VoiceProfile::Private,
        VoicePackProfile::Minimal => VoiceProfile::Minimal,
    };
    let pack = read_voice_pack(path)?
        .into_profile(profile)
        .map_err(|error| FttsError::Input(error.to_string()))?;
    let bytes = serialize_voice_pack(&pack)
        .map_err(|error| FttsError::ArtifactFormat(error.to_string()))?;
    write_voice_pack_new(output, &bytes, &|| Ok(()))?;
    write_json_line(
        stdout,
        &json!({
            "schema_version": 1,
            "event": "voice_export",
            "output": output.display().to_string(),
            "profile": profile.as_str(),
            "conditioning": if pack.codec_codes.is_some() { "icl" } else { "x_vector" },
            "mean_members": pack.mean_members.len(),
            "reference_audio_present": pack.reference_audio.is_some()
                || pack.mean_members.iter().any(|member| member.reference_audio.is_some()),
            "sha256": ftts_artifacts::sha256::hex_digest(&bytes),
        }),
    )
}

fn run_voice_extract_member(
    path: &Path,
    index: u8,
    output: &Path,
    stdout: &mut dyn Write,
) -> Result<(), FttsError> {
    let pack = read_voice_pack(path)?;
    let member = index
        .checked_sub(1)
        .and_then(|i| pack.mean_members.get(usize::from(i)))
        .ok_or_else(|| {
            FttsError::Input(format!(
                "member {index} is unavailable; this pack has {} mean members",
                pack.mean_members.len()
            ))
        })?;
    let single = ftts_artifacts::voice::serialize_voice_pack(member)
        .map_err(|error| FttsError::ArtifactFormat(error.to_string()))?;
    write_voice_pack_new(output, &single, &|| Ok(()))?;
    write_json_line(
        stdout,
        &json!({
            "member": index, "output": output.display().to_string(),
            "source_audio_sha256": member.provenance.source_audio_sha256,
            "sha256": ftts_artifacts::sha256::hex_digest(&single),
        }),
    )
}

fn run_voice_inspect(
    path: &Path,
    stdout: &mut dyn Write,
    human_output: bool,
) -> Result<(), FttsError> {
    let path = resolve_existing_file(path, "voice pack")?;
    let bytes = read_voice_file_bytes(path)?;
    if bytes.starts_with(ftts_artifacts::voice::VOICE_MAGIC) {
        let pack = ftts_artifacts::voice::parse_voice_pack(&bytes).map_err(|error| {
            FttsError::Input(format!(
                "{} is not a valid voice pack: {error}",
                path.display()
            ))
        })?;
        if human_output {
            style::ok(
                stdout,
                &format!(
                    "{} — {} voice pack",
                    style::emphasis(&path.display().to_string()),
                    pack.profile.as_str(),
                ),
            )
            .map_err(output_error)?;
        }
        let has_audio = pack.reference_audio.is_some()
            || pack
                .mean_members
                .iter()
                .any(|member| member.reference_audio.is_some());
        if human_output && !pack.mean_members.is_empty() {
            style::info(
                stdout,
                &format!(
                    "equal-weight QUICK mean of {} reference packs",
                    pack.mean_members.len()
                ),
            )
            .map_err(output_error)?;
        }
        if human_output {
            let consent = if pack.consent.attested {
                format!("attested ({})", pack.consent.method.as_str())
            } else {
                "NOT ATTESTED".to_owned()
            };
            style::info(
                stdout,
                &format!(
                    "consent {consent} · embedding {} f32 · transcript {} · codec tokens {} · audio {}",
                    pack.embedding.len(),
                    if pack.transcript.is_some() {
                        "yes"
                    } else {
                        "no"
                    },
                    match pack.codec_codes.as_deref() {
                        Some(codes) => format!(
                            "{} frames",
                            codes.len() / ftts_model_qwen::codec::CODEC_GROUPS
                        ),
                        None => "none".to_owned(),
                    },
                    if has_audio { "embedded" } else { "absent" },
                ),
            )
            .map_err(output_error)?;
            if let Some(dx) = &pack.diagnostics {
                for warning in dx_warnings(dx) {
                    style::warn(stdout, &warning).map_err(output_error)?;
                }
            }
        }
        write_json_line(
            stdout,
            &json!({
                "schema_version": ROBOT_SCHEMA_VERSION,
                "event": "voice_inspect",
                "path": path.display().to_string(),
                "status": "ok",
                "profile": pack.profile.as_str(),
                "consent_attested": pack.consent.attested,
                "consent_method": pack.consent.method.as_str(),
                "language": pack.language,
                "transcript_present": pack.transcript.is_some(),
                "codec_codes_present": pack.codec_codes.is_some(),
                "reference_audio_present": has_audio,
                "mean_members": pack.mean_members.iter().map(|member| json!({
                    "source_audio_sha256": member.provenance.source_audio_sha256,
                    "recipe_hash": member.recipe_hash().ok(),
                    "reference_audio_present": member.reference_audio.is_some(),
                })).collect::<Vec<_>>(),
                "reference_segments": pack.preprocessing.as_ref().map(|recipe| recipe.reference_segments
                    .iter().map(|c| c.to_json()).collect::<Vec<_>>()),
                "diagnostics": pack.diagnostics
                    .as_ref()
                    .map(|dx| json!({
                        "clipping_fraction": dx.clipping_fraction,
                        "longest_clip_run": dx.longest_clip_run,
                        "intersample_overshoot_db": dx.intersample_overshoot_db,
                        "snr_estimate_db": dx.snr_estimate_db,
                        "pause_floor_dbfs": dx.pause_floor_dbfs,
                        "reverb_time_s": dx.reverb_time_s,
                        "music_bed_likelihood": dx.music_bed_likelihood,
                        "stationarity_drift": dx.stationarity_drift,
                        "loudness_rms_dbfs": dx.loudness_rms_dbfs,
                        "voice_activity_ratio": dx.voice_activity_ratio,
                    })),
                "recipe_hash": pack.recipe_hash().ok(),
                "embedding_sha256": ftts_artifacts::sha256::hex_digest(&{
                    let mut bytes = Vec::with_capacity(pack.embedding.len() * 4);
                    for value in &pack.embedding {
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                    bytes
                }),
                "provenance_engine": pack.provenance.engine,
            }),
        )
    } else if bytes.len() == synth::SPEAKER_VECTOR_BYTES {
        for (index, sample) in bytes.as_chunks::<4>().0.iter().enumerate() {
            if !f32::from_le_bytes(*sample).is_finite() {
                return Err(FttsError::Input(format!(
                    "{} contains a non-finite speaker value at index {index}",
                    path.display()
                )));
            }
        }
        write_json_line(
            stdout,
            &json!({
                "schema_version": ROBOT_SCHEMA_VERSION,
                "event": "voice_inspect",
                "path": path.display().to_string(),
                "status": "legacy_speaker_vector",
            }),
        )
    } else {
        Err(FttsError::Input(format!(
            "{} is neither a .ftvoice pack nor a raw .spk vector; re-enroll to produce a pack",
            path.display()
        )))
    }
}

/// Re-renders a stored diagnostics record through the live advisory thresholds, so an old pack
/// speaks with the same voice the enrollment console used.
fn dx_warnings(dx: &ftts_artifacts::voice::EnrollmentDiagnostics) -> Vec<String> {
    let audio = crate::diagnostics::AudioDiagnostics {
        clipping_fraction: dx.clipping_fraction,
        longest_clip_run: dx.longest_clip_run,
        intersample_overshoot_db: dx.intersample_overshoot_db,
        snr_estimate_db: dx.snr_estimate_db,
        pause_floor_dbfs: dx.pause_floor_dbfs,
        reverb_time_s: dx.reverb_time_s,
        music_bed_likelihood: dx.music_bed_likelihood,
        stationarity_drift: dx.stationarity_drift,
        loudness_rms_dbfs: dx.loudness_rms_dbfs,
        voice_activity_ratio: dx.voice_activity_ratio,
    };
    audio.warnings()
}

fn run_robot(
    command: RobotCommand,
    environment: &Environment,
    stdout: &mut dyn Write,
) -> Result<(), FttsError> {
    // Every object below is built from `robot::EventType`, so the discriminator and
    // schema_version cannot be forgotten, and the frozen contract test in ftts-conformance
    // fails if any of these stops matching the catalogue.
    let event = match command {
        RobotCommand::Schema { contract } => match contract {
            SchemaContract::Run => robot::schema_document(robot::DOCUMENTED_ENVIRONMENT),
            SchemaContract::Session => {
                session_protocol::session_schema_document(robot::DOCUMENTED_ENVIRONMENT)
            }
            SchemaContract::Batch => batch::schema_document(),
        },
        RobotCommand::Health => {
            let searched = model_search_paths(environment);
            let found = searched.iter().find(|path| looks_like_model_artifact(path));
            let mut object = robot::EventType::Health.event();
            object.insert("status".to_owned(), json!("phase0_skeleton"));
            object.insert("model_loaded".to_owned(), json!(false));
            // Presence is a magic-bytes header sniff, never a tensor load: `robot health` must
            // stay cheap enough for an agent to call it on every invocation.
            object.insert("model_present".to_owned(), json!(found.is_some()));
            object.insert(
                "model_path".to_owned(),
                json!(found.map(|path| path.display().to_string())),
            );
            object.insert(
                "model_dir".to_owned(),
                json!(environment.value("FTTS_MODEL_DIR")),
            );
            // Every directory consulted, so a resolution failure is actionable rather than a
            // bare "not found".
            object.insert(
                "searched".to_owned(),
                json!(
                    searched
                        .iter()
                        .map(|path| path.display().to_string())
                        .collect::<Vec<_>>()
                ),
            );
            object.insert("stateless_default".to_owned(), json!(true));
            object.insert(
                "threads".to_owned(),
                json!(
                    environment
                        .value("FTTS_THREADS")
                        .and_then(|value| value.parse::<u64>().ok())
                ),
            );
            object.insert(
                "recommended_command".to_owned(),
                json!("ftts say --check --model PATH TEXT"),
            );
            Value::Object(object)
        }
        RobotCommand::Backends => {
            let mut object = robot::EventType::Backends.event();
            // Capability vs executed-route split: `available` is every tier this build can
            // certify on this CPU; `dispatched` is the one the int8 route would actually run.
            object.insert(
                "available".to_owned(),
                json!(
                    ftts_kernels::int8::Int8Tier::available()
                        .iter()
                        .map(|tier| tier.as_str())
                        .collect::<Vec<_>>()
                ),
            );
            object.insert(
                "dispatched".to_owned(),
                json!(ftts_kernels::int8::Int8Tier::dispatch().as_str()),
            );
            object.insert("isa_features".to_owned(), json!(detected_isa_features()));
            let plan = ftts_kernels::int8::autotuned_plan();
            object.insert(
                "kernel_plan".to_owned(),
                json!({
                    "version": 0,
                    "math_mode": MathMode::active().as_str(),
                    "decode_gemv": plan.decode_gemv.as_str(),
                    "batch_gemm": plan.batch_gemm.as_str(),
                    "persisted": matches!(
                        ftts_kernels::int8::plan_source(),
                        ftts_kernels::int8::PlanSource::PersistedCache
                    ),
                }),
            );
            object.insert("pool_sizing".to_owned(), Value::Null);
            object.insert(
                "force_arch".to_owned(),
                json!(environment.value("FTTS_FORCE_ARCH")),
            );
            Value::Object(object)
        }
        RobotCommand::Selftest => {
            // The permanent integer-kernel law, executed on the end user's silicon: every census
            // binding row through the real dot kernels on every dispatchable tier. The event's
            // top-level fields are pinned by the frozen v1 schema fixture (status/reason/checks);
            // per-row detail lives inside `checks`.
            let report = ftts_kernels::selftest::run_selftest();
            let checks: Vec<Value> = report
                .checks
                .iter()
                .map(|check| {
                    json!({
                        "row": check.row.id,
                        "scope": check.row.scope.as_str(),
                        "census_tensor": check.row.census_tensor,
                        "reduction_k": check.row.reduction_k,
                        "tier": check.tier.as_str(),
                        "contract": check.contract.as_str(),
                        "dispatched": check.tier == report.dispatched,
                        "accumulator_i32": check.accumulator_i32,
                        "reference_i64": check.reference_i64,
                        "passed": check.passed,
                    })
                })
                .collect();
            let mut object = robot::EventType::Selftest.event();
            object.insert(
                "status".to_owned(),
                json!(if report.passed() { "passed" } else { "failed" }),
            );
            object.insert("reason".to_owned(), Value::Null);
            object.insert("checks".to_owned(), json!(checks));
            Value::Object(object)
        }
    };
    write_json_line(stdout, &event)
}

/// Every path the model resolver consults, in order.
///
/// Shared by `robot health` and the resolution error so the two can never disagree about what
/// was searched — a "not found" that lists different directories than `health` reports is worse
/// than no list at all.
fn model_search_paths(environment: &Environment) -> Vec<PathBuf> {
    let mut searched = environment
        .value("FTTS_MODEL_DIR")
        .map(std::env::split_paths)
        .map(|paths| {
            paths
                .map(|path| path.join(MODEL_BASENAME))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    if let Some(home) = std::env::var_os("HOME") {
        let home = PathBuf::from(home);
        searched.push(home.join(".cache/franken_tts/models").join(MODEL_BASENAME));
        // The `ftts pull` destination, listed after the legacy plural directory so existing
        // installs keep winning; it is also the bundle-directory fallback in `resolve_model_from`,
        // which is what lets a bare `ftts pull` then `ftts say` work with no env var at all.
        searched.push(home.join(DEFAULT_MODEL_CACHE_SUBDIR).join(MODEL_BASENAME));
    }
    searched
}

/// A cheap header sniff: is there a plausible `.fttsq` artifact at this path?
///
/// Reads the magic bytes only. Deliberately never opens the tensor data — `robot health` is
/// meant to be callable on every agent invocation, and a multi-gigabyte read would make it a
/// thing agents avoid calling, which defeats the point.
fn looks_like_model_artifact(path: &Path) -> bool {
    use std::io::Read as _;

    let Ok(mut file) = fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 5];
    file.read_exact(&mut magic).is_ok() && &magic == b"FTTSQ"
}

/// ISA features detected at runtime, for `robot backends`.
///
/// Reported as a plain list so an agent can see what the dispatcher had available; the kernel
/// tiers themselves land with the Phase-3 engines.
fn detected_isa_features() -> Vec<&'static str> {
    let mut features = Vec::new();
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            features.push("neon");
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            features.push("dotprod");
        }
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            features.push("i8mm");
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            features.push("avx2");
        }
        if std::arch::is_x86_feature_detected!("avxvnni") {
            features.push("avx-vnni");
        }
        if std::arch::is_x86_feature_detected!("avx512vnni") {
            features.push("avx512-vnni");
        }
    }
    features
}

fn run_doctor(
    args: &DoctorArgs,
    environment: &Environment,
    stdout: &mut dyn Write,
) -> Result<(), FttsError> {
    let model_present = model_search_paths(environment)
        .iter()
        .find(|path| looks_like_model_artifact(path))
        .map(|path| path.display().to_string());
    let report = json!({
        "schema_version": ROBOT_SCHEMA_VERSION,
        "status": if model_present.is_some() { "ready" } else { "model_missing" },
        "stateless_default": true,
        "persistent_history": false,
        "model_present": model_present,
        "environment": environment.documented_values(),
        "recommended_command": if model_present.is_some() {
            "ftts say \"hello\" -o hello.wav"
        } else {
            "ftts pull"
        },
    });
    if args.json {
        write_json_line(stdout, &report)
    } else {
        let human = format!(
            "FrankenTTS ftts — local readiness\nstateless default: yes\nmodel: {}\nnext: {}\n",
            model_present.as_deref().map_or_else(
                || "missing — run `ftts pull`".to_owned(),
                |p| format!("present ({p})")
            ),
            report["recommended_command"]
                .as_str()
                .unwrap_or("ftts robot schema"),
        );
        write!(stdout, "{human}").map_err(output_error)
    }
}

fn write_json_line(writer: &mut dyn Write, value: &Value) -> Result<(), FttsError> {
    let mut line = serde_json::to_vec(value)
        .map_err(|error| FttsError::Generic(format!("cannot serialize CLI JSON: {error}")))?;
    line.push(b'\n');
    writer.write_all(&line).map_err(output_error)
}

fn output_error(error: io::Error) -> FttsError {
    let message = format!("cannot write CLI output: {error}");
    if error.kind() == io::ErrorKind::TimedOut {
        FttsError::BudgetTimeout(message)
    } else {
        FttsError::Generic(message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn say_cancellation_during_terminal_receipt_preserves_cancelled_exit() {
        struct CancellingSink<'a> {
            cancellation: &'a CancelState,
            fail_write: bool,
            accepted: Vec<u8>,
        }

        impl Write for CancellingSink<'_> {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.cancellation.token.cancel();
                if self.fail_write {
                    Err(io::Error::other("cancelled while writing final receipt"))
                } else {
                    self.accepted.extend_from_slice(bytes);
                    Ok(bytes.len())
                }
            }

            fn flush(&mut self) -> io::Result<()> {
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
            let outcome = finish_say_run(
                Err(FttsError::ModelNotFound("model unavailable".into())),
                &robot::RunContext::generate(),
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
                assert_eq!(receipt["event"], "run_error");
                assert_eq!(receipt["exit_code"], exit_code.as_u8());
            }
        }
    }

    #[test]
    fn raw_cancel_discards_queued_output_and_wakes_the_full_queue_producer() {
        let (tx, rx) = std::sync::mpsc::sync_channel(2);
        tx.send(1).unwrap();
        tx.send(2).unwrap();
        let producer = std::thread::spawn(move || {
            for packet in 3..=5 {
                tx.send(packet)?;
            }
            Ok::<_, std::sync::mpsc::SendError<i32>>(())
        });

        let interrupted = std::cell::Cell::new(false);
        let mut delivered = Vec::new();
        let outcome = consume_live_output(
            rx,
            || interrupted.get(),
            |packet| {
                delivered.push(packet);
                interrupted.set(true);
                Ok(())
            },
        );
        assert!(matches!(outcome, Err(FttsError::Cancelled(_))));
        assert_eq!(delivered, [1]);
        assert!(producer.join().unwrap().is_err());
    }

    #[test]
    fn live_delivery_preserves_fifo_and_stops_at_the_first_write_error() {
        for fail_at in [None, Some(2)] {
            let (tx, rx) = std::sync::mpsc::sync_channel(3);
            for packet in 1..=3 {
                tx.send(packet).unwrap();
            }
            drop(tx);
            let mut delivered = Vec::new();
            let outcome = consume_live_output(
                rx,
                || false,
                |packet| {
                    if Some(packet) == fail_at {
                        return Err(FttsError::Generic("pipe closed".into()));
                    }
                    delivered.push(packet);
                    Ok(())
                },
            );
            if fail_at.is_some() {
                assert!(
                    matches!(outcome, Err(FttsError::Generic(message)) if message == "pipe closed")
                );
                assert_eq!(delivered, [1]);
            } else {
                outcome.unwrap();
                assert_eq!(delivered, [1, 2, 3]);
            }
        }
    }

    #[test]
    fn talk_audio_format_defaults_to_native_pcm_and_accepts_telephony() {
        for (arguments, expected) in [
            (vec!["ftts", "talk"], talk::TalkAudioFormat::S16le),
            (
                vec!["ftts", "talk", "--format", "s16le"],
                talk::TalkAudioFormat::S16le,
            ),
            (
                vec!["ftts", "talk", "--format", "mulaw-8khz"],
                talk::TalkAudioFormat::Mulaw8Khz,
            ),
        ] {
            let cli = Cli::try_parse_from(arguments).unwrap();
            let Command::Talk(args) = cli.command else {
                panic!("talk args")
            };
            assert_eq!(args.format, expected);
        }
        assert!(Cli::try_parse_from(["ftts", "talk", "--format", "mulaw-24khz"]).is_err());
    }

    #[test]
    fn talk_resident_is_explicit_and_combines_with_icl_and_telephony() {
        let cli = Cli::try_parse_from(["ftts", "talk"]).unwrap();
        let Command::Talk(args) = cli.command else {
            panic!("talk args")
        };
        assert!(!args.resident);
        let cli = Cli::try_parse_from([
            "ftts",
            "talk",
            "--resident",
            "--icl",
            "--format",
            "mulaw-8khz",
            "--language",
            "auto",
        ])
        .unwrap();
        let Command::Talk(args) = cli.command else {
            panic!("talk args")
        };
        assert!(args.resident);
        assert!(args.icl);
        assert_eq!(args.format, talk::TalkAudioFormat::Mulaw8Khz);
        assert_eq!(args.language, SynthesisLanguage::Auto);
    }

    #[test]
    fn say_resolves_native_mulaw_without_changing_default_pcm_or_accepting_conflicts() {
        for (path, requested, expected) in [
            ("speech.wav", None, talk::TalkAudioFormat::S16le),
            ("speech.mp3", None, talk::TalkAudioFormat::S16le),
            ("speech.ulaw", None, talk::TalkAudioFormat::Mulaw8Khz),
            ("speech.MULAW", None, talk::TalkAudioFormat::Mulaw8Khz),
            (
                "speech",
                Some(talk::TalkAudioFormat::Mulaw8Khz),
                talk::TalkAudioFormat::Mulaw8Khz,
            ),
        ] {
            let plan = OutputPlan::for_path_and_format(Path::new(path), requested).unwrap();
            assert_eq!(plan.audio_format(), expected, "{path}");
            if expected == talk::TalkAudioFormat::Mulaw8Khz {
                assert_eq!(
                    plan.wav_path, plan.final_path,
                    "native output has no staging WAV"
                );
                plan.finalize(&CancelState::new())
                    .expect("mu-law never invokes a system encoder");
            }
        }
        for (path, requested) in [
            ("speech.wav", "mulaw-8khz"),
            ("speech.flac", "mulaw-8khz"),
            ("speech.ulaw", "s16le"),
        ] {
            let cli = Cli::try_parse_from([
                "ftts",
                "say",
                "Hello.",
                "-o",
                path,
                "--format",
                requested,
                "--model",
                "/nonexistent/telephony-format-check",
            ])
            .unwrap();
            let mut events = Vec::new();
            let mut errors = Vec::new();
            let result = dispatch(
                cli,
                &Environment::default(),
                &mut io::empty(),
                &mut events,
                &mut errors,
                IoCapabilities::default(),
            );
            assert!(
                matches!(result, Err(FttsError::Usage(_))),
                "{path}: {result:?}"
            );
            assert!(
                events.is_empty(),
                "conflicting format refused before model work"
            );
        }
        for (format, expected) in [
            ("s16le", talk::TalkAudioFormat::S16le),
            ("mulaw-8khz", talk::TalkAudioFormat::Mulaw8Khz),
        ] {
            let cli = Cli::try_parse_from([
                "ftts", "say", "Hello.", "--stream", "raw", "--format", format,
            ])
            .unwrap();
            let Command::Say(args) = cli.command else {
                panic!("say args")
            };
            assert_eq!(args.format, Some(expected));
        }
        assert!(Cli::try_parse_from(["ftts", "say", "Hello.", "--format", "mulaw-24khz"]).is_err());
    }

    #[test]
    fn prepare_telephony_dispatches_without_model_resolution() {
        let root = std::env::temp_dir().join(format!(
            "ftts-prepare-command-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        fs::create_dir_all(&root).unwrap();
        let input = root.join("capture.ulaw");
        let ulaw = root.join("copy.ulaw");
        let wav = root.join("playback.wav");
        let bytes: Vec<u8> = (0..160).collect();
        fs::write(&input, &bytes).unwrap();
        let cli = Cli::try_parse_from([
            "ftts",
            "prepare-telephony",
            input.to_str().unwrap(),
            "--ulaw-out",
            ulaw.to_str().unwrap(),
            "--wav-out",
            wav.to_str().unwrap(),
            "--input-format",
            "mulaw-8khz",
        ])
        .unwrap();
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        dispatch(
            cli,
            &Environment::default(),
            &mut io::empty(),
            &mut stdout,
            &mut stderr,
            IoCapabilities::default(),
        )
        .unwrap();
        let receipt: Value = serde_json::from_slice(&stdout).unwrap();
        assert_eq!(receipt["input_format"], "mulaw-8khz");
        assert_eq!(receipt["audio_profile"]["rate"], 8_000);
        assert_eq!(receipt["valid_samples"], 160);
        assert_eq!(fs::read(&ulaw).unwrap(), bytes);
        assert_eq!(&fs::read(&wav).unwrap()[..4], b"RIFF");
        assert!(stderr.is_empty());

        let cli = Cli::try_parse_from([
            "ftts",
            "prepare-telephony",
            "input.wav",
            "--ulaw-out",
            "out.ulaw",
            "--wav-out",
            "out.wav",
        ])
        .unwrap();
        let Command::PrepareTelephony(args) = cli.command else {
            panic!("converter args")
        };
        assert!(matches!(
            args.input_format,
            telephony::TelephonyInputFormat::Pcm
        ));
    }

    #[test]
    fn document_video_uses_the_document_synthesis_path() {
        for invalid in [
            vec!["--chunk-chars", "64"],
            vec!["--document", "--chunk-chars", "31"],
            vec!["--document", "--chunk-chars", "4001"],
            vec!["--document", "--audio", "existing.wav"],
        ] {
            assert!(
                Cli::try_parse_from(
                    ["ftts", "make-video", "-o", "clip.y4m"]
                        .into_iter()
                        .chain(invalid)
                )
                .is_err()
            );
        }

        let cli = Cli::parse_from([
            "ftts",
            "make-video",
            "--document",
            "--chunk-chars",
            "32",
            "--file",
            "-",
            "--label",
            "Narrator",
            "-o",
            "clip.y4m",
            "--model",
            "__ftts_missing_document_video_test_model__",
        ]);
        let Command::MakeVideo(args) = &cli.command else {
            panic!("video args")
        };
        assert_eq!(args.chunk_characters, Some(32));
        let mut events = Vec::new();
        let mut errors = Vec::new();
        let text = b"A first passage from the script. Another passage follows the first.";
        let result = run_make_video(
            &cli,
            args,
            &Environment::default(),
            &mut Cursor::new(text),
            &mut events,
            &mut errors,
            IoCapabilities::default(),
        );
        // Fail at the explicit missing model, after preparing the supplied document.
        assert!(matches!(result, Err(FttsError::ModelNotFound(_))));
        let events: Vec<Value> = serde_json::Deserializer::from_slice(&events)
            .into_iter::<Value>()
            .collect::<Result<_, _>>()
            .unwrap();
        assert!(
            events
                .iter()
                .any(|event| event["name"] == "document_prepare")
        );
        assert!(!events.iter().any(|event| event["name"] == "video_render"));
    }

    #[test]
    fn multilingual_document_preflight_uses_passage_languages_without_loading_weights() {
        let cli = Cli::parse_from([
            "ftts",
            "say",
            "--document=jsonl",
            "--file",
            "-",
            "--language",
            "pt",
            "--model",
            concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"),
            "--check",
        ]);
        let mut events = Vec::new();
        dispatch(
            cli,
            &Environment::default(),
            &mut Cursor::new(b"{\"text\":\"Bonjour.\",\"language\":\"fr\"}\n{\"text\":\"Ola.\"}"),
            &mut events,
            &mut Vec::new(),
            IoCapabilities::default(),
        )
        .unwrap();
        let receipt = serde_json::Deserializer::from_slice(&events)
            .into_iter::<Value>()
            .map(Result::unwrap)
            .find(|v| v["event"] == "check_complete")
            .unwrap();
        assert_eq!(
            receipt["admission"]["document"]["language_chunk_counts"],
            json!({"french": 1, "portuguese": 1})
        );
        let cli = Cli::parse_from([
            "ftts",
            "make-video",
            "--document=jsonl",
            "--file",
            "-",
            "-o",
            "out.y4m",
        ]);
        assert!(matches!(
            cli.command,
            Command::MakeVideo(MakeVideoArgs {
                document: Some(document::DocumentFormat::Jsonl),
                ..
            })
        ));
    }

    #[test]
    fn language_flags_preserve_default_and_reach_synthesis_and_enrollment_inputs() {
        let cli = Cli::parse_from(["ftts", "say", "Hello."]);
        let Command::Say(args) = cli.command else {
            panic!("say args")
        };
        assert_eq!(args.language, SynthesisLanguage::English);
        let cli = Cli::parse_from(["ftts", "say", "Bonjour.", "--language", "FR"]);
        let Command::Say(args) = cli.command else {
            panic!("say args")
        };
        let request = SynthesisRequest::new(args.text.unwrap()).with_language(args.language);
        assert_eq!(request.language, SynthesisLanguage::French);

        let cli = Cli::parse_from([
            "ftts",
            "make-video",
            "Olá.",
            "speech.y4m",
            "--language",
            "pt",
        ]);
        let Command::MakeVideo(args) = cli.command else {
            panic!("video args")
        };
        assert_eq!(args.language, SynthesisLanguage::Portuguese);
        let cli = Cli::parse_from(["ftts", "talk", "--language", "auto"]);
        let Command::Talk(args) = cli.command else {
            panic!("talk args")
        };
        assert_eq!(args.language, SynthesisLanguage::Auto);

        for (label, expected) in [("de", Some("german")), ("auto", None)] {
            let cli = Cli::parse_from([
                "ftts",
                "enroll",
                "reference.wav",
                "-o",
                "voice.ftvoice",
                "--language",
                label,
            ]);
            let Command::Enroll(args) = cli.command else {
                panic!("enroll args")
            };
            assert_eq!(reference_language(&args).as_deref(), expected);
        }
        assert!(
            Cli::try_parse_from(["ftts", "say", "Hello.", "--language", "unsupported"]).is_err()
        );
    }

    #[test]
    fn audition_cli_requires_paths_and_preserves_global_pack_profile() {
        for (profile, expected) in [
            ("private", VoicePackProfile::Private),
            ("portable", VoicePackProfile::Portable),
            ("minimal", VoicePackProfile::Minimal),
        ] {
            let cli = Cli::parse_from([
                "ftts",
                "--voice-pack",
                profile,
                "voice",
                "audition",
                "reference.wav",
                "--output-dir",
                "auditions",
                "--consent-attest",
                "--model",
                "model",
                "--export-references",
                "--no-denoise",
            ]);
            let Command::Voice(VoiceArgs {
                command: VoiceCommand::Audition(args),
            }) = &cli.command
            else {
                panic!("audition args")
            };
            assert_eq!(args.model.as_deref(), Some(Path::new("model")));
            assert_eq!(
                EffectiveSettings::resolve(&cli, environment())
                    .unwrap()
                    .voice_pack,
                expected
            );
        }
        assert!(
            Cli::try_parse_from(["ftts", "voice", "audition", "--output-dir", "auditions"])
                .is_err()
        );
        assert!(Cli::try_parse_from(["ftts", "voice", "audition", "reference.wav"]).is_err());
    }

    #[test]
    fn audition_dispatch_refuses_missing_consent_or_occupied_output_before_model_lookup() {
        for consent in [false, true] {
            let mut arguments = vec![
                "ftts",
                "voice",
                "audition",
                "missing-reference.wav",
                "--output-dir",
                ".",
                "--model",
                "missing-model",
            ];
            if consent {
                arguments.push("--consent-attest");
            }
            let cli = Cli::parse_from(arguments);
            let mut stdin: &[u8] = &[];
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            let error = dispatch(
                cli,
                environment(),
                &mut stdin,
                &mut stdout,
                &mut stderr,
                IoCapabilities::default(),
            )
            .expect_err("preflight must fail before any model or source read");
            if consent {
                assert!(matches!(error, FttsError::Input(_)));
                assert!(error.to_string().contains("already exists"));
            } else {
                assert!(matches!(error, FttsError::Usage(_)));
                assert!(error.to_string().contains("--consent-attest"));
            }
            assert!(stdout.is_empty());
            assert!(stderr.is_empty());
        }
    }

    #[test]
    fn seed_help_describes_the_active_sampler_and_unsupported_flags_still_fail() {
        let help = Cli::command().render_long_help().to_string();
        assert!(help.contains("Production sampling seed (default 0)"));
        assert!(!help.contains("future sampler"));
        assert!(Cli::try_parse_from(["ftts", "say", "--temperature", "0.5", "hello"]).is_err());
    }

    #[test]
    fn talk_pronunciation_accepts_global_mode_in_either_position() {
        for arguments in [
            vec![
                "ftts",
                "--normalize",
                "locale-aware",
                "talk",
                "--pronounce",
                "New York=new york",
            ],
            vec![
                "ftts",
                "talk",
                "--pronounce",
                "New York=new york",
                "--normalize",
                "locale-aware",
            ],
        ] {
            let cli = Cli::try_parse_from(arguments).expect("talk pronunciation grammar");
            let Command::Talk(args) = &cli.command else {
                panic!("talk args")
            };
            let settings = EffectiveSettings::resolve(&cli, &Environment::default()).unwrap();
            let normalization =
                normalization_for_say(settings.normalize.into(), &args.pronounce).unwrap();
            let text = ftts_model_qwen::tokenizer::normalize_text("New York", &normalization)
                .expect("shared pronunciation preparation");
            assert_eq!(text.text, "new york");
        }
    }

    #[test]
    fn talk_rejects_invalid_pronunciations_before_signals_model_or_output() {
        for options in [
            vec!["--pronounce", "GPU=gee pee you"],
            vec!["--normalize", "verbatim", "--pronounce", "GPU=gee pee you"],
            vec![
                "--normalize",
                "conservative",
                "--pronounce",
                "GPU=gee pee you",
            ],
            vec![
                "--normalize",
                "locale-aware",
                "--pronounce",
                "GPU=gee pee you",
                "--pronounce",
                "GPU=gpu",
            ],
        ] {
            let mut arguments = vec![
                "ftts",
                "talk",
                "--model",
                "must-not-read",
                "--pcm-out",
                "must-not-create",
            ];
            arguments.extend(options);
            let cli = Cli::try_parse_from(arguments).expect("semantic pronunciation validation");
            let Command::Talk(args) = &cli.command else {
                panic!("talk args")
            };
            let error = run_talk_command(&cli, args, &Environment::default())
                .expect_err("invalid rules must fail before model lookup or output creation");
            assert_eq!(error.exit_code(), FttsExitCode::Usage, "{error}");
        }
    }

    #[test]
    fn pronunciation_rules_require_explicit_mode_and_conflict_with_existing_video_audio() {
        for command in ["say", "make-video"] {
            for mode in [None, Some("verbatim"), Some("conservative")] {
                for before_subcommand in [true, false] {
                    let mut arguments = vec!["ftts"];
                    if let (true, Some(mode)) = (before_subcommand, mode) {
                        arguments.extend(["--normalize", mode]);
                    }
                    arguments.extend([command, "GPU"]);
                    if command == "make-video" {
                        arguments.push("must-not-create.y4m");
                    }
                    arguments.extend(["--pronounce", "GPU=gee", "--model", "must-not-read.fttsq"]);
                    if let (false, Some(mode)) = (before_subcommand, mode) {
                        arguments.extend(["--normalize", mode]);
                    }
                    let cli = Cli::try_parse_from(arguments).expect("valid argument syntax");
                    let rules = match &cli.command {
                        Command::Say(args) => &args.pronounce,
                        Command::MakeVideo(args) => &args.pronounce,
                        _ => unreachable!(),
                    };
                    let settings =
                        EffectiveSettings::resolve(&cli, &Environment::default()).unwrap();
                    assert!(matches!(
                        normalization_for_say(settings.normalize.into(), rules),
                        Err(FttsError::Usage(_))
                    ));
                    let mut input: &[u8] = &[];
                    let mut output = Vec::new();
                    let mut errors = Vec::new();
                    let error = dispatch(
                        cli,
                        &Environment::default(),
                        &mut input,
                        &mut output,
                        &mut errors,
                        IoCapabilities::default(),
                    )
                    .expect_err("pronunciation must explicitly select locale-aware normalization");
                    assert!(matches!(error, FttsError::Usage(_)));
                    assert!(
                        error
                            .to_string()
                            .contains("--pronounce requires --normalize locale-aware")
                    );
                    assert!(output.is_empty());
                    if command == "say" {
                        let event: Value = serde_json::from_slice(&errors)
                            .expect("one structured pronunciation refusal on stderr");
                        assert_eq!(event["event"], "run_error");
                        assert_eq!(event["exit_code"], 2);
                        assert!(
                            event["message"]
                                .as_str()
                                .unwrap()
                                .contains("--pronounce requires --normalize locale-aware")
                        );
                        assert!(
                            robot::validate_ndjson(std::str::from_utf8(&errors).unwrap())
                                .is_empty()
                        );
                    } else {
                        assert!(errors.is_empty());
                    }
                }
            }
        }
        let cli = Cli::parse_from([
            "ftts",
            "--normalize",
            "locale-aware",
            "make-video",
            "GPU",
            "speech.y4m",
            "--pronounce",
            "GPU=gee pee you",
        ]);
        let Command::MakeVideo(args) = &cli.command else {
            panic!("video args")
        };
        assert_eq!(args.pronounce.len(), 1);
        assert_eq!(args.pronounce[0].surface, "GPU");
        assert!(
            Cli::try_parse_from([
                "ftts",
                "--normalize",
                "locale-aware",
                "make-video",
                "--audio",
                "recording.wav",
                "-o",
                "speech.y4m",
                "--pronounce",
                "GPU=gee",
            ])
            .is_err()
        );
    }

    #[test]
    fn pronunciation_global_mode_works_before_and_after_each_synthesis_subcommand() {
        for command in ["say", "make-video"] {
            for before_subcommand in [true, false] {
                let mut arguments = vec!["ftts"];
                if before_subcommand {
                    arguments.extend(["--normalize", "locale-aware"]);
                }
                arguments.extend([command, "GPU"]);
                if command == "make-video" {
                    arguments.push("speech.y4m");
                }
                arguments.extend(["--pronounce", "GPU=gee pee you"]);
                if !before_subcommand {
                    arguments.extend(["--normalize", "locale-aware"]);
                }
                let cli =
                    Cli::try_parse_from(arguments).expect("global mode works in either position");
                let rules = match &cli.command {
                    Command::Say(args) => &args.pronounce,
                    Command::MakeVideo(args) => &args.pronounce,
                    _ => unreachable!(),
                };
                let settings = EffectiveSettings::resolve(&cli, &Environment::default()).unwrap();
                let normalization =
                    normalization_for_say(settings.normalize.into(), rules).unwrap();
                assert_eq!(
                    preview_normalized_text("GPU", &normalization).unwrap(),
                    "gee pee you",
                );
            }
        }
    }

    #[test]
    fn pronunciation_preview_preserves_original_request_and_canonicalizes_rule_keys() {
        let cli = Cli::parse_from([
            "ftts",
            "--normalize",
            "locale-aware",
            "say",
            "A B",
            "--pronounce",
            "A=B",
            "--pronounce",
            "B=C",
        ]);
        let Command::Say(args) = &cli.command else {
            panic!("say args")
        };
        let settings = EffectiveSettings::resolve(&cli, &Environment::default()).unwrap();
        let options = normalization_for_say(settings.normalize.into(), &args.pronounce).unwrap();
        assert!(
            options
                .pronunciation_lexicon
                .iter()
                .all(|entry| entry.language == "und")
        );
        let request = SynthesisRequest::new("A B".to_owned()).with_normalization_options(options);
        assert_eq!(
            preview_normalized_text(&request.text, &request.normalization_options).unwrap(),
            "B C"
        );
        assert_eq!(request.text, "A B");

        let keys = vec!["é=ay".parse().unwrap(), "e\u{301}=ee".parse().unwrap()];
        assert!(normalization_for_say(settings.normalize.into(), &keys).is_err());
        let decomposed = vec!["e\u{301}=ay".parse().unwrap()];
        let options = normalization_for_say(settings.normalize.into(), &decomposed).unwrap();
        assert_eq!(preview_normalized_text("é", &options).unwrap(), "ay");
    }

    #[test]
    fn say_check_counts_spoken_replacements_without_logging_the_rules() {
        let model = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let cli = Cli::parse_from([
            "ftts",
            "--normalize",
            "locale-aware",
            "say",
            "GPU",
            "--pronounce",
            "GPU=gee pee you",
            "--check",
            "--model",
            model.to_str().unwrap(),
        ]);
        let mut input: &[u8] = &[];
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        dispatch(
            cli,
            &Environment::default(),
            &mut input,
            &mut stdout,
            &mut stderr,
            IoCapabilities::default(),
        )
        .unwrap();
        assert!(stderr.is_empty());
        let output = String::from_utf8(stdout).unwrap();
        assert!(robot::validate_ndjson(&output).is_empty());
        assert!(!output.contains("GPU"));
        assert!(!output.contains("gee pee you"));
        let check = output
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .find(|event| event["event"] == "check_complete")
            .unwrap();
        assert_eq!(check["admission"]["text_bytes"], 11);
        assert_eq!(check["admission"]["text_characters"], 11);
    }

    #[test]
    fn oversized_pronunciation_expansion_fails_before_model_lookup() {
        let text = "X".repeat(2_048);
        let rule = format!("X={}", "spoken".repeat(170));
        let cli = Cli::parse_from([
            "ftts",
            "--normalize",
            "locale-aware",
            "say",
            &text,
            "--pronounce",
            &rule,
            "--check",
            "--model",
            "missing-model.fttsq",
        ]);
        let mut input: &[u8] = &[];
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let error = dispatch(
            cli,
            &Environment::default(),
            &mut input,
            &mut stdout,
            &mut stderr,
            IoCapabilities::default(),
        )
        .expect_err("bound must refuse expanded text before resolving the missing model");
        assert!(matches!(error, FttsError::BudgetTimeout(_)));
        assert!(
            !String::from_utf8(stdout)
                .unwrap()
                .contains("check_complete")
        );
    }

    #[test]
    fn preset_voices_are_valid_speaker_vectors() {
        assert!(
            PRESET_VOICES
                .iter()
                .any(|(name, _, _)| *name == DEFAULT_PRESET_VOICE),
            "the default preset must exist in the table"
        );
        for (name, character, bytes) in PRESET_VOICES {
            assert_eq!(
                bytes.len(),
                synth::SPEAKER_VECTOR_BYTES,
                "preset {name} must be exactly one 1,024-float x-vector"
            );
            assert!(
                !character.is_empty(),
                "preset {name} needs a character line"
            );
        }
    }

    #[test]
    fn preset_names_resolve_and_unknown_names_do_not() {
        let environment = Environment::default();
        let resolved = resolve_requested_voice(Some(Path::new("aria")), &environment)
            .expect("preset name resolves")
            .expect("preset yields a path");
        let bytes = fs::read(&resolved).expect("materialized preset readable");
        assert_eq!(bytes.len(), synth::SPEAKER_VECTOR_BYTES);

        let error = resolve_requested_voice(Some(Path::new("no-such-voice")), &environment)
            .expect_err("unknown names are refused");
        assert!(
            error.to_string().contains("aria"),
            "the refusal must list the built-in names, got: {error}"
        );
    }

    // Re-baselined for the `talk` subcommand (bead frankentts-edz0), which landed without
    // updating this snapshot. The snapshot exists to make CLI-surface changes deliberate rather
    // than accidental, so it is re-baselined only alongside a real, intended command — never
    // widened to stop failing.
    const CLAP_SURFACE_SNAPSHOT: &str = "commands=say,batch,prepare-telephony,make-video,enroll,voice,voices,card,convert,pack,pull,talk,robot,doctor,resident-daemon\nrobot=schema,health,backends,selftest\nsay=document,cast,subtitles,chunk-chars,language,pronounce,text-locale,file,model,voice,output,stream,format,check,robot,no-resident\npull=model,force\nglobal=profile,packet-frames,math-mode,voice-pack,normalize,trace,seed\n";

    #[test]
    fn clap_surface_matches_snapshot() {
        let command = Cli::command();
        let commands = command
            .get_subcommands()
            .map(|command| command.get_name())
            .collect::<Vec<_>>()
            .join(",");
        let robot = command
            .get_subcommands()
            .find(|command| command.get_name() == "robot")
            .expect("robot subcommand")
            .get_subcommands()
            .map(|command| command.get_name())
            .collect::<Vec<_>>()
            .join(",");
        let say = command
            .get_subcommands()
            .find(|command| command.get_name() == "say")
            .expect("say subcommand")
            .get_arguments()
            .filter_map(|argument| argument.get_long())
            .collect::<Vec<_>>()
            .join(",");
        let pull = command
            .get_subcommands()
            .find(|command| command.get_name() == "pull")
            .expect("pull subcommand")
            .get_arguments()
            .filter_map(|argument| argument.get_long())
            .collect::<Vec<_>>()
            .join(",");
        let global = command
            .get_arguments()
            .filter_map(|argument| argument.get_long())
            .filter(|argument| *argument != "help")
            .collect::<Vec<_>>()
            .join(",");
        let actual = format!(
            "commands={commands}\nrobot={robot}\nsay={say}\npull={pull}\nglobal={global}\n"
        );
        assert_eq!(actual, CLAP_SURFACE_SNAPSHOT);
    }

    #[test]
    fn argument_file_and_stdin_text_are_identical() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../README.md");
        let expected = fs::read_to_string(&root).expect("checked-in README");
        let from_argument = read_text(
            &SayArgs {
                document: None,
                cast: Vec::new(),
                subtitles: None,
                chunk_characters: None,
                language: SynthesisLanguage::English,
                pronounce: Vec::new(),
                text_locale: None,
                output_positional: None,
                text: Some(expected.clone()),
                file: None,
                model: None,
                voice: None,
                output: None,
                stream: None,
                format: None,
                check: true,
                robot: false,
                no_resident: true,
            },
            &mut Cursor::new(Vec::<u8>::new()),
        )
        .expect("argument text");
        let from_file = read_text(
            &SayArgs {
                document: None,
                cast: Vec::new(),
                subtitles: None,
                chunk_characters: None,
                language: SynthesisLanguage::English,
                pronounce: Vec::new(),
                text_locale: None,
                output_positional: None,
                text: None,
                file: Some(root),
                model: None,
                voice: None,
                output: None,
                stream: None,
                format: None,
                check: true,
                robot: false,
                no_resident: true,
            },
            &mut Cursor::new(Vec::<u8>::new()),
        )
        .expect("file text");
        let from_stdin = read_text(
            &SayArgs {
                document: None,
                cast: Vec::new(),
                subtitles: None,
                chunk_characters: None,
                language: SynthesisLanguage::English,
                pronounce: Vec::new(),
                text_locale: None,
                output_positional: None,
                text: Some("-".to_owned()),
                file: None,
                model: None,
                voice: None,
                output: None,
                stream: None,
                format: None,
                check: true,
                robot: false,
                no_resident: true,
            },
            &mut Cursor::new(expected.as_bytes()),
        )
        .expect("stdin text");

        assert_eq!(from_argument, from_file);
        assert_eq!(from_argument, from_stdin);
    }

    #[test]
    fn check_plan_is_deterministic_and_marks_its_scope() {
        let settings = EffectiveSettings {
            profile: ExecutionProfile::Strict,
            packet_frames: PacketFrames::Four,
            math_mode: MathMode::Strict,
            voice_pack: VoicePackProfile::Portable,
            normalize: NormalizeMode::Conservative,
        };
        let first = admission_plan("hello", &settings).expect("admission plan");
        let second = admission_plan("hello", &settings).expect("admission plan");
        assert_eq!(first, second);
        assert_eq!(first["status"], "accepted");
        // The preflight is explicit that it estimates the prompt and that the engine decides.
        assert!(
            first["scope"]
                .as_str()
                .unwrap_or_default()
                .contains("ESTIMATED")
        );
    }

    #[test]
    fn the_cli_preflight_and_the_engine_agree_on_the_same_request() {
        // The property that matters: `--check` saying yes and the engine then saying no is worse
        // than no preflight, because the caller budgeted on the first answer. Both must be the
        // same computation, not two implementations of the same rule.
        let settings = EffectiveSettings {
            profile: ExecutionProfile::Balanced,
            packet_frames: PacketFrames::Four,
            math_mode: MathMode::Strict,
            voice_pack: VoicePackProfile::Portable,
            normalize: NormalizeMode::Verbatim,
        };
        let text = "a moderately sized utterance for admission";
        let plan = admission_plan(text, &settings).expect("preflight admits");

        let policy = ftts_core::process_engine_config().admission;
        let engine = policy
            .admit(text.chars().count() as u64)
            .expect("engine admits the same request");

        assert_eq!(plan["predicted_peak_bytes"], engine.predicted_peak_bytes);
        assert_eq!(plan["predicted_max_frames"], engine.predicted_max_frames);
        assert_eq!(plan["budget_bytes"], engine.budget_bytes);
        assert_eq!(
            plan["binding_constraint"],
            engine.binding_constraint.as_str()
        );
    }

    fn collect_say_mulaw(
        audio: &mut AudioOutput,
        pcm: &[f32],
        chunk_samples: usize,
        raw: &mut dyn Write,
    ) -> Vec<Value> {
        let run = robot::RunContext::generate();
        let cancel = CancelState::new();
        let mut seq = 0;
        let mut events = Vec::new();
        for chunk in pcm.chunks(chunk_samples) {
            audio
                .deliver_live(
                    chunk,
                    u8::try_from(chunk.len().div_ceil(ftts_core::audio::SAMPLES_PER_FRAME))
                        .unwrap(),
                    AudioDelivery {
                        raw,
                        run: &run,
                        cancel: &cancel,
                        seq: &mut seq,
                        emit: &mut |event| {
                            events.push(event.clone());
                            Ok(())
                        },
                    },
                )
                .unwrap();
        }
        for _ in 0..2 {
            audio
                .finish_live(AudioDelivery {
                    raw,
                    run: &run,
                    cancel: &cancel,
                    seq: &mut seq,
                    emit: &mut |event| {
                        events.push(event.clone());
                        Ok(())
                    },
                })
                .unwrap();
        }
        events
    }

    #[test]
    fn say_mulaw_stream_and_file_match_core_across_packet_schedules_with_exact_metadata() {
        let pcm: Vec<f32> = (0..5_767).map(|i| (i as f32 * 0.27).sin() * 0.3).collect();
        let valid_samples = pcm.len().div_ceil(3);
        let mut reference = Vec::new();
        let mut encoder = Mulaw8KhzEncoder::new();
        let mut collect = |packet: &[u8; MULAW_FRAME_SAMPLES], _| {
            reference.extend_from_slice(packet);
            Ok::<_, std::convert::Infallible>(())
        };
        encoder.push(&pcm, &mut collect).unwrap();
        encoder.finish(&mut collect).unwrap();

        // These are the same native callback boundary used by inline and resident
        // synthesis, including 1/2/4-frame model packets and arbitrary split PCM.
        for chunk in [1, 479, 1_920, 3_840, 7_680] {
            let mut audio = AudioOutput::raw_mulaw();
            let mut raw = Vec::new();
            let events = collect_say_mulaw(&mut audio, &pcm, chunk, &mut raw);
            assert_eq!(raw, reference, "source chunk {chunk}");
            assert_eq!(audio.byte_offset(), reference.len() as u64);
            assert_eq!(audio.sample_rate_hz(), 8_000);
            assert_eq!(audio.finish_recording(true).unwrap(), valid_samples as u64);
            assert_eq!(
                events
                    .iter()
                    .filter(|event| event["event"] == "stage")
                    .count(),
                1
            );
            let packets: Vec<_> = events
                .iter()
                .filter(|event| event["event"] == "audio_chunk")
                .collect();
            assert_eq!(packets.len(), valid_samples.div_ceil(MULAW_FRAME_SAMPLES));
            let mut sample_index = 0;
            for (index, event) in packets.iter().enumerate() {
                assert!(robot::validate_event(event).is_empty(), "{event:?}");
                let samples = (valid_samples - sample_index).min(MULAW_FRAME_SAMPLES);
                assert_eq!(event["byte_offset"], index * MULAW_FRAME_SAMPLES);
                assert_eq!(event["bytes"], MULAW_FRAME_SAMPLES);
                assert_eq!(event["format"], "mulaw-8khz");
                assert_eq!(event["sample_rate_hz"], 8_000);
                assert_eq!(event["samples"], samples);
                assert_eq!(event["sample_index"], sample_index);
                assert_eq!(event["duration_ms"], samples * 1000 / 8_000);
                assert_eq!(event["sink"], "stdout");
                sample_index += samples;
            }
            assert_eq!(sample_index, valid_samples);
            assert!(raw[valid_samples..].iter().all(|&byte| byte == 0xff));
        }

        let path = std::env::temp_dir().join(format!(
            "ftts-say-mulaw-{}-{}.ulaw",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        let mut audio = AudioOutput::mulaw_file(&path).unwrap();
        let mut raw = Vec::new();
        let events = collect_say_mulaw(&mut audio, &pcm, 1_920, &mut raw);
        assert_eq!(audio.finish_recording(true).unwrap(), valid_samples as u64);
        assert_eq!(fs::read(&path).unwrap(), reference);
        assert!(raw.is_empty(), "file audio never enters the event stream");
        assert!(
            events
                .iter()
                .filter(|event| event["event"] == "audio_chunk")
                .all(|event| event["sink"] == "file")
        );
    }

    #[test]
    fn say_mulaw_cancellation_before_or_during_final_flush_discards_undelivered_tail() {
        struct CancelOnFlush<'a> {
            bytes: &'a mut Vec<u8>,
            cancel: &'a CancelState,
        }
        impl Write for CancelOnFlush<'_> {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.bytes.extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                trip_cancel_state(self.cancel);
                Ok(())
            }
        }
        // Push emits three packets. A clean finish of 1,920 samples needs one
        // full packet; one extra native sample also needs a padded 1-sample packet.
        // Cover cancellation in the last callback, as well as between tail packets.
        for (input_samples, cancel_before) in
            [(1_920, true), (1_920, false), (1_921, true), (1_921, false)]
        {
            let mut audio = AudioOutput::raw_mulaw();
            let run = robot::RunContext::generate();
            let cancel = CancelState::new();
            let mut seq = 0;
            let mut raw = Vec::new();
            let mut events = Vec::new();
            audio
                .deliver_live(
                    &vec![0.25; input_samples],
                    2,
                    AudioDelivery {
                        raw: &mut raw,
                        run: &run,
                        cancel: &cancel,
                        seq: &mut seq,
                        emit: &mut |event| {
                            events.push(event.clone());
                            Ok(())
                        },
                    },
                )
                .unwrap();
            assert_eq!(raw.len(), 3 * MULAW_FRAME_SAMPLES);
            if cancel_before {
                trip_cancel_state(&cancel);
            }
            let result = audio.finish_live(AudioDelivery {
                raw: &mut CancelOnFlush {
                    bytes: &mut raw,
                    cancel: &cancel,
                },
                run: &run,
                cancel: &cancel,
                seq: &mut seq,
                emit: &mut |event| {
                    events.push(event.clone());
                    Ok(())
                },
            });
            assert!(matches!(result, Err(FttsError::Cancelled(_))));
            let packets = if cancel_before { 3 } else { 4 };
            assert_eq!(raw.len(), packets * MULAW_FRAME_SAMPLES);
            assert_eq!(audio.byte_offset(), raw.len() as u64);
            assert_eq!(audio.samples_written, raw.len() as u64);
            assert_eq!(
                events
                    .iter()
                    .filter(|event| event["event"] == "audio_chunk")
                    .count(),
                packets
            );
            let disposition = cancelled_run_disposition(audio, None);
            assert!(
                disposition
                    .to_string()
                    .contains(&format!("{} raw mu-law bytes", raw.len()))
            );
        }
    }

    #[test]
    fn say_mulaw_partial_write_timeout_counts_valid_samples_and_cannot_resume() {
        struct PrefixThenTimeout {
            bytes: Vec<u8>,
        }
        impl Write for PrefixThenTimeout {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                let accepted = (3 - self.bytes.len()).min(bytes.len());
                if accepted == 0 {
                    return Err(io::Error::new(io::ErrorKind::TimedOut, "reader stopped"));
                }
                self.bytes.extend_from_slice(&bytes[..accepted]);
                Ok(accepted)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        for input_samples in [1_usize, 1_920] {
            let mut audio = AudioOutput::raw_mulaw();
            let mut raw = PrefixThenTimeout { bytes: Vec::new() };
            let run = robot::RunContext::generate();
            let cancel = CancelState::new();
            let mut seq = 0;
            let mut events = Vec::new();
            let pushed = audio.deliver_live(
                &vec![0.25; input_samples],
                1,
                AudioDelivery {
                    raw: &mut raw,
                    run: &run,
                    cancel: &cancel,
                    seq: &mut seq,
                    emit: &mut |event| {
                        events.push(event.clone());
                        Ok(())
                    },
                },
            );
            let result = pushed.and_then(|()| {
                audio.finish_live(AudioDelivery {
                    raw: &mut raw,
                    run: &run,
                    cancel: &cancel,
                    seq: &mut seq,
                    emit: &mut |event| {
                        events.push(event.clone());
                        Ok(())
                    },
                })
            });
            assert!(matches!(result, Err(FttsError::BudgetTimeout(_))));
            assert_eq!(audio.byte_offset(), 3);
            assert_eq!(
                audio.samples_written,
                input_samples.div_ceil(3).min(3) as u64
            );
            assert!(events.iter().all(|event| event["event"] != "audio_chunk"));
            let mut retry = Vec::new();
            assert!(
                audio
                    .finish_live(AudioDelivery {
                        raw: &mut retry,
                        run: &run,
                        cancel: &cancel,
                        seq: &mut seq,
                        emit: &mut |_| Ok(()),
                    })
                    .is_err()
            );
            assert!(
                retry.is_empty(),
                "a partially delivered packet is never repeated"
            );
        }
    }

    #[test]
    fn say_mulaw_event_failure_stops_output_and_file_failure_keeps_only_delivered_audio() {
        let mut audio = AudioOutput::raw_mulaw();
        let run = robot::RunContext::generate();
        let cancel = CancelState::new();
        let mut seq = 0;
        let mut raw = Vec::new();
        let result = audio.deliver_live(
            &[0.25; 1_920],
            1,
            AudioDelivery {
                raw: &mut raw,
                run: &run,
                cancel: &cancel,
                seq: &mut seq,
                emit: &mut |event| {
                    if event["event"] == "audio_chunk" {
                        Err(FttsError::Input("event pipe closed".into()))
                    } else {
                        Ok(())
                    }
                },
            },
        );
        assert!(matches!(result, Err(FttsError::Input(_))));
        assert_eq!(raw.len(), MULAW_FRAME_SAMPLES);
        assert!(
            audio
                .finish_live(AudioDelivery {
                    raw: &mut raw,
                    run: &run,
                    cancel: &cancel,
                    seq: &mut seq,
                    emit: &mut |_| Ok(()),
                })
                .is_err()
        );
        assert_eq!(raw.len(), MULAW_FRAME_SAMPLES);

        let path = std::env::temp_dir().join(format!(
            "ftts-say-mulaw-partial-{}-{}.ulaw",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        let plan = OutputPlan::for_path(&path).unwrap();
        let mut file = AudioOutput::mulaw_file(&path).unwrap();
        file.deliver_live(
            &[0.25; 1_920],
            1,
            AudioDelivery {
                raw: &mut io::sink(),
                run: &run,
                cancel: &cancel,
                seq: &mut seq,
                emit: &mut |_| Ok(()),
            },
        )
        .unwrap();
        let failure = finalize_partial_on_failure(
            file,
            Some(&plan),
            FttsError::Input("resident disconnected".into()),
        );
        assert!(matches!(failure, FttsError::Input(_)));
        assert!(failure.to_string().contains("480 samples"));
        assert_eq!(
            fs::read(&path).unwrap().len(),
            480,
            "no FIR flush after producer failure"
        );
    }

    #[test]
    fn a_wav_sink_writes_a_playable_file_and_conforming_audio_chunk_events() {
        let dir = std::env::temp_dir().join(format!("ftts-wav-sink-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("out.wav");

        let frame: Vec<f32> = (0..1_920)
            .map(|i| (i as f32 / 1_920.0 * std::f32::consts::TAU).sin() * 0.5)
            .collect();
        let mut sink = AudioOutput::wav(&path).expect("wav sink");
        let mut discard = Vec::new();

        let first = sink
            .write_packet(&frame, &mut discard, "run-1", 1)
            .expect("packet 1");
        let second = sink
            .write_packet(&frame, &mut discard, "run-1", 1)
            .expect("packet 2");

        // Every emitted object must satisfy the frozen robot contract, not merely look plausible.
        assert!(robot::validate_event(&first).is_empty(), "{first:?}");
        assert!(robot::validate_event(&second).is_empty(), "{second:?}");
        assert_eq!(first["sink"], "file");
        assert_eq!(first["byte_offset"], 0);
        assert_eq!(first["bytes"], 1_920 * 2);
        assert_eq!(first["duration_ms"], 80, "1,920 samples at 24 kHz is 80 ms");
        // The offset is cumulative, so a consumer can seek with it.
        assert_eq!(second["byte_offset"], 1_920 * 2);

        let samples = sink.finish().expect("finish");
        assert_eq!(samples, 1_920 * 2);

        // The file on disk must describe exactly what it holds.
        let bytes = std::fs::read(&path).expect("read wav");
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        let declared = u32::from_le_bytes(bytes[40..44].try_into().expect("data size"));
        assert_eq!(declared as usize, 1_920 * 2 * 2);
        assert_eq!(bytes.len(), 44 + 1_920 * 2 * 2);
        assert!(
            discard.is_empty(),
            "a file sink must not also emit raw PCM to the stream"
        );
    }

    #[test]
    fn interrupted_raw_packet_counts_only_bytes_that_reached_the_consumer() {
        struct Partial(bool);
        impl Write for Partial {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if self.0 {
                    self.0 = false;
                    Ok(3.min(bytes.len()))
                } else {
                    Err(io::Error::other("downstream stopped"))
                }
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let mut audio = AudioOutput::raw();
        assert!(
            audio
                .write_packet(&[0.0; 4], &mut Partial(true), "run", 1)
                .is_err()
        );
        assert_eq!(audio.byte_offset(), 3);
        assert!(
            cancelled_run_disposition(audio, None)
                .to_string()
                .contains("3 raw PCM bytes")
        );
    }

    #[test]
    fn a_raw_sink_writes_pcm_to_the_stream_and_never_mixes_it_with_events() {
        // The stream contract: under --stream raw, stdout carries PCM only. An event object landing
        // in the same buffer would corrupt both — the audio and the NDJSON.
        let mut sink = AudioOutput::raw();
        let mut raw = Vec::new();
        let pcm = vec![0.5f32; 4];
        let event = sink
            .write_packet(&pcm, &mut raw, "run-1", 1)
            .expect("packet");

        assert!(robot::validate_event(&event).is_empty(), "{event:?}");
        assert_eq!(event["sink"], "stdout");
        assert_eq!(raw.len(), 8, "four 16-bit samples");
        let first = i16::from_le_bytes([raw[0], raw[1]]);
        assert_eq!(first, ftts_core::audio::sample_to_i16(0.5));
        // The PCM buffer must contain no JSON.
        assert!(
            !raw.windows(2).any(|w| w == b"{\""),
            "raw PCM stream must never contain an event object"
        );
    }

    #[test]
    fn a_none_sink_still_reports_conforming_events() {
        let mut sink = AudioOutput::none();
        let mut discard = Vec::new();
        let event = sink
            .write_packet(&[0.0f32; 960], &mut discard, "run-1", 2)
            .expect("packet");
        assert!(robot::validate_event(&event).is_empty(), "{event:?}");
        assert_eq!(event["sink"], "none");
        assert_eq!(event["packet_frames"], "2");
        assert!(discard.is_empty());
        assert_eq!(sink.finish().expect("finish"), 960);
    }

    #[test]
    fn a_health_violation_renders_as_a_contract_conforming_robot_event() {
        // The engine-to-wire seam: the violation's class, remedy and invalidates_output must
        // survive the crossing, and the result must satisfy the frozen robot contract.
        let silent =
            ftts_core::HealthEvent::Violation(ftts_core::health::HealthViolation::OutputSilent {
                silent_millis: 1_500,
            });
        let event = robot::health_violation_event("run-1", silent, 42);
        assert!(
            robot::validate_event(&event).is_empty(),
            "{:?}",
            robot::validate_event(&event)
        );
        assert_eq!(event["event"], "health_violation");
        assert_eq!(event["violation"], "output_silent");
        assert_eq!(event["invalidates_output"], true);
        assert!(event["detail"].as_str().expect("detail").contains("1500"));
        assert!(event["remedy"].as_str().expect("remedy").len() > 40);

        // A kernel demotion is informational: the run stayed correct, just slower. If this were
        // reported as invalidating, an agent would discard good audio.
        let demoted =
            ftts_core::HealthEvent::Violation(ftts_core::health::HealthViolation::KernelDemoted {
                from: ftts_core::health::KernelTier::Optimized("i8mm"),
                to: ftts_core::health::KernelTier::Scalar,
            });
        let event = robot::health_violation_event("run-1", demoted, 43);
        assert!(robot::validate_event(&event).is_empty());
        assert_eq!(event["invalidates_output"], false);

        // Budget and cancellation are health signals too, and both truncate the audio.
        for event in [
            ftts_core::HealthEvent::BudgetExceeded,
            ftts_core::HealthEvent::Cancelled,
        ] {
            let rendered = robot::health_violation_event("run-1", event, 44);
            assert!(robot::validate_event(&rendered).is_empty());
            assert_eq!(rendered["invalidates_output"], true);
        }
    }

    #[test]
    fn normalization_defaults_to_verbatim_conformance_mode() {
        let cli = Cli {
            profile: None,
            packet_frames: None,
            math_mode: None,
            voice_pack: None,
            normalize: None,
            trace: None,
            seed: None,
            command: Command::Robot(RobotArgs {
                command: RobotCommand::Health,
            }),
        };
        assert_eq!(
            EffectiveSettings::resolve(&cli, &Environment::default())
                .expect("default settings")
                .normalize,
            NormalizeMode::Verbatim
        );
        assert_eq!(
            normalization_for_say(
                EffectiveSettings::resolve(&cli, &Environment::default())
                    .expect("default settings")
                    .normalize
                    .into(),
                &[],
            )
            .expect("default normalization"),
            NormalizationOptions::default(),
            "CLI defaults must use the same verbatim options as the library"
        );
    }

    #[test]
    fn strict_profile_selects_canonical_math_unless_explicitly_overridden() {
        for (profile, expected) in [
            ("interactive", MathMode::Fast),
            ("balanced", MathMode::Fast),
            ("throughput", MathMode::Fast),
            ("strict", MathMode::Strict),
        ] {
            let cli =
                Cli::try_parse_from(["ftts", "--profile", profile, "robot", "backends"]).unwrap();
            let resolved = EffectiveSettings::resolve(&cli, &Environment::default()).unwrap();
            assert_eq!(resolved.math_mode, expected, "profile {profile}");
        }

        let mut environment = Environment::default();
        environment
            .values
            .insert("FTTS_PROFILE", Some(OsString::from("strict")));
        let cli = Cli::try_parse_from(["ftts", "robot", "backends"]).unwrap();
        assert_eq!(
            EffectiveSettings::resolve(&cli, &environment)
                .unwrap()
                .math_mode,
            MathMode::Strict
        );
        environment
            .values
            .insert("FTTS_MATH_MODE", Some(OsString::from("fast")));
        assert_eq!(
            EffectiveSettings::resolve(&cli, &environment)
                .unwrap()
                .math_mode,
            MathMode::Fast
        );
        let cli =
            Cli::try_parse_from(["ftts", "robot", "backends", "--math-mode", "strict"]).unwrap();
        assert_eq!(
            EffectiveSettings::resolve(&cli, &environment)
                .unwrap()
                .math_mode,
            MathMode::Strict
        );
    }

    #[test]
    fn legacy_canonical_switch_cannot_be_misreported_as_fast_math() {
        let cli =
            Cli::try_parse_from(["ftts", "--math-mode", "fast", "robot", "backends"]).unwrap();
        let environment = Environment {
            canonical_norm: true,
            ..Environment::default()
        };
        assert_eq!(
            EffectiveSettings::resolve(&cli, &environment)
                .unwrap()
                .math_mode,
            MathMode::Strict
        );
    }

    #[test]
    fn cli_normalization_modes_map_to_shared_engine_options() {
        for (cli_mode, engine_mode) in [
            (NormalizeMode::Verbatim, NormalizationMode::Verbatim),
            (NormalizeMode::Conservative, NormalizationMode::Conservative),
            (NormalizeMode::LocaleAware, NormalizationMode::LocaleAware),
        ] {
            let settings = EffectiveSettings {
                profile: ExecutionProfile::Balanced,
                packet_frames: PacketFrames::Four,
                math_mode: MathMode::Strict,
                voice_pack: VoicePackProfile::Portable,
                normalize: cli_mode,
            };
            assert_eq!(
                normalization_for_say(settings.normalize.into(), &[])
                    .expect("normalization options")
                    .mode,
                engine_mode,
            );
        }
    }

    #[test]
    fn embed_q8_flag_flips_exactly_the_text_embedding_and_says_so_in_the_manifest() {
        let default_specs = pinned_main_tensor_specs(false, false).expect("inventory parses");
        let armed_specs = pinned_main_tensor_specs(true, false).expect("inventory parses");
        assert_eq!(default_specs.len(), armed_specs.len());
        for (default, armed) in default_specs.iter().zip(&armed_specs) {
            assert_eq!(default.name, armed.name);
            if default.name == "talker.model.text_embedding.weight" {
                assert_eq!(default.storage, TensorStoragePolicy::Verbatim);
                assert_eq!(armed.storage, TensorStoragePolicy::Q8PerGroup64);
            } else {
                assert_eq!(
                    default.storage, armed.storage,
                    "--embed-q8 must touch no tensor but the text embedding ({})",
                    default.name
                );
            }
        }
    }

    #[test]
    fn micro_q8_flag_flips_exactly_the_microdecoder_tables_and_says_so_in_the_manifest() {
        let default_specs = pinned_main_tensor_specs(false, false).expect("inventory parses");
        let armed_specs = pinned_main_tensor_specs(false, true).expect("inventory parses");
        assert_eq!(default_specs.len(), armed_specs.len());
        let mut flipped = 0;
        for (default, armed) in default_specs.iter().zip(&armed_specs) {
            assert_eq!(default.name, armed.name);
            if is_micro_table(&default.name) {
                assert_eq!(default.storage, TensorStoragePolicy::Verbatim);
                assert_eq!(
                    armed.storage,
                    TensorStoragePolicy::Q8PerOutputChannel,
                    "--micro-q8 must quantize every microdecoder table ({})",
                    armed.name
                );
                flipped += 1;
            } else {
                assert_eq!(
                    default.storage, armed.storage,
                    "--micro-q8 must touch no tensor outside the microdecoder tables ({})",
                    default.name
                );
            }
        }
        assert_eq!(
            flipped, 30,
            "15 residual embedding tables plus 15 scoring heads"
        );
    }

    #[test]
    fn pinned_main_conversion_plan_preserves_the_reviewed_q8_boundary() {
        let specs =
            pinned_main_tensor_specs(false, false).expect("checked-in main inventory parses");
        let (_manifest, _plan) = pinned_main_conversion_plan(false, false, false)
            .expect("checked-in main conversion plan builds");
        assert_eq!(specs.len(), PINNED_MAIN_TENSOR_COUNT);
        assert_eq!(
            specs
                .iter()
                .filter(|spec| spec.storage == TensorStoragePolicy::Q8PerOutputChannel)
                .count(),
            231,
            "28 talker + 5 microdecoder layers times seven attention/MLP projections"
        );

        let text_embedding = specs
            .iter()
            .find(|spec| spec.name == "talker.model.text_embedding.weight");
        assert!(
            text_embedding.is_some(),
            "pinned inventory must contain the text embedding"
        );
        if let Some(text_embedding) = text_embedding {
            assert_eq!(text_embedding.storage, TensorStoragePolicy::Verbatim);
            assert_eq!(text_embedding.access_class, AccessClass::ColdTextEmbedding);
        }

        let talker_projection = specs
            .iter()
            .find(|spec| spec.name == "talker.model.layers.0.mlp.down_proj.weight");
        assert!(
            talker_projection.is_some(),
            "pinned inventory must contain the talker projection"
        );
        if let Some(talker_projection) = talker_projection {
            assert_eq!(
                talker_projection.storage,
                TensorStoragePolicy::Q8PerOutputChannel
            );
            assert_eq!(
                talker_projection.access_class,
                AccessClass::HotRecurrentTalker
            );
        }

        let micro_projection = specs
            .iter()
            .find(|spec| spec.name == "talker.code_predictor.model.layers.0.mlp.down_proj.weight");
        assert!(
            micro_projection.is_some(),
            "pinned inventory must contain the microdecoder projection"
        );
        if let Some(micro_projection) = micro_projection {
            assert_eq!(
                micro_projection.storage,
                TensorStoragePolicy::Q8PerOutputChannel
            );
            assert_eq!(
                micro_projection.access_class,
                AccessClass::HotRecurrentMicrodecoder
            );
        }

        let primary_embedding = specs
            .iter()
            .find(|spec| spec.name == "talker.model.codec_embedding.weight");
        assert!(
            primary_embedding.is_some(),
            "pinned inventory must contain the primary-code embedding"
        );
        if let Some(primary_embedding) = primary_embedding {
            assert_eq!(
                primary_embedding.access_class,
                AccessClass::HotRecurrentMicrodecoder,
                "the primary-code embedding feeds residual depth one every frame"
            );
        }

        let primary_head = specs
            .iter()
            .find(|spec| spec.name == "talker.codec_head.weight");
        assert!(
            primary_head.is_some(),
            "pinned inventory must contain the primary-code head"
        );
        if let Some(primary_head) = primary_head {
            assert_eq!(primary_head.storage, TensorStoragePolicy::Verbatim);
            assert_eq!(primary_head.access_class, AccessClass::HotRecurrentTalker);
        }

        let text_projection = specs
            .iter()
            .find(|spec| spec.name == "talker.text_projection.linear_fc1.weight");
        assert!(
            text_projection.is_some(),
            "pinned inventory must contain the text-projection MLP"
        );
        if let Some(text_projection) = text_projection {
            assert_eq!(text_projection.storage, TensorStoragePolicy::Verbatim);
            assert_eq!(
                text_projection.access_class,
                AccessClass::HotRecurrentTalker
            );
        }

        let head = specs
            .iter()
            .find(|spec| spec.name == "talker.code_predictor.lm_head.0.weight");
        assert!(
            head.is_some(),
            "pinned inventory must contain the residual-code head"
        );
        if let Some(head) = head {
            assert_eq!(head.storage, TensorStoragePolicy::Verbatim);
            assert_eq!(head.access_class, AccessClass::HotRecurrentMicrodecoder);
        }

        let speaker = specs
            .iter()
            .find(|spec| spec.name == "speaker_encoder.fc.weight");
        assert!(
            speaker.is_some(),
            "pinned inventory must contain the speaker encoder"
        );
        if let Some(speaker) = speaker {
            assert_eq!(speaker.storage, TensorStoragePolicy::Verbatim);
            assert_eq!(speaker.access_class, AccessClass::EnrollmentSpeakerEncoder);
        }
    }

    #[test]
    fn conversion_notice_carries_changes_and_the_full_license() {
        let notice = pinned_license_notice();
        assert!(notice.contains("Copyright 2026 Alibaba Cloud"));
        assert!(notice.contains("CHANGES: the original bfloat16 weights were converted"));
        assert!(notice.contains("Apache License"));
        assert!(notice.contains("TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION"));
    }

    #[test]
    fn convert_refusal_still_emits_a_versioned_robot_lifecycle() {
        let cli = Cli {
            profile: None,
            packet_frames: None,
            math_mode: None,
            voice_pack: None,
            normalize: None,
            trace: None,
            seed: None,
            command: Command::Robot(RobotArgs {
                command: RobotCommand::Health,
            }),
        };
        let args = ConvertArgs {
            // A readable file with the wrong name reaches the explicit pinned-source refusal
            // before any destination is created.
            source: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"),
            output: PathBuf::from("never-created.fttsq"),
            codec: None,
            codec_only: false,
            embed_q8: false,
            micro_q8: false,
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let error = run_convert(
            &cli,
            &args,
            &Environment::default(),
            &mut stdout,
            &mut stderr,
        )
        .expect_err("the non-pinned source must be refused");
        assert_eq!(error.exit_code(), FttsExitCode::Input);

        let stdout = String::from_utf8(stdout).expect("NDJSON stdout");
        let stderr = String::from_utf8(stderr).expect("NDJSON stderr");
        assert!(robot::validate_ndjson(&stdout).is_empty());
        assert!(robot::validate_ndjson(&stderr).is_empty());
        let stdout_events = stdout
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).expect("JSON event"))
            .collect::<Vec<_>>();
        assert_eq!(stdout_events[0]["event"], "run_start");
        assert_eq!(stdout_events[1]["event"], "stage");
        assert_eq!(
            serde_json::from_str::<Value>(stderr.trim()).expect("run error")["event"],
            "run_error"
        );
    }

    #[test]
    fn implicit_voice_refusal_preserves_existing_audio_outputs() {
        let root = voice_writer_test_dir("say-voice-refusal");
        let missing = root.join("absent.ftvoice");
        for extension in ["wav", "ulaw"] {
            let destination = root.join(format!("existing.{extension}"));
            for pre_cancelled in [false, true] {
                fs::write(&destination, b"previous complete recording").unwrap();
                let cli = Cli::parse_from([
                    "ftts",
                    "say",
                    "Do not replace an existing recording for an invalid voice.",
                    "--model",
                    root.to_str().unwrap(),
                    "--voice",
                    missing.to_str().unwrap(),
                    "-o",
                    destination.to_str().unwrap(),
                ]);
                let Command::Say(args) = &cli.command else {
                    panic!("say command");
                };
                let cancel = std::sync::Arc::new(CancelState::new());
                if pre_cancelled {
                    cancel.token.cancel();
                }
                let mut discard = io::sink();
                let result = run_say_events(
                    &cli,
                    args,
                    &Environment::default(),
                    &mut io::empty(),
                    &robot::RunContext::generate(),
                    SayEventOutput {
                        cancel: &cancel,
                        raw_audio: &mut discard,
                        human_progress: false,
                    },
                    &mut |_| Ok(()),
                );
                assert_eq!(
                    fs::read(&destination).unwrap(),
                    b"previous complete recording",
                    "{extension}: voice refusal must precede opening the output",
                );
                let error = result.expect_err("missing or cancelled voice must be refused");
                if pre_cancelled {
                    assert!(matches!(&error, FttsError::Cancelled(_)), "{error}");
                } else {
                    assert!(
                        matches!(&error, FttsError::ModelNotFound(message)
                            if message.contains(missing.to_str().unwrap())),
                        "{error}"
                    );
                }
            }
        }
    }

    #[test]
    fn say_check_emits_a_versioned_admission_outcome() {
        let model = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let cli = Cli {
            profile: Some(ExecutionProfile::Balanced),
            packet_frames: Some(PacketFrames::Four),
            math_mode: Some(MathMode::Strict),
            voice_pack: Some(VoicePackProfile::Portable),
            normalize: Some(NormalizeMode::Conservative),
            trace: None,
            seed: Some(7),
            command: Command::Robot(RobotArgs {
                command: RobotCommand::Health,
            }),
        };
        let args = SayArgs {
            document: None,
            cast: Vec::new(),
            subtitles: None,
            chunk_characters: None,
            language: SynthesisLanguage::English,
            pronounce: Vec::new(),
            text_locale: None,
            text: Some("checked text".to_owned()),
            output_positional: None,
            file: None,
            model: Some(model),
            voice: None,
            output: None,
            stream: None,
            format: None,
            check: true,
            robot: false,
            no_resident: true,
        };
        let mut stdin = Cursor::new(Vec::<u8>::new());
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();

        run_say(
            &cli,
            &args,
            &Environment::default(),
            &mut stdin,
            &mut stdout,
            &mut stderr,
            IoCapabilities::default(),
        )
        .expect("check path");

        assert!(stderr.is_empty());
        let text = String::from_utf8(stdout).expect("utf-8 events");

        // The whole emitted stream must conform, not just the event this test cares about.
        assert!(
            robot::validate_ndjson(&text).is_empty(),
            "emitted stream violates the contract: {:?}",
            robot::validate_ndjson(&text)
        );

        let events: Vec<Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).expect("one JSON object per line"))
            .collect();
        let names: Vec<&str> = events
            .iter()
            .map(|event| event["event"].as_str().expect("event name"))
            .collect();
        assert_eq!(
            names,
            vec![
                "run_start",
                "stage",
                "stage",
                "text_prepared",
                "stage",
                "stage",
                "check_complete",
                "run_complete",
            ],
            "the skeleton lifecycle must flow end-to-end on the empty pipeline"
        );

        // Every event in a run repeats the same run_id, which is what lets an agent stitch a run
        // together across the two streams.
        let run_id = events[0]["run_id"]
            .as_str()
            .expect("run_start carries run_id");
        assert!(!run_id.is_empty());
        assert!(events.iter().all(|event| event["run_id"] == run_id));
        assert!(
            events
                .iter()
                .all(|event| event["schema_version"] == ROBOT_SCHEMA_VERSION)
        );

        // Stage sequence numbers are dense and ordered, so a consumer can detect a dropped event.
        let seqs: Vec<u64> = events
            .iter()
            .filter(|event| event["event"] == "stage")
            .map(|event| event["seq"].as_u64().expect("seq"))
            .collect();
        assert_eq!(seqs, vec![0, 1, 2, 3]);

        let check = &events[6];
        // "accepted", not "scaffold_accepted": the preflight is now the engine's own
        // ftts_core::admission computation rather than a CLI-local heuristic, so `--check` and the
        // synthesis that follows it cannot reach different verdicts for the same request.
        assert_eq!(check["admission"]["status"], "accepted");
        assert!(
            check["admission"]["predicted_peak_bytes"].is_u64(),
            "the engine-backed plan reports a real predicted peak"
        );
        assert_eq!(check["normalization_trace_requested"], false);

        // text_prepared reports shape and provenance only; the input text must never appear.
        let prepared = &events[3];
        assert_eq!(prepared["char_count"], "checked text".chars().count());
        assert!(prepared["unicode_version"].is_string());
        assert!(
            !text.contains("checked text"),
            "the event stream must not carry the user's text"
        );

        assert_eq!(events[7]["exit_code"], 0);
    }

    #[test]
    fn a_newline_inside_a_field_cannot_break_ndjson_framing() {
        // The entire contract rests on one JSON object per line. serde_json escapes control
        // characters, so a message containing a newline stays one line and the newline survives as
        // data -- but nothing pinned that until now, and a hand-rolled serializer or a raw write
        // path would silently break every downstream parser.
        let run = robot::RunContext::with_id("r-test");
        let error = FttsError::Generic("first\nsecond".to_owned());
        let mut event = run.event(robot::EventType::RunError);
        event.insert("exit_code".to_owned(), json!(error.exit_code().as_u8()));
        event.insert("kind".to_owned(), json!(error.exit_code().description()));
        event.insert("message".to_owned(), json!(error.to_string()));
        event.insert("remediation".to_owned(), json!(error.remediation()));
        event.insert("elapsed_ms".to_owned(), json!(0));
        let value = Value::Object(event);

        let mut buffer = Vec::new();
        write_json_line(&mut buffer, &value).expect("serializes");
        let text = String::from_utf8(buffer).expect("utf-8");

        assert_eq!(
            text.lines().count(),
            1,
            "framing broken by an embedded newline"
        );
        assert!(robot::validate_ndjson(&text).is_empty());
        let parsed: Value = serde_json::from_str(text.trim_end()).expect("still one object");
        assert!(
            parsed["message"].as_str().expect("message").contains('\n'),
            "the newline must survive as data, not be stripped"
        );
    }

    #[test]
    fn pinned_copies_match_the_truth_pack_canonicals() {
        //  `pinned/` exists because `cargo package` cannot ship the truth pack. The truth pack
        //  stays canonical; a drifted copy would embed a stale pin assertion or attribution in
        //  the shipped binary, so byte-identity is asserted whenever the repo checkout is present.
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for (canonical, embedded, name) in [
            (
                "docs/truth-pack/TENSOR_INVENTORY.json",
                PINNED_TENSOR_INVENTORY,
                "TENSOR_INVENTORY.json",
            ),
            (
                "docs/truth-pack/snapshots/hf/config.json",
                PINNED_MODEL_CONFIG,
                "model_config.json",
            ),
            (
                "docs/truth-pack/snapshots/gh/LICENSE",
                APACHE_LICENSE,
                "QWEN_APACHE_LICENSE",
            ),
        ] {
            match std::fs::read_to_string(root.join(canonical)) {
                Ok(bytes) => assert_eq!(
                    bytes, embedded,
                    "pinned/{name} drifted from {canonical}; re-copy it"
                ),
                Err(_) => eprintln!(
                    "SKIP pinned-copy check for {name}: {canonical} absent (no repo checkout)"
                ),
            }
        }
    }

    #[test]
    fn embedded_model_manifest_is_wellformed_and_agrees_with_the_converter_pin() {
        let manifest = ModelManifest::embedded().expect("embedded manifest parses");
        assert_eq!(manifest.model_id, "qwen3-tts-12hz-0.6b-base");
        assert_eq!(manifest.release_tag, "model-qwen3-tts-v1");
        assert_eq!(manifest.repo, "Dicklesworthstone/franken_tts");
        assert_eq!(manifest.files.len(), 8);

        for file in &manifest.files {
            assert!(
                is_sha256_hex(&file.sha256),
                "{} carries a malformed digest",
                file.asset
            );
            assert!(file.bytes > 0, "{} has no pinned size", file.asset);
            let dest = Path::new(&file.dest);
            assert!(!dest.is_absolute(), "{} dest is absolute", file.asset);
            assert!(
                dest.components()
                    .all(|component| matches!(component, std::path::Component::Normal(_))),
                "{} dest can traverse out of the model directory",
                file.asset
            );
        }

        // Since frankentts-zm5 the pull ships the canonical quantized artifact, not the raw main
        // checkpoint: enrollment and synthesis both hydrate from the .fttsq, so pulling the raw
        // 1.7 GB main would be pure waste. The artifact lands at the exact basename every model
        // search path probes for.
        let main = manifest
            .files
            .iter()
            .find(|file| file.dest == MODEL_BASENAME)
            .expect("manifest carries the canonical artifact");
        assert_eq!(
            manifest.download_urls(main),
            [
                "https://huggingface.co/Dicklesworthstone/franken-tts-qwen3-tts-12hz-0.6b-base/resolve/main/qwen3-tts-12hz-0.6b-base.fttsq",
                "https://github.com/Dicklesworthstone/franken_tts/releases/download/model-qwen3-tts-v1/qwen3-tts-12hz-0.6b-base.fttsq",
            ]
        );
        assert!(
            !manifest
                .files
                .iter()
                .any(|file| file.dest == PINNED_MAIN_WEIGHTS_FILENAME),
            "pull must not fetch the raw main checkpoint alongside the canonical artifact"
        );

        // Together the files are exactly what ModelBundle::resolve requires plus the two config
        // sidecars, so a completed pull always resolves.
        let dests: Vec<&str> = manifest
            .files
            .iter()
            .map(|file| file.dest.as_str())
            .collect();
        for required in [
            MODEL_BASENAME,
            "speech_tokenizer/model.safetensors",
            "vocab.json",
            "merges.txt",
            "tokenizer_config.json",
        ] {
            assert!(dests.contains(&required), "manifest is missing {required}");
        }
    }

    #[test]
    fn malformed_model_manifests_are_refused_with_the_field_named() {
        fn manifest_with(
            schema_version: u64,
            asset: &str,
            dest: &str,
            sha256: &str,
            bytes: u64,
        ) -> String {
            json!({
                "schema_version": schema_version,
                "model_id": "m",
                "release_tag": "t",
                "repo": "owner/repo",
                "files": [{"asset": asset, "dest": dest, "sha256": sha256, "bytes": bytes}],
            })
            .to_string()
        }
        let good_sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

        // The happy shape parses, so every refusal below is attributable to its one bad field.
        ModelManifest::parse(&manifest_with(1, "a.bin", "a.bin", good_sha, 1))
            .expect("well-formed manifest parses");

        for (label, text) in [
            (
                "unsupported schema_version",
                manifest_with(2, "a.bin", "a.bin", good_sha, 1),
            ),
            (
                "short sha256",
                manifest_with(1, "a.bin", "a.bin", "abc123", 1),
            ),
            (
                "uppercase sha256",
                manifest_with(1, "a.bin", "a.bin", &good_sha.to_uppercase(), 1),
            ),
            (
                "zero bytes",
                manifest_with(1, "a.bin", "a.bin", good_sha, 0),
            ),
            (
                "absolute dest",
                manifest_with(1, "a.bin", "/etc/passwd", good_sha, 1),
            ),
            (
                "traversal dest",
                manifest_with(1, "a.bin", "../escape.bin", good_sha, 1),
            ),
            (
                "asset with a path separator",
                manifest_with(1, "dir/a.bin", "a.bin", good_sha, 1),
            ),
            (
                "empty files array",
                json!({
                    "schema_version": 1,
                    "model_id": "m",
                    "release_tag": "t",
                    "repo": "owner/repo",
                    "files": [],
                })
                .to_string(),
            ),
        ] {
            let error = ModelManifest::parse(&text)
                .expect_err(&format!("a manifest with {label} must be refused"));
            assert_eq!(error.exit_code(), FttsExitCode::ArtifactFormat, "{label}");
        }
    }

    #[test]
    fn pull_skips_only_a_file_matching_both_pinned_size_and_digest() {
        let dir = std::env::temp_dir().join(format!("ftts-pull-decision-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("temp dir");
        let payload = b"pinned payload";
        let file = ModelManifestFile {
            asset: "a.bin".to_owned(),
            dest: "a.bin".to_owned(),
            sha256: ftts_artifacts::sha256::hex_digest(payload),
            bytes: payload.len() as u64,
        };
        let dest = dir.join("a.bin");

        let _ = fs::remove_file(&dest);
        assert_eq!(
            pull_decision(&dest, &file, false),
            PullDecision::Download,
            "absent file must download"
        );

        fs::write(&dest, payload).expect("write verified payload");
        assert_eq!(
            pull_decision(&dest, &file, false),
            PullDecision::Skip,
            "matching size and digest must skip"
        );
        assert_eq!(
            pull_decision(&dest, &file, true),
            PullDecision::Download,
            "--force must re-download even a verified file"
        );

        fs::write(&dest, b"pinned_payload").expect("write same-length corruption");
        assert_eq!(
            pull_decision(&dest, &file, false),
            PullDecision::Download,
            "a same-length corruption must be caught by the digest"
        );

        fs::write(&dest, b"short").expect("write truncation");
        assert_eq!(
            pull_decision(&dest, &file, false),
            PullDecision::Download,
            "a truncated file must be caught by the size check"
        );
    }

    #[test]
    fn model_resolution_prefers_explicit_then_searched_then_the_pull_directory() {
        let root = std::env::temp_dir().join(format!("ftts-resolve-order-{}", std::process::id()));

        // A complete bundle directory: ModelBundle::resolve only asks `is_file`, so empty files
        // are a sufficient fake (and would fail loudly if the resolver ever started reading).
        let bundle = root.join("bundle");
        for relative in [
            "model.safetensors",
            "speech_tokenizer/model.safetensors",
            "vocab.json",
            "merges.txt",
            "tokenizer_config.json",
        ] {
            let path = bundle.join(relative);
            fs::create_dir_all(path.parent().expect("bundle parent")).expect("bundle dirs");
            fs::write(&path, b"").expect("bundle file");
        }
        assert!(
            synth::ModelBundle::resolve(&bundle).is_ok(),
            "five empty files must satisfy the resolver's is_file checks"
        );

        let searched_artifact = root.join("searched").join(MODEL_BASENAME);
        fs::create_dir_all(searched_artifact.parent().expect("searched parent"))
            .expect("searched dir");
        fs::write(&searched_artifact, b"").expect("searched artifact");
        let searched = vec![searched_artifact.clone()];
        let absent = vec![root.join("absent").join(MODEL_BASENAME)];

        // 1. `--model` outranks everything.
        assert_eq!(
            resolve_model_from(Some(&bundle), &searched, Some(&bundle)).expect("explicit"),
            bundle.display().to_string()
        );

        // 2. A searched artifact outranks the pull directory.
        assert_eq!(
            resolve_model_from(None, &searched, Some(&bundle)).expect("searched"),
            searched_artifact.display().to_string()
        );

        // 3. The pull directory resolves when nothing searched exists.
        assert_eq!(
            resolve_model_from(None, &absent, Some(&bundle)).expect("pull fallback"),
            bundle.display().to_string()
        );

        // 4. An incomplete pull directory does not resolve, and the error teaches `ftts pull`.
        let incomplete = root.join("incomplete");
        fs::create_dir_all(&incomplete).expect("incomplete dir");
        let error = resolve_model_from(None, &absent, Some(&incomplete))
            .expect_err("an empty pull directory must not resolve");
        assert_eq!(error.exit_code(), FttsExitCode::ModelNotFound);
        assert!(error.to_string().contains("ftts pull"), "{error}");
        assert!(error.to_string().contains("2.0 GB"), "{error}");
        assert!(error.to_string().contains("FTTS_MODEL_DIR"), "{error}");
    }

    #[test]
    fn model_resolution_respects_location_order_across_checkpoint_formats() {
        let root = std::env::temp_dir().join(format!(
            "ftts-resolve-formats-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock after epoch")
                .as_nanos()
        ));
        let preferred = root.join("preferred-raw");
        let cached = root.join("cached-canonical");
        fs::create_dir_all(&preferred).expect("preferred model directory");
        fs::create_dir_all(&cached).expect("cached model directory");
        fs::write(preferred.join("model.safetensors"), []).expect("raw checkpoint");
        let preferred_artifact = preferred.join(MODEL_BASENAME);
        let cached_artifact = cached.join(MODEL_BASENAME);
        fs::write(&cached_artifact, []).expect("cached artifact");

        assert_eq!(
            resolve_model_from(
                None,
                &[preferred_artifact.clone(), cached_artifact.clone()],
                None,
            )
            .expect("first directory's raw checkpoint wins"),
            preferred.display().to_string(),
            "a lower-priority canonical cache must not replace the configured raw bundle"
        );
        assert_eq!(
            resolve_model_from(
                None,
                &[cached_artifact.clone(), preferred_artifact.clone()],
                None,
            )
            .expect("reversed location order"),
            cached_artifact.display().to_string()
        );

        fs::write(&preferred_artifact, []).expect("canonical artifact at first location");
        assert_eq!(
            resolve_model_from(None, &[preferred_artifact.clone(), cached_artifact], None,)
                .expect("canonical format still wins within a location"),
            preferred_artifact.display().to_string()
        );
    }

    #[test]
    fn model_resolution_never_falls_back_from_a_missing_explicit_checkpoint() {
        let root = std::env::temp_dir().join(format!(
            "ftts-resolve-explicit-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock after epoch")
                .as_nanos()
        ));
        fs::create_dir_all(&root).expect("model directory");
        let cached = root.join(MODEL_BASENAME);
        fs::write(&cached, []).expect("available fallback artifact");
        for name in ["missing.safetensors", "missing.fttsq"] {
            let requested = root.join(name);
            let error = resolve_model_from(Some(&requested), std::slice::from_ref(&cached), None)
                .expect_err("an explicit request may not silently use another model");
            assert_eq!(error.exit_code(), FttsExitCode::ModelNotFound);
            assert!(
                error.to_string().contains(&requested.display().to_string()),
                "{error}"
            );
        }
    }

    #[test]
    fn the_pull_directory_default_prefers_the_env_override() {
        let mut environment = Environment::default();
        environment
            .values
            .insert("FTTS_MODEL_DIR", Some(OsString::from("/tmp/env-model-dir")));
        assert_eq!(
            default_pull_model_dir(&environment),
            Some(PathBuf::from("/tmp/env-model-dir"))
        );

        // Without the override the default lives under $HOME; the exact suffix is the contract
        // `ftts pull` and model resolution share.
        if std::env::var_os("HOME").is_some() {
            let fallback = default_pull_model_dir(&Environment::default())
                .expect("HOME is set, so a default exists");
            assert!(
                fallback.ends_with(DEFAULT_MODEL_CACHE_SUBDIR),
                "{fallback:?}"
            );
        }
    }

    /// Two-strike semantics: the first signal cancels cooperatively, every later one
    /// is a force-exit — the state machine the ctrlc hook runs.
    #[test]
    fn first_signal_trips_and_later_signals_force_exit() {
        assert_eq!(next_strike_action(0), StrikeAction::Trip);
        assert_eq!(next_strike_action(1), StrikeAction::Trip);
        assert_eq!(next_strike_action(2), StrikeAction::ForceExit);
        assert_eq!(next_strike_action(9), StrikeAction::ForceExit);
    }

    /// The handler-trip path without an OS signal: tripping the shared token through
    /// the same routine the hook calls must flip both the flag and the engine token,
    /// which is what `was_tripped` reports to the run's error paths.
    #[test]
    fn a_signal_never_crosses_from_the_observed_run_into_its_successor() {
        for _ in 0..10 {
            let observed = std::sync::Arc::new(CancelState::new());
            let successor = std::sync::Arc::new(CancelState::new());

            // This is the handler's exact TOCTOU boundary: it cloned A while
            // holding ACTIVE_CANCEL, then B became active before the trip.
            *ACTIVE_CANCEL.lock().expect("lock") = Some(observed.clone());
            let selected = ACTIVE_CANCEL
                .lock()
                .expect("lock")
                .as_ref()
                .expect("installed run")
                .clone();
            *ACTIVE_CANCEL.lock().expect("lock") = Some(successor.clone());
            trip_cancel_state(&selected);

            assert!(
                observed.was_tripped(),
                "the observed run receives its signal"
            );
            assert!(
                !successor.was_tripped(),
                "a later run must never inherit an earlier run's signal"
            );
        }
        *ACTIVE_CANCEL.lock().expect("lock") = None;
    }

    fn staged_encoder_test_plan() -> (OutputPlan, Vec<u8>) {
        let path = std::env::temp_dir().join(format!(
            "ftts-encoder-cancel-{}-{}.m4a",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        let plan = OutputPlan::for_path(&path).unwrap();
        let mut audio = AudioOutput::wav(&plan.wav_path).unwrap();
        audio
            .write_packet(&[0.25; 1_920], &mut io::sink(), "encoder-cancel", 1)
            .unwrap();
        audio.finish_recording(true).unwrap();
        let bytes = fs::read(&plan.wav_path).unwrap();
        (plan, bytes)
    }

    #[test]
    fn cancelled_encoding_never_launches_a_tool_and_keeps_the_staged_wav() {
        let (plan, before) = staged_encoder_test_plan();
        let cancel = CancelState::new();
        cancel.token.cancel();
        let error = plan.finalize(&cancel).unwrap_err();
        assert!(matches!(error, FttsError::Cancelled(_)));
        assert!(
            error
                .to_string()
                .contains(&plan.wav_path.display().to_string())
        );
        assert_eq!(fs::read(&plan.wav_path).unwrap(), before);
        assert!(!plan.final_path.exists());
    }

    #[cfg(unix)]
    #[test]
    fn encoding_cancellation_terminates_and_reaps_a_blocked_child_promptly() {
        use std::process::Stdio;
        use std::sync::mpsc;
        use std::time::Duration;

        let (plan, before) = staged_encoder_test_plan();
        let cancel = CancelState::new();
        // Shell read is a builtin: this is one blocked direct child, with no
        // descendant process and no global environment mutation or model files.
        let mut child = std::process::Command::new("sh")
            .args(["-c", "read value"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        // Keep stdin outside Child so even a regressed blocking wait can be
        // released after the watchdog fires, before the scoped thread is joined.
        let input = child.stdin.take().unwrap();
        let (done, result) = mpsc::channel();
        std::thread::scope(|scope| {
            let output_plan = &plan;
            let request_cancel = &cancel;
            let worker = scope.spawn(move || {
                let outcome =
                    output_plan.finish_encoder("test-encoder", &mut child, request_cancel);
                let _ = done.send(outcome);
                child
            });
            let waiting = result.recv_timeout(Duration::from_millis(75));
            cancel.token.cancel();
            let stopped = result.recv_timeout(Duration::from_secs(2));
            drop(input);
            let mut child = worker.join().expect("encoder waiter panicked");
            assert!(matches!(waiting, Err(mpsc::RecvTimeoutError::Timeout)));
            let error = stopped
                .expect("encoder cancellation did not return promptly")
                .unwrap_err();
            assert!(matches!(error, FttsError::Cancelled(_)));
            assert!(
                error
                    .to_string()
                    .contains(&plan.wav_path.display().to_string())
            );
            assert!(
                child.try_wait().unwrap().is_some(),
                "encoder must be reaped"
            );
        });
        assert_eq!(fs::read(&plan.wav_path).unwrap(), before);
    }

    #[cfg(unix)]
    #[test]
    fn encoder_failure_keeps_its_error_class_and_the_staged_wav() {
        use std::process::Stdio;

        let (plan, before) = staged_encoder_test_plan();
        let cancel = CancelState::new();
        let mut child = std::process::Command::new("sh")
            .args(["-c", "exit 7"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let error = plan
            .finish_encoder("test-encoder", &mut child, &cancel)
            .unwrap_err();
        assert!(matches!(error, FttsError::Generic(_)));
        assert!(!cancel.was_tripped());
        assert_eq!(child.try_wait().unwrap().unwrap().code(), Some(7));
        assert!(
            error
                .to_string()
                .contains(&plan.wav_path.display().to_string())
        );
        assert_eq!(fs::read(&plan.wav_path).unwrap(), before);
    }

    /// The disposition wording per sink kind: file sinks name the kept artifact,
    /// compressed targets state the skipped encoding and staging path, raw streams
    /// report streamed bytes. These messages ride the EXISTING run_error.message
    /// field — no new event vocabulary anywhere.
    #[test]
    fn cancelled_dispositions_name_what_happened_to_the_audio() {
        let scratch = std::env::temp_dir().join(format!(
            "ftts-cancel-disposition-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&scratch).expect("scratch dir");

        // WAV: partial file finalized at the requested path.
        let wav_plan = OutputPlan::for_path(&scratch.join("out.wav")).expect("wav plan");
        let audio = AudioOutput::wav(&wav_plan.wav_path).expect("wav sink");
        let error = cancelled_run_disposition(audio, Some(&wav_plan));
        assert_eq!(error.exit_code(), FttsExitCode::Cancelled);
        assert!(error.to_string().contains("partial WAV kept at"), "{error}");
        assert!(error.to_string().contains("out.wav"), "{error}");

        // Compressed: encoding skipped, staging WAV named.
        let m4a_plan = OutputPlan::for_path(&scratch.join("out.m4a")).expect("m4a plan");
        assert_eq!(
            m4a_plan.format,
            OutputFormat::M4a,
            "extension selects the compressed arm"
        );
        assert!(
            m4a_plan
                .wav_path
                .to_string_lossy()
                .ends_with(".ftts-staging.wav")
        );
        let audio = AudioOutput::wav(&m4a_plan.wav_path).expect("staging sink");
        let error = cancelled_run_disposition(audio, Some(&m4a_plan));
        assert!(error.to_string().contains("encoding to"), "{error}");
        assert!(error.to_string().contains("skipped"), "{error}");
        assert!(error.to_string().contains(".ftts-staging.wav"), "{error}");

        // Raw: no artifact exists; the byte count is the receipt.
        let audio = AudioOutput::raw();
        let error = cancelled_run_disposition(audio, None);
        assert!(
            error.to_string().contains("streaming 0 raw PCM bytes"),
            "{error}"
        );

        // A zero-packet WAV run still leaves a parseable (header-only) file behind.
        let empty_plan = OutputPlan::for_path(&scratch.join("empty.wav")).expect("plan");
        let audio = AudioOutput::wav(&empty_plan.wav_path).expect("sink");
        let _ = cancelled_run_disposition(audio, Some(&empty_plan));
        let header = std::fs::read(&empty_plan.final_path).expect("finalized wav");
        assert!(header.len() >= 44, "RIFF header present: {}", header.len());
        assert_eq!(&header[..4], b"RIFF", "must be a parseable RIFF file");
    }

    #[test]
    fn voices_lists_the_whole_roster_as_one_event_when_piped() {
        let cli = Cli::parse_from(["ftts", "voices"]);
        let mut stdout: Vec<u8> = Vec::new();
        let mut stderr: Vec<u8> = Vec::new();
        let mut stdin: &[u8] = &[];
        dispatch(
            cli,
            environment(),
            &mut stdin,
            &mut stdout,
            &mut stderr,
            IoCapabilities::default(),
        )
        .expect("listing needs no model");
        let text = String::from_utf8(stdout).expect("utf-8 output");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines.len(),
            1,
            "piped output is exactly one NDJSON line: {text}"
        );
        let event: serde_json::Value = serde_json::from_str(lines[0]).expect("json event");
        assert_eq!(event["event"], "preset_voices");
        assert_eq!(event["schema_version"], json!(ROBOT_SCHEMA_VERSION));
        assert_eq!(event["default_voice"], DEFAULT_PRESET_VOICE);
        assert_eq!(event["preview_sentence"], PREVIEW_SENTENCE);
        let listed: Vec<&str> = event["voices"]
            .as_array()
            .expect("voices array")
            .iter()
            .map(|voice| voice["name"].as_str().expect("name"))
            .collect();
        let expected: Vec<&str> = PRESET_VOICES.iter().map(|(name, _, _)| *name).collect();
        assert_eq!(listed, expected, "every preset, in table order");
        for voice in event["voices"].as_array().unwrap() {
            assert!(!voice["character"].as_str().unwrap().is_empty());
            assert_eq!(voice["default"], voice["name"] == DEFAULT_PRESET_VOICE);
        }
        assert!(stderr.is_empty());
    }

    #[test]
    fn voices_human_view_names_every_preset_without_json() {
        let cli = Cli::parse_from(["ftts", "voices"]);
        let mut stdout: Vec<u8> = Vec::new();
        let mut stderr: Vec<u8> = Vec::new();
        let mut stdin: &[u8] = &[];
        dispatch(
            cli,
            environment(),
            &mut stdin,
            &mut stdout,
            &mut stderr,
            IoCapabilities {
                human_output: true,
                can_confirm: false,
            },
        )
        .expect("listing needs no model");
        let text = String::from_utf8(stdout).expect("utf-8 output");
        for (name, character, _) in PRESET_VOICES {
            let line = text
                .lines()
                .find(|line| line.trim_start().starts_with(name))
                .unwrap_or_else(|| panic!("{name} missing from the human view:\n{text}"));
            assert!(line.contains(character), "{name}'s character line is shown");
        }
        assert!(
            text.contains("(default)") && text.contains(PREVIEW_SENTENCE),
            "the default is marked and the preview sentence is spelled out:\n{text}"
        );
        assert!(
            !text.lines().any(|line| line.starts_with('{')),
            "a terminal never sees NDJSON mixed into the table:\n{text}"
        );
    }

    #[test]
    fn voices_preview_refuses_an_unknown_name_before_touching_the_model() {
        let cli = Cli::parse_from(["ftts", "voices", "--preview", "nobody"]);
        let mut stdout: Vec<u8> = Vec::new();
        let mut stderr: Vec<u8> = Vec::new();
        let mut stdin: &[u8] = &[];
        let error = dispatch(
            cli,
            environment(),
            &mut stdin,
            &mut stdout,
            &mut stderr,
            IoCapabilities::default(),
        )
        .expect_err("an unknown preset is an input error");
        let message = error.to_string();
        assert!(
            message.contains("`nobody` is not a built-in voice") && message.contains("matt"),
            "names the roster: {message}"
        );
        assert!(
            stdout.is_empty(),
            "no events before the refusal: {stdout:?}"
        );
    }

    #[test]
    fn voices_preview_flags_require_a_preview() {
        for args in [
            ["ftts", "voices", "-o", "x.wav"],
            ["ftts", "voices", "--model", "m.fttsq"],
        ] {
            assert!(
                Cli::try_parse_from(args).is_err(),
                "{args:?} must be rejected without --preview"
            );
        }
        let cli = Cli::parse_from(["ftts", "voices", "--preview", "aria", "-o", "a.mp3"]);
        let Command::Voices(args) = cli.command else {
            panic!("parsed as another command")
        };
        assert_eq!(args.preview.as_deref(), Some("aria"));
        assert_eq!(args.output.as_deref(), Some(Path::new("a.mp3")));
    }

    #[cfg(unix)]
    #[test]
    fn captioned_reference_preview_and_enrollment_bind_the_same_audio_and_words() {
        use std::os::unix::fs::PermissionsExt;
        let dir = voice_writer_test_dir("captioned-preview-enroll");
        let recording = dir.join("source.wav");
        let captions = dir.join("source.srt");
        let model = dir.join("model.safetensors");
        let output = dir.join("existing.ftvoice");
        let helper = dir.join("verify");
        let rate = 16_000;
        let pcm = (0..rate * 14)
            .map(|i| {
                if i % rate < rate * 4 / 5 {
                    (i as f32 * (0.04 + (i / (7 * rate)) as f32 * 0.008)).sin() * 0.3
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        fs::write(
            &recording,
            ftts_core::audio::encode_reference_wav(&pcm, rate as u32).unwrap(),
        )
        .unwrap();
        fs::write(
            &captions,
            concat!(
                "1\n00:00:00,125 --> 00:00:02,500\nThese are the opening words.\n\n",
                "2\n00:00:02,500 --> 00:00:06,125\nThen comes the second sentence.\n\n",
                "3\n00:00:07,500 --> 00:00:13,500\nA different speaker passage begins here.\n",
            ),
        )
        .unwrap();
        let preview = Cli::parse_from([
            "ftts",
            "voice",
            "segments",
            recording.to_str().unwrap(),
            "--reference-srt",
            captions.to_str().unwrap(),
        ]);
        let mut stdout = Vec::new();
        dispatch(
            preview,
            &Environment::default(),
            &mut io::empty(),
            &mut stdout,
            &mut Vec::new(),
            IoCapabilities::default(),
        )
        .unwrap();
        let report: Value = serde_json::from_slice(&stdout).unwrap();
        let ranked = report["reference_segments"].as_array().unwrap();
        assert_eq!(report["selection"], "caption_aligned");
        assert_eq!(ranked.len(), 2);
        let passage = &ranked[1];
        let start = passage["start_sample"].as_u64().unwrap() as usize;
        let end = passage["end_sample"].as_u64().unwrap() as usize;
        let expected = match (start, end) {
            (3_000, 147_000) => "These are the opening words. Then comes the second sentence.",
            (180_000, 324_000) => "A different speaker passage begins here.",
            _ => panic!("unexpected caption boundaries {start}..{end}"),
        };
        assert_eq!(passage["transcript"], expected);
        fs::write(&model, b"no model should load before transcript checks").unwrap();
        fs::write(&output, b"preserved voice").unwrap();
        fs::write(&helper, concat!(
            "#!/bin/sh\nset -eu\ncd -- \"$(dirname -- \"$0\")\"\n",
            "request=$(cat)\nprintf '%s' \"$request\" > request.json\n",
            "path=$(printf '%s' \"$request\" | sed -n 's/.*\"audio_path\":\"\\([^\"]*\\)\".*/\\1/p')\n",
            "cp -- \"$path\" observed.wav\n",
            "printf '%s\\n' '{\"schema_version\":1,\"recognized_transcript\":\"Unrelated words disagree completely.\",\"confidence\":0.99}'\n",
        )).unwrap();
        fs::set_permissions(&helper, fs::Permissions::from_mode(0o700)).unwrap();
        let cli = Cli::parse_from([
            "ftts",
            "enroll",
            recording.to_str().unwrap(),
            "--reference-srt",
            captions.to_str().unwrap(),
            "--segment-rank",
            "2",
            "--mode",
            "quality",
            "--model",
            model.to_str().unwrap(),
            "--transcript-verifier",
            helper.to_str().unwrap(),
            "--consent-attest",
            "--overwrite",
            "-o",
            output.to_str().unwrap(),
        ]);
        let Command::Enroll(args) = cli.command else {
            unreachable!()
        };
        let error = run_enroll_with_cancellation(
            &args,
            VoicePackProfile::Private,
            &Environment::default(),
            &mut io::empty(),
            &mut Vec::new(),
            IoCapabilities::default(),
            &CancelState::new(),
        )
        .unwrap_err();
        assert!(
            matches!(error, FttsError::EnrollmentQualityRefusal(_)),
            "{error}"
        );
        let req: VerifierRequest =
            serde_json::from_slice(&fs::read(dir.join("request.json")).unwrap()).unwrap();
        assert_eq!(req.transcript, expected);
        assert_eq!(req.sample_count, (end - start) as u64);
        let decoded = synth::decode_reference_audio(&recording).unwrap();
        assert_eq!(
            synth::decode_reference_audio(&dir.join("observed.wav")).unwrap(),
            &decoded[start..end]
        );
        assert!(!Path::new(&req.audio_path).exists());
        assert_eq!(fs::read(output).unwrap(), b"preserved voice");
    }

    #[test]
    fn diarized_preview_and_enrollment_exclude_interfering_speakers() {
        let dir = voice_writer_test_dir("diarized-preview-enroll");
        let recording = dir.join("conversation.wav");
        let turns = dir.join("conversation.rttm");
        let captions = dir.join("conversation.srt");
        let model = dir.join("model.safetensors");
        let output = dir.join("voice.ftvoice");
        let rate = 16_000;
        let pcm = (0..rate * 12)
            .map(|i| {
                if i % rate < rate * 4 / 5 {
                    (i as f32 * 0.06).sin() * 0.3
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        fs::write(
            &recording,
            ftts_core::audio::encode_reference_wav(&pcm, rate as u32).unwrap(),
        )
        .unwrap();
        fs::write(
            &turns,
            concat!(
                "SPEAKER call 1 0 7 <NA> <NA> guest <NA> <NA>\n",
                "SPEAKER call 1 5 7 <NA> <NA> host <NA> <NA>\n",
            ),
        )
        .unwrap();
        fs::write(
            &captions,
            concat!(
                "1\n00:00:00,000 --> 00:00:04,000\nThe guest discusses a different topic.\n\n",
                "2\n00:00:04,000 --> 00:00:07,001\nThis cue crosses the overlap.\n\n",
                "3\n00:00:07,500 --> 00:00:11,500\nOnly the host speaks during this sentence.\n",
            ),
        )
        .unwrap();
        let source_args = [
            recording.to_str().unwrap(),
            "--reference-rttm",
            turns.to_str().unwrap(),
            "--reference-speaker",
            "host",
        ];
        let preview = |extra: &[&str]| {
            let cli = Cli::parse_from(
                ["ftts", "voice", "segments"]
                    .into_iter()
                    .chain(source_args)
                    .chain(extra.iter().copied()),
            );
            let mut bytes = Vec::new();
            dispatch(
                cli,
                &Environment::default(),
                &mut io::empty(),
                &mut bytes,
                &mut Vec::new(),
                IoCapabilities::default(),
            )
            .unwrap();
            serde_json::from_slice::<Value>(&bytes).unwrap()
        };
        let report = preview(&[]);
        assert_eq!(report["reference_speaker"], "host");
        assert_eq!(report["reference_segments"].as_array().unwrap().len(), 1);
        assert_eq!(report["reference_segments"][0]["start_sample"], 7 * 24_000);
        assert_eq!(report["reference_segments"][0]["end_sample"], 12 * 24_000);
        let report = preview(&["--reference-srt", captions.to_str().unwrap()]);
        let passages = report["reference_segments"].as_array().unwrap();
        assert_eq!(passages.len(), 1);
        assert_eq!(
            passages[0]["transcript"],
            "Only the host speaks during this sentence."
        );
        assert_eq!(passages[0]["start_sample"], 180_000);
        assert_eq!(passages[0]["end_sample"], 276_000);
        let parsed = Cli::parse_from(["ftts", "enroll"].into_iter().chain(source_args));
        let Command::Enroll(args) = parsed.command else {
            unreachable!()
        };
        let decoded = synth::decode_reference_audio(&recording).unwrap();
        let ranges = args
            .speaker_selection
            .ranges(decoded.len(), &|| Ok(()))
            .unwrap();
        let chosen = enrollment_segments(&args, &decoded, ranges.as_deref(), &|| Ok(())).unwrap();
        assert_eq!(chosen[0].start_sample, 7 * 24_000);
        assert_eq!(chosen[0].end_sample, 12 * 24_000);

        // A fully overlapped speaker can never fall back to the original mixed audio,
        // including the explicit force path. Refuse before loading an encoder or writing.
        fs::write(
            &turns,
            concat!(
                "SPEAKER call 1 5 7 <NA> <NA> host <NA> <NA>\n",
                "SPEAKER call 1 0 12 <NA> <NA> guest <NA> <NA>\n",
            ),
        )
        .unwrap();
        assert!(
            preview(&[])["reference_segments"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        fs::write(&model, b"no encoder should load").unwrap();
        fs::write(&output, b"keep existing voice").unwrap();
        let cli = Cli::parse_from(["ftts", "enroll"].into_iter().chain(source_args).chain([
            "--mode",
            "quick",
            "--model",
            model.to_str().unwrap(),
            "--force",
            "--consent-attest",
            "--overwrite",
            "-o",
            output.to_str().unwrap(),
        ]));
        let Command::Enroll(args) = cli.command else {
            unreachable!()
        };
        let error = run_enroll_with_cancellation(
            &args,
            VoicePackProfile::Private,
            &Environment::default(),
            &mut io::empty(),
            &mut Vec::new(),
            IoCapabilities::default(),
            &CancelState::new(),
        )
        .unwrap_err();
        assert!(
            matches!(error, FttsError::EnrollmentQualityRefusal(_)),
            "{error}"
        );
        assert_eq!(fs::read(output).unwrap(), b"keep existing voice");
    }

    #[test]
    fn segment_preview_uses_decoded_source_coordinates_without_a_model() {
        let path = std::env::temp_dir().join(format!("ftts-segments-{}.wav", std::process::id()));
        let rate = 16_000;
        let samples: Vec<f32> = (0..rate * 12)
            .map(|i| {
                if i >= rate * 6 && i % rate < rate * 2 / 3 {
                    (i as f32 * 0.05).sin() * 0.3
                } else {
                    0.0
                }
            })
            .collect();
        std::fs::write(
            &path,
            ftts_core::audio::encode_reference_wav(&samples, rate).unwrap(),
        )
        .unwrap();
        let cli = Cli::parse_from(["ftts", "voice", "segments", path.to_str().unwrap()]);
        let mut output = Vec::new();
        dispatch(
            cli,
            &Environment::default(),
            &mut &[][..],
            &mut output,
            &mut Vec::new(),
            IoCapabilities::default(),
        )
        .unwrap();
        let report: Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(report["sample_rate_hz"], 24_000);
        assert_eq!(report["source_samples"], 288_000);
        assert_eq!(report["reference_segments"][0]["start_sample"], 144_000);
        assert_eq!(report["reference_segments"][0]["end_sample"], 288_000);
    }

    #[test]
    fn explicit_rank_selects_exactly_one_previewed_interval_or_refuses() {
        let parse = |rank: &str| {
            let cli = Cli::try_parse_from([
                "ftts",
                "enroll",
                "reference.wav",
                "--segment-rank",
                rank,
                "--mode",
                "quality",
                "--transcript-text",
                "Words from the second clip.",
            ])?;
            let Command::Enroll(args) = cli.command else {
                unreachable!()
            };
            Ok::<_, clap::Error>(args)
        };
        assert!(parse("0").is_err());
        assert!(parse("4").is_err());
        assert!(
            Cli::try_parse_from([
                "ftts",
                "enroll",
                "reference.wav",
                "--segment-rank",
                "1",
                "--select-segment"
            ])
            .is_err()
        );
        let pcm: Vec<_> = (0..18 * 24_000)
            .map(|i| {
                if i % 24_000 < 16_000 {
                    (i as f32 * 0.04).sin() * 0.3
                } else {
                    0.0
                }
            })
            .collect();
        let preview = segments::ranked(&pcm);
        assert!(preview.len() >= 2);
        let args = parse("2").unwrap();
        assert_eq!(
            enrollment_segments(&args, &pcm, None, &|| Ok(())).unwrap(),
            [preview[1]]
        );
        assert!(matches!(
            enrollment_segments(&args, &pcm[..24_000], None, &|| Ok(())),
            Err(FttsError::Input(_))
        ));
    }

    #[test]
    fn selection_keeps_transcripts_aligned() {
        for transcript in ["--transcript-text", "--transcript-file"] {
            assert!(
                Cli::try_parse_from([
                    "ftts",
                    "enroll",
                    "ref.wav",
                    "--select-segment",
                    transcript,
                    "some words"
                ])
                .is_err()
            );
        }
        for unpaired in [
            ["--mode", "quality"],
            ["--transcript-verifier", "/selected/recognizer"],
        ] {
            let mut argv = vec!["ftts", "enroll", "ref.wav", "--select-segment"];
            argv.extend(unpaired);
            let err = dispatch(
                Cli::parse_from(argv),
                &Environment::default(),
                &mut &[][..],
                &mut Vec::new(),
                &mut Vec::new(),
                IoCapabilities::default(),
            )
            .unwrap_err();
            assert!(
                matches!(err, FttsError::Usage(ref message) if message.contains("--transcribe"))
            );
        }
    }

    #[test]
    fn voice_profile_export_through_dispatch_preserves_sources_and_both_conditioning_modes() {
        use ftts_artifacts::voice::{
            ConsentAttestation, ConsentMethod, Provenance, VoicePack, VoiceProfile,
            parse_voice_pack, serialize_voice_pack,
        };
        let dir = std::env::temp_dir().join(format!(
            "ftts-voice-export-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let quality = VoicePack {
            profile: VoiceProfile::Portable,
            consent: ConsentAttestation {
                attested: true,
                method: ConsentMethod::Imported,
            },
            language: Some("en".into()),
            transcript: Some("The exact reference words.".into()),
            speech_regions: vec![(0, 1_920)],
            diagnostics: None,
            preprocessing: None,
            provenance: Provenance {
                source_audio_sha256: Some("a".repeat(64)),
                ..Provenance::default()
            },
            embedding: vec![0.25; 1_024],
            codec_codes: Some(vec![7; 16]),
            reference_audio: Some(
                ftts_core::audio::encode_reference_wav(&[0.125; 1_920], 24_000).unwrap(),
            ),
            mean_members: Vec::new(),
            section_digests: Default::default(),
        };
        let mut first = quality.clone();
        first.transcript = None;
        first.codec_codes = None;
        let mut second = first.clone();
        second.provenance.source_audio_sha256 = Some("b".repeat(64));
        second.embedding.fill(0.5);
        let mean = VoicePack::from_mean_members(vec![first, second]).unwrap();
        for (name, source) in [("quality", quality), ("mean", mean)] {
            let input = dir.join(format!("{name}.ftvoice"));
            let original = serialize_voice_pack(&source).unwrap();
            std::fs::write(&input, &original).unwrap();
            for (profile, expected) in [
                ("private", VoiceProfile::Private),
                ("minimal", VoiceProfile::Minimal),
            ] {
                let output = dir.join(format!("{name}-{profile}.ftvoice"));
                let mut args = vec![
                    "ftts",
                    "voice",
                    "export",
                    input.to_str().unwrap(),
                    "-o",
                    output.to_str().unwrap(),
                ];
                if profile == "minimal" {
                    args.extend(["--voice-pack", profile]);
                }
                let mut stdout = Vec::new();
                dispatch(
                    Cli::parse_from(args.clone()),
                    &Environment::default(),
                    &mut &[][..],
                    &mut stdout,
                    &mut Vec::new(),
                    IoCapabilities::default(),
                )
                .unwrap();
                let event: serde_json::Value = serde_json::from_slice(&stdout).unwrap();
                assert_eq!(event["profile"], profile);
                assert_eq!(event["event"], "voice_export");
                assert_eq!(
                    event["conditioning"],
                    if name == "quality" && profile == "private" {
                        "icl"
                    } else {
                        "x_vector"
                    }
                );
                let exported_bytes = std::fs::read(&output).unwrap();
                assert_eq!(
                    event["sha256"],
                    ftts_artifacts::sha256::hex_digest(&exported_bytes)
                );
                let exported = parse_voice_pack(&exported_bytes).unwrap();
                assert_eq!(exported.profile, expected);
                assert_eq!(exported.embedding, source.embedding);
                assert_eq!(exported.consent, source.consent);
                assert_eq!(exported.provenance, source.provenance);
                assert!(exported.reference_audio.is_none());
                assert_eq!(exported.mean_members.len(), source.mean_members.len());
                assert!(
                    exported.mean_members.iter().all(
                        |member| member.profile == expected && member.reference_audio.is_none()
                    )
                );
                assert_eq!(
                    exported.codec_codes.is_some(),
                    name == "quality" && profile == "private"
                );
                assert!(
                    dispatch(
                        Cli::parse_from(args),
                        &Environment::default(),
                        &mut &[][..],
                        &mut Vec::new(),
                        &mut Vec::new(),
                        IoCapabilities::default(),
                    )
                    .is_err()
                );
                assert_eq!(std::fs::read(&output).unwrap(), exported_bytes);
                assert_eq!(std::fs::read(&input).unwrap(), original);

                let unavailable = dir.join(format!("{name}-{profile}-portable.ftvoice"));
                assert!(
                    run_voice_export(
                        &output,
                        &unavailable,
                        VoicePackProfile::Portable,
                        &mut Vec::new()
                    )
                    .is_err()
                );
                assert!(!unavailable.exists());
            }
            assert!(
                run_voice_export(&input, &input, VoicePackProfile::Private, &mut Vec::new())
                    .is_err()
            );
            assert_eq!(std::fs::read(&input).unwrap(), original);
        }

        let corrupt = dir.join("corrupt.ftvoice");
        std::fs::write(&corrupt, b"incomplete voice header").unwrap();
        let protected = dir.join("existing.ftvoice");
        std::fs::write(&protected, b"keep this existing voice").unwrap();
        assert!(matches!(
            run_voice_export(
                &corrupt,
                &protected,
                VoicePackProfile::Private,
                &mut Vec::new()
            ),
            Err(FttsError::ArtifactFormat(_)),
        ));
        assert_eq!(
            std::fs::read(&protected).unwrap(),
            b"keep this existing voice"
        );
    }

    #[test]
    fn voice_inspect_renders_a_real_pack_through_dispatch() {
        let dir = std::env::temp_dir().join(format!(
            "ftts-inspect-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let embedding = vec![0.25_f32; 1024];
        let pack = ftts_artifacts::voice::VoicePack {
            profile: ftts_artifacts::voice::VoiceProfile::Portable,
            consent: ftts_artifacts::voice::ConsentAttestation {
                attested: true,
                method: ftts_artifacts::voice::ConsentMethod::Flag,
            },
            language: Some("en".to_owned()),
            transcript: Some("Please call Stella.".to_owned()),
            speech_regions: vec![(0, 24_000)],
            diagnostics: None,
            preprocessing: None,
            provenance: Default::default(),
            embedding,
            codec_codes: Some(vec![7, 9]),
            reference_audio: None,
            mean_members: Vec::new(),
            section_digests: Default::default(),
        };
        let bytes = ftts_artifacts::voice::serialize_voice_pack(&pack).expect("serialize pack");
        let path = dir.join("inspect.ftvoice");
        std::fs::write(&path, &bytes).expect("write pack");

        let cli = Cli::parse_from([
            "ftts",
            "voice",
            "inspect",
            path.to_str().expect("utf-8 path"),
        ]);
        let mut stdout: Vec<u8> = Vec::new();
        let mut stderr: Vec<u8> = Vec::new();
        let mut stdin: &[u8] = &[];
        dispatch(
            cli,
            environment(),
            &mut stdin,
            &mut stdout,
            &mut stderr,
            IoCapabilities::default(),
        )
        .expect("inspect succeeds");
        let text = String::from_utf8(stdout).expect("utf-8 output");
        assert_eq!(
            text.lines().count(),
            1,
            "redirected output must be pure NDJSON"
        );
        let event: serde_json::Value = serde_json::from_str(&text).expect("json event");
        assert_eq!(event["event"], "voice_inspect");
        assert_eq!(event["status"], "ok");
        assert_eq!(event["profile"], "portable");
        assert_eq!(event["consent_attested"], true);
        assert_eq!(event["consent_method"], "flag");
        assert_eq!(event["transcript_present"], true);
        assert_eq!(event["codec_codes_present"], true);
        assert_eq!(event["reference_audio_present"], false);
        // SHA256 of (00 00 80 3e) repeated 1,024 times, not SHA256 of a digest.
        assert_eq!(
            event["embedding_sha256"],
            "e72bf0fc4428836d51d35ca01b7490e47d33879194b5790ec5c94c6d57001123"
        );
        assert!(
            event["recipe_hash"].as_str().is_some_and(|h| h.len() == 64),
            "recipe hash must be a sha256 hex digest"
        );

        // Explicit machine flags win on terminals too. Human inspection retains
        // its summary and the exact same final structured record.
        for human_output in [false, true] {
            for flag in [None, Some("--json"), Some("--robot")] {
                let mut arguments = vec!["ftts", "voice", "inspect", path.to_str().unwrap()];
                if let Some(flag) = flag {
                    arguments.push(flag);
                }
                let mut stdout = Vec::new();
                let mut stderr = Vec::new();
                dispatch(
                    Cli::parse_from(arguments),
                    environment(),
                    &mut &[][..],
                    &mut stdout,
                    &mut stderr,
                    IoCapabilities {
                        human_output,
                        can_confirm: false,
                    },
                )
                .unwrap();
                let text = String::from_utf8(stdout).unwrap();
                assert_eq!(text.lines().count() == 1, !human_output || flag.is_some());
                let actual: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
                assert_eq!(actual, event);
                assert!(stderr.is_empty());
            }
        }
    }

    #[test]
    fn voice_inspect_reports_legacy_speaker_vectors() {
        let dir = std::env::temp_dir().join(format!("ftts-inspect-spk-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("legacy.spk");
        let vector: Vec<u8> = (0..synth::SPEAKER_VECTOR_BYTES)
            .map(|i| (i % 251) as u8)
            .collect();
        // A finite f32 vector, not arbitrary noise: encode like the enrollment writer.
        let mut bytes = Vec::with_capacity(synth::SPEAKER_VECTOR_BYTES);
        for i in 0..1024usize {
            bytes.extend_from_slice(&(i as f32 * 0.001).to_le_bytes());
        }
        drop(vector);
        std::fs::write(&path, &bytes).expect("write vector");

        let cli = Cli::parse_from([
            "ftts",
            "voice",
            "inspect",
            path.to_str().expect("utf-8 path"),
        ]);
        let mut stdout: Vec<u8> = Vec::new();
        let mut stderr: Vec<u8> = Vec::new();
        let mut stdin: &[u8] = &[];
        dispatch(
            cli,
            environment(),
            &mut stdin,
            &mut stdout,
            &mut stderr,
            IoCapabilities::default(),
        )
        .expect("inspect of a legacy vector still succeeds");
        let text = String::from_utf8(stdout).expect("utf-8 output");
        assert_eq!(text.lines().count(), 1);
        let event: serde_json::Value = serde_json::from_str(&text).expect("json");
        assert_eq!(event["status"], "legacy_speaker_vector");
    }

    #[test]
    fn voice_file_readers_preserve_missing_input_error_kinds() {
        let dir = voice_writer_test_dir("missing-voice-input");
        let path = dir.join("missing.ftvoice");
        let output = dir.join("must-not-exist.ftvoice");
        let mut receipts = Vec::new();
        assert!(matches!(read_voice_pack(&path), Err(FttsError::Input(_))));
        assert!(matches!(
            run_voice_export(&path, &output, VoicePackProfile::Private, &mut receipts),
            Err(FttsError::Input(_))
        ));
        assert!(matches!(
            run_voice_extract_member(&path, 1, &output, &mut receipts),
            Err(FttsError::Input(_))
        ));
        assert!(matches!(
            run_voice_inspect(&path, &mut receipts, false),
            Err(FttsError::ModelNotFound(_))
        ));
        assert!(receipts.is_empty());
        assert!(!output.exists());
    }

    #[test]
    fn voice_inspect_rejects_oversized_files_and_non_finite_legacy_vectors() {
        let dir = voice_writer_test_dir("inspect-input-limits");
        let path = dir.join("oversized.ftvoice");
        std::fs::File::create(&path)
            .unwrap()
            .set_len(64 * 1024 * 1024 + 1)
            .unwrap();
        let mut output = Vec::new();
        let error = run_voice_inspect(&path, &mut output, false).unwrap_err();
        assert!(matches!(error, FttsError::Input(_)));
        assert!(error.to_string().contains("64 MiB"));
        assert!(output.is_empty());
        assert!(matches!(read_voice_pack(&path), Err(FttsError::Input(_))));

        let path = dir.join("non-finite.spk");
        let mut bytes = vec![0; synth::SPEAKER_VECTOR_BYTES];
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            bytes[28..32].copy_from_slice(&invalid.to_le_bytes());
            std::fs::write(&path, &bytes).unwrap();
            let error = run_voice_inspect(&path, &mut output, false).unwrap_err();
            assert!(matches!(error, FttsError::Input(_)));
            assert!(error.to_string().contains("index 7"));
            assert!(output.is_empty());
        }
    }

    #[test]
    fn enroll_mode_resolution_follows_the_documented_policy() {
        use EnrollMode::*;
        let text = "Please call Stella.";
        let local = assess_transcript(text, 2.0, None);
        let verified = assess_transcript(
            text,
            2.0,
            Some(&ftts_core::transcript::VerifierResponse {
                schema_version: VERIFIER_SCHEMA_VERSION,
                recognized_transcript: text.to_owned(),
                confidence: 0.99,
                alignment_confidence: Some(0.95),
            }),
        );
        let failed = assess_transcript(
            text,
            2.0,
            Some(&ftts_core::transcript::VerifierResponse {
                schema_version: VERIFIER_SCHEMA_VERSION,
                recognized_transcript: "An entirely different recording.".to_owned(),
                confidence: 0.99,
                alignment_confidence: None,
            }),
        );
        // Explicit QUALITY never silently becomes QUICK, and --force cannot affect this policy.
        assert_eq!(
            resolve_enroll_mode(Quality, Some(&local)).unwrap(),
            ResolvedEnrollMode::Quality
        );
        assert_eq!(
            resolve_enroll_mode(Quality, None).unwrap_err().exit_code(),
            FttsExitCode::EnrollmentQualityRefusal
        );
        assert!(resolve_enroll_mode(Quality, Some(&failed)).is_err());
        // AUTO requires recognition evidence; local plausibility alone cannot confirm words.
        for assessment in [None, Some(&local), Some(&failed)] {
            let fallback = resolve_enroll_mode(Auto, assessment).unwrap();
            let ResolvedEnrollMode::Quick { reason } = fallback else {
                panic!("expected QUICK")
            };
            assert!(!reason.is_empty());
        }
        assert!(matches!(
            resolve_enroll_mode(Quick, Some(&verified)).unwrap(),
            ResolvedEnrollMode::Quick { .. }
        ));
        assert_eq!(
            resolve_enroll_mode(Auto, Some(&verified)).unwrap(),
            ResolvedEnrollMode::Quality
        );
        assert_eq!(
            resolve_enroll_mode(Quality, Some(&verified)).unwrap(),
            ResolvedEnrollMode::Quality
        );
    }

    #[test]
    fn unusable_references_name_their_reason() {
        let silent = crate::diagnostics::AudioDiagnostics {
            clipping_fraction: 0.0,
            longest_clip_run: 0,
            intersample_overshoot_db: 0.0,
            snr_estimate_db: None,
            pause_floor_dbfs: -120.0,
            reverb_time_s: None,
            music_bed_likelihood: 0.0,
            stationarity_drift: 0.0,
            loudness_rms_dbfs: -120.0,
            voice_activity_ratio: 0.0,
        };
        let reason = unusable_reference_reason(&silent, 48_000).expect("silent is unusable");
        assert!(reason.contains("no speech"), "{reason}");
        assert!(unusable_reference_reason(&silent, 0).is_some());
        let healthy = crate::diagnostics::AudioDiagnostics {
            voice_activity_ratio: 0.8,
            ..silent
        };
        assert!(unusable_reference_reason(&healthy, 48_000).is_none());
    }

    #[test]
    fn quick_and_minimal_enrollment_do_not_read_unused_transcripts() {
        for (mode, privacy) in [
            ("quick", VoicePackProfile::Private),
            ("auto", VoicePackProfile::Minimal),
        ] {
            let cli = Cli::parse_from([
                "ftts",
                "enroll",
                "unused.wav",
                "-o",
                "voice.ftvoice",
                "--mode",
                mode,
                "--transcript-file",
                "/missing/transcript.txt",
                "--transcript-verifier",
                "/missing/verifier",
            ]);
            let Command::Enroll(args) = cli.command else {
                panic!("enroll args")
            };
            assert!(
                read_enrollment_transcript(&args, privacy)
                    .unwrap()
                    .is_none()
            );
            assert!(matches!(
                resolve_enroll_pack_mode(args.mode, None, privacy).unwrap(),
                ResolvedEnrollMode::Quick { .. }
            ));
        }
        assert!(
            Cli::try_parse_from([
                "ftts",
                "enroll",
                "ref.wav",
                "-o",
                "voice.ftvoice",
                "--verifier-timeout-ms",
                "0",
            ])
            .is_err()
        );
    }

    #[cfg(unix)]
    #[test]
    fn enrollment_verifier_drives_auto_and_quality_before_model_inference() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("ftts-enroll-verify-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let recording = dir.join("reference.wav");
        std::fs::write(
            &recording,
            ftts_core::audio::encode_reference_wav(&vec![0.1; 48_000], 24_000).unwrap(),
        )
        .unwrap();
        let verifier = dir.join("verify");
        for (recognized, expected_quality) in [
            ("Please call Stella.", true),
            ("This is a different recording.", false),
        ] {
            let response = serde_json::json!({
                "schema_version": VERIFIER_SCHEMA_VERSION,
                "recognized_transcript": recognized,
                "confidence": 0.99,
            });
            std::fs::write(
                &verifier,
                format!("#!/bin/sh\ncat >/dev/null\nprintf '%s\\n' '{response}'\n"),
            )
            .unwrap();
            std::fs::set_permissions(&verifier, std::fs::Permissions::from_mode(0o700)).unwrap();
            let cli = Cli::parse_from([
                "ftts",
                "enroll",
                recording.to_str().unwrap(),
                "-o",
                "voice.ftvoice",
                "--transcript-text",
                "Please call Stella.",
                "--transcript-verifier",
                verifier.to_str().unwrap(),
            ]);
            let Command::Enroll(args) = cli.command else {
                panic!("enroll args")
            };
            let text = read_enrollment_transcript(&args, VoicePackProfile::Private)
                .unwrap()
                .unwrap();
            let report = assess_enrollment_transcript(&args, &text, 48_000, 2.0, None, &|| false);
            assert_eq!(report.is_recognition_verified(), expected_quality);
            assert_eq!(
                matches!(
                    resolve_enroll_pack_mode(
                        EnrollMode::Auto,
                        Some(&report),
                        VoicePackProfile::Private
                    )
                    .unwrap(),
                    ResolvedEnrollMode::Quality
                ),
                expected_quality
            );
            assert_eq!(
                resolve_enroll_mode(EnrollMode::Quality, Some(&report)).is_ok(),
                expected_quality
            );
        }
        let cli = Cli::parse_from([
            "ftts",
            "enroll",
            recording.to_str().unwrap(),
            "-o",
            "voice.ftvoice",
            "--transcript-verifier",
            "/missing/verifier",
        ]);
        let Command::Enroll(args) = cli.command else {
            panic!("enroll args")
        };
        let report =
            assess_enrollment_transcript(&args, "Please call Stella.", 48_000, 2.0, None, &|| {
                false
            });
        assert!(!report.accepted);
        assert!(
            report
                .issues
                .iter()
                .any(|issue| issue.code == TranscriptIssueCode::VerifierFailure)
        );
        assert!(resolve_enroll_mode(EnrollMode::Quality, Some(&report)).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn enrollment_can_transcribe_audio_before_selecting_quality() {
        use std::os::unix::fs::PermissionsExt;
        let dir =
            std::env::temp_dir().join(format!("ftts-enroll-transcribe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let recording = dir.join("reference.wav");
        std::fs::write(&recording, b"owned input for scripted recognizer").unwrap();
        let verifier = dir.join("recognize");
        let cli = Cli::parse_from([
            "ftts",
            "enroll",
            recording.to_str().unwrap(),
            "-o",
            "voice.ftvoice",
            "--transcribe",
            "--transcript-verifier",
            verifier.to_str().unwrap(),
            "--language",
            "fr",
        ]);
        let Command::Enroll(args) = cli.command else {
            panic!("enroll args")
        };
        let recognized = "  Bonjour, café!\nÀ demain.  ";
        for confidence in [0.99, 0.2] {
            let response = serde_json::json!({
                "schema_version": VERIFIER_SCHEMA_VERSION,
                "recognized_transcript": recognized,
                "confidence": confidence,
            });
            std::fs::write(
                &verifier,
                format!(
                    "#!/bin/sh\nrequest=$(cat)\ncase \"$request\" in *'\"transcript\":\"\"'*) ;; *) exit 12 ;; esac\ncase \"$request\" in *'\"language\":\"french\"'*) ;; *) exit 13 ;; esac\nprintf '%s\\n' '{response}'\n"
                ),
            )
            .unwrap();
            std::fs::set_permissions(&verifier, std::fs::Permissions::from_mode(0o700)).unwrap();
            let supplied = read_enrollment_transcript(&args, VoicePackProfile::Private).unwrap();
            assert!(supplied.is_none());
            let (transcript, report) =
                prepare_enrollment_transcript(&args, supplied, 72_000, 3.0, None, &|| false);
            assert_eq!(transcript.as_deref(), Some(recognized));
            let report = report.unwrap();
            assert_eq!(report.evidence, TranscriptEvidence::ExternalTranscription);
            assert!(report.comparison.is_none());
            let accepted = confidence >= 0.8;
            assert_eq!(report.is_recognition_backed(), accepted);
            assert_eq!(
                matches!(
                    resolve_enroll_pack_mode(
                        EnrollMode::Auto,
                        Some(&report),
                        VoicePackProfile::Private,
                    )
                    .unwrap(),
                    ResolvedEnrollMode::Quality
                ),
                accepted,
            );
            assert_eq!(
                resolve_enroll_mode(EnrollMode::Quality, Some(&report)).is_ok(),
                accepted,
            );
        }
        std::fs::write(&verifier, "#!/bin/sh\ncat >/dev/null\nprintf 'malformed'\n").unwrap();
        let (transcript, report) =
            prepare_enrollment_transcript(&args, None, 72_000, 3.0, None, &|| false);
        assert!(transcript.is_none());
        let report = report.unwrap();
        assert!(
            report
                .issues
                .iter()
                .any(|issue| issue.code == TranscriptIssueCode::VerifierFailure)
        );
        assert!(resolve_enroll_mode(EnrollMode::Quality, Some(&report)).is_err());
    }

    #[test]
    fn pre_cancelled_enrollment_refuses_before_resolving_any_input() {
        let cli = Cli::parse_from([
            "ftts",
            "enroll",
            "/missing/reference.wav",
            "--model",
            "/missing/model",
            "-o",
            "/missing/voice.ftvoice",
            "--mode",
            "quick",
            "--consent-attest",
        ]);
        let Command::Enroll(args) = cli.command else {
            unreachable!()
        };
        let cancellation = CancelState::new();
        cancellation.token.cancel();
        let error = run_enroll_with_cancellation(
            &args,
            VoicePackProfile::Private,
            &Environment::default(),
            &mut io::empty(),
            &mut Vec::new(),
            IoCapabilities::default(),
            &cancellation,
        )
        .unwrap_err();
        assert!(matches!(error, FttsError::Cancelled(_)));
    }

    #[cfg(unix)]
    #[test]
    fn automatic_enrollment_recognition_retries_bind_the_chosen_pcm_and_keep_explicit_rank_exact() {
        use std::os::unix::fs::PermissionsExt;

        let rate = ftts_core::audio::SAMPLE_RATE_HZ as usize;
        let pcm: Vec<f32> = (0..24 * rate)
            .map(|sample| {
                if sample % rate < rate * 2 / 3 {
                    (sample as f32 * (0.04 + (sample / (6 * rate)) as f32 * 0.003)).sin() * 0.3
                } else {
                    0.0
                }
            })
            .collect();
        let candidates = segments::ranked(&pcm);
        assert!(candidates.len() >= 2, "fixture needs an actual alternative");
        let accepted_text = "  Keep only these exact accepted words.  ";
        let rejected_text = "These rejected words must not condition the voice.";
        let accepted = json!({
            "schema_version": VERIFIER_SCHEMA_VERSION,
            "recognized_transcript": accepted_text,
            "confidence": 0.99,
        });
        let rejected = json!({
            "schema_version": VERIFIER_SCHEMA_VERSION,
            "recognized_transcript": rejected_text,
            "confidence": 0.2,
        });

        for (mode, explicit_rank, accept_second) in [
            ("auto", false, true),
            ("quality", false, true),
            ("auto", false, false),
            ("quality", false, false),
            ("auto", true, false),
        ] {
            let dir = voice_writer_test_dir("automatic-recognition-selection");
            let recording = dir.join("reference.wav");
            let source_bytes = ftts_core::audio::encode_reference_wav(&pcm, 24_000).unwrap();
            fs::write(&recording, &source_bytes).unwrap();
            let model = dir.join("model.safetensors");
            fs::write(
                &model,
                b"selection must finish before native weights can load",
            )
            .unwrap();
            let codec_directory = dir.join("speech_tokenizer");
            fs::create_dir(&codec_directory).unwrap();
            fs::write(
                codec_directory.join("model.safetensors"),
                b"unused codec fixture",
            )
            .unwrap();
            let output = dir.join("existing.ftvoice");
            fs::write(&output, b"original voice").unwrap();
            let verifier = dir.join("recognize");
            let accept_at = if accept_second { 2 } else { 99 };
            fs::write(
                &verifier,
                format!(
                    "#!/bin/sh\nset -eu\nIFS= read -r request || exit 9\nn=0\nif [ -f \"$0.count\" ]; then IFS= read -r n < \"$0.count\"; fi\nn=$((n+1))\nprintf '%s\\n' \"$n\" > \"$0.count\"\nprintf '%s' \"$request\" > \"$0.request-$n.json\"\npath=$(printf '%s' \"$request\" | sed -n 's/.*\"audio_path\":\"\\([^\"]*\\)\".*/\\1/p')\ncp -- \"$path\" \"$0.observed-$n.wav\"\nif [ \"$n\" -eq {accept_at} ]; then printf '%s\\n' '{accepted}'; else printf '%s\\n' '{rejected}'; fi\n"
                ),
            )
            .unwrap();
            fs::set_permissions(&verifier, fs::Permissions::from_mode(0o700)).unwrap();
            let mut argv = vec![
                "ftts",
                "enroll",
                recording.to_str().unwrap(),
                "--model",
                model.to_str().unwrap(),
                "-o",
                output.to_str().unwrap(),
                "--mode",
                mode,
                "--overwrite",
                "--consent-attest",
                "--transcribe",
                "--transcript-verifier",
                verifier.to_str().unwrap(),
            ];
            if explicit_rank {
                argv.extend(["--segment-rank", "2"]);
            } else {
                argv.push("--select-segment");
            }
            let Command::Enroll(args) = Cli::parse_from(argv).command else {
                unreachable!()
            };
            let mut log = Vec::new();
            let error = run_enroll_with_cancellation(
                &args,
                VoicePackProfile::Private,
                &Environment::default(),
                &mut io::empty(),
                &mut log,
                IoCapabilities::default(),
                &CancelState::new(),
            )
            .expect_err("fake model cannot complete enrollment");
            let log = String::from_utf8(log).unwrap();
            let attempts = if explicit_rank {
                1
            } else if accept_second {
                2
            } else {
                candidates.len()
            };
            assert_eq!(
                fs::read_to_string(verifier.with_extension("count"))
                    .unwrap()
                    .trim(),
                attempts.to_string(),
            );
            let selected = candidates[usize::from(explicit_rank || accept_second)];
            assert!(
                log.contains(&format!(
                    "selected reference excerpt {:.2}–{:.2} s",
                    selected.start_sample as f64 / rate as f64,
                    selected.end_sample as f64 / rate as f64,
                )),
                "{log}"
            );
            assert!(!log.contains(accepted_text.trim()));
            assert!(!log.contains(rejected_text));
            if accept_second {
                assert!(log.contains("using recognition-backed reference rank 2"));
                assert!(
                    log.contains(
                        "rejected higher-ranked excerpts are not part of this voice recipe"
                    )
                );
                assert!(
                    log.contains("reference transcript supplied by the selected speech recognizer")
                );
                assert!(!log.contains("QUICK mode"));
                assert!(
                    !matches!(error, FttsError::EnrollmentQualityRefusal(_)),
                    "{error}"
                );
            } else if mode == "auto" {
                assert!(log.contains("QUICK mode"));
                assert!(
                    !matches!(error, FttsError::EnrollmentQualityRefusal(_)),
                    "{error}"
                );
            } else {
                assert!(
                    matches!(error, FttsError::EnrollmentQualityRefusal(_)),
                    "{error}"
                );
            }
            for attempt in 1..=attempts {
                let request: VerifierRequest = serde_json::from_slice(
                    &fs::read(dir.join(format!("recognize.request-{attempt}.json"))).unwrap(),
                )
                .unwrap();
                let candidate = candidates[if explicit_rank { 1 } else { attempt - 1 }];
                let expected = &pcm[candidate.start_sample as usize..candidate.end_sample as usize];
                let observed_path = dir.join(format!("recognize.observed-{attempt}.wav"));
                let observed = synth::decode_reference_audio(&observed_path).unwrap();
                assert_eq!(observed, expected);
                assert_eq!(
                    ftts_artifacts::sha256::hex_digest(&fs::read(&observed_path).unwrap()),
                    ftts_artifacts::sha256::hex_digest(
                        &ftts_core::audio::encode_reference_wav(expected, 24_000).unwrap()
                    ),
                );
                assert_eq!(request.sample_count, expected.len() as u64);
                assert!(request.transcript.is_empty());
                assert!(!Path::new(&request.audio_path).exists());
            }
            assert_eq!(fs::read(&recording).unwrap(), source_bytes);
            assert_eq!(fs::read(&output).unwrap(), b"original voice");
            assert!(!dir.join("existing.ftvoice.bak").exists());
        }
    }

    #[cfg(unix)]
    #[test]
    fn automatic_enrollment_stops_operational_failures_and_source_changes_during_rejected_content()
    {
        use std::os::unix::fs::PermissionsExt;

        let rate = ftts_core::audio::SAMPLE_RATE_HZ as usize;
        let pcm: Vec<f32> = (0..24 * rate)
            .map(|i| {
                if i % rate < rate * 2 / 3 {
                    (i as f32 * 0.04).sin() * 0.3
                } else {
                    0.0
                }
            })
            .collect();
        assert!(segments::ranked(&pcm).len() >= 2);
        for change_source in [false, true] {
            let dir = voice_writer_test_dir("automatic-selection-integrity");
            let recording = dir.join("reference.wav");
            fs::write(
                &recording,
                ftts_core::audio::encode_reference_wav(&pcm, 24_000).unwrap(),
            )
            .unwrap();
            let model = dir.join("model.safetensors");
            fs::write(
                &model,
                b"must not load after failed recognition or changed source",
            )
            .unwrap();
            let output = dir.join("existing.ftvoice");
            fs::write(&output, b"original voice").unwrap();
            let verifier = dir.join("recognize");
            let behavior = if change_source {
                "printf 'changed source' > \"$(dirname -- \"$0\")/reference.wav\"\nprintf '%s\\n' '{\"schema_version\":1,\"recognized_transcript\":\"Please read these words clearly.\",\"confidence\":0.2}'"
            } else {
                "printf 'invalid protocol response'"
            };
            fs::write(&verifier, format!(
                "#!/bin/sh\nset -eu\nIFS= read -r request || exit 9\nprintf '%s\\n' called >> \"$0.calls\"\n{behavior}\n"
            )).unwrap();
            fs::set_permissions(&verifier, fs::Permissions::from_mode(0o700)).unwrap();
            let Command::Enroll(args) = Cli::parse_from([
                "ftts",
                "enroll",
                recording.to_str().unwrap(),
                "--model",
                model.to_str().unwrap(),
                "-o",
                output.to_str().unwrap(),
                "--overwrite",
                "--consent-attest",
                "--select-segment",
                "--transcribe",
                "--transcript-verifier",
                verifier.to_str().unwrap(),
            ])
            .command
            else {
                unreachable!()
            };
            let mut log = Vec::new();
            let error = run_enroll_with_cancellation(
                &args,
                VoicePackProfile::Private,
                &Environment::default(),
                &mut io::empty(),
                &mut log,
                IoCapabilities::default(),
                &CancelState::new(),
            )
            .unwrap_err();
            assert_eq!(
                fs::read_to_string(verifier.with_extension("calls")).unwrap(),
                "called\n"
            );
            assert!(!String::from_utf8(log).unwrap().contains("QUICK mode"));
            assert!(
                error.to_string().contains(if change_source {
                    "changed during enrollment"
                } else {
                    "invalid verifier JSON"
                }),
                "{error}"
            );
            assert_eq!(fs::read(output).unwrap(), b"original voice");
            assert!(!dir.join("existing.ftvoice.bak").exists());
        }
    }

    #[cfg(unix)]
    #[test]
    fn cancelled_recognition_never_downgrades_auto_or_replaces_a_voice() {
        use std::os::unix::fs::PermissionsExt;
        let dir = voice_writer_test_dir("cancel-recognition");
        let recording = dir.join("reference.wav");
        // The pauses satisfy the energy-floor VAD, and the longer recording supplies
        // a selected excerpt whose private staging must survive until cancellation.
        let rate = ftts_core::audio::SAMPLE_RATE_HZ as usize;
        let pcm: Vec<f32> = (0..12 * rate)
            .map(|i| {
                if i % rate < rate * 2 / 3 {
                    (i as f32 * 0.04).sin() * 0.3
                } else {
                    0.0
                }
            })
            .collect();
        std::fs::write(
            &recording,
            ftts_core::audio::encode_reference_wav(&pcm, 24_000).unwrap(),
        )
        .unwrap();
        let model = dir.join("model.safetensors");
        std::fs::write(&model, b"must never load cancelled enrollment weights").unwrap();
        let output = dir.join("existing.ftvoice");
        std::fs::write(&output, b"original voice").unwrap();
        let verifier = dir.join("recognize");
        std::fs::write(
            &verifier,
            concat!(
                "#!/bin/sh\nIFS= read -r request || exit 9\n",
                "printf '%s' \"$request\" > \"$0.request\"\n",
                "while :; do :; done\n",
            ),
        )
        .unwrap();
        std::fs::set_permissions(&verifier, std::fs::Permissions::from_mode(0o700)).unwrap();
        let cli = Cli::parse_from([
            "ftts",
            "enroll",
            recording.to_str().unwrap(),
            "--model",
            model.to_str().unwrap(),
            "-o",
            output.to_str().unwrap(),
            "--overwrite",
            "--consent-attest",
            "--select-segment",
            "--transcribe",
            "--transcript-verifier",
            verifier.to_str().unwrap(),
            "--verifier-timeout-ms",
            "5000",
        ]);
        let Command::Enroll(args) = cli.command else {
            unreachable!()
        };
        let cancellation = CancelState::new();
        let request_path = verifier.with_extension("request");
        let (outcome, request_ready, wait_after_cancel) = std::thread::scope(|scope| {
            let cancel = &cancellation;
            let request_path = &request_path;
            let watcher = scope.spawn(move || {
                let start = std::time::Instant::now();
                let ready = loop {
                    if std::fs::read(request_path)
                        .ok()
                        .and_then(|bytes| serde_json::from_slice::<VerifierRequest>(&bytes).ok())
                        .is_some()
                    {
                        break true;
                    }
                    if start.elapsed() >= std::time::Duration::from_secs(5) {
                        break false;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                };
                cancel.token.cancel();
                (ready, std::time::Instant::now())
            });
            let outcome = run_enroll_with_cancellation(
                &args,
                VoicePackProfile::Private,
                &Environment::default(),
                &mut io::empty(),
                &mut Vec::new(),
                IoCapabilities::default(),
                &cancellation,
            );
            let (request_ready, cancelled_at) = watcher.join().unwrap();
            (outcome, request_ready, cancelled_at.elapsed())
        });
        assert!(
            request_ready,
            "recognizer did not receive a complete request before the watchdog"
        );
        let error = outcome.unwrap_err();
        assert!(matches!(error, FttsError::Cancelled(_)), "{error}");
        assert!(wait_after_cancel < std::time::Duration::from_secs(2));
        assert_eq!(std::fs::read(&output).unwrap(), b"original voice");
        assert!(!dir.join("existing.ftvoice.bak").exists());
        let request: VerifierRequest =
            serde_json::from_slice(&std::fs::read(request_path).unwrap()).unwrap();
        assert_ne!(Path::new(&request.audio_path), recording.as_path());
        assert!(
            !Path::new(&request.audio_path).exists(),
            "cancelled excerpt must be released"
        );
    }

    #[cfg(unix)]
    #[test]
    fn enrollment_budget_stops_a_stalled_recognizer_without_quick_fallback_or_publication() {
        use std::os::unix::fs::PermissionsExt;
        let dir = voice_writer_test_dir("recognition-budget");
        let recording = dir.join("reference.wav");
        let rate = ftts_core::audio::SAMPLE_RATE_HZ as usize;
        let pcm: Vec<f32> = (0..12 * rate)
            .map(|i| {
                if i % rate < rate * 2 / 3 {
                    (i as f32 * 0.04).sin() * 0.3
                } else {
                    0.0
                }
            })
            .collect();
        std::fs::write(
            &recording,
            ftts_core::audio::encode_reference_wav(&pcm, 24_000).unwrap(),
        )
        .unwrap();
        let model = dir.join("model.safetensors");
        std::fs::write(
            &model,
            b"an expired enrollment must never load these weights",
        )
        .unwrap();
        let output = dir.join("existing.ftvoice");
        std::fs::write(&output, b"original voice").unwrap();
        let verifier = dir.join("recognize");
        std::fs::write(
            &verifier,
            concat!(
                "#!/bin/sh\nIFS= read -r request || exit 9\n",
                "printf '%s' \"$request\" > \"$0.request\"\n",
                "while :; do :; done\n",
            ),
        )
        .unwrap();
        std::fs::set_permissions(&verifier, std::fs::Permissions::from_mode(0o700)).unwrap();
        let cli = Cli::parse_from([
            "ftts",
            "enroll",
            recording.to_str().unwrap(),
            "--model",
            model.to_str().unwrap(),
            "-o",
            output.to_str().unwrap(),
            "--overwrite",
            "--consent-attest",
            "--mode",
            "auto",
            "--select-segment",
            "--transcribe",
            "--transcript-verifier",
            verifier.to_str().unwrap(),
            "--verifier-timeout-ms",
            "20000",
        ]);
        let Command::Enroll(args) = cli.command else {
            unreachable!()
        };
        let mut environment = Environment::default();
        environment.stage_budget_values.insert(
            OsString::from("FTTS_STAGE_BUDGET_ENROLL_MS"),
            OsString::from("5000"),
        );
        let cancellation = CancelState::new();
        let started = std::time::Instant::now();
        let error = run_enroll_with_cancellation(
            &args,
            VoicePackProfile::Private,
            &environment,
            &mut io::empty(),
            &mut Vec::new(),
            IoCapabilities::default(),
            &cancellation,
        )
        .unwrap_err();
        assert_eq!(error.exit_code(), FttsExitCode::BudgetTimeout, "{error}");
        assert!(started.elapsed() < std::time::Duration::from_secs(15));
        assert!(!cancellation.was_tripped());
        assert_eq!(std::fs::read(&output).unwrap(), b"original voice");
        assert!(!dir.join("existing.ftvoice.bak").exists());
        let request: VerifierRequest =
            serde_json::from_slice(&std::fs::read(verifier.with_extension("request")).unwrap())
                .unwrap();
        assert_ne!(Path::new(&request.audio_path), recording.as_path());
        assert!(request.sample_count < pcm.len() as u64);
        assert!(
            !Path::new(&request.audio_path).exists(),
            "timed-out recognition retained its private excerpt"
        );
    }

    #[test]
    fn transcription_requires_one_recognizer_and_a_transcript_bearing_pack() {
        let base = [
            "ftts",
            "enroll",
            "reference.wav",
            "-o",
            "voice.ftvoice",
            "--transcribe",
        ];
        assert!(Cli::try_parse_from(base).is_err());
        for supplied in [
            vec!["--transcript-text", "manual words"],
            vec!["--transcript-file", "manual.txt"],
        ] {
            let mut argv = base.to_vec();
            argv.extend(["--transcript-verifier", "/selected/recognizer"]);
            argv.extend(supplied);
            assert!(Cli::try_parse_from(argv).is_err());
        }
        let mut argv = base.to_vec();
        argv.extend(["--transcript-verifier", "/selected/recognizer"]);
        argv.push("--select-segment");
        let cli = Cli::parse_from(argv);
        let Command::Enroll(mut args) = cli.command else {
            panic!("enroll args")
        };
        for (mode, profile) in [
            (EnrollMode::Quick, VoicePackProfile::Private),
            (EnrollMode::Auto, VoicePackProfile::Minimal),
        ] {
            args.mode = mode;
            let error = run_enroll(
                &args,
                profile,
                &Environment::default(),
                &mut std::io::empty(),
                &mut Vec::new(),
                IoCapabilities::default(),
            )
            .unwrap_err();
            assert!(matches!(error, FttsError::Usage(ref message)
                if message.contains("--transcribe requires auto or quality mode")));
        }
    }

    #[cfg(unix)]
    #[test]
    fn selected_transcription_reads_the_exact_excerpt_and_releases_its_recording() {
        use std::os::unix::fs::PermissionsExt;

        let dir =
            std::env::temp_dir().join(format!("ftts-selected-transcribe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let recording = dir.join("source.wav");
        let mut source_pcm = vec![1.0; 6 * 24_000];
        source_pcm.extend((0..6 * 24_000).map(|i| {
            if i % 24_000 < 16_000 {
                (i as f32 * 0.04).sin() * 0.3
            } else {
                0.0
            }
        }));
        let original = ftts_core::audio::encode_reference_wav(&source_pcm, 24_000).unwrap();
        std::fs::write(&recording, &original).unwrap();
        let candidates = segments::ranked(&source_pcm);
        let chosen = candidates.first().unwrap();
        assert_eq!((chosen.start_sample, chosen.end_sample), (144_000, 288_000));
        let excerpt = &source_pcm[chosen.start_sample as usize..chosen.end_sample as usize];
        let original_source = reference_source::ReferenceSource::capture(&recording).unwrap();

        let verifier = dir.join("recognize");
        // The fixture's generated paths contain no JSON escapes. The copied input lets the
        // parent inspect exactly what the helper opened after the private staging file is gone.
        std::fs::write(
            &verifier,
            concat!(
                "#!/bin/sh\nset -eu\ncd -- \"$(dirname -- \"$0\")\"\n",
                "request=$(cat)\nprintf '%s' \"$request\" > request.json\n",
                "path=$(printf '%s' \"$request\" | sed -n 's/.*\"audio_path\":\"\\([^\"]*\\)\".*/\\1/p')\n",
                "cp -- \"$path\" observed.wav\n",
                "printf '%s\\n' '{\"schema_version\":1,\"recognized_transcript\":\"Bonjour, voici les mots du passage choisi.\",\"confidence\":0.99}'\n",
            ),
        )
        .unwrap();
        std::fs::set_permissions(&verifier, std::fs::Permissions::from_mode(0o700)).unwrap();
        let cli = Cli::parse_from([
            "ftts",
            "enroll",
            recording.to_str().unwrap(),
            "--select-segment",
            "--transcribe",
            "--transcript-verifier",
            verifier.to_str().unwrap(),
            "--language",
            "fr",
        ]);
        let Command::Enroll(args) = cli.command else {
            panic!("enroll args")
        };
        let (transcript, report) =
            prepare_enrollment_transcript(&args, None, excerpt.len(), 4.0, Some(excerpt), &|| {
                false
            });
        assert_eq!(
            transcript.as_deref(),
            Some("Bonjour, voici les mots du passage choisi.")
        );
        let report = report.unwrap();
        assert!(report.is_recognition_backed(), "{report:?}");
        assert!(matches!(
            resolve_enroll_mode(EnrollMode::Auto, Some(&report)).unwrap(),
            ResolvedEnrollMode::Quality
        ));
        assert!(resolve_enroll_mode(EnrollMode::Quality, Some(&report)).is_ok());
        let request: VerifierRequest =
            serde_json::from_slice(&std::fs::read(dir.join("request.json")).unwrap()).unwrap();
        assert_eq!(request.sample_count, 144_000);
        assert_eq!(request.sample_rate_hz, 24_000);
        assert_eq!(request.language.as_deref(), Some("french"));
        assert!(request.transcript.is_empty());
        assert_ne!(
            Path::new(&request.audio_path),
            recording.canonicalize().unwrap()
        );
        assert!(!Path::new(&request.audio_path).exists());
        assert_eq!(
            synth::decode_reference_audio(&dir.join("observed.wav")).unwrap(),
            excerpt
        );
        assert_eq!(
            original_source.verified_digest().unwrap(),
            ftts_artifacts::sha256::hex_digest(&original)
        );
        assert_eq!(std::fs::read(&recording).unwrap(), original);

        // A corrected, user-supplied transcript is independently compared against
        // recognition of the chosen interval. Preserve the caller's verbatim spelling.
        let corrected = "  Bonjour, voici les mots du passage choisi!  ";
        let manual = Cli::parse_from([
            "ftts",
            "enroll",
            recording.to_str().unwrap(),
            "--segment-rank",
            "1",
            "--transcript-text",
            corrected,
            "--transcript-verifier",
            verifier.to_str().unwrap(),
        ]);
        let Command::Enroll(manual) = manual.command else {
            unreachable!()
        };
        let (saved, report) = prepare_enrollment_transcript(
            &manual,
            Some(corrected.into()),
            excerpt.len(),
            4.0,
            Some(excerpt),
            &|| false,
        );
        assert_eq!(saved.as_deref(), Some(corrected));
        assert!(report.unwrap().is_recognition_verified());
        let request: VerifierRequest =
            serde_json::from_slice(&std::fs::read(dir.join("request.json")).unwrap()).unwrap();
        assert_eq!(request.transcript, corrected);
        assert_eq!(request.sample_count, excerpt.len() as u64);
        assert_ne!(
            Path::new(&request.audio_path),
            recording.canonicalize().unwrap()
        );
        assert!(!Path::new(&request.audio_path).exists());
        assert_eq!(
            synth::decode_reference_audio(&dir.join("observed.wav")).unwrap(),
            excerpt
        );
        let (_, mismatch) = prepare_enrollment_transcript(
            &manual,
            Some("Other words from a different passage".into()),
            excerpt.len(),
            4.0,
            Some(excerpt),
            &|| false,
        );
        let mismatch = mismatch.unwrap();
        assert!(!mismatch.accepted);
        assert!(resolve_enroll_mode(EnrollMode::Quality, Some(&mismatch)).is_err());

        // When discovery keeps the whole recording, the existing original-path protocol stays
        // intact, including source-bound ASR sidecars. No selected WAV is needed.
        let (_, report) =
            prepare_enrollment_transcript(&args, None, source_pcm.len(), 8.0, None, &|| false);
        assert!(report.unwrap().is_recognition_backed());
        let request: VerifierRequest =
            serde_json::from_slice(&std::fs::read(dir.join("request.json")).unwrap()).unwrap();
        assert_eq!(
            Path::new(&request.audio_path),
            recording.canonicalize().unwrap()
        );
        assert_eq!(request.sample_count, source_pcm.len() as u64);
    }

    #[cfg(unix)]
    #[test]
    fn selected_transcription_refuses_changed_or_failed_helpers_and_cleans_up() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!(
            "ftts-selected-transcribe-failures-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let recording = dir.join("source.wav");
        std::fs::write(&recording, b"the original source must never be staged over").unwrap();
        let verifier = dir.join("recognize");
        let cli = Cli::parse_from([
            "ftts",
            "enroll",
            recording.to_str().unwrap(),
            "--select-segment",
            "--transcribe",
            "--transcript-verifier",
            verifier.to_str().unwrap(),
        ]);
        let Command::Enroll(mut args) = cli.command else {
            panic!("enroll args")
        };
        let excerpt = vec![0.1; 72_000];
        for (behavior, expected) in [
            (
                "printf 'changed audio' > \"$path\"\nprintf '%s' '{\"schema_version\":1,\"recognized_transcript\":\"These words should never be accepted.\",\"confidence\":0.99}'",
                "changed during transcription",
            ),
            ("printf 'not json'", "invalid verifier JSON"),
            ("while :; do :; done", "deadline"),
            // An original recording's sidecar is never silently attached to a different clip.
            ("test -f \"$path.asr.json\" || exit 7", "verifier failed"),
        ] {
            std::fs::write(
                recording.with_extension("wav.asr.json"),
                b"an ASR sidecar for the full source",
            )
            .unwrap();
            std::fs::write(
                &verifier,
                format!(
                    "#!/bin/sh\nset -eu\ncd -- \"$(dirname -- \"$0\")\"\nrequest=$(cat)\nprintf '%s' \"$request\" > request.json\npath=$(printf '%s' \"$request\" | sed -n 's/.*\"audio_path\":\"\\([^\"]*\\)\".*/\\1/p')\n{behavior}\n"
                ),
            )
            .unwrap();
            std::fs::set_permissions(&verifier, std::fs::Permissions::from_mode(0o700)).unwrap();
            args.verifier_timeout_ms = Some(if expected == "deadline" { 300 } else { 3_000 });
            let original_source = reference_source::ReferenceSource::capture(&recording).unwrap();
            let (transcript, report) = prepare_enrollment_transcript(
                &args,
                None,
                excerpt.len(),
                3.0,
                Some(&excerpt),
                &|| false,
            );
            assert!(transcript.is_none());
            let report = report.unwrap();
            assert!(
                report.issues.iter().any(|issue| {
                    issue.code == TranscriptIssueCode::VerifierFailure
                        && issue.message.contains(expected)
                }),
                "{report:?}"
            );
            assert!(matches!(
                resolve_enroll_mode(EnrollMode::Auto, Some(&report)).unwrap(),
                ResolvedEnrollMode::Quick { .. }
            ));
            assert!(resolve_enroll_mode(EnrollMode::Quality, Some(&report)).is_err());
            let request: VerifierRequest =
                serde_json::from_slice(&std::fs::read(dir.join("request.json")).unwrap()).unwrap();
            assert!(!Path::new(&request.audio_path).exists(), "{expected}");
            original_source.verified_digest().unwrap();
        }
    }

    #[test]
    fn quick_pack_roundtrips_and_quality_pack_carries_identity() {
        let embedding: Vec<f32> = (0..1024).map(|i| i as f32 * 0.001).collect();
        let dx = ftts_artifacts::voice::EnrollmentDiagnostics {
            clipping_fraction: 0.0,
            longest_clip_run: 0,
            intersample_overshoot_db: 0.2,
            snr_estimate_db: Some(30.0),
            pause_floor_dbfs: -55.0,
            reverb_time_s: Some(0.3),
            music_bed_likelihood: 0.01,
            stationarity_drift: 0.1,
            loudness_rms_dbfs: -20.0,
            voice_activity_ratio: 0.9,
        };
        let quick = assemble_enrollment_pack(AssemblePackInput {
            language: Some("french".to_owned()),
            profile: ftts_artifacts::voice::VoiceProfile::Private,
            consent: ftts_artifacts::voice::ConsentAttestation {
                attested: true,
                method: ftts_artifacts::voice::ConsentMethod::Flag,
            },
            transcript: None,
            speech_regions: vec![(0, 24_000)],
            diagnostics: dx.clone(),
            preprocessing: ftts_artifacts::voice::PreprocessingRecipe {
                target_sample_rate_hz: 24_000,
                resampler: "lanczos6".to_owned(),
                reference_segments: Vec::new(),
                denoise: None,
                dereverb: None,
            },
            provenance: Default::default(),
            embedding: embedding.clone(),
            codec_codes: None,
            reference_audio: None,
        });
        assert_eq!(quick.profile.as_str(), "private");
        let parsed = parse_pack_ok(&quick);
        assert!(parsed.transcript.is_none());
        assert_eq!(parsed.language.as_deref(), Some("french"));

        let quality = assemble_enrollment_pack(AssemblePackInput {
            profile: ftts_artifacts::voice::VoiceProfile::Portable,
            transcript: Some("Please call Stella.".to_owned()),
            codec_codes: Some(vec![3, 1, 4]),
            ..AssemblePackInput {
                language: quick.language.clone(),
                profile: quick.profile,
                consent: quick.consent,
                transcript: None,
                speech_regions: quick.speech_regions.clone(),
                diagnostics: dx,
                preprocessing: quick.preprocessing.clone().unwrap(),
                provenance: Default::default(),
                embedding,
                codec_codes: None,
                reference_audio: None,
            }
        });
        let parsed_q = parse_pack_ok(&quality);
        assert_eq!(parsed_q.transcript.as_deref(), Some("Please call Stella."));
        assert_eq!(parsed_q.codec_codes.as_deref(), Some(&[3u32, 1, 4][..]));
        assert_eq!(parsed_q.profile.as_str(), "portable");
        assert_eq!(parsed_q.language.as_deref(), Some("french"));
    }

    #[test]
    fn enrollment_privacy_selects_conditioning_before_encoding() {
        let cli = Cli::parse_from(["ftts", "enroll", "voice.wav", "-o", "voice.ftvoice"]);
        assert_eq!(
            EffectiveSettings::resolve(&cli, &Environment::default())
                .unwrap()
                .voice_pack,
            VoicePackProfile::Private,
            "a recording must only be embedded on explicit request"
        );
        let assessment = assess_transcript("Please call Stella.", 2.0, None);
        for profile in [VoicePackProfile::Private, VoicePackProfile::Portable] {
            assert_eq!(
                resolve_enroll_pack_mode(EnrollMode::Quality, Some(&assessment), profile).unwrap(),
                ResolvedEnrollMode::Quality,
                "private packs must keep ICL features without keeping audio"
            );
        }
        assert!(
            resolve_enroll_pack_mode(
                EnrollMode::Quality,
                Some(&assessment),
                VoicePackProfile::Minimal
            )
            .is_err()
        );
        assert!(matches!(
            resolve_enroll_pack_mode(
                EnrollMode::Auto,
                Some(&assessment),
                VoicePackProfile::Minimal
            )
            .unwrap(),
            ResolvedEnrollMode::Quick { .. }
        ));
    }

    #[test]
    fn enrollment_profiles_keep_exact_reference_or_remove_private_payloads() {
        use ftts_artifacts::voice::VoiceProfile;
        let pcm = [0.123_456_79, -0.765_432_1, 1.125, -1.125];
        let wav = ftts_core::audio::encode_reference_wav(&pcm, 24_000).unwrap();
        for profile in [
            VoiceProfile::Portable,
            VoiceProfile::Private,
            VoiceProfile::Minimal,
        ] {
            let pack = assemble_enrollment_pack(AssemblePackInput {
                language: Some("french".to_owned()),
                profile,
                consent: ftts_artifacts::voice::ConsentAttestation {
                    attested: true,
                    method: ftts_artifacts::voice::ConsentMethod::Flag,
                },
                transcript: Some("Please call Stella.".to_owned()),
                speech_regions: vec![(0, pcm.len() as u64)],
                diagnostics: Default::default(),
                preprocessing: ftts_artifacts::voice::PreprocessingRecipe {
                    target_sample_rate_hz: 24_000,
                    resampler: "lanczos6".to_owned(),
                    reference_segments: Vec::new(),
                    denoise: None,
                    dereverb: None,
                },
                provenance: Default::default(),
                embedding: vec![0.25; 1024],
                codec_codes: Some(vec![7; 16]),
                reference_audio: Some(wav.clone()),
            });
            let parsed = parse_pack_ok(&pack);
            assert_eq!(parsed.profile, profile);
            assert_eq!(
                parsed.language.as_deref(),
                (profile != VoiceProfile::Minimal).then_some("french")
            );
            assert_eq!(parsed.embedding, vec![0.25; 1024]);
            assert!(parsed.consent.attested);
            assert_eq!(
                parsed.transcript.is_some(),
                profile != VoiceProfile::Minimal
            );
            assert_eq!(
                parsed.codec_codes.is_some(),
                profile != VoiceProfile::Minimal
            );
            assert_eq!(
                parsed.diagnostics.is_some(),
                profile != VoiceProfile::Minimal
            );
            assert_eq!(
                parsed.preprocessing.is_some(),
                profile != VoiceProfile::Minimal
            );
            assert_eq!(
                parsed.speech_regions.is_empty(),
                profile == VoiceProfile::Minimal
            );
            assert_eq!(
                parsed.reference_audio.is_some(),
                profile == VoiceProfile::Portable
            );
            if let Some(audio) = parsed.reference_audio {
                assert_eq!(audio, wav, "pack must preserve the lossless reference WAV");
                let dir =
                    std::env::temp_dir().join(format!("ftts-reference-wav-{}", std::process::id()));
                std::fs::create_dir_all(&dir).unwrap();
                let path = dir.join("reference.wav");
                std::fs::write(&path, audio).unwrap();
                let decoded = synth::decode_reference_audio_any(&path).unwrap();
                assert_eq!(
                    decoded, pcm,
                    "native decoder must recover the exact enrollment samples"
                );
            }
        }
    }

    fn parse_pack_ok(pack: &ftts_artifacts::voice::VoicePack) -> ftts_artifacts::voice::VoicePack {
        let bytes = ftts_artifacts::voice::serialize_voice_pack(pack)
            .map_err(|e| e.to_string())
            .expect("serialize");
        ftts_artifacts::voice::parse_voice_pack(&bytes)
            .map_err(|e| e.to_string())
            .expect("parse")
    }

    pub(super) fn voice_writer_test_dir(label: &str) -> PathBuf {
        static SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "enroll-writer-{label}-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).expect("unique writer test directory");
        dir
    }

    #[test]
    fn cancelled_voice_publication_keeps_the_destination_and_completed_backups() {
        let dir = voice_writer_test_dir("cancel-publish");
        let path = dir.join("voice.ftvoice");
        let after_staging = || {
            if std::fs::read_dir(&dir).unwrap().any(|entry| {
                let entry = entry.unwrap();
                entry.file_name().to_string_lossy().contains(".partial.")
                    && entry.metadata().unwrap().len() == 3
            }) {
                Err(FttsError::Cancelled("cancelled during staging".into()))
            } else {
                Ok(())
            }
        };
        assert!(matches!(
            write_voice_pack_new(&path, b"new", &after_staging),
            Err(FttsError::Cancelled(_))
        ));
        assert!(!path.exists());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);

        write_voice_pack_new(&path, b"original", &|| Ok(())).unwrap();
        assert!(matches!(
            replace_voice_pack(&path, b"new", &after_staging),
            Err(FttsError::Cancelled(_))
        ));
        assert_eq!(std::fs::read(&path).unwrap(), b"original");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);

        let backup = dir.join("voice.ftvoice.bak");
        let after_backup = || {
            if backup.exists() {
                Err(FttsError::Cancelled("cancelled after backup".into()))
            } else {
                Ok(())
            }
        };
        assert!(matches!(
            replace_voice_pack(&path, b"new", &after_backup),
            Err(FttsError::Cancelled(_))
        ));
        assert_eq!(std::fs::read(&path).unwrap(), b"original");
        assert_eq!(std::fs::read(&backup).unwrap(), b"original");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        let next = replace_voice_pack(&path, b"completed", &|| Ok(())).unwrap();
        assert_eq!(next, dir.join("voice.ftvoice.bak.1"));
        assert_eq!(std::fs::read(&path).unwrap(), b"completed");
    }

    #[test]
    fn expired_enrollment_budget_preserves_publication_and_backup_boundaries() {
        use std::time::{Duration, Instant};
        let dir = voice_writer_test_dir("budget-publish");
        let path = dir.join("voice.ftvoice");
        let cancellation = CancelState::new();
        let started = Instant::now();
        let limit = Duration::from_secs(1);
        let budget = enrollment_budget::EnrollmentBudget::started_at(limit, &cancellation, started);
        let after_staging = || {
            let staged = std::fs::read_dir(&dir).unwrap().any(|entry| {
                let entry = entry.unwrap();
                entry.file_name().to_string_lossy().contains(".partial.")
                    && entry.metadata().unwrap().len() == 3
            });
            budget.checkpoint_at(if staged { started + limit } else { started })
        };
        let error = write_voice_pack_new(&path, b"new", &after_staging).unwrap_err();
        assert_eq!(error.exit_code(), FttsExitCode::BudgetTimeout);
        assert!(!path.exists());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);

        write_voice_pack_new(&path, b"original", &|| Ok(())).unwrap();
        let error = replace_voice_pack(&path, b"new", &after_staging).unwrap_err();
        assert_eq!(error.exit_code(), FttsExitCode::BudgetTimeout);
        assert_eq!(std::fs::read(&path).unwrap(), b"original");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);

        let backup = dir.join("voice.ftvoice.bak");
        let after_backup = || {
            budget.checkpoint_at(if backup.exists() {
                started + limit
            } else {
                started
            })
        };
        let error = replace_voice_pack(&path, b"new", &after_backup).unwrap_err();
        assert_eq!(error.exit_code(), FttsExitCode::BudgetTimeout);
        assert_eq!(std::fs::read(&path).unwrap(), b"original");
        assert_eq!(std::fs::read(&backup).unwrap(), b"original");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        assert!(!cancellation.was_tripped());

        let next = replace_voice_pack(&path, b"completed", &|| Ok(())).unwrap();
        assert_eq!(next, dir.join("voice.ftvoice.bak.1"));
        assert_eq!(std::fs::read(&path).unwrap(), b"completed");
    }

    #[test]
    fn pack_writers_stage_and_back_up_without_replacing_the_extension() {
        let dir = voice_writer_test_dir("backups");
        let path = dir.join("w.ftvoice");
        write_voice_pack_new(&path, b"first", &|| Ok(())).expect("first write");
        let backup = replace_voice_pack(&path, b"second", &|| Ok(())).expect("replace");
        assert_eq!(backup, dir.join("w.ftvoice.bak"));
        assert_eq!(std::fs::read(&backup).unwrap(), b"first");
        assert_eq!(std::fs::read(&path).unwrap(), b"second");
        let next_backup = replace_voice_pack(&path, b"third", &|| Ok(())).expect("replace again");
        assert_eq!(next_backup, dir.join("w.ftvoice.bak.1"));
        assert_eq!(std::fs::read(&backup).unwrap(), b"first");
        assert_eq!(std::fs::read(&next_backup).unwrap(), b"second");
        assert_eq!(std::fs::read(&path).unwrap(), b"third");
        assert!(!std::fs::read_dir(&dir).unwrap().any(|entry| {
            entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains(".partial.")
        }));
    }

    #[test]
    fn new_voice_never_clobbers_an_existing_pack_or_unowned_partial() {
        let dir = voice_writer_test_dir("exclusive");
        let path = dir.join("w.ftvoice");
        let old_stage = dir.join("w.ftvoice.partial");
        std::fs::write(&old_stage, b"another enrollment's unfinished pack").unwrap();
        write_voice_pack_new(&path, b"original", &|| Ok(())).unwrap();
        let error = write_voice_pack_new(&path, b"replacement", &|| Ok(())).unwrap_err();
        assert!(error.to_string().contains("already exists"), "{error}");
        assert_eq!(std::fs::read(&path).unwrap(), b"original");
        assert_eq!(
            std::fs::read(&old_stage).unwrap(),
            b"another enrollment's unfinished pack"
        );
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
    }

    #[test]
    fn concurrent_voice_creators_publish_exactly_one_complete_pack() {
        let dir = voice_writer_test_dir("race");
        let path = dir.join("w.ftvoice");
        let barrier = std::sync::Barrier::new(2);
        let results = std::thread::scope(|scope| {
            let first = scope.spawn(|| {
                barrier.wait();
                write_voice_pack_new(&path, b"first", &|| Ok(()))
            });
            let second = scope.spawn(|| {
                barrier.wait();
                write_voice_pack_new(&path, b"second", &|| Ok(()))
            });
            [first.join().unwrap(), second.join().unwrap()]
        });
        assert_eq!(results.iter().filter(|result| result.is_ok()).count(), 1);
        let expected: &[u8] = if results[0].is_ok() {
            b"first"
        } else {
            b"second"
        };
        assert_eq!(std::fs::read(&path).unwrap(), expected);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn new_voice_rejects_symlink_destinations_and_keeps_identity_private() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let dir = voice_writer_test_dir("symlink");
        let original = dir.join("reference.wav");
        std::fs::write(&original, b"owned source recording").unwrap();
        let destination = dir.join("voice.ftvoice");
        symlink(&original, &destination).unwrap();
        assert!(write_voice_pack_new(&destination, b"pack", &|| Ok(())).is_err());
        assert_eq!(std::fs::read(&original).unwrap(), b"owned source recording");
        assert!(
            std::fs::symlink_metadata(&destination)
                .unwrap()
                .is_symlink()
        );

        let private = dir.join("private.ftvoice");
        write_voice_pack_new(&private, b"derived voice identity", &|| Ok(())).unwrap();
        assert_eq!(
            std::fs::metadata(&private).unwrap().permissions().mode() & 0o077,
            0,
            "voice payloads must not become group/world readable through staging"
        );
    }

    #[test]
    fn overwrite_lease_refuses_contention_and_recovers_after_owner_release() {
        let dir = voice_writer_test_dir("overwrite-lease");
        let path = dir.join("voice.ftvoice");
        write_voice_pack_new(&path, b"original", &|| Ok(())).unwrap();
        let lease = acquire_voice_overwrite_lease(&path).unwrap();
        let lease_path = lease.path.clone();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&lease_path).unwrap().permissions().mode() & 0o077,
                0
            );
        }
        let error = replace_voice_pack(&path, b"contender", &|| Ok(())).unwrap_err();
        assert!(error.to_string().contains("overwrite lease"), "{error}");
        assert!(
            lease_path.exists(),
            "a contender must not release the owner"
        );
        assert_eq!(std::fs::read(&path).unwrap(), b"original");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);

        drop(lease);
        assert!(!lease_path.exists());
        let backup = replace_voice_pack(&path, b"replacement", &|| Ok(())).unwrap();
        assert_eq!(std::fs::read(backup).unwrap(), b"original");
        assert_eq!(std::fs::read(&path).unwrap(), b"replacement");
        assert!(!lease_path.exists());

        // A pre-existing lease may be another process's, or evidence of a crash.
        // Refusal must preserve it verbatim instead of trying to reclaim it.
        std::fs::write(&lease_path, b"foreign owner").unwrap();
        assert!(replace_voice_pack(&path, b"refused", &|| Ok(())).is_err());
        assert_eq!(std::fs::read(&lease_path).unwrap(), b"foreign owner");
        assert_eq!(std::fs::read(&path).unwrap(), b"replacement");
    }

    #[test]
    fn failed_overwrite_releases_only_its_owned_lease_and_staging() {
        let dir = voice_writer_test_dir("overwrite-failure");
        let path = dir.join("missing.ftvoice");
        assert!(replace_voice_pack(&path, b"replacement", &|| Ok(())).is_err());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);

        write_voice_pack_new(&path, b"created later", &|| Ok(())).unwrap();
        let backup = replace_voice_pack(&path, b"recovered", &|| Ok(())).unwrap();
        assert_eq!(std::fs::read(backup).unwrap(), b"created later");
        assert_eq!(std::fs::read(&path).unwrap(), b"recovered");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
    }

    #[test]
    fn concurrent_overwriters_retain_every_successfully_published_identity() {
        let dir = voice_writer_test_dir("overwrite-history");
        let path = dir.join("voice.ftvoice");
        // A larger displaced pack exposes the source-open/backup/rename overlap
        // that formerly let every writer save the same old inode and lose winners.
        write_voice_pack_new(&path, &vec![b'O'; 8 * 1024 * 1024], &|| Ok(())).unwrap();
        let barrier = std::sync::Barrier::new(4);
        let outcomes = std::thread::scope(|scope| {
            let mut tasks = Vec::new();
            for marker in *b"ABCD" {
                let barrier = &barrier;
                let path = &path;
                tasks.push(scope.spawn(move || {
                    barrier.wait();
                    (marker, replace_voice_pack(path, &[marker], &|| Ok(())))
                }));
            }
            tasks
                .into_iter()
                .map(|task| task.join().unwrap())
                .collect::<Vec<_>>()
        });
        let mut retained = vec![std::fs::read(&path).unwrap()[0]];
        let mut successes = 0;
        for (_, result) in &outcomes {
            match result {
                Ok(backup) => {
                    successes += 1;
                    retained.push(std::fs::read(backup).unwrap()[0]);
                }
                Err(error) => {
                    assert!(error.to_string().contains("overwrite lease"), "{error}");
                }
            }
        }
        assert!(successes > 0);
        for (marker, result) in &outcomes {
            if result.is_ok() {
                assert!(
                    retained.contains(marker),
                    "successful identity {} disappeared from current voice and backups",
                    char::from(*marker),
                );
            }
        }
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), successes + 1);
    }

    #[test]
    fn doctor_reports_expected_json_and_human_format() {
        let environment = Environment::default();

        // JSON mode
        let mut json_out = Vec::new();
        let args_json = DoctorArgs { json: true };
        run_doctor(&args_json, &environment, &mut json_out).expect("run_doctor json");
        let report: Value = serde_json::from_slice(&json_out).expect("valid json");
        assert_eq!(report["schema_version"], ROBOT_SCHEMA_VERSION);
        assert_eq!(report["stateless_default"], true);
        assert_eq!(report["persistent_history"], false);

        // Human mode
        let mut text_out = Vec::new();
        let args_text = DoctorArgs { json: false };
        run_doctor(&args_text, &environment, &mut text_out).expect("run_doctor text");
        let text_str = String::from_utf8(text_out).expect("valid utf8");
        assert!(text_str.contains("FrankenTTS ftts — local readiness"));
        assert!(text_str.contains("stateless default: yes"));
    }
}

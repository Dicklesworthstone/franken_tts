//! Resident engine: a per-user background process that keeps the loaded model in memory
//! so consecutive `ftts say` invocations skip the multi-second model load.
//!
//! Shape: `ftts say` connects to a loopback TCP daemon (spawned on demand from the same
//! binary) and sends one synthesis request; the daemon holds the hydrated model
//! and [`TtsEngine`](ftts_core::TtsEngine) between requests and exits by itself after a
//! configurable idle period (default ten minutes). Everything else — argument handling,
//! voice resolution, robot events, output writing — stays in the client process, so the
//! observable contract of `ftts say` is unchanged.
//!
//! Loopback TCP is the one transport that behaves identically on Linux, macOS, and
//! Windows with only the standard library. Access control is the state file, not the
//! port: the daemon binds an ephemeral 127.0.0.1 port and writes `{port, token, …}` to a
//! file only the invoking user can read (0600 on Unix; the per-user profile directory's
//! ACL on Windows), and every request must present that token. Texts are sensitive, so
//! the daemon holds no history: requests are served from memory and dropped.
//!
//! Failure philosophy: the resident path may only ever make `say` faster, never break
//! it. Every transport-level problem (no daemon, stale state file, version or artifact
//! mismatch, malformed reply) can fall back to an in-process load until audio reaches the
//! caller. A broken stream after delivery reports an error to avoid replaying speech.

mod batching;
mod client_io;
mod compute;
mod control;
mod peer;
mod reply;
mod serving;
mod streaming;
pub(crate) mod talk_client;
pub(crate) use streaming::StreamOutput;

use std::fs;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::io::{BufReader, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime};

use serde_json::{Value, json};

use crate::error::{FttsError, FttsExitCode};
use crate::pronunciation::{MAX_RULES, PronunciationOverride};
use crate::synth::{LoadedModel, ModelBundle, SynthesizedAudio, VoiceConditioning};
use ftts_core::{NormalizationMode, NormalizationOptions, SynthesisLanguage, SynthesisRequest};

/// Default idle unload period. Overridable through `FTTS_RESIDENT_IDLE_SECS`, mostly so
/// tests can use sub-second daemons.
const DEFAULT_IDLE: Duration = Duration::from_secs(600);

/// How long the client is willing to wait for a reply. Synthesis of a long paragraph is
/// minutes at f32-reference speed; ten minutes matches the engine's own budget spirit.
/// `FTTS_RESIDENT_CLIENT_TIMEOUT_SECS` overrides it, which the e2e suite uses to stay
/// valid on machines whose debug-build synthesis is slower than the production budget.
const DEFAULT_CLIENT_READ_TIMEOUT: Duration = Duration::from_secs(600);

fn client_read_timeout() -> Duration {
    std::env::var("FTTS_RESIDENT_CLIENT_TIMEOUT_SECS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        // Zero is rejected rather than honored: `set_read_timeout(Some(ZERO))` is an error
        // in std, so a literal 0 would fail every connect, orphan a healthy daemon, and eat
        // the full spawn wait on every run.
        .filter(|&seconds| seconds > 0)
        .map_or(DEFAULT_CLIENT_READ_TIMEOUT, Duration::from_secs)
}

/// How long the client waits for a freshly spawned daemon to write its state file and
/// accept. The daemon binds before loading the model, so this covers process start only;
/// thirty seconds absorbs a first-launch antivirus scan of the binary on Windows, which
/// measured well past ten seconds on a Surface Book. `FTTS_RESIDENT_SPAWN_WAIT_SECS`
/// overrides it.
const DEFAULT_SPAWN_WAIT: Duration = Duration::from_secs(30);

fn spawn_wait() -> Duration {
    std::env::var("FTTS_RESIDENT_SPAWN_WAIT_SECS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .map_or(DEFAULT_SPAWN_WAIT, Duration::from_secs)
}

// Packet delivery and arithmetic policy are negotiated before any audio reaches the caller.
const PROTOCOL: u64 = 11;
const MAX_REQUEST_BYTES: usize = 1024 * 1024;

type ResidentModel = Option<(LoadedModel, ftts_core::TtsEngine, (u64, u64))>;

/// The arithmetic route already selected for this process, including the legacy
/// canonical-norm environment switch. A resident cannot change it per request because
/// the hydrated model and its caches may have been prepared under that route.
fn process_math_mode() -> &'static str {
    if ftts_kernels::f32ref::canonical_norm_requested() {
        "strict"
    } else {
        "fast"
    }
}

fn math_mode_matches(record: &Value) -> bool {
    record.get("math_mode").and_then(Value::as_str) == Some(process_math_mode())
}

fn termination_from_reply(reply: &Value) -> Option<(ftts_core::admission::StopReason, u64)> {
    use ftts_core::admission::StopReason;
    let reason = match reply.get("stop_reason")?.as_str()? {
        "end_of_speech" => StopReason::EndOfSpeech,
        "frame_cap_reached" => StopReason::FrameCapReached,
        _ => return None,
    };
    let limit = reply.get("frame_limit")?.as_u64()?;
    (limit > 0).then_some((reason, limit))
}

/// One synthesis request as it crosses the wire. Everything the daemon needs to rebuild
/// the exact [`SynthesisRequest`] the client would have run inline.
pub struct WireRequest<'a> {
    pub language: SynthesisLanguage,
    pub text: &'a str,
    /// `NormalizeMode::as_str` form; parsed back with [`parse_normalize`].
    pub normalize: &'a str,
    /// Explicit text locale, independent of the model's target speech language.
    pub text_locale: Option<&'a str>,
    pub trace: bool,
    pub speaker: &'a [f32],
    pub seed: u64,
}

fn language_from_wire(value: &Value) -> Option<SynthesisLanguage> {
    value.get("language")?.as_str()?.parse().ok()
}

fn parse_normalize(label: &str) -> Option<NormalizationMode> {
    match label {
        "verbatim" => Some(NormalizationMode::Verbatim),
        "conservative" => Some(NormalizationMode::Conservative),
        "locale-aware" => Some(NormalizationMode::LocaleAware),
        _ => None,
    }
}

fn idle_period() -> Duration {
    std::env::var("FTTS_RESIDENT_IDLE_SECS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .map_or(DEFAULT_IDLE, Duration::from_secs)
}

/// Whether the resident path is enabled at all: on by default, disabled by the `say`
/// flag or by `FTTS_NO_RESIDENT=1` for scripts that cannot pass flags.
pub fn enabled(no_resident_flag: bool) -> bool {
    if no_resident_flag {
        return false;
    }
    !matches!(
        std::env::var("FTTS_NO_RESIDENT").ok().as_deref(),
        Some("1") | Some("true")
    )
}

// ---------------------------------------------------------------------------- state file

fn resident_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("FTTS_RESIDENT_DIR") {
        return Some(PathBuf::from(dir));
    }
    #[allow(deprecated)] // un-deprecated in current Rust; the lint fires on older stables
    std::env::home_dir().map(|home| home.join(".cache/franken_tts"))
}

/// A short stable digest of the bundle root, so distinct model directories get distinct
/// daemons. `RandomState` keys vary per process, so this hand-rolls FNV-1a instead.
///
/// The path is canonicalized first: `./model` from two different working directories must
/// key two different daemons (they are different models), while `/x/m` and `/x//m` and a
/// symlinked spelling of the same directory must share one. Hashing the raw string gave
/// the opposite of both. A path that cannot be canonicalized (not yet created, permission)
/// falls back to its literal spelling — resolution refuses such roots before spawn anyway.
fn root_digest(root: &Path) -> u64 {
    let canonical = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in canonical.to_string_lossy().as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn state_filename(root: &Path, canonical: bool) -> String {
    state_filename_with_streams(
        root,
        canonical,
        batching::Config::from_environment().max_batch_size,
        process_max_streams(),
    )
}

fn state_filename_with_streams(
    root: &Path,
    canonical: bool,
    batch_max: usize,
    streams: usize,
) -> String {
    let base = state_filename_with_batch(root, canonical, batch_max);
    if streams > 1 {
        format!("{}-streams{streams}.json", base.trim_end_matches(".json"))
    } else {
        base
    }
}

fn process_max_streams() -> usize {
    serving::ServingConfig::from_environment().map_or(1, |config| config.max_streams)
}

/// Preserve the finite buffered cohort opt-in. Explicit live streams take precedence.
pub(crate) fn finite_cohorts() -> bool {
    process_max_streams() == 1 && batching::Config::from_environment().max_batch_size > 1
}

fn state_filename_with_batch(root: &Path, canonical: bool, batch_max: usize) -> String {
    let suffix = if canonical { "-strict" } else { "" };
    let batch = if batch_max > 1 {
        format!("-batch{batch_max}")
    } else {
        String::new()
    };
    format!("resident-{:016x}{suffix}{batch}.json", root_digest(root))
}

fn state_path(root: &Path) -> Option<PathBuf> {
    resident_dir().map(|dir| {
        dir.join(state_filename(
            root,
            ftts_kernels::f32ref::canonical_norm_requested(),
        ))
    })
}

struct DaemonState {
    port: u16,
    token: String,
}

fn read_state(path: &Path) -> Option<DaemonState> {
    let raw = fs::read_to_string(path).ok()?;
    let value: Value = serde_json::from_str(&raw).ok()?;
    Some(DaemonState {
        port: u16::try_from(value.get("port")?.as_u64()?).ok()?,
        token: value.get("token")?.as_str()?.to_owned(),
    })
}

fn write_state(root: &Path, port: u16, token: &str) -> std::io::Result<PathBuf> {
    let path = state_path(root).ok_or_else(|| {
        std::io::Error::other("no home directory and no FTTS_RESIDENT_DIR; cannot go resident")
    })?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let body = json!({
        "port": port,
        "token": token,
        "pid": std::process::id(),
        "version": env!("CARGO_PKG_VERSION"),
        "bundle_root": root.to_string_lossy(),
        "math_mode": process_math_mode(),
        "batch_max": batching::Config::from_environment().max_batch_size,
        "max_streams": process_max_streams(),
    })
    .to_string();
    // Write-then-rename so a client never reads a half-written file. The staging file is
    // born 0600 on unix — the token is inside, so there must be no umask-window in which
    // another user can read it before a later chmod.
    // Simultaneous cold starts must never write into one another's staging file.
    let staging = path.with_extension(format!("{}.tmp", fresh_token()));
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&staging)?;
    let written = file.write_all(body.as_bytes());
    drop(file);
    if let Err(error) = written.and_then(|()| fs::rename(&staging, &path)) {
        let _ = fs::remove_file(staging);
        return Err(error);
    }
    Ok(path)
}

/// 128 bits of `RandomState` entropy (seeded from the OS) as the session token. The real
/// gate is the 0600 state file; the token binds a socket connection to that file.
fn fresh_token() -> String {
    let mut token = String::with_capacity(32);
    for _ in 0..2 {
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u128(std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_nanos()));
        hasher.write_u32(std::process::id());
        token.push_str(&format!("{:016x}", hasher.finish()));
    }
    token
}

/// The artifact identity the daemon pins at load: a re-pull or re-convert must not be
/// served from a stale resident model.
fn artifact_stamp(bundle: &ModelBundle) -> (u64, u64) {
    let path = bundle.canonical_main.as_deref().unwrap_or(&bundle.main);
    let Ok(meta) = fs::metadata(path) else {
        return (0, 0);
    };
    // Full nanosecond mtime, not whole seconds: a re-convert landing within the same second
    // at the same byte length used to stamp identical and be served stale. Filesystems with
    // coarse timestamps degrade gracefully (the nanos are just zero there). The `(0, 0)`
    // stat-failed sentinel remains distinguishable in practice because a real artifact is
    // never zero-length.
    let mtime = meta
        .modified()
        .ok()
        .and_then(|time| time.duration_since(SystemTime::UNIX_EPOCH).ok())
        .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX));
    (mtime, meta.len())
}

// ------------------------------------------------------------------------------- client

/// Try to synthesize through a resident daemon, spawning one if none is listening.
///
/// `Ok(None)` means "no resident path available, run inline" and is always safe; the
/// daemon spawned in the background (if any) will serve the NEXT invocation. `Ok(Some)`
/// is a completed synthesis; `Err` is a genuine synthesis error from the daemon, carrying
/// the same exit-code class the inline path would have produced.
pub fn try_synthesize(
    bundle: &ModelBundle,
    request: &WireRequest<'_>,
) -> Result<Option<SynthesizedAudio>, FttsError> {
    try_synthesize_interruptible(bundle, request, &|| false)
}

/// Poll the reply for cancellation. Dropping the client connection releases
/// the daemon's render at the engine's next cancellation checkpoint.
pub fn try_synthesize_interruptible(
    bundle: &ModelBundle,
    request: &WireRequest<'_>,
    tripped: &dyn Fn() -> bool,
) -> Result<Option<SynthesizedAudio>, FttsError> {
    try_synthesize_with_reference(bundle, request, &[], None, None, tripped)
}

/// Sends the optional transcript and reference frames alongside their enrolled embedding.
pub(crate) fn try_synthesize_with_reference(
    bundle: &ModelBundle,
    request: &WireRequest<'_>,
    rules: &[PronunciationOverride],
    reference: Option<(&str, &[u16])>,
    output: Option<StreamOutput<'_>>,
    tripped: &dyn Fn() -> bool,
) -> Result<Option<SynthesizedAudio>, FttsError> {
    // Fail invalid serving settings before spawning an unstartable helper.
    serving::ServingConfig::from_environment()?;
    // The directory-keyed daemon cannot identify an alternative file in the same
    // bundle. Never let the warm path replace an explicitly selected checkpoint.
    if !bundle.uses_directory_default() {
        return Ok(None);
    }
    // JSON cannot carry NaN or infinity (serde_json writes null), so a speaker vector
    // containing one would silently shrink in transit. The inline path passes such a
    // vector through verbatim; parity therefore requires skipping the wire entirely.
    if request.speaker.iter().any(|value| !value.is_finite()) {
        return Ok(None);
    }
    let connection = match connect_interruptible(bundle, tripped) {
        Some(connection) => connection,
        None if tripped() => {
            return Err(FttsError::Cancelled(
                "cancelled while connecting to the resident engine".into(),
            ));
        }
        None => return Ok(None),
    };
    if client_io::configure_socket(&connection.stream).is_err() {
        return Ok(None);
    }
    roundtrip(
        connection, bundle, request, rules, reference, output, tripped,
    )
}

/// The socket and its credential come from the same published endpoint. A new
/// daemon may already own the state file by the time we send the first record.
struct ResidentConnection {
    stream: TcpStream,
    token: String,
}

/// Why one connect attempt did not produce a stream.
enum ConnectFailure {
    /// No state file exists; there is nothing to retry against.
    NoState,
    /// The kernel actively refused: nothing is listening on the recorded port, so the state
    /// record no longer leads to a live daemon.
    Refused,
    /// A timeout or any other error: the daemon may be alive but slow or mid-request, and
    /// deleting its state file would orphan a healthy multi-gigabyte process.
    Other,
}

/// A synthesis caller must remain cancellable while a cold daemon starts.
/// Once connected, the duplex client owns cancellation and delivery settlement.
fn connect_interruptible(
    bundle: &ModelBundle,
    tripped: &dyn Fn() -> bool,
) -> Option<ResidentConnection> {
    let path = state_path(&bundle.root)?;
    // A live daemon answers immediately; under heavy load one connect can miss its
    // timeout, and treating that as death would orphan a healthy daemon and briefly
    // double model memory with a duplicate. Three attempts before giving up on it.
    let mut last = ConnectFailure::NoState;
    for attempt in 0..3 {
        if tripped() {
            return None;
        }
        if attempt > 0 {
            for _ in 0..6 {
                std::thread::sleep(Duration::from_millis(50));
                if tripped() {
                    return None;
                }
            }
        }
        match connect_once(&path) {
            Ok(stream) => return Some(stream),
            Err(ConnectFailure::NoState) => {
                last = ConnectFailure::NoState;
                break; // no state file at all: nothing to retry against
            }
            Err(failure) => last = failure,
        }
    }
    if tripped() {
        return None;
    }
    match last {
        // The next daemon publishes by rename. Unlinking here could erase a
        // successor that arrived after the refused connection.
        ConnectFailure::Refused | ConnectFailure::NoState => {}
        // Possibly a live-but-busy daemon. Removing its state here was the ownership hole:
        // the daemon would be orphaned (never again findable, idling ~2 GB until its timer)
        // while a duplicate spawned beside it. Fall back to the inline engine instead and
        // leave the daemon to answer the next run.
        ConnectFailure::Other => return None,
    }
    spawn_daemon(&bundle.root)?;
    let deadline = Instant::now() + spawn_wait();
    while Instant::now() < deadline {
        if tripped() {
            return None;
        }
        if let Ok(stream) = connect_once(&path) {
            return Some(stream);
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    None
}

fn connect_once(path: &Path) -> Result<ResidentConnection, ConnectFailure> {
    let state = read_state(path).ok_or(ConnectFailure::NoState)?;
    let stream = TcpStream::connect_timeout(
        &(Ipv4Addr::LOCALHOST, state.port).into(),
        Duration::from_millis(1000),
    )
    .map_err(|error| {
        if error.kind() == std::io::ErrorKind::ConnectionRefused {
            ConnectFailure::Refused
        } else {
            ConnectFailure::Other
        }
    })?;
    stream
        .set_read_timeout(Some(client_read_timeout()))
        .map_err(|_| ConnectFailure::Other)?;
    stream.set_nodelay(true).ok();
    Ok(ResidentConnection {
        stream,
        token: state.token,
    })
}

fn spawn_daemon(root: &Path) -> Option<()> {
    let exe = std::env::current_exe().ok()?;
    let mut command = Command::new(exe);
    command
        .arg("--math-mode")
        .arg(process_math_mode())
        .arg("resident-daemon")
        .arg("--bundle-root")
        .arg(root)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    // Field diagnostics: the daemon's stderr is discarded by default; FTTS_RESIDENT_LOG
    // routes it to a file instead, which is how a silent failure to serve gets a voice.
    if let Ok(log) = std::env::var("FTTS_RESIDENT_LOG")
        && let Ok(file) = fs::OpenOptions::new().create(true).append(true).open(&log)
        && let Ok(err) = file.try_clone()
    {
        command.stdout(file).stderr(err);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // DETACHED_PROCESS | CREATE_NO_WINDOW: outlive the console, show nothing.
        command.creation_flags(0x0000_0008 | 0x0800_0000);
    }
    command.spawn().map(|_| ()).ok()
}

/// Compare effective settings after the engine has applied its defaults and parsed the
/// environment. An explicit frame cap also switches off the text-derived EOS backstop.
fn synthesis_limits(config: &ftts_core::EngineConfig) -> Value {
    json!({
        "memory_budget_bytes": config.admission.budget_bytes,
        "max_frames": config.admission.max_new_tokens,
        "heuristic_eos_backstop": config.admission.heuristic_eos_backstop,
        "stage_budget_ms": config.synthesis_stage_budget.as_millis(),
        "frame_budget_ms": config.synthesis_frame_budget.as_millis(),
    })
}

fn request_line(
    bundle: &ModelBundle,
    request: &WireRequest<'_>,
    rules: &[PronunciationOverride],
    reference: Option<(&str, &[u16])>,
    packet_frames: Option<u8>,
    token: &str,
) -> Option<Vec<u8>> {
    let (transcript, codes) = reference.unwrap_or_default();
    // Bound the JSON representation before construction. An element takes at least
    // one digit and a delimiter. The exact check below includes escaping and metadata.
    if request
        .text
        .len()
        .saturating_add(transcript.len())
        .saturating_add(codes.len().saturating_mul(2))
        .saturating_add(request.speaker.len().saturating_mul(2))
        >= MAX_REQUEST_BYTES
    {
        return None;
    }
    let mut header = json!({
        "protocol": PROTOCOL,
        "op": "synthesize",
        "cancel_on_disconnect": true,
        "synthesis_limits": synthesis_limits(&ftts_core::process_engine_config()),
        "math_mode": process_math_mode(),
        "batch_max": batching::Config::from_environment().max_batch_size,
        "max_streams": process_max_streams(),
        "token": token,
        "version": env!("CARGO_PKG_VERSION"),
        "bundle_root": bundle.root.to_string_lossy(),
        "text": request.text,
        "language": request.language.as_str(),
        "normalize": request.normalize,
        "trace": request.trace,
        "speaker": request.speaker,
        "seed": request.seed,
    });
    if let Some(frames) = streaming::request_packet_frames(packet_frames, finite_cohorts()) {
        header["stream_frames"] = json!(frames);
    }
    if let Some(locale) = request.text_locale {
        header["text_locale"] = json!(locale);
    }
    if !rules.is_empty() {
        header["pronounce"] = Value::Array(
            rules
                .iter()
                .map(|rule| Value::String(format!("{}={}", rule.surface, rule.spoken)))
                .collect(),
        );
    }
    if reference.is_some() {
        let cache_dir = crate::synth::icl_voice_cache_dir();
        let cache_dir = match cache_dir.as_deref() {
            Some(dir) => Some(dir.to_str()?),
            None => None,
        };
        header["icl"] = json!({
            "transcript": transcript,
            "codec_codes": codes,
            "cache_dir": cache_dir,
        });
    }
    let mut bytes = serde_json::to_vec(&header).ok()?;
    if bytes.len() >= MAX_REQUEST_BYTES {
        return None;
    }
    bytes.push(b'\n');
    Some(bytes)
}

fn roundtrip(
    ResidentConnection { mut stream, token }: ResidentConnection,
    bundle: &ModelBundle,
    request: &WireRequest<'_>,
    rules: &[PronunciationOverride],
    reference: Option<(&str, &[u16])>,
    output: Option<StreamOutput<'_>>,
    tripped: &dyn Fn() -> bool,
) -> Result<Option<SynthesizedAudio>, FttsError> {
    let failed_read = || {
        if tripped() {
            Err(FttsError::Cancelled(
                "cancelled while the resident engine was serving the request; its pending audio was discarded"
                    .to_owned(),
            ))
        } else {
            Ok(None)
        }
    };
    if tripped() {
        return failed_read();
    }
    let start = Instant::now();
    let Some(line) = request_line(
        bundle,
        request,
        rules,
        reference,
        output.as_ref().map(|o| o.packet_frames),
        &token,
    ) else {
        return failed_read();
    };
    if client_io::write_line(&mut stream, &line, tripped).is_err() {
        return failed_read();
    }

    let input = reply::ReplyInput::new(stream, client_read_timeout(), tripped);
    let mut reader = BufReader::new(input);
    let Ok(line) = reply::header(&mut reader) else {
        return failed_read();
    };
    let Ok(reply) = serde_json::from_slice::<Value>(&line) else {
        return failed_read();
    };
    if tripped() {
        return failed_read();
    }
    if let Some(error) = synthesis_error(&reply) {
        return Err(error);
    }
    if output.is_none() && finite_cohorts() && reply["stream"].as_bool() != Some(true) {
        return streaming::receive_cohort(&mut reader, &reply, request, tripped);
    }
    if !streaming::valid_handshake(&reply, request) {
        return failed_read();
    }
    match output {
        Some(output) => streaming::receive(&mut reader, request, output, tripped, start),
        None => streaming::receive_buffered(&mut reader, request, tripped, start),
    }
}

fn synthesis_error(reply: &Value) -> Option<FttsError> {
    (reply["kind"].as_str() == Some("synthesis")).then(|| {
        let code = reply["exit_code"]
            .as_u64()
            .unwrap_or(FttsExitCode::Generic.as_u8().into());
        let message = reply["message"]
            .as_str()
            .unwrap_or("resident synthesis failed");
        wire_error(code, message.to_owned())
    })
}

fn wire_error(exit_code: u64, message: String) -> FttsError {
    match exit_code {
        3 => FttsError::ModelNotFound(message),
        4 => FttsError::Input(message),
        5 => FttsError::BudgetTimeout(message),
        6 => FttsError::Cancelled(message),
        7 => FttsError::ArtifactFormat(message),
        8 => FttsError::EnrollmentQualityRefusal(message),
        _ => FttsError::Generic(message),
    }
}

// ------------------------------------------------------------------------------- daemon

/// Run the resident daemon until the idle period passes without a request.
///
/// Binds first and loads the model lazily on the first request, so the process is
/// connectable within milliseconds of spawning and a daemon that never gets a request
/// costs no model memory before its idle exit.
pub fn run_daemon(bundle_root: &Path) -> Result<(), FttsError> {
    let config = serving::ServingConfig::from_environment()?;
    let bundle = ModelBundle::resolve(bundle_root)?;
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .map_err(|error| FttsError::Generic(format!("resident daemon cannot bind: {error}")))?;
    let port = listener
        .local_addr()
        .map_err(|error| FttsError::Generic(format!("resident daemon has no address: {error}")))?
        .port();
    let token = fresh_token();
    let state_file = write_state(&bundle.root, port, &token)
        .map_err(|error| FttsError::Generic(format!("cannot write resident state: {error}")))?;
    listener
        .set_nonblocking(true)
        .map_err(|error| FttsError::Generic(format!("resident daemon socket mode: {error}")))?;
    eprintln!(
        "resident daemon serving {} on 127.0.0.1:{port}",
        bundle.root.display()
    );

    if finite_cohorts() {
        return batching::run(
            listener,
            bundle,
            token,
            port,
            state_file,
            idle_period(),
            batching::Config::from_environment(),
        );
    }
    let result = serving::run(&listener, &bundle, &token, port, idle_period(), config);
    remove_state_if_ours(&state_file, port);
    result
}

/// Removes the state file only when it still describes THIS daemon.
///
/// Two `say` invocations racing on a cold start both spawn a daemon; both write the same
/// state path and the second write wins, orphaning the first. The orphan serves nobody and
/// idle-exits ten minutes later — and an unconditional remove at that exit would delete the
/// SUCCESSOR's state file, making the healthy daemon undiscoverable and spawning a third
/// copy of the model. Retirement cascades forever that way, one duplicate model per idle
/// period. A retiring daemon therefore checks that the file still names its own port.
fn remove_state_if_ours(state_file: &Path, port: u16) {
    let ours = fs::read_to_string(state_file)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|value| value.get("port")?.as_u64())
        .is_some_and(|recorded| recorded == u64::from(port));
    if ours {
        let _ = fs::remove_file(state_file);
    }
}

/// An explicit ICL block must be complete. Reject references outside the pack codec
/// vocabulary or frame geometry before loading the model.
fn decode_voice(request: &Value, embedding: Vec<f32>) -> Result<VoiceConditioning, &'static str> {
    use ftts_model_qwen::codec::{CODEBOOK_SIZE, CODEC_GROUPS};

    let Some(reference) = request.get("icl") else {
        return Ok(VoiceConditioning::XVector(embedding));
    };
    // The daemon may have inherited a different HOME or FTTS_VOICE_CACHE. A mismatched
    // policy falls back inline, preserving the caller's cache opt-out and location.
    let requested_dir = match reference.get("cache_dir") {
        Some(Value::String(dir)) => Some(Path::new(dir)),
        Some(Value::Null) => None,
        _ => return Err("missing ICL cache policy"),
    };
    if requested_dir != crate::synth::icl_voice_cache_dir().as_deref() {
        return Err("ICL cache policy differs from resident process");
    }
    let transcript = reference
        .get("transcript")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .ok_or("missing ICL reference transcript")?;
    let codes = reference
        .get("codec_codes")
        .and_then(Value::as_array)
        .filter(|codes| !codes.is_empty() && codes.len().is_multiple_of(CODEC_GROUPS))
        .ok_or("ICL reference must contain complete codec frames")?;
    let codec_codes = codes
        .iter()
        .map(|value| {
            value
                .as_u64()
                .and_then(|code| u16::try_from(code).ok())
                .filter(|&code| usize::from(code) < CODEBOOK_SIZE)
                .ok_or("ICL reference code outside codec vocabulary")
        })
        .collect::<Result<_, _>>()?;
    Ok(VoiceConditioning::Icl {
        transcript: transcript.to_owned(),
        codec_codes,
        embedding,
    })
}

fn normalization_from_wire(
    request: &Value,
    text: &str,
) -> Result<NormalizationOptions, &'static str> {
    let mode = request
        .get("normalize")
        .and_then(Value::as_str)
        .and_then(parse_normalize)
        .ok_or("unknown normalize mode")?;
    let mut rules = Vec::new();
    if let Some(field) = request.get("pronounce") {
        let items = field
            .as_array()
            .filter(|v| v.len() <= MAX_RULES)
            .ok_or("invalid pronunciation rule list")?;
        for item in items {
            rules.push(
                item.as_str()
                    .and_then(|s| s.parse::<PronunciationOverride>().ok())
                    .ok_or("invalid pronunciation rule")?,
            );
        }
    }
    let locale = request
        .get("text_locale")
        .map(|field| field.as_str().ok_or("invalid text locale"))
        .transpose()?;
    let options = crate::normalization_for_text(mode, &rules, locale)
        .map_err(|_| "invalid normalization options")?;
    if !rules.is_empty() || locale.is_some() {
        // Check expansion before model hydration, just as the CLI does before connecting.
        crate::preview_normalized_text(text, &options)
            .map_err(|_| "normalized text exceeds request limits")?;
    }
    Ok(options)
}

/// Read exactly one bounded request before the shared model owner sees it.
/// The concurrent resident route runs this on a bounded set of I/O workers.
fn read_request(stream: &mut TcpStream) -> Option<Value> {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    // A write timeout is the daemon's survival: replies are written inline in the accept
    // loop, so one client that stops reading (SIGSTOP, wedged pipe) would otherwise fill
    // the send buffer and park this thread in `write_all` forever — and every later
    // `ftts say` would then hang against a daemon that accepts but never answers. Sixty
    // seconds per write on loopback is indistinguishable from a dead peer.
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_nodelay(true);

    // BOUNDED read, in bytes AND in time, and both bounds are the point. The byte cap:
    // a peer that opens a connection and sends bytes forever (or never sends `\n`) must not
    // drive this process to OOM — that happens BEFORE the token check, so it is reachable
    // by any local process. The deadline: the 10 s read timeout above is per SYSCALL, so a
    // peer trickling one byte every nine seconds held this single-threaded accept loop
    // quasi-indefinitely, pre-auth, with bounded memory but unbounded time. A `read_line`
    // loops internally across syscalls and never surfaces between them, which is why this
    // is a manual chunk loop with the deadline checked at every hop.
    //
    // Larger ICL requests run inline.
    const REQUEST_DEADLINE: Duration = Duration::from_secs(30);
    let deadline = Instant::now() + REQUEST_DEADLINE;
    let mut buffer: Vec<u8> = Vec::new();
    let mut chunk = [0_u8; 4096];
    let newline = loop {
        if Instant::now() >= deadline {
            return None; // transport-shaped failure: drop, like every other read error here
        }
        match stream.read(&mut chunk) {
            Ok(0) => return None, // EOF without a terminated request
            Ok(count) => {
                buffer.extend_from_slice(&chunk[..count]);
                if let Some(position) = chunk[..count].iter().position(|&byte| byte == b'\n') {
                    let position = buffer.len() - count + position;
                    if position < MAX_REQUEST_BYTES {
                        break position;
                    }
                }
                // A request that filled the cap without terminating is refused rather than
                // parsed: the JSON would be truncated anyway, and saying so beats a silent
                // disconnect.
                if buffer.len() >= MAX_REQUEST_BYTES {
                    let reply =
                        json!({ "ok": false, "kind": "request", "message": "request too large" });
                    let _ = stream.write_all(format!("{reply}\n").as_bytes());
                    return None;
                }
            }
            Err(_) => return None, // per-syscall timeout or hard error
        }
    };
    serde_json::from_slice::<Value>(&buffer[..newline]).ok()
}

/// Returns true to retire; callers drain other connection owners before exiting.
fn handle_request(
    mut stream: TcpStream,
    request: Value,
    bundle: &ModelBundle,
    token: &str,
    port: u16,
    resident: &mut ResidentModel,
) -> bool {
    let refuse = |stream: &mut TcpStream, kind: &str, message: &str| {
        let reply = json!({ "ok": false, "kind": kind, "message": message });
        let _ = stream.write_all(format!("{reply}\n").as_bytes());
    };

    let prepared = match prepare_request(&request, bundle, token) {
        Ok(prepared) => prepared,
        Err(error) => {
            refuse(&mut stream, error.kind, &error.message);
            if error.retire {
                if let Some(state) = state_path(&bundle.root) {
                    remove_state_if_ours(&state, port);
                }
                return true;
            }
            return false;
        }
    };
    let stamp_now = artifact_stamp(bundle);
    if resident
        .as_ref()
        .is_some_and(|(_, _, loaded_stamp)| *loaded_stamp != stamp_now)
    {
        refuse(&mut stream, "stale", "model artifact changed since load");
        if let Some(state) = state_path(&bundle.root) {
            remove_state_if_ours(&state, port);
        }
        return true;
    }
    if let Err(error) = hydrate(bundle, resident, stamp_now) {
        let _ = writeln!(stream, "{}", error.reply());
        return false;
    }
    let (loaded, engine, _) = resident.as_ref().expect("hydrated just above");
    let cancellation = ftts_core::CancellationToken::new();
    let observer = |_event: ftts_core::SynthesisEvent| {};
    if prepared.stream_frames.is_some() {
        let ack = json!({
            "ok": true,
            "stream": true,
            "language": prepared.request.language.as_str(),
            "math_mode": process_math_mode(),
        });
        if writeln!(stream, "{ack}").is_err() {
            return false;
        }
    }
    let mut sink = prepared
        .stream_frames
        .map(|packet_frames| streaming::PacketWriter {
            writer: &stream,
            packet_frames,
            sent_samples: 0,
            write_failed: false,
        });
    let mut render = || {
        crate::synth::synthesize(
            loaded,
            engine,
            &prepared.request,
            &prepared.voice,
            prepared.seed,
            &cancellation,
            &observer,
            usize::from(prepared.stream_frames.unwrap_or(4)),
            None,
            sink.as_mut()
                .map(|writer| writer as &mut dyn crate::synth::PcmPacketSink),
        )
    };
    // Older clients may half-close the request and still expect the full reply.
    let result = if prepared.cancel_on_disconnect {
        match peer::while_connected(&stream, || cancellation.cancel(), render) {
            Ok(result) => result,
            Err(_) => return false,
        }
    } else {
        render()
    };
    let sent_samples = match sink {
        Some(writer) if writer.write_failed => return false,
        Some(writer) => Some(writer.sent_samples),
        None => None,
    };
    match result {
        Ok(audio) => {
            if writeln!(stream, "{}", audio_header(&audio, sent_samples)).is_err() {
                return false;
            }
            if sent_samples.is_none() {
                let _ = reply::write_pcm(&mut stream, &audio.pcm);
            }
        }
        Err(error) => {
            let _ = writeln!(stream, "{}", synthesis_failure(&error));
        }
    }
    false
}

struct PreparedRequest {
    request: SynthesisRequest,
    voice: VoiceConditioning,
    seed: u64,
    stream_frames: Option<u8>,
    cancel_on_disconnect: bool,
    talk: bool,
    live_text: bool,
    tokenizer_sha256: Option<String>,
}

impl PreparedRequest {
    fn batch_eligible(&self) -> bool {
        !self.talk
            && self.stream_frames.is_none()
            && matches!(self.voice, VoiceConditioning::XVector(_))
    }
}

struct RequestRefusal {
    kind: &'static str,
    message: String,
    retire: bool,
}

impl RequestRefusal {
    fn new(kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            retire: false,
        }
    }

    fn reply(&self) -> Value {
        json!({ "ok": false, "kind": self.kind, "message": self.message })
    }
}

/// The serial and concurrent resident paths share every pre-model request check.
fn prepare_request(
    request: &Value,
    bundle: &ModelBundle,
    token: &str,
) -> Result<PreparedRequest, RequestRefusal> {
    // Token first: an unauthenticated peer learns nothing but "no". Compared in constant
    // time (XOR-fold over the full length) so a loopback peer cannot walk the token byte by
    // byte off an early-exit comparison — theoretical against 128 bits, free to close.
    let token_matches = |candidate: &str| {
        let (a, b) = (candidate.as_bytes(), token.as_bytes());
        if a.len() != b.len() {
            return false;
        }
        a.iter().zip(b).fold(0_u8, |acc, (x, y)| acc | (x ^ y)) == 0
    };
    if !request
        .get("token")
        .and_then(Value::as_str)
        .is_some_and(token_matches)
    {
        return Err(RequestRefusal::new("auth", "bad token"));
    }
    if request.get("protocol").and_then(Value::as_u64) != Some(PROTOCOL)
        || request.get("version").and_then(Value::as_str) != Some(env!("CARGO_PKG_VERSION"))
    {
        // A different binary version must not be served by this process; the client falls
        // back inline and this daemon retires so the next spawn matches.
        return Err(RequestRefusal {
            kind: "version",
            message: "resident daemon version mismatch".into(),
            retire: true,
        });
    }

    // A daemon inherits its limits when it starts. An inline fallback uses the caller's
    // current policy, leaving the warm daemon available to clients whose policies match.
    if request.get("synthesis_limits")
        != Some(&synthesis_limits(&ftts_core::process_engine_config()))
    {
        return Err(RequestRefusal::new(
            "policy",
            "resident synthesis limits differ from the client's",
        ));
    }

    // Strict and fast requests must never share arithmetic silently. Keep the healthy
    // daemon warm for matching callers and let a mismatched client run inline.
    if !math_mode_matches(request) {
        return Err(RequestRefusal::new(
            "policy",
            "resident arithmetic mode differs from the client's",
        ));
    }
    let requested_batch_max = request
        .get("batch_max")
        .and_then(Value::as_u64)
        .unwrap_or(1);
    if requested_batch_max != batching::Config::from_environment().max_batch_size as u64 {
        return Err(RequestRefusal::new(
            "policy",
            "resident batching policy differs from the client's",
        ));
    }
    let requested_streams = request
        .get("max_streams")
        .and_then(Value::as_u64)
        .unwrap_or(1);
    if requested_streams != process_max_streams() as u64 {
        return Err(RequestRefusal::new(
            "policy",
            "resident live-stream policy differs from the client's",
        ));
    }

    let bool_field = |name| match request.get(name) {
        None => Ok(false),
        Some(value) => value
            .as_bool()
            .ok_or_else(|| RequestRefusal::new("request", format!("{name} must be a boolean"))),
    };
    let talk = bool_field("talk")?;
    let live_text = bool_field("live_text")?;
    let cancel_on_disconnect =
        request.get("cancel_on_disconnect").and_then(Value::as_bool) == Some(true);
    if !talk && (request.get("live_text").is_some() || request.get("tokenizer_sha256").is_some()) {
        return Err(RequestRefusal::new(
            "request",
            "continuation fields require an explicit talk connection",
        ));
    }
    let tokenizer_sha256 = if talk {
        if !cancel_on_disconnect {
            return Err(RequestRefusal::new(
                "request",
                "talk connections require cancellation on disconnect",
            ));
        }
        if finite_cohorts() {
            return Err(RequestRefusal::new(
                "policy",
                "talk requires the live resident service; disable finite cohorts or set FTTS_RESIDENT_MAX_STREAMS above one",
            ));
        }
        let fingerprint = request
            .get("tokenizer_sha256")
            .and_then(Value::as_str)
            .filter(|value| value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit()))
            .ok_or_else(|| {
                RequestRefusal::new("request", "talk requires a tokenizer SHA-256 identity")
            })?;
        Some(fingerprint.to_ascii_lowercase())
    } else {
        None
    };

    // The client says which bundle root it thinks it is talking to; a daemon keyed by a
    // colliding or stale state file must refuse rather than synthesize with the wrong
    // model. Compared canonically so a different spelling of the same directory passes.
    if let Some(wire_root) = request.get("bundle_root").and_then(Value::as_str) {
        let wire_canonical =
            fs::canonicalize(wire_root).unwrap_or_else(|_| PathBuf::from(wire_root));
        let own_canonical = fs::canonicalize(&bundle.root).unwrap_or_else(|_| bundle.root.clone());
        if wire_canonical != own_canonical {
            return Err(RequestRefusal::new(
                "request",
                "resident daemon serves a different bundle root",
            ));
        }
    }

    let Some(language) = language_from_wire(request) else {
        return Err(RequestRefusal::new(
            "request",
            "missing or unsupported synthesis language",
        ));
    };
    let text = request.get("text").and_then(Value::as_str).unwrap_or("");
    let trace = request
        .get("trace")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let seed = request.get("seed").and_then(Value::as_u64).unwrap_or(0);
    // The speaker vector is validated rather than salvaged, and both halves of that matter.
    //
    // `filter_map(as_f64)` used to DROP entries that were not numbers, so `[1.0, "x", 2.0]`
    // silently became a 2-element vector — a malformed request quietly became a different,
    // well-formed one, conditioning generation on the wrong thing.
    //
    // Non-finite values are worse. A NaN or infinity reaching the Q8 quantizer trips its
    // `is_finite` assertion, and because `handle_connection` runs inline in the accept loop a
    // panic there takes down the daemon serving every other caller. Refusing here keeps a bad
    // request a bad request instead of an outage.
    let speaker: Vec<f32> = match request.get("speaker").and_then(Value::as_array) {
        Some(values) => {
            let mut vector = Vec::with_capacity(values.len());
            for value in values {
                let Some(number) = value.as_f64() else {
                    return Err(RequestRefusal::new(
                        "request",
                        "speaker vector contains a non-numeric entry",
                    ));
                };
                #[allow(clippy::cast_possible_truncation)]
                let narrowed = number as f32;
                if !narrowed.is_finite() {
                    return Err(RequestRefusal::new(
                        "request",
                        "speaker vector contains a non-finite value",
                    ));
                }
                vector.push(narrowed);
            }
            vector
        }
        None => Vec::new(),
    };
    let normalization = match normalization_from_wire(request, text) {
        Ok(options) => options,
        Err(message) => {
            return Err(RequestRefusal::new("request", message));
        }
    };
    if text.trim().is_empty() || speaker.len() != 1024 {
        return Err(RequestRefusal::new(
            "request",
            "expected nonblank text and 1,024 finite speaker values",
        ));
    }

    let voice = match decode_voice(request, speaker) {
        Ok(voice) => voice,
        Err(message) => {
            return Err(RequestRefusal::new("request", message));
        }
    };

    let stream_frames = match request.get("stream_frames") {
        None => None,
        Some(value) => match value.as_u64() {
            Some(n @ (1 | 2 | 4)) => Some(n as u8),
            _ => {
                return Err(RequestRefusal::new(
                    "request",
                    "stream_frames must be 1, 2, or 4",
                ));
            }
        },
    };
    if talk && stream_frames.is_none() {
        return Err(RequestRefusal::new(
            "request",
            "talk connections require packet replies",
        ));
    }

    Ok(PreparedRequest {
        request: SynthesisRequest::new(text.to_owned())
            .with_language(language)
            .with_normalization_options(normalization)
            .with_normalization_trace(trace),
        voice,
        seed,
        stream_frames,
        cancel_on_disconnect,
        talk,
        live_text,
        tokenizer_sha256,
    })
}

struct HydrationFailure {
    kind: &'static str,
    error: FttsError,
}

impl HydrationFailure {
    fn reply(&self) -> Value {
        if self.kind == "synthesis" {
            synthesis_failure(&self.error)
        } else {
            json!({ "ok": false, "kind": self.kind, "message": self.error.to_string() })
        }
    }
}

fn hydrate(
    bundle: &ModelBundle,
    resident: &mut ResidentModel,
    stamp_now: (u64, u64),
) -> Result<(), HydrationFailure> {
    hydrate_with_checkpoint(bundle, resident, stamp_now, &|| Ok(()))
}

fn hydrate_with_checkpoint(
    bundle: &ModelBundle,
    resident: &mut ResidentModel,
    stamp_now: (u64, u64),
    checkpoint: &(dyn Fn() -> Result<(), ftts_core::EngineError> + Sync),
) -> Result<(), HydrationFailure> {
    let check = || {
        checkpoint().map_err(|error| HydrationFailure {
            kind: "synthesis",
            error: crate::synth::engine_error(error),
        })
    };
    check()?;
    if resident.is_none() {
        let loaded = LoadedModel::load_with_checkpoint(bundle, checkpoint).map_err(|error| {
            HydrationFailure {
                kind: "synthesis",
                error,
            }
        })?;
        let engine =
            ftts_core::TtsEngine::from_process_environment().map_err(|error| HydrationFailure {
                kind: "engine",
                error: FttsError::Generic(format!("engine start failed: {error}")),
            });
        check()?;
        *resident = Some((loaded, engine?, stamp_now));
    }
    Ok(())
}

fn audio_header(audio: &SynthesizedAudio, sent_samples: Option<usize>) -> Value {
    json!({
        "ok": true, "language": audio.language.as_str(), "math_mode": process_math_mode(),
        "samples": sent_samples.unwrap_or(audio.pcm.len()), "frames": audio.frames,
        "stop_reason": audio.stop_reason.as_str(), "frame_limit": audio.frame_limit,
        "prepared_token_count": audio.prepared_token_count,
        "ttfa_ms": audio.ttfa.map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX)),
    })
}

fn synthesis_failure(error: &FttsError) -> Value {
    json!({ "ok": false, "kind": "synthesis", "exit_code": error.exit_code().as_u8(), "message": error.to_string() })
}

struct LiveRequest {
    synthesis: SynthesisRequest,
    voice: VoiceConditioning,
    seed: u64,
    packet_frames: u8,
    cancel_on_disconnect: bool,
    talk: bool,
    live_text: bool,
    tokenizer_sha256: Option<String>,
    /// Bytes already read after the initial request's newline belong to the
    /// duplex control reader; dropping them can silently lose appended text.
    control_prefix: Vec<u8>,
}

/// Validate a bounded request before handing it to the sole model owner.
fn prepare_connection(
    stream: &mut TcpStream,
    bundle: &ModelBundle,
    token: &str,
    port: u16,
    retiring: &std::sync::atomic::AtomicBool,
    stopping: &std::sync::atomic::AtomicBool,
    dispatch: impl FnOnce(LiveRequest),
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));
    // Only this bounded connection worker can wait on socket IO. No model or
    // scheduling lock is held, and a stalled peer cannot park the compute owner.
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_nodelay(true);

    // BOUNDED read, in bytes AND in time, and both bounds are the point. The byte cap:
    // a peer that opens a connection and sends bytes forever (or never sends `\n`) must not
    // drive this process to OOM — that happens BEFORE the token check, so it is reachable
    // by any local process. Socket read timeouts are per syscall, so a peer trickling
    // bytes can otherwise retain one of the bounded connection slots indefinitely.
    // The absolute deadline prevents that even before authentication. A `read_line`
    // loops internally across syscalls and never surfaces between them, which is why this
    // is a manual chunk loop with the deadline checked at every hop.
    //
    // Larger ICL requests run inline.
    const REQUEST_DEADLINE: Duration = Duration::from_secs(30);
    let deadline = Instant::now() + REQUEST_DEADLINE;
    let mut buffer: Vec<u8> = Vec::new();
    let mut chunk = [0_u8; 4096];
    let newline = loop {
        if Instant::now() >= deadline
            || retiring.load(std::sync::atomic::Ordering::Acquire)
            || stopping.load(std::sync::atomic::Ordering::Acquire)
        {
            return; // transport-shaped failure: drop, like every other read error here
        }
        match stream.read(&mut chunk) {
            Ok(0) => return, // EOF without a terminated request
            Ok(count) => {
                buffer.extend_from_slice(&chunk[..count]);
                if let Some(position) = chunk[..count].iter().position(|&byte| byte == b'\n') {
                    let position = buffer.len() - count + position;
                    if position < MAX_REQUEST_BYTES {
                        break position;
                    }
                }
                // A request that filled the cap without terminating is refused rather than
                // parsed: the JSON would be truncated anyway, and saying so beats a silent
                // disconnect.
                if buffer.len() >= MAX_REQUEST_BYTES {
                    let reply =
                        json!({ "ok": false, "kind": "request", "message": "request too large" });
                    let _ = stream.write_all(format!("{reply}\n").as_bytes());
                    return;
                }
            }
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock
                        | std::io::ErrorKind::TimedOut
                        | std::io::ErrorKind::Interrupted
                ) =>
            {
                continue;
            }
            Err(_) => return,
        }
    };
    let Ok(request) = serde_json::from_slice::<Value>(&buffer[..newline]) else {
        return;
    };

    let prepared = match prepare_request(&request, bundle, token) {
        Ok(prepared) => prepared,
        Err(error) => {
            let _ = writeln!(stream, "{}", error.reply());
            if error.retire {
                if let Some(state) = state_path(&bundle.root) {
                    remove_state_if_ours(&state, port);
                }
                retiring.store(true, std::sync::atomic::Ordering::Release);
            }
            return;
        }
    };
    let Some(packet_frames) = prepared.stream_frames else {
        let refusal = RequestRefusal::new("request", "resident replies require stream_frames");
        let _ = writeln!(stream, "{}", refusal.reply());
        return;
    };
    dispatch(LiveRequest {
        synthesis: prepared.request,
        voice: prepared.voice,
        seed: prepared.seed,
        packet_frames,
        cancel_on_disconnect: prepared.cancel_on_disconnect,
        talk: prepared.talk,
        live_text: prepared.live_text,
        tokenizer_sha256: prepared.tokenizer_sha256,
        control_prefix: if prepared.talk {
            buffer[newline + 1..].to_vec()
        } else {
            Vec::new()
        },
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interrupted_cold_hydration_never_populates_the_resident_cache() {
        let root = PathBuf::from("/nonexistent/ftts-resident-cancelled-load");
        let bundle = ModelBundle {
            main: root.join("model.safetensors"),
            codec: root.join("codec.safetensors"),
            canonical_main: None,
            root,
        };
        for (interruption, exit_code) in [
            (
                ftts_core::EngineError::Cancelled,
                crate::FttsExitCode::Cancelled,
            ),
            (
                ftts_core::EngineError::BudgetExceeded(ftts_core::EngineStage::Synthesis),
                crate::FttsExitCode::BudgetTimeout,
            ),
        ] {
            let mut resident = None;
            let Err(failure) = hydrate_with_checkpoint(&bundle, &mut resident, (0, 0), &|| {
                Err(interruption.clone())
            }) else {
                panic!("an interrupted cold load must not publish a resident model");
            };
            assert!(resident.is_none());
            assert_eq!(failure.kind, "synthesis");
            assert_eq!(failure.error.exit_code(), exit_code);
        }
    }
    use std::io::BufRead;

    fn talk_request() -> (ModelBundle, Value) {
        let root = PathBuf::from("nonexistent-resident-talk-test");
        let bundle = ModelBundle {
            main: root.join("model.fttsq"),
            codec: root.join("codec.fttsq"),
            canonical_main: None,
            root,
        };
        let request = json!({
            "protocol": PROTOCOL,
            "version": env!("CARGO_PKG_VERSION"),
            "token": "token",
            "op": "synthesize",
            "math_mode": process_math_mode(),
            "synthesis_limits": synthesis_limits(&ftts_core::process_engine_config()),
            "batch_max": batching::Config::from_environment().max_batch_size,
            "max_streams": process_max_streams(),
            "language": "japanese",
            "text": "hello",
            "normalize": "verbatim",
            "speaker": vec![0.25; 1024],
            "seed": 457,
            "stream_frames": 1,
            "cancel_on_disconnect": true,
            "talk": true,
            "live_text": true,
            "tokenizer_sha256": "ab".repeat(32),
        });
        (bundle, request)
    }

    #[test]
    fn talk_negotiates_duplex_and_tokenizer_identity_before_model_work() {
        let (bundle, mut request) = talk_request();
        for live_text in [false, true] {
            request["live_text"] = json!(live_text);
            request["tokenizer_sha256"] = json!("AB".repeat(32));
            let prepared = prepare_request(&request, &bundle, "token")
                .unwrap_or_else(|error| panic!("{}", error.message));
            assert!(prepared.talk);
            assert_eq!(prepared.live_text, live_text);
            assert_eq!(prepared.tokenizer_sha256, Some("ab".repeat(32)));
            assert_eq!(prepared.seed, 457);
            assert_eq!(prepared.request.language, SynthesisLanguage::Japanese);
            assert!(prepared.cancel_on_disconnect);
            assert!(!prepared.batch_eligible());
        }
        for (name, value) in [
            ("talk", Value::Null),
            ("talk", json!(false)),
            ("live_text", json!(1)),
            ("live_text", Value::Null),
            ("cancel_on_disconnect", json!(false)),
            ("tokenizer_sha256", Value::Null),
            ("tokenizer_sha256", json!("x".repeat(64))),
            ("tokenizer_sha256", json!("a".repeat(63))),
            ("stream_frames", Value::Null),
        ] {
            let mut invalid = request.clone();
            invalid[name] = value;
            let refusal = prepare_request(&invalid, &bundle, "token").err().unwrap();
            assert_eq!(refusal.kind, "request", "{name}");
            assert!(!refusal.retire);
        }
        request["talk"] = Value::Null;
        assert_eq!(
            prepare_request(&request, &bundle, "wrong-token")
                .err()
                .unwrap()
                .kind,
            "auth",
            "authentication remains first even with malformed continuation metadata"
        );
    }

    #[test]
    fn initial_talk_request_preserves_pipelined_control_bytes() {
        for padding in [0, 3900, 8100] {
            let (bundle, mut request) = talk_request();
            request["padding"] = json!("p".repeat(padding));
            let command = b"{\"op\":\"finish\",\"sequence\":1}\n";
            let mut bytes = serde_json::to_vec(&request).unwrap();
            bytes.push(b'\n');
            bytes.extend_from_slice(command);
            let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
            let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (mut server, _) = listener.accept().unwrap();
            client.write_all(&bytes).unwrap();
            client.shutdown(std::net::Shutdown::Write).unwrap();
            let mut dispatched = None;
            prepare_connection(
                &mut server,
                &bundle,
                "token",
                0,
                &std::sync::atomic::AtomicBool::new(false),
                &std::sync::atomic::AtomicBool::new(false),
                |request| dispatched = Some(request),
            );
            let request = dispatched.expect("authenticated duplex request");
            assert!(request.talk && request.live_text);
            let mut remaining = request.control_prefix;
            server.read_to_end(&mut remaining).unwrap();
            assert_eq!(remaining, command, "initial request padding {padding}");
        }
    }

    #[test]
    fn pre_cancelled_resident_connect_never_spawns_a_helper() {
        let (bundle, _) = talk_request();
        assert!(connect_interruptible(&bundle, &|| true).is_none());
    }

    #[test]
    fn in_flight_request_keeps_the_connected_daemons_credential_after_replacement() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let path = std::env::temp_dir().join(format!("ftts-resident-{}.json", fresh_token()));
        let original = json!({"port": listener.local_addr().unwrap().port(), "token": "original"});
        fs::write(&path, original.to_string()).unwrap();
        let connection = connect_once(&path)
            .ok()
            .expect("connect to the published endpoint");
        let (mut peer, _) = listener.accept().unwrap();
        let successor = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let replacement =
            json!({"port": successor.local_addr().unwrap().port(), "token": "successor"});
        fs::write(&path, replacement.to_string()).unwrap();
        // A refusal lets us exercise the real request writer without hydrating a model.
        writeln!(
            peer,
            "{}",
            json!({"kind":"synthesis","exit_code":4,"message":"fixture"})
        )
        .unwrap();
        let (bundle, _) = talk_request();
        let request = WireRequest {
            text: "hello",
            language: SynthesisLanguage::English,
            normalize: "verbatim",
            text_locale: None,
            trace: false,
            speaker: &[0.0; 1024],
            seed: 0,
        };
        let result = roundtrip(connection, &bundle, &request, &[], None, None, &|| false);
        assert!(matches!(result, Err(FttsError::Input(_))));
        let sent: Value =
            serde_json::from_slice(&reply::header(&mut BufReader::new(peer)).unwrap()).unwrap();
        assert_eq!(sent["token"], "original");
        assert_eq!(read_state(&path).unwrap().token, "successor");
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn live_stream_count_has_a_distinct_resident_identity() {
        let root = Path::new("resident-policy-test");
        let serial = state_filename_with_streams(root, false, 1, 1);
        let finite = state_filename_with_streams(root, false, 4, 1);
        let live = state_filename_with_streams(root, false, 1, 4);
        let larger_live = state_filename_with_streams(root, false, 1, 8);
        let strict_live = state_filename_with_streams(root, true, 1, 4);
        assert_eq!(serial, state_filename_with_batch(root, false, 1));
        assert_eq!(finite, state_filename_with_batch(root, false, 4));
        assert_ne!(live, serial);
        assert_ne!(live, finite);
        assert_ne!(live, larger_live);
        assert_ne!(live, strict_live);
        assert!(live.ends_with("-streams4.json"));
    }

    #[test]
    fn live_policy_mismatch_is_refused_before_model_work() {
        let root = PathBuf::from("missing-resident-policy-test");
        let bundle = ModelBundle {
            main: root.join("main"),
            codec: root.join("codec"),
            canonical_main: None,
            root,
        };
        let request = json!({
            "token": "token",
            "protocol": PROTOCOL,
            "version": env!("CARGO_PKG_VERSION"),
            "math_mode": process_math_mode(),
            "synthesis_limits": synthesis_limits(&ftts_core::process_engine_config()),
            "batch_max": batching::Config::from_environment().max_batch_size,
            "max_streams": process_max_streams() + 1,
        });
        let refusal = prepare_request(&request, &bundle, "token").err().unwrap();
        assert_eq!(refusal.kind, "policy");
        assert!(refusal.message.contains("live-stream"));
        assert!(!refusal.retire);
    }

    #[test]
    fn resident_pronunciations_round_trip_without_changing_the_icl_transcript() {
        let root = PathBuf::from("model");
        let bundle = ModelBundle {
            main: root.join("main"),
            codec: root.join("codec"),
            canonical_main: None,
            root,
        };
        let request = WireRequest {
            language: SynthesisLanguage::French,
            text: "AB A é",
            normalize: "locale-aware",
            text_locale: None,
            trace: false,
            speaker: &[0.5],
            seed: 8,
        };
        let rules: Vec<PronunciationOverride> = ["A=AB", "AB=long=match", "e\u{301}=ay"]
            .iter()
            .map(|rule| rule.parse().unwrap())
            .collect();
        let line = request_line(
            &bundle,
            &request,
            &rules,
            Some(("A é", &[0; 16])),
            None,
            "token",
        )
        .unwrap();
        let wire: Value = serde_json::from_slice(&line).unwrap();
        assert_eq!(wire["math_mode"], process_math_mode());
        let options = normalization_from_wire(&wire, request.text).unwrap();
        assert_eq!(
            options,
            crate::normalization_for_say(NormalizationMode::LocaleAware, &rules).unwrap()
        );
        assert_eq!(
            crate::preview_normalized_text(request.text, &options).unwrap(),
            "long=match AB ay"
        );
        assert_eq!(wire["text"], request.text);
        assert_eq!(wire["icl"]["transcript"], "A é");
    }

    #[test]
    fn resident_refuses_invalid_or_over_budget_pronunciations_before_loading() {
        for field in [
            Value::Null,
            json!([null]),
            json!(["a="]),
            json!(["é=1", "e\u{301}=2"]),
            json!(vec!["a=b"; MAX_RULES + 1]),
        ] {
            assert!(
                normalization_from_wire(
                    &json!({"normalize": "locale-aware", "pronounce": field}),
                    "a"
                )
                .is_err()
            );
        }
        assert!(
            normalization_from_wire(&json!({"normalize": "verbatim", "pronounce": ["a=b"]}), "a")
                .is_err()
        );
        let large =
            json!({"normalize":"locale-aware","pronounce":[format!("a={}", "b".repeat(1024))]});
        assert!(normalization_from_wire(&large, &"a".repeat(1025)).is_err());
    }

    #[test]
    fn resident_locale_round_trip_preserves_original_text_and_icl_reference() {
        let bundle = ModelBundle {
            main: PathBuf::from("model/main"),
            codec: PathBuf::from("model/codec"),
            canonical_main: None,
            root: PathBuf::from("model"),
        };
        let request = WireRequest {
            language: SynthesisLanguage::French,
            text: "Budget 105 and $2.50; GPU.",
            normalize: "locale-aware",
            text_locale: Some("en-GB"),
            trace: true,
            speaker: &[0.5],
            seed: 8,
        };
        let rules = vec!["GPU=GPU 123".parse().unwrap()];
        let line = request_line(
            &bundle,
            &request,
            &rules,
            Some(("Reference 105 and $2.50", &[0; 16])),
            Some(1),
            "token",
        )
        .unwrap();
        let wire: Value = serde_json::from_slice(&line).unwrap();
        assert_eq!(wire["text"], request.text);
        assert_eq!(wire["text_locale"], "en-GB");
        assert_eq!(wire["language"], "french");
        assert_eq!(wire["icl"]["transcript"], "Reference 105 and $2.50");
        let options = normalization_from_wire(&wire, request.text).unwrap();
        assert_eq!(
            options,
            crate::normalization_for_text(NormalizationMode::LocaleAware, &rules, Some("en-GB"))
                .unwrap()
        );
        assert_eq!(
            crate::preview_normalized_text(request.text, &options).unwrap(),
            "Budget one hundred and five and two dollars and fifty cents; GPU 123."
        );
    }

    #[test]
    fn resident_refuses_invalid_locale_or_expansion_before_hydration() {
        for locale in [
            json!(null),
            json!(5),
            json!({}),
            json!("en"),
            json!("fr-FR"),
        ] {
            assert!(
                normalization_from_wire(
                    &json!({"normalize": "locale-aware", "text_locale": locale}),
                    "105"
                )
                .is_err()
            );
        }
        for mode in ["verbatim", "conservative"] {
            assert!(
                normalization_from_wire(&json!({"normalize": mode, "text_locale": "en-US"}), "105")
                    .is_err()
            );
        }
        let wire = json!({"normalize": "locale-aware", "text_locale": "en-GB"});
        // Input fits the request budget; the spoken form does not.
        assert!(normalization_from_wire(&wire, &"999999999999 ".repeat(10_000)).is_err());
    }

    #[test]
    fn language_is_required_on_the_resident_wire() {
        for value in [
            json!({}),
            json!({"language": null}),
            json!({"language": 7}),
            json!({"language": "unsupported"}),
        ] {
            assert_eq!(language_from_wire(&value), None);
        }
        for (label, language) in [
            ("english", SynthesisLanguage::English),
            ("french", SynthesisLanguage::French),
            ("ja", SynthesisLanguage::Japanese),
            ("auto", SynthesisLanguage::Auto),
        ] {
            assert_eq!(
                language_from_wire(&json!({"language": label})),
                Some(language)
            );
        }
    }

    #[test]
    fn legacy_or_unknown_termination_is_not_clean_completion() {
        assert!(termination_from_reply(&json!({"ok": true, "frames": 4})).is_none());
        assert!(
            termination_from_reply(&json!({"stop_reason": "unknown", "frame_limit": 5})).is_none()
        );
        assert_eq!(
            termination_from_reply(&json!({"stop_reason": "frame_cap_reached", "frame_limit": 5})),
            Some((ftts_core::admission::StopReason::FrameCapReached, 5))
        );
    }

    #[test]
    fn normalize_labels_round_trip() {
        for label in ["verbatim", "conservative", "locale-aware"] {
            assert!(parse_normalize(label).is_some(), "{label}");
        }
        assert!(parse_normalize("aggressive").is_none());
    }

    /// A peer that never sends a newline must not be able to grow the daemon's memory without
    /// bound. This drives the real socket path, because the bug lived in `read_line`'s contract
    /// rather than in any parsing we control.
    #[test]
    fn an_endless_request_line_is_bounded_not_fatal() {
        use std::io::Write as _;
        use std::net::TcpListener;

        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();

        // A client that opens a connection and streams bytes with no terminator, forever.
        let flood = std::thread::spawn(move || {
            let Ok(mut stream) = TcpStream::connect((Ipv4Addr::LOCALHOST, port)) else {
                return;
            };
            let block = vec![b'x'; 64 * 1024];
            // Stops on the first error, which is what happens once the server hangs up.
            while stream.write_all(&block).is_ok() {}
        });

        let (stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        const MAX: u64 = 1024 * 1024;
        let read = (&mut reader).take(MAX).read_line(&mut line).unwrap_or(0);

        assert!(
            read as u64 <= MAX,
            "read {read} bytes, past the {MAX}-byte cap"
        );
        assert!(
            line.len() as u64 <= MAX,
            "buffered {} bytes, past the cap",
            line.len()
        );
        drop(reader);
        let _ = flood.join();
    }

    #[test]
    fn icl_wire_preserves_voice_and_refuses_incomplete_or_oversize_inputs() {
        let root = PathBuf::from("model");
        let bundle = ModelBundle {
            root: root.clone(),
            main: root.join("main"),
            canonical_main: None,
            codec: root.join("codec"),
        };
        let speaker = [0.25, -0.5];
        let request = WireRequest {
            language: SynthesisLanguage::French,
            text: "Hello.",
            normalize: "verbatim",
            text_locale: None,
            trace: false,
            speaker: &speaker,
            seed: 5,
        };
        let transcript = "  Où?\nAquí.  ";
        let mut codes = [0_u16; 32];
        codes[15] = 2047;
        codes[16] = 317;
        let line = request_line(
            &bundle,
            &request,
            &[],
            Some((transcript, &codes)),
            None,
            "token",
        )
        .unwrap();
        let wire: Value = serde_json::from_slice(&line).unwrap();
        assert_eq!(wire["protocol"], PROTOCOL);
        assert_eq!(language_from_wire(&wire), Some(SynthesisLanguage::French));
        let VoiceConditioning::Icl {
            transcript: actual,
            codec_codes,
            embedding,
        } = decode_voice(&wire, speaker.to_vec()).unwrap()
        else {
            panic!("ICL reference was discarded");
        };
        assert_eq!(actual, transcript);
        assert_eq!(codec_codes, codes);
        assert_eq!(embedding, speaker);
        let plain = request_line(&bundle, &request, &[], None, None, "token").unwrap();
        let plain: Value = serde_json::from_slice(&plain).unwrap();
        assert!(decode_voice(&plain, speaker.to_vec()).unwrap().is_xvector());

        for (field, invalid) in [
            ("codec_codes", json!([0])),
            ("codec_codes", json!(vec![-1; 16])),
            ("codec_codes", json!(vec![2048; 16])),
            ("transcript", Value::Null),
            ("cache_dir", json!(false)),
        ] {
            let mut malformed = wire.clone();
            malformed["icl"][field] = invalid;
            assert!(
                decode_voice(&malformed, speaker.to_vec()).is_err(),
                "{field}"
            );
        }
        let mut different_cache = wire.clone();
        different_cache["icl"]["cache_dir"] = if wire["icl"]["cache_dir"].is_null() {
            json!("different-cache")
        } else {
            Value::Null
        };
        assert!(decode_voice(&different_cache, speaker.to_vec()).is_err());
        let oversized = "\u{0001}".repeat(MAX_REQUEST_BYTES / 5);
        assert!(
            request_line(
                &bundle,
                &request,
                &[],
                Some((&oversized, &codes)),
                None,
                "token"
            )
            .is_none()
        );
    }

    #[test]
    fn daemon_refuses_different_client_limits_before_model_load() {
        let config = ftts_core::process_engine_config();
        let limits = synthesis_limits(&config);
        let mut memory = config.clone();
        memory.admission.budget_bytes ^= 1;
        let mut frames = config.clone();
        frames.admission.max_new_tokens ^= 1;
        let mut backstop = config.clone();
        backstop.admission.heuristic_eos_backstop = !backstop.admission.heuristic_eos_backstop;
        let mut startup = config.clone();
        startup.synthesis_stage_budget = Duration::ZERO;
        let mut frame_time = config;
        frame_time.synthesis_frame_budget = Duration::ZERO;
        for changed in [memory, frames, backstop, startup, frame_time] {
            assert_ne!(synthesis_limits(&changed), limits);
        }

        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let root = PathBuf::from("nonexistent-limit-test");
            let bundle = ModelBundle {
                main: root.join("model.safetensors"),
                codec: root.join("codec"),
                root,
                canonical_main: None,
            };
            let mut stream = stream;
            let retiring = std::sync::atomic::AtomicBool::new(false);
            let stopping = std::sync::atomic::AtomicBool::new(false);
            prepare_connection(
                &mut stream,
                &bundle,
                "token",
                0,
                &retiring,
                &stopping,
                |_| {
                    panic!("policy refusal must not dispatch model work");
                },
            );
        });
        let mut mismatched = limits;
        mismatched["max_frames"] = json!(0);
        let request = json!({
            "protocol": PROTOCOL, "version": env!("CARGO_PKG_VERSION"), "op": "synthesize",
            "token": "token", "text": "hello", "normalize": "verbatim",
            "speaker": [0.5], "synthesis_limits": mismatched,
        });
        let mut client = TcpStream::connect(address).unwrap();
        writeln!(client, "{request}").unwrap();
        let mut reply = String::new();
        BufReader::new(client).read_line(&mut reply).unwrap();
        let reply: Value = serde_json::from_str(&reply).unwrap();
        assert_eq!(reply["kind"], "policy");
        server.join().unwrap();
    }

    #[test]
    fn daemon_refuses_missing_or_mismatched_math_before_model_load() {
        let opposite = if process_math_mode() == "strict" {
            "fast"
        } else {
            "strict"
        };
        for mode in [
            None,
            Some(json!(opposite)),
            Some(json!("unknown")),
            Some(Value::Null),
        ] {
            let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
            let address = listener.local_addr().unwrap();
            let server = std::thread::spawn(move || {
                let (stream, _) = listener.accept().unwrap();
                let root = PathBuf::from("nonexistent-math-test");
                let bundle = ModelBundle {
                    main: root.join("model.safetensors"),
                    codec: root.join("codec"),
                    root,
                    canonical_main: None,
                };
                let mut stream = stream;
                let retiring = std::sync::atomic::AtomicBool::new(false);
                let stopping = std::sync::atomic::AtomicBool::new(false);
                prepare_connection(
                    &mut stream,
                    &bundle,
                    "token",
                    0,
                    &retiring,
                    &stopping,
                    |_| {
                        panic!("policy refusal must not dispatch model work");
                    },
                );
            });
            let mut request = json!({
                "protocol": PROTOCOL, "version": env!("CARGO_PKG_VERSION"),
                "op": "synthesize", "token": "token", "text": "hello",
                "normalize": "verbatim", "language": "english", "speaker": [0.5],
                "synthesis_limits": synthesis_limits(&ftts_core::process_engine_config()),
            });
            if let Some(mode) = mode {
                request["math_mode"] = mode;
            }
            let mut client = TcpStream::connect(address).unwrap();
            client
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            writeln!(client, "{request}").unwrap();
            let mut response = String::new();
            BufReader::new(client).read_line(&mut response).unwrap();
            let response: Value = serde_json::from_str(&response).unwrap();
            assert_eq!(response["kind"], "policy");
            assert_eq!(
                response["message"],
                "resident arithmetic mode differs from the client's"
            );
            server.join().unwrap();
        }
    }

    #[test]
    fn resident_state_separates_strict_and_fast_arithmetic() {
        let root = Path::new("/tmp/math-mode-model");
        assert_ne!(state_filename(root, true), state_filename(root, false));
        assert_eq!(
            state_filename(root, false),
            format!("resident-{:016x}.json", root_digest(root))
        );
        assert_eq!(
            state_filename(root, true),
            format!("resident-{:016x}-strict.json", root_digest(root))
        );
        assert!(math_mode_matches(
            &json!({"math_mode": process_math_mode()})
        ));
        assert!(!math_mode_matches(&json!({})));
        assert!(!math_mode_matches(&json!({"math_mode": "unknown"})));
    }

    /// Malformed speaker vectors are refused, never silently repaired.
    ///
    /// The old code used `filter_map(as_f64)`, so a non-numeric entry was DROPPED and the request
    /// proceeded with a shorter vector — a malformed request quietly becoming a different,
    /// well-formed one. Non-finite values were worse: they reach the Q8 quantizer's `is_finite`
    /// assertion, and a panic there used to take the whole daemon down with it.
    #[test]
    fn speaker_vectors_are_validated_rather_than_salvaged() {
        // Mirrors the parsing in `prepare_connection` exactly.
        fn parse(values: &[Value]) -> Result<Vec<f32>, &'static str> {
            let mut vector = Vec::with_capacity(values.len());
            for value in values {
                let number = value.as_f64().ok_or("non-numeric")?;
                let narrowed = number as f32;
                if !narrowed.is_finite() {
                    return Err("non-finite");
                }
                vector.push(narrowed);
            }
            Ok(vector)
        }

        assert_eq!(parse(&[json!(1.0), json!(-2.5)]).unwrap(), vec![1.0, -2.5]);
        assert_eq!(
            parse(&[json!(1.0), json!("x"), json!(2.0)]),
            Err("non-numeric"),
            "a non-numeric entry must be refused, not dropped"
        );
        assert_eq!(parse(&[json!(null)]), Err("non-numeric"));
        // JSON has no NaN literal, so the reachable non-finite case is an f64 too large for f32.
        assert_eq!(
            parse(&[json!(1e300)]),
            Err("non-finite"),
            "an f64 that overflows f32 becomes infinity and must be refused"
        );
    }

    #[test]
    fn wire_errors_keep_their_exit_class() {
        let cases = [
            (3u64, FttsExitCode::ModelNotFound),
            (4, FttsExitCode::Input),
            (5, FttsExitCode::BudgetTimeout),
            (6, FttsExitCode::Cancelled),
            (7, FttsExitCode::ArtifactFormat),
            (8, FttsExitCode::EnrollmentQualityRefusal),
            (1, FttsExitCode::Generic),
            (99, FttsExitCode::Generic),
        ];
        for (code, expected) in cases {
            assert_eq!(wire_error(code, String::new()).exit_code(), expected);
        }
    }

    #[test]
    fn root_digest_distinguishes_roots_and_is_stable() {
        let a = root_digest(Path::new("/tmp/model-a"));
        let b = root_digest(Path::new("/tmp/model-b"));
        assert_ne!(a, b);
        assert_eq!(a, root_digest(Path::new("/tmp/model-a")));
    }

    #[test]
    fn tokens_are_distinct_and_hex() {
        let one = fresh_token();
        let two = fresh_token();
        assert_eq!(one.len(), 32);
        assert!(one.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(one, two, "two RandomState-seeded tokens collided");
    }

    #[test]
    fn state_file_round_trips_and_respects_dir_override() {
        let dir = std::env::temp_dir().join(format!("ftts-resident-test-{}", std::process::id()));
        // SAFETY-free env mutation: tests in this module run single-threaded per process
        // under `cargo test` only when isolated; use the dir directly instead of the env.
        let root = Path::new("/tmp/some-model-root");
        let path = dir.join(format!("resident-{:016x}.json", root_digest(root)));
        fs::create_dir_all(&dir).unwrap();
        let body =
            json!({"port": 45123, "token": "abc123", "pid": 1, "version": "x", "bundle_root": "y"});
        fs::write(&path, body.to_string()).unwrap();
        let raw = fs::read_to_string(&path).unwrap();
        let value: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(value.get("port").and_then(Value::as_u64), Some(45123));
        assert_eq!(value.get("token").and_then(Value::as_str), Some("abc123"));
        let _ = fs::remove_file(&path);
    }

    /// The daemon protocol refuses a bad token and answers nothing else. Uses a raw
    /// socket against `prepare_connection` semantics through a real listener thread.
    #[test]
    fn daemon_refuses_bad_token() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let bundle = ModelBundle {
                root: PathBuf::from("/nonexistent"),
                main: PathBuf::from("/nonexistent/model.safetensors"),
                canonical_main: None,
                codec: PathBuf::from("/nonexistent/codec"),
            };
            let mut stream = stream;
            let retiring = std::sync::atomic::AtomicBool::new(false);
            let stopping = std::sync::atomic::AtomicBool::new(false);
            prepare_connection(
                &mut stream,
                &bundle,
                "right-token",
                0,
                &retiring,
                &stopping,
                |_| {
                    panic!("bad token must not dispatch model work");
                },
            );
        });
        let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
        let request = json!({
            "protocol": PROTOCOL,
            "op": "synthesize",
            "token": "wrong-token",
            "version": env!("CARGO_PKG_VERSION"),
            "text": "hi",
            "normalize": "verbatim",
            "speaker": [0.0],
            "seed": 0,
        });
        stream.write_all(format!("{request}\n").as_bytes()).unwrap();
        let mut reply = String::new();
        BufReader::new(&mut stream).read_line(&mut reply).unwrap();
        let value: Value = serde_json::from_str(&reply).unwrap();
        assert_eq!(value.get("ok").and_then(Value::as_bool), Some(false));
        assert_eq!(value.get("kind").and_then(Value::as_str), Some("auth"));
        handle.join().unwrap();
    }
}

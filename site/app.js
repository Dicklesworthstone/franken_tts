// Playground orchestration: loader → worker-hosted engine → WebAudio playback.

import { clearCache, cachedBytes } from "./loader.js?v=@SITEV@";
import { selectLocalModelFiles, readLocalModel } from "./local-model.js?v=@SITEV@";
import { TOTAL_BYTES } from "./model-manifest.js?v=@SITEV@";
import { READING_TEXT_LIMIT, SPEECH_SAMPLE_LIMIT, joinSpeech, readingSrt, readSections } from "./reading.js?v=@SITEV@";
import { PASSAGE_SOURCE_LIMIT, assignCastRole, loadPassageVoices, preparePassageScript } from "./passage-script.js?v=@SITEV@";
import { preparePronunciation } from "./pronunciation.js?v=@SITEV@";
import { normalizeSynthesisSeed } from "./synthesis-seed.js?v=@SITEV@";
import { createVoiceRecorder } from "./recording.js?v=@SITEV@";
import { readReferenceWav } from "./reference-audio.js?v=@SITEV@";
import { chooseReferenceInterval } from "./reference-chooser.js?v=@SITEV@";
import { createReferenceAuditioner } from "./reference-audition.js?v=@SITEV@";
import { createVoiceLibrary } from "./voice-library.js?v=@SITEV@";
import { createQuickVoicePack, exportVoiceProfile } from "./voice-export.js?v=@SITEV@";
import { exportReadingProject, readReadingProject } from "./reading-project.js?v=@SITEV@";
import {
  PRESETS, PREVIEW_SENTENCE, previewClipUrl, decodeSpeakerVector, encodeSpeakerVector, readVoiceFile, MAX_VOICE_FILE_BYTES,
} from "./voices.js?v=@SITEV@";
import {
  SYNTHESIS_LANGUAGES,
  DEFAULT_SYNTHESIS_LANGUAGE,
  normalizeSynthesisLanguage,
  requireSynthesisLanguage,
} from "./languages.js?v=@SITEV@";

// The deploy stamp (deploy.sh rewrites the token), so static clips ride the same cache-busting
// as the scripts that reference them.
const SITE_VERSION = "@SITEV@";

const ui = Object.fromEntries(
  [
    "consent",
    "consent-yes",
    "consent-no",
    "load-model",
    "choose-local-model",
    "model-folder",
    "retry-local-model",
    "local-model-status",
    "cancel-model-load",
    "dl-bar",
    "dl-status",
    "memory-warning",
    "voice",
    "voice-preview",
    "voice-character",
    "record",
    "cancel-enrollment",
    "clone-recording",
    "recording-file",
    "choose-wav-excerpt",
    "wav-excerpt",
    "wav-duration",
    "wav-preview",
    "wav-start",
    "wav-end",
    "wav-use",
    "wav-cancel",
    "wav-error",
    "wav-find",
    "wav-scan-status",
    "wav-candidates",
    "wav-listen",
    "wav-audition",
    "wav-audition-group",
    "wav-audition-preview",
    "wav-audition-status",
    "record-status",
    "script",
    "script-wrap",
    "clone-name",
    "clone-consent",
    "import-voice",
    "voice-file",
    "export-voice",
    "voice-export-profile",
    "voice-export-note",
    "voice-export-status",
    "save-voice",
    "saved-voices",
    "rename-saved-voice",
    "delete-saved-voice",
    "saved-voice-status",
    "text",
    "pronunciations",
    "pronunciation-editor",
    "pronunciation-trace",
    "pronunciation-preview",
    "language",
    "language-note",
    "seed",
    "speak",
    "stop-synthesis",
    "resume-reading",
    "synth-status",
    "synth-bar",
    "player",
    "download",
    "share",
    "error",
    "clear-cache",
    "char-count",
    "read-sections",
    "reading-format",
    "reading-format-wrap",
    "passage-help",
    "passage-status",
    "passage-example",
    "cast-role",
    "cast-voice",
    "cast-assign",
    "cast-list",
    "cast-status",
    "play-while-generating",
    "dice",
    "wave-canvas",
    "voice-cards",
    "play-again",
    "download-mp3",
    "reading-transcript",
    "transcript-cues",
    "download-srt",
    "export-reading-project",
    "import-reading-project",
    "reading-project-file",
    "cancel-reading-project",
    "reading-project-status",
  ].map((id) => [id.replace(/-([a-z])/g, (_, c) => c.toUpperCase()), document.getElementById(id)]),
);

// Keep readiness separate from button state: asynchronous completions must not
// re-enable a model whose cold embedding cache has just been removed.
let engineReady = false;
let engineStreaming = false;
let engineBusy = false;
let modelLoading = false;
let modelLoadCancelled = false;
let resumeModelLoad = null;
let localCandidate = null;
let activeLocalModel = null;
let lastModelSource = null;
let localVerification = null;
let loadingLocal = false;
let sharedLocalSource = false;
let cacheClearing = false;
let unfinishedReading = null;
let recordingState = "idle";
const voiceLibrary = createVoiceLibrary();
const castBindings = new Map();
const sessionProjectVoices = new Map();
let savedCastVoiceNames = new Map();
let castVoiceNames = new Map();
let voiceLibraryReady = false;
let voiceLibraryBusy = false;
let activeSavedVoiceId = null;
let clonedVector = null;
let clonedPack = null;
let clonedUsesReference = false;
let clonedName = "my voice";
let voiceSelectionRevision = 0;
let voiceExportBusy = false;
const RECORDING_NEEDS_MODEL = "Load the model before recording your voice.";

function engineOccupied() {
  return engineBusy || modelLoading || cacheClearing || voiceExportBusy || recordingState !== "idle";
}

function updateEngineControls() {
  const occupied = engineOccupied();
  ui.speak.disabled = !engineReady || occupied;
  ui.resumeReading.classList.toggle("hidden", !unfinishedReading || engineBusy);
  ui.resumeReading.disabled = !engineReady || occupied;
  if (unfinishedReading) ui.resumeReading.textContent = `Resume previous reading at section ${unfinishedReading.from.sections + 1}`;
  ui.playWhileGenerating.disabled = !engineReady || !engineStreaming || occupied;
  ui.record.disabled = recordingState === "recording" ? false : !engineReady || occupied || !ui.cloneConsent.checked;
  ui.cancelEnrollment.classList.toggle("hidden", recordingState === "idle" || recordingState === "disposed");
  ui.cloneRecording.disabled = !engineReady || occupied || !ui.cloneConsent.checked;
  ui.cloneConsent.disabled = occupied;
  ui.importVoice.disabled = occupied;
  ui.loadModel.disabled = occupied;
  ui.chooseLocalModel.disabled = occupied;
  ui.retryLocalModel.disabled = occupied;
  ui.retryLocalModel.classList.toggle("hidden", !localCandidate || localCandidate === activeLocalModel || modelLoading);
  if (localCandidate) ui.retryLocalModel.textContent = `Retry local model · ${localCandidate.name}`;
  ui.localModelStatus.textContent = activeLocalModel ? `Using local model · ${activeLocalModel.name}. Files are open for this session.` : "";
  ui.cancelModelLoad.classList.toggle("hidden", !modelLoading);
  ui.cancelModelLoad.disabled = !modelLoading || modelLoadCancelled;
  ui.clearCache.disabled = occupied;
  ui.consentYes.disabled = occupied;
  if (ui.exportReadingProject) ui.exportReadingProject.disabled = occupied || voiceLibraryBusy || !ui.readSections.checked;
  if (ui.importReadingProject) ui.importReadingProject.disabled = occupied || voiceLibraryBusy;
  updateSavedVoiceControls();
  ui.record.title = !engineReady ? RECORDING_NEEDS_MODEL : "Record a reference for your cloned voice";
  if (recordingState === "idle") {
    if (!engineReady && !occupied) ui.recordStatus.textContent = RECORDING_NEEDS_MODEL;
    else if (ui.recordStatus.textContent === RECORDING_NEEDS_MODEL) ui.recordStatus.textContent = "";
  }
}
updateEngineControls();

let worker = null;
let workerInitialization = null;
let workerSerialMode = null;
const pending = new Map();
let requestCounter = 0;
let readingController = null;

// The last line of defense against a wedged engine Worker. A dead kernel Worker strands the
// engine Worker inside `memory.atomic.wait`, where it can run no JS ever again — no reply,
// no error, nothing (`panic = "abort"` on the wasm build makes in-wasm recovery impossible).
// Only THIS thread can still speak, so a call that outlives its generous ceiling is failed
// here and its worker is retired so the page can load a fresh engine. Ceilings are deliberately far
// past slow-phone reality (browser synthesis measured 0.31-0.43x realtime; hydration runs
// minutes on a cold phone): the watchdog exists to catch "never", not "slow".
const CALL_CEILINGS_MS = { init: 120_000, load: 20 * 60_000, synthesize: 15 * 60_000, enroll: 5 * 60_000, inspectVoice: 120_000, checkPassageVoice: 120_000 };

function call(type, payload = {}, transfer = [], onProgress) {
  return new Promise((resolve, reject) => {
    const requestId = ++requestCounter;
    const key = `${type}:${requestId}`;
    // A separate four-byte flag lets Stop reach synchronous Wasm checkpoints
    // while the worker cannot dispatch messages. This never shares Wasm memory,
    // so serial engines retain their existing memory-growth behavior.
    let cancelFlag = null;
    if (type === "synthesize" && engineStreaming && globalThis.crossOriginIsolated &&
        typeof SharedArrayBuffer !== "undefined") {
      try { cancelFlag = new Int32Array(new SharedArrayBuffer(Int32Array.BYTES_PER_ELEMENT)); }
      catch { /* Keep message-based cancellation when shared storage is unavailable. */ }
    }
    const ceiling = CALL_CEILINGS_MS[type];
    const timer = ceiling
      ? setTimeout(() => {
          if (!pending.has(key)) return;
          recordStage(`watchdog:${type}`);
          retireWorker(new Error(`The engine stopped responding to "${type}". Load the model to retry.`));
        }, ceiling)
      : null;
    const entry = {
      onProgress,
      streaming: type === "synthesize" && engineStreaming,
      requestId,
      packetCount: 0,
      sampleCount: 0,
      chunks: onProgress ? null : [],
      cancelFlag,
      cancelTimer: null,
      resolve: (value) => {
        if (timer) clearTimeout(timer);
        clearTimeout(entry.cancelTimer);
        resolve(value);
      },
      reject: (error) => {
        if (timer) clearTimeout(timer);
        clearTimeout(entry.cancelTimer);
        reject(error);
      },
    };
    pending.set(key, entry);
    try {
      worker.postMessage({ type, requestId, ...payload, stream: entry.streaming,
        ...(cancelFlag ? { cancelBuffer: cancelFlag.buffer } : {}),
      }, transfer);
    } catch (error) {
      const entry = pending.get(key);
      pending.delete(key);
      entry.reject(error);
    }
  });
}

// Used by streaming packets and by the single buffered reply from older engines.
// A preview may have no progress consumer, so validate before acknowledging,
// accumulating, or resolving any caller's audio.
function checkedWorkerSamples(data, received) {
  if (!(data.pcm instanceof ArrayBuffer) || data.pcm.byteLength % 4 ||
      data.sampleRate !== 24000 || data.pcm.byteLength === 0) {
    throw new Error("The engine returned invalid speech audio.");
  }
  const samples = new Float32Array(data.pcm);
  if (samples.length > SPEECH_SAMPLE_LIMIT - received) {
    throw new Error("Recording exceeds five minutes. Read a shorter passage.");
  }
  for (let i = 0; i < samples.length; i++) {
    if (!Number.isFinite(samples[i])) throw new Error(`The engine returned non-finite speech audio at sample ${received + i}.`);
  }
  return samples;
}

async function receiveSynthesisChunk(data) {
  const entry = pending.get(`synthesize:${data.requestId}`);
  if (!entry?.streaming) return;
  const owner = worker;
  try {
    if (entry.abortReason) throw entry.abortReason;
    if (entry.packetError) throw entry.packetError;
    if (entry.processing || data.packetIndex !== entry.packetCount) {
      throw new Error("Speech packets arrived out of order.");
    }
    const samples = checkedWorkerSamples(data, entry.sampleCount);
    entry.processing = true;
    entry.sampleCount += samples.length;
    entry.packetCount++;
    if (entry.onProgress) await entry.onProgress(data);
    else entry.chunks.push(samples);
    if (entry.abortReason) throw entry.abortReason;
    if (entry.packetError) throw entry.packetError;
    if (worker === owner) owner.postMessage({
      type: "synthesisAck", requestId: data.requestId, packetIndex: data.packetIndex, ok: true,
    });
  } catch (error) {
    entry.packetError ??= error;
    if (worker === owner) owner.postMessage({
      type: "synthesisAck", requestId: data.requestId, packetIndex: data.packetIndex,
      ok: false, error: String(error),
    });
  } finally {
    entry.processing = false;
  }
}

// ── crash breadcrumbs ────────────────────────────────────────────────────────────────────────
//
// When iOS reclaims the tab there is no error, no unload event, and no console: the diagnosis dies
// with the page. The only evidence that survives a kill is what reached durable storage BEFORE the
// dangerous step ran. So the engine Worker announces each hydration stage as it ENTERS it, the
// page commits that synchronously to localStorage, and a stage still marked "entered" on the next
// load is — by construction — the one that killed us.
//
// It lives here rather than in the Worker because Workers have no localStorage at all.
const CRASH_KEY = "ftts-last-stage";

const stageStarted = new Map();

/// Update ONLY the crash breadcrumb, without touching the stage history.
///
/// Streaming reports progress many times a second. Routing those through `recordStage` pushed a
/// history entry per tick — 179 of them in one run — burying the init stages that say which build
/// loaded, which is the history's whole reason for existing. The breadcrumb is a single
/// last-known-position that wants overwriting; the history is a log that does not.
function markPosition(stage, detail) {
  try {
    localStorage.setItem(CRASH_KEY, JSON.stringify({ stage, detail, at: Date.now() }));
  } catch {
    /* private mode: diagnosis is best-effort, never a reason to fail the load */
  }
}

function recordStage(stage, detail) {
  try {
    localStorage.setItem(CRASH_KEY, JSON.stringify({ stage, detail, at: Date.now() }));
  } catch {
    /* private mode: diagnosis is best-effort, never a reason to fail the load */
  }
  // Show it too, not just record it. A page that says only "hydrating" for minutes is
  // indistinguishable from a hung one — which is exactly the report this is here to answer.
  // Naming the live stage turns "it never finishes" into "it is stuck in widen-codec".
  stageStarted.set(stage, performance.now());
  // Full history, not just the latest. Download progress rewrites the status line many times a
  // second, so the init stages — the ones that say which build actually loaded — were erased
  // before anyone could read them. The harness reads this array.
  (globalThis.__fttsStages ??= []).push(detail ? `${stage} [${detail}]` : stage);
  // Message-arrival pings (`msg:synthesize`, …) are forensics, not status: painting them
  // here replaced "Model loaded — 6 kernel threads" with the literal text "msg:synthesize"
  // on every click. They still land in localStorage and the stage history above.
  if (stage.startsWith("msg:")) return;
  const status = document.getElementById("dl-status");
  if (status) {
    status.textContent = detail ? `${stage} — ${detail}` : stage;
  }
}

function clearStage() {
  try {
    localStorage.removeItem(CRASH_KEY);
  } catch {
    /* as above */
  }
}

/// Surfaces the stage that killed the previous visit, if there was one.
export function reportPreviousCrash() {
  let noted;
  try {
    noted = JSON.parse(localStorage.getItem(CRASH_KEY) ?? "null");
  } catch {
    return null;
  }
  return noted?.stage ? noted : null;
}

function handleWorkerMessage({ data }) {
  if (data.type === "synthesisChunk") {
    void receiveSynthesisChunk(data);
    return;
  }
  // Stage pings are telemetry, not request replies: they carry no requestId and must not be
  // matched against the pending map or they would resolve someone else's promise.
  if (data.type === "downloadProgress") {
    const entry = pending.get(`download:${data.requestId}`) ?? pending.get(`cachedModel:${data.requestId}`);
    if (!entry?.abortReason) entry?.onProgress?.(data);
    return;
  }
  if (data.type === "stage") {
    recordStage(data.stage, data.detail);
    return;
  }
  // Streaming-into-wasm progress: also telemetry. The worker emits one of these per slice
  // precisely so the bar keeps moving during the multi-ten-second hydration phase; they
  // were silently discarded before, freezing the bar at 100%-downloaded.
  // Re-emit the worker's errors on the page console, which is the only one anything outside the
  // browser can observe. See the mirror in engine-worker.js for why this exists.
  if (data.type === "workerLog") {
    console.error(`[engine-worker] ${data.text}`);
    return;
  }
  if (data.type === "loadProgress") {
    if (modelLoadCancelled) return;
    // The worker's own total wins when it sends one: it stages the artifact's hot prefix rather
    // than the whole file, so the download total would leave the bar short of 100% forever.
    const total = Number.isFinite(data.bytesTotal) && data.bytesTotal > 0
      ? data.bytesTotal
      : hydrateTotalBytes;
    if (total > 0 && Number.isFinite(data.bytesDone)) {
      const percent = Math.min(100, (data.bytesDone / total) * 100);
      ui.dlBar.style.width = `${percent.toFixed(1)}%`;
      ui.dlStatus.textContent = `Streaming into the engine: ${gigabytes(data.bytesDone)} / ${gigabytes(total)} GB`;
      // Overwrite the breadcrumb with the live wasm size. A tab killed by the OS gets no
      // callback, no error and no unload, so the ONLY way to learn how big linear memory was at
      // the moment of death is to have written it down beforehand. Streaming is where a phone
      // died, and "it crashed somewhere in streaming" is not a number anyone can act on.
      if (Number.isFinite(data.wasmBytes)) {
        markPosition(
          "stream-artifact",
          `${gigabytes(data.bytesDone)} GB in, wasm ${gigabytes(data.wasmBytes)} GB`,
        );
      }
    }
    return;
  }
  const key = `${data.type}:${data.requestId ?? ""}`;
  // Every reply now echoes its requestId; the by-type fallback survives only for an older
  // worker script paired with a newer page mid-deploy. It settles exactly ONE promise —
  // the earlier version deleted every same-type key, so a second in-flight call of the
  // same type was dropped without ever settling.
  const fallbackKey =
    data.requestId === undefined
      ? [...pending.keys()].find((k) => k.startsWith(`${data.type}:`))
      : undefined;
  const matched = pending.has(key) ? key : fallbackKey;
  const entry = matched === undefined ? undefined : pending.get(matched);
  if (!entry) return;
  pending.delete(matched);
  const modelFailure = /^(download|cachedModel|load)$/.test(data.type) && !data.ok && !data.cancelled;
  if (data.type === "load" && !data.ok && (data.previousEngineReady === true ||
      data.retrySerialQ8 === true || data.retryFreshWorker === true)) {
    // A handoff is a control reply, not a failed validation. Stop remains
    // authoritative if the worker posted that reply just before cancellation.
    const cancelledHandoff = entry.abortReason &&
      (data.retrySerialQ8 === true || data.retryFreshWorker === true);
    const error = data.cancelled || cancelledHandoff
      ? entry.abortReason ?? new DOMException("Model loading stopped.", "AbortError")
      : new Error(data.error);
    error.previousEngineReady = data.previousEngineReady === true;
    error.retrySerialQ8 = data.retrySerialQ8 === true && !data.cancelled && !entry.abortReason;
    error.retryFreshWorker = data.retryFreshWorker === true && !data.cancelled && !entry.abortReason;
    entry.reject(error);
  } else if (modelFailure) {
    // A transactional writer can fail while closing after Stop. Report that
    // error even if a stop request raced its reply.
    entry.reject(new Error(data.error));
  } else if (entry.abortReason || entry.packetError) {
    entry.reject(entry.abortReason || entry.packetError);
  } else if (data.ok) {
    // The last recorded stage completed without killing the tab; clearing here is what
    // makes the crash-breadcrumb contract true — a stage still marked "entered" on the
    // next visit is one that genuinely never finished.
    clearStage();
    try {
      if (entry.streaming) {
        if (!data.streamed || data.packetCount !== entry.packetCount || !entry.sampleCount) {
          throw new Error("The speech stream ended without a complete recording.");
        }
        if (entry.chunks) data.pcm = joinSpeech(entry.chunks, entry.sampleCount);
      } else if (data.type === "synthesize") {
        checkedWorkerSamples(data, 0);
      }
      entry.resolve(data);
    } catch (error) { entry.reject(error); }
  } else entry.reject(data.cancelled
    ? new DOMException(data.type === "synthesize" || data.type === "checkPassageVoice"
      ? "Synthesis stopped." : "Model loading stopped.", "AbortError")
    : new Error(data.error));
}

// A worker that dies before (or instead of) replying must fail the calls, not strand them:
// a top-level import error in the worker script previously left `call("init")` pending
// forever and the page stuck on "Model not loaded." with zero error surface.
function retireWorker(reason) {
  const previous = worker;
  worker = null;
  workerInitialization = null;
  workerSerialMode = null;
  engineStreaming = false;
  previous?.terminate();
  activeLocalModel = null;
  engineReady = false;
  ui.loadModel.classList.remove("hidden");
  ui.dlBar.style.width = "0%";
  ui.dlStatus.textContent = "Model unloaded.";
  updateEngineControls();
  for (const entry of pending.values()) entry.reject(reason);
  pending.clear();
}

// Retiring an unresponsive engine also retires its nested kernel workers. A
// retry initializes fresh serial/threaded Wasm memory before hydration.
function initializeWorker(forceSerial = false) {
  if (workerInitialization) return workerInitialization;
  const requested = new URLSearchParams(location.search).get("serial") === "1";
  const serialMode = requested ? "requested" : forceSerial ? "q8-compatibility" : null;
  const url = "./engine-worker.js?v=@SITEV@" + (serialMode ? "&serial=1" : "");
  const current = new Worker(url, { type: "module" });
  worker = current;
  workerSerialMode = serialMode;
  current.onmessage = (event) => {
    if (worker === current) handleWorkerMessage(event);
  };
  const failed = (message) => {
    if (worker !== current) return;
    const error = new Error(message);
    retireWorker(error);
    showError(error);
  };
  current.onerror = (event) => failed(event.message || "Engine worker crashed.");
  current.onmessageerror = () => failed("Engine worker reply could not be read.");
  workerInitialization = call("init").then((initialized) => {
    engineRoute = initialized?.route ?? "";
    engineStreaming = initialized?.streaming === true;
    updateLanguageChoices(initialized?.languages);
  }).catch((error) => {
    if (worker === current) retireWorker(error);
    throw error;
  });
  return workerInitialization;
}

function stopSynthesis() {
  const requests = [...pending.entries()].filter(([key]) =>
    key.startsWith("synthesize:") || key.startsWith("checkPassageVoice:"));
  const generating = requests.length > 0;
  if (!readingController && !generating) return;
  const reason = new DOMException("Synthesis stopped.", "AbortError");
  readingController?.abort(reason);
  let retired = false;
  for (const [key, entry] of requests) {
    if (!entry.streaming && key.startsWith("synthesize:")) {
      retireWorker(reason);
      retired = true;
      break;
    }
    entry.abortReason = reason;
    if (entry.cancelFlag) Atomics.store(entry.cancelFlag, 0, 1);
    worker.postMessage({ type: "cancelSynthesis", requestId: entry.requestId });
    // A dead kernel worker can still wedge synchronous frame computation.
    // Preserve the original hard-stop escape after a bounded cooperative wait.
    entry.cancelTimer ??= setTimeout(() => {
      if (pending.has(key)) retireWorker(reason);
    }, 10_000);
  }
  clearStage();
  ui.synthBar.style.width = "0%";
  ui.synthStatus.textContent = "Synthesis stopped.";
  if (retired) ui.dlStatus.textContent = "Model unloaded. Load it again to speak.";
}
ui.stopSynthesis.addEventListener("click", stopSynthesis);

function stopModelLoading() {
  if (!modelLoading || modelLoadCancelled) return;
  modelLoadCancelled = true;
  const reason = new DOMException("Model loading stopped.", "AbortError");
  if (localVerification) {
    localVerification.abort(reason);
    ui.dlStatus.textContent = "Stopping local verification…";
    updateEngineControls();
    return;
  }
  const requests = [...pending.entries()].filter(([key]) =>
    /^(download|cachedModel|load):/.test(key));
  for (const [key, entry] of requests) {
    entry.abortReason = reason;
    worker.postMessage({ type: "cancelModel", requestId: entry.requestId });
    // Cancellation normally closes the writer and releases the cache lock.
    // A synchronous Wasm trap or stuck storage operation cannot process it;
    // retain a bounded hard-stop escape, then reinitialize on retry.
    entry.cancelTimer ??= setTimeout(() => {
      if (pending.has(key)) retireWorker(reason);
    }, 10_000);
  }
  if (!requests.length) retireWorker(reason); // initialization has no OPFS writer
  ui.dlStatus.textContent = loadingLocal ? "Stopping local model load…" : "Stopping model load; keeping downloaded data…";
  updateEngineControls();
}
ui.cancelModelLoad.addEventListener("click", stopModelLoading);

function checkModelLoading() {
  if (modelLoadCancelled) throw new DOMException("Model loading stopped.", "AbortError");
}

function readyLocalModel() {
  // Standard-cache repair may replace OPFS bytes. A local engine instead owns
  // immutable File snapshots, so its cold rows remain usable throughout repair.
  return engineReady && activeLocalModel && worker ? {
    worker, source: activeLocalModel, width: ui.dlBar.style.width,
  } : null;
}

function modelLoadingFailed(error, retry, previous = null, hydrationStarted = false) {
  const keptPrevious = previous && worker === previous.worker &&
    (!hydrationStarted || error.previousEngineReady === true);
  if (keptPrevious) {
    engineReady = true;
    ui.dlBar.style.width = previous.width;
    const stopped = modelLoadCancelled || error.name === "AbortError";
    ui.dlStatus.textContent = `${stopped ? "Model switch stopped." : "Replacement model was not loaded."} ` +
      `Local model · ${previous.source.name} is still ready to speak.`;
    resumeModelLoad = stopped && error.name === "AbortError" ? retry : null;
    ui.loadModel.textContent = resumeModelLoad ? "Resume switch to standard model" : "Use standard model…";
    ui.loadModel.classList.remove("hidden");
    clearStage();
    if (error.name !== "AbortError") showError(error);
    return;
  }
  engineReady = false;
  if (hydrationStarted) {
    // Once replacement starts, only an explicit worker receipt can prove that
    // the former engine still exists. Never revive it from stale page metadata.
    retireWorker(error);
  }
  if (modelLoadCancelled || error.name === "AbortError") {
    // A partially hydrated/armed engine must not survive cancellation. The
    // download's terminal reply has already closed its owned OPFS handles.
    if (!hydrationStarted) retireWorker(error);
    clearStage();
    if (error.name === "AbortError") {
      resumeModelLoad = retry;
      ui.loadModel.textContent = "Resume model load";
      ui.dlStatus.textContent = "Model loading stopped. Resume to continue from the saved bytes.";
    }
  }
  if (error.name !== "AbortError") showError(error);
  ui.loadModel.classList.remove("hidden");
}

function showError(error) {
  ui.error.textContent = String(error);
  ui.error.classList.remove("hidden");
}

function clearError() {
  ui.error.classList.add("hidden");
}

const gigabytes = (bytes) => (bytes / 1024 ** 3).toFixed(2);

// PRESETS (the built-in roster) lives in voices.js, imported above, so the Node tests can
// hold it against the wasm module's table without a DOM.

let lastWavBlob = null;
let lastWavUrl = null;
let lastSamples = null; // Float32Array of the latest synthesis, for MP3 encoding
let lastSampleRate = 24000;
let lastMp3Blob = null; // encoded lazily, once per synthesis
let mp3Exporting = false;
let supportedLanguages = [DEFAULT_SYNTHESIS_LANGUAGE];

for (const language of SYNTHESIS_LANGUAGES) {
  const option = document.createElement("option");
  option.value = language.name;
  option.textContent = language.label;
  ui.language.appendChild(option);
}
ui.language.value = DEFAULT_SYNTHESIS_LANGUAGE;

function updateLanguageChoices(languages) {
  supportedLanguages = languages ?? [DEFAULT_SYNTHESIS_LANGUAGE];
  for (const option of ui.language.options) {
    option.disabled = !supportedLanguages.includes(option.value);
  }
  // Keep a restored choice visible even when this engine cannot honor it. Silently
  // resetting it would run a shared Japanese utterance with an English prompt.
  ui.languageNote.textContent = supportedLanguages.length === 1
    ? "This version of the speech engine supports English only."
    : "Sets the language to speak; Auto infers it from your text. Voice previews stay in English.";
}

// One object URL per synthesis, shared by the player and the download link; the
// previous one is revoked so repeated syntheses don't leak blobs.
function wavObjectUrl() {
  return lastWavUrl;
}
function setWavBlob(blob) {
  if (lastWavUrl) URL.revokeObjectURL(lastWavUrl);
  lastWavBlob = blob;
  lastWavUrl = URL.createObjectURL(blob);
}

// ── voice previews ───────────────────────────────────────────────────────────────────────────
//
// One fixed sentence in every voice, so voices can be compared before anything is typed and
// before the model exists in this tab. Presets play pre-rendered clips (site/assets/audio/
// previews, made by site/scripts/render-voice-previews.sh from the CLI at seed 0), which is
// why a press answers at once: synthesizing here would take seconds per press and nothing at
// all until the 1.86 GB download finished. A cloned voice has no clip anywhere, so its preview
// is synthesized live once the engine is loaded, and kept for the session so the second press
// is instant. One preview plays at a time, and a preview and the main player never overlap.
const previewAudio = new Audio();
previewAudio.preload = "none";
let activePreview = null; // { button, token, playing } from the press until playback stops
let previewToken = 0; // bumped on every start/stop, so a slow source cannot start a stale preview
let clonedPreview = null; // { vector, url }: the live-synthesized clone preview, once per clone

function setPreviewButtonState(button, state) {
  // One glyph in every state, so the control never changes size and nothing around it moves.
  const label = button.dataset.previewLabel;
  if (state === "playing") {
    button.textContent = "■";
    button.setAttribute("aria-label", `Stop the preview of ${label}`);
    button.setAttribute("aria-pressed", "true");
  } else if (state === "busy") {
    button.textContent = "…";
    button.setAttribute("aria-label", `Synthesizing the preview of ${label}; press again to cancel`);
    button.setAttribute("aria-pressed", "true");
  } else {
    button.textContent = "▶";
    button.setAttribute("aria-label", `Preview ${label}`);
    button.setAttribute("aria-pressed", "false");
  }
}

function makePreviewButton(label) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "pg-btn pg-preview";
  button.dataset.previewLabel = label;
  button.title = "Hear this voice read the sample sentence";
  setPreviewButtonState(button, "idle");
  return button;
}

function stopPreview() {
  previewToken += 1;
  previewAudio.pause();
  if (activePreview) {
    const { button, synthesizing } = activePreview;
    activePreview = null;
    // A pending cloned preview owns the engine until its PCM arrives. Every
    // dismissal (picker change, preset preview, replay or Stop) releases it.
    if (synthesizing) stopSynthesis();
    setPreviewButtonState(button, "idle");
    // The picker's control froze its availability while live; recompute it now.
    if (button === ui.voicePreview) updatePreviewControl();
  }
}

/// Starts a preview on `button`. `source` is a clip URL, or an async function producing one (the
/// cloned voice, which synthesizes on first use); a null URL means nothing to play.
async function playPreview(button, source) {
  if (readingController) stopSynthesis();
  // Pressing the control that is already playing (or synthesizing) stops it.
  if (activePreview?.button === button) {
    stopPreview();
    return;
  }
  stopPreview();
  ui.player.pause();
  const token = previewToken;
  activePreview = { button, token, synthesizing: false };
  let url = source;
  if (typeof source === "function") {
    setPreviewButtonState(button, "busy");
    try {
      url = await source(activePreview);
    } catch (error) {
      // Cancelled or superseded while the source was being made: that press already reported.
      if (token !== previewToken) return;
      stopPreview();
      showError(error);
      return;
    }
    if (token !== previewToken) return;
  }
  if (!url) {
    stopPreview();
    return;
  }
  activePreview.playing = true;
  previewAudio.src = url;
  setPreviewButtonState(button, "playing");
  try {
    await previewAudio.play();
  } catch (error) {
    // A superseded play() rejects with AbortError by design; only the live press reports.
    if (token !== previewToken) return;
    stopPreview();
    showError(error);
  }
}

// Media events arrive as queued tasks, so one can describe a playback that has since been
// replaced: the element's `pause` event in particular fires AFTER stopPreview() paused the old
// clip, by which time a new press may be live (and, for the cloned voice, still synthesizing).
// Only events about the playback the active press actually started are acted on, which is why
// nothing here listens to `pause` — an outside pause (media keys) leaves the control lit until
// it is pressed again, which then stops it, and that is the lesser wrong.
previewAudio.addEventListener("ended", () => {
  if (activePreview?.playing) stopPreview();
});
previewAudio.addEventListener("error", () => {
  // A missing or unplayable clip: reset the control; play()'s rejection reports the cause.
  if (activePreview?.playing) stopPreview();
});
previewAudio.addEventListener("play", () => {
  if (previewAudio.paused) return;
  ui.wavPreview.pause();
  ui.wavAuditionPreview.pause();
});
// The main player and a preview never talk over each other, in either direction.
ui.player.addEventListener("play", () => {
  if (ui.player.paused) return;
  if (readingController) stopSynthesis();
  stopPreview();
  ui.wavPreview.pause();
  ui.wavAuditionPreview.pause();
});
ui.wavPreview.addEventListener("play", () => {
  if (ui.wavPreview.paused) return;
  stopPreview();
  ui.player.pause();
});
ui.wavAuditionPreview.addEventListener("play", () => {
  if (ui.wavAuditionPreview.paused) return;
  stopPreview();
  ui.player.pause();
});

/// The cloned voice's preview URL, synthesizing it on first use and caching it per clone. The
/// engine is busy for those seconds, so the main Synthesize control waits too rather than
/// queueing a second job behind this one.
async function clonedPreviewUrl(owner) {
  const voiceVector = clonedVector;
  const voicePack = clonedPack;
  if (!voiceVector) return null;
  if (clonedPreview?.vector === voiceVector && clonedPreview.pack === voicePack) return clonedPreview.url;
  if (!engineReady || engineOccupied()) return null;
  owner.synthesizing = true;
  engineBusy = true;
  updateEngineControls();
  ui.synthStatus.textContent = `synthesizing a preview of “${clonedName}”… (a few seconds)`;
  try {
    const { pcm, sampleRate } = await call("synthesize", {
      text: PREVIEW_SENTENCE,
      seed: 0,
      voiceVector,
      voicePack,
      language: DEFAULT_SYNTHESIS_LANGUAGE,
    });
    // A reply belongs to the voice captured at submission, even if a later
    // enrollment or restored shared voice changed the selection while it ran.
    if (clonedVector !== voiceVector || clonedPack !== voicePack) return null;
    if (clonedPreview?.url) URL.revokeObjectURL(clonedPreview.url);
    clonedPreview = {
      vector: voiceVector,
      pack: voicePack,
      url: URL.createObjectURL(pcmToWavBlob(new Float32Array(pcm), sampleRate)),
    };
    return clonedPreview.url;
  } finally {
    owner.synthesizing = false;
    if (activePreview === owner) ui.synthStatus.textContent = "";
    engineBusy = false;
    updateEngineControls();
  }
}

/// The preview control beside the voice picker follows the selection: a preset plays its clip
/// at any time; the cloned voice needs a clone AND a loaded, idle engine, and says so.
function updatePreviewControl() {
  const button = ui.voicePreview;
  if (!button) return;
  // A live preview keeps its state until it stops: Synthesize is disabled DURING the cloned
  // preview's own synthesis, and refreshing here would cancel exactly the press that caused it.
  if (activePreview?.button === button) return;
  const cloned = ui.voice.value === "__cloned__";
  button.dataset.previewLabel = cloned ? `“${clonedName}”` : ui.voice.value;
  setPreviewButtonState(button, "idle");
  if (cloned) {
    const ready = Boolean(clonedVector) && !ui.speak.disabled;
    button.disabled = !ready;
    button.title = ready
      ? "Hear your cloned voice read the sample sentence (synthesized here, once)"
      : "A cloned voice is previewed by synthesizing it here, so the model must be loaded first";
  } else {
    button.disabled = false;
    button.title = "Hear this voice read the sample sentence";
  }
}
if (ui.voicePreview) {
  ui.voicePreview.addEventListener("click", () => {
    const button = ui.voicePreview;
    if (ui.voice.value === "__cloned__") playPreview(button, clonedPreviewUrl);
    else playPreview(button, previewClipUrl(ui.voice.value, SITE_VERSION));
  });
  // Synthesize's enabled state IS "engine loaded and idle"; every path that flips it (load,
  // synthesis start/end, cache clear) is a moment the cloned preview's availability changes.
  new MutationObserver(updatePreviewControl).observe(ui.speak, {
    attributes: true,
    attributeFilter: ["disabled"],
  });
}

for (const preset of PRESETS) {
  const option = document.createElement("option");
  option.value = preset.name;
  option.textContent = preset.name;
  ui.voice.appendChild(option);
}
{
  const cloned = document.createElement("option");
  cloned.value = "__cloned__";
  cloned.textContent = "my cloned voice";
  cloned.disabled = true;
  ui.voice.appendChild(cloned);
}
buildVoiceCards(PRESETS);
applySharedFragment();
updateVoiceCharacter();
updateReadingLimit();
void loadSavedVoices({ restore: !location.hash.startsWith("#v=") });

/// Partitions the engine actually armed, reported by the worker after hydration.
///
/// Read rather than assumed: the team is sized from the workers that genuinely parked, so a build
/// where they failed to start runs serially and must say so. A page that cannot tell 1 from 6 is
/// how a fully-serial run went unnoticed for a whole session.
let engineThreads = 1;

// The armed int8/fast-math route, straight from the engine. Surfaced in the ready line
// because the wasm build arms quantized codec paths by default while native does not:
// same seed + same artifact can differ in PCM bits by platform, and that must be
// discoverable without reading source (parity doctrine: no silent numerics switches).
let engineRoute = "";

// Total bytes the load call will stream into wasm, for the hydration progress bar.
let hydrateTotalBytes = 0;

async function boot() {
  // Surface, don't just record: the breadcrumb only helps if somebody reads it back.
  const crash = reportPreviousCrash();
  clearStage();

  // The sender's model is session-local. Opening the link must not substitute
  // the standard cached artifact or allocate its worker before the user chooses.
  if (sharedLocalSource) {
    ui.dlStatus.textContent = "Choose the matching local model folder for this shared utterance.";
    return;
  }
  await initializeWorker();
  const bootWorker = worker;

  // Persistence contract: the model downloads ONCE and stays in this browser's storage until
  // "Clear model cache". When a complete cache exists the page normally hydrates on open —
  // consent is for the download, not for using what was already approved and downloaded.
  //
  // UNLESS the previous visit died during hydration. Auto-loading into a hydration that kills the
  // tab makes the page unreachable: every visit re-crashes before anything can be clicked, so the
  // user cannot even reach the button that clears the cache. That happened on an iPhone, and it is
  // a trap of our own making — the cached model turns the site into a brick.
  //
  // A crash breadcrumb that names a hydration stage is therefore treated as a refusal to retry
  // automatically. The user can still load deliberately, and is pointed at the standalone reset
  // page, which loads no engine at all and so cannot crash for the same reason.
  const crashedHydrating =
    crash?.stage && !["compile-module", "create-memory", "instantiate"].includes(crash.stage);
  const cached = await cachedBytes();
  if (worker !== bootWorker || modelLoading || engineReady || localCandidate) return;

  if (crashedHydrating) {
    // The detail is the whole point on a device that was killed by the OS. It carries how far
    // staging got and how large linear memory was at that instant, and a tab reclaimed by iOS
    // reports nothing else at all — no error, no unload, no callback. Showing only the stage name
    // threw away the one measurement that says whether the ceiling was hit and where.
    ui.dlStatus.innerHTML =
      `The previous visit stopped during <b>${crash.stage}</b>` +
      `${crash.detail ? ` — <code>${crash.detail}</code>` : ""}, so the model was not loaded ` +
      `automatically this time. Press “Download &amp; load model…” to try again, or ` +
      `<a href="reset.html">clear the cached model</a> if it keeps failing.`;
    ui.loadModel.classList.remove("hidden");
    updateEngineControls();
    return;
  }
  if (crash) {
    ui.dlStatus.textContent = `Note: the previous visit ended during “${crash.stage}”.`;
  }

  // Say the hard thing BEFORE the download, not after the tab dies.
  //
  // Hydration's resident set is ~2.45 GB, and that is not a tuning problem: 1.31 GB is the q8
  // artifact (read in place, zero-copy), 0.70 GB the widened codec, and the remaining 0.34 GB is
  // spread across 477 small f32 tensors with no dominant one. iOS Safari caps a tab well below
  // that once its own overhead is counted, so on an iPhone this reliably kills the tab — after a
  // 1.86 GB download the visitor has already paid for.
  //
  // The page still ALLOWS the attempt: it is the visitor's device, and the ceiling is a measured
  // expectation rather than a certainty. It just refuses to spend someone's bandwidth on a likely
  // crash without saying so first.
  if (isMemoryConstrainedDevice()) {
    ui.memoryWarning.innerHTML =
      `<b>This may not work on a phone.</b> Loading the model needs about 1.9 GB of memory at ` +
      `once, and mobile Safari allows a tab roughly 2 GB — so it is close, and it depends on the ` +
      `device. The download is 1.86 GB. If the tab crashes while loading, that is why, and a ` +
      `desktop browser will work. You can also <a href="reset.html">clear the cached model</a> ` +
      `afterwards.`;
    ui.memoryWarning.classList.remove("hidden");
  }
  if (cached >= TOTAL_BYTES) {
    ui.dlStatus.textContent = "Model cached. Verifying and loading…";
    await loadFromStore();
  } else if (cached > 0) {
    ui.dlStatus.textContent = `${gigabytes(cached)} GB of a partial download cached; click to resume.`;
  }
}

/// True on devices whose per-tab memory ceiling sits below what hydration needs.
///
/// Sniffs the platform rather than measuring, because there is no way to ASK a browser for its
/// tab ceiling, and the one measurement available — allocating until it fails — IS the crash
/// being avoided. iPadOS is caught by the touch test rather than the userAgent: it reports itself
/// as "MacIntel", so a string check alone would miss every iPad.
function isMemoryConstrainedDevice() {
  const ua = navigator.userAgent;
  const iOS =
    /iPhone|iPad|iPod/.test(ua) ||
    (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  if (iOS) return true;
  // Android and small laptops. deviceMemory is coarse (rounded, capped at 8) and absent in
  // Safari, so it can only ever ADD a warning here, never clear one.
  return typeof navigator.deviceMemory === "number" && navigator.deviceMemory <= 4;
}

/// The visualization containers, by id. Kept here rather than imported from viz.js because this
/// must work even if viz.js failed to load at all.
const VIZ_CONTAINERS = [
  "anatomy-viz",
  "rvq-viz",
  "seams-viz",
  "speed-ladder",
  "wasm-stepper",
  "rms-bars",
];

/// Stop the page's decorative DOM from competing with the engine for a small device's memory.
///
/// Two things, and the teardown is not redundant with the flag. viz.js builds lazily on scroll but
/// ALSO on a 3.5-second timeout, so on a phone the visualizations are already built and animating
/// long before anyone presses load — the flag only prevents future builds. An iPhone that reached
/// "ready to speak" died on the very next scroll, with the engine resident at 1.61 GB; these
/// scenes are live SVG with their own animation loops, and they are what scrolling was touching.
///
/// Only on devices that need it, and only for this page view: a reload brings the whole page back.
function releasePageMemoryForEngine() {
  globalThis.__fttsEngineResident = true;
  if (!isMemoryConstrainedDevice()) return;
  for (const id of VIZ_CONTAINERS) {
    const node = document.getElementById(id);
    if (!node) continue;
    // replaceChildren() drops the subtree, its animation loops, and its compositor layers.
    node.replaceChildren();
    node.classList.add("hidden");
  }
  // Then the rest of the page below the playground.
  //
  // Scrolling is what kills it. iOS Safari synthesized successfully and then died on the scroll
  // down to the player, and the engine is not what moved — compositing is. Ten sections of
  // marketing page with 27 reveal-animated blocks each want a layer as they come into view, and
  // at ~1.6 GB resident there is nothing left to give them.
  //
  // Only the playground survives, and only on a device that needs it, and only until reload.
  // Someone who loaded a 1.86 GB model came for the playground; the prose can wait for a tab
  // that is not holding a neural network.
  for (const section of document.querySelectorAll("section")) {
    if (section.id === "playground" || section.id === "top") continue;
    section.remove();
  }
  // Reveal observers on surviving nodes have nothing left to reveal, and the animations
  // themselves are layer-creating. Show everything, animate nothing.
  for (const revealed of document.querySelectorAll(".reveal")) {
    revealed.classList.remove("reveal");
  }
  const note = document.getElementById("viz-note");
  if (note) {
    note.textContent =
      "The rest of this page is hidden while the model is loaded, so the engine has this " +
      "device's memory to itself. Reload without loading the model to read it.";
    note.classList.remove("hidden");
  }
}

async function getModelFiles(requestType, onProgress) {
  // The worker owns the OPFS sync handle. It can flush each completed range
  // without copying the whole file into a replacement writable on every chunk.
  const fullVerify = new URLSearchParams(location.search).has("fullverify");
  await initializeWorker();
  checkModelLoading();
  const { files } = await call(requestType, { fullVerify }, [], onProgress);
  checkModelLoading();
  return files;
}

async function hydrateModel(files, local = null) {
  ui.dlStatus.textContent = local ? `Loading local model · ${local.name}…` : "Hydrating the engine (this takes a minute at wasm speed)…";
  hydrateTotalBytes = (files.codec?.bytes ?? 0) + files.fttsq.bytes;
  let loaded;
  let restarted = false;
  let retriedSerial = false;
  for (;;) {
    checkModelLoading();
    try {
      loaded = await call("load", {
        fttsq: files.fttsq, codec: files.codec, vocab: files.vocab, merges: files.merges, tokenizerConfig: files.tokenizerConfig,
        // Restore the standard route only after the current worker validates
        // its replacement. Download or layout failures keep the local engine.
        freshWorker: !local && workerSerialMode === "q8-compatibility",
      });
      break;
    } catch (error) {
      if (modelLoadCancelled || error.name === "AbortError") throw error;
      if (error.retryFreshWorker === true && !restarted) {
        restarted = true;
        const keepSerial = Boolean(local && workerSerialMode === "q8-compatibility");
        retireWorker(error);
        ui.dlStatus.textContent = "Preparing a fresh engine for the verified model…";
        await initializeWorker(keepSerial);
      } else if (error.retrySerialQ8 === true && local && !workerSerialMode && !retriedSerial) {
        retriedSerial = true;
        retireWorker(error);
        ui.dlStatus.textContent = "Starting the serial engine for this model's Q8 text embeddings…";
        await initializeWorker(true);
      } else {
        throw error;
      }
      // Retry the same verified File snapshots and tokenizer strings. No
      // download, source reselection, or unbounded worker-restart loop occurs.
      checkModelLoading();
    }
  }
  checkModelLoading();
  if (local !== lastModelSource) {
    // A partial reading and a synthesized preview belong to the old artifact.
    // Keep the playable/downloadable recording, but never splice different models.
    unfinishedReading = null;
    if (clonedPreview?.url) URL.revokeObjectURL(clonedPreview.url);
    clonedPreview = null;
  }
  lastModelSource = activeLocalModel = local;
  sharedLocalSource = Boolean(local);
  engineThreads = loaded?.threads ?? 1;
  ui.dlBar.style.width = "100%";
  ui.dlStatus.textContent = (engineThreads > 1 ? `Model loaded - ${engineThreads} kernel threads.` : "Model loaded (single thread).") +
    (engineRoute ? ` int8 route: ${engineRoute}.` : "") +
    (workerSerialMode === "q8-compatibility" ? " Serial Q8 compatibility." : workerSerialMode === "requested" ? " Serial engine requested." : "") +
    " Ready to speak.";
  engineReady = true;
  if (local) {
    ui.loadModel.textContent = "Use standard model…";
    ui.loadModel.classList.remove("hidden");
  } else {
    localCandidate = null;
    resumeModelLoad = null;
    ui.loadModel.textContent = "Download & load model…";
    ui.loadModel.classList.add("hidden");
  }
}

async function loadLocalModel(selection) {
  if (!selection || engineOccupied()) return;
  clearError();
  const previousStatus = ui.dlStatus.textContent;
  const previousWidth = ui.dlBar.style.width;
  localCandidate = selection;
  loadingLocal = modelLoading = true;
  modelLoadCancelled = false;
  localVerification = new AbortController();
  updateEngineControls();
  ui.consent.classList.add("hidden");
  const previousWorker = worker;
  const previousReady = engineReady;
  let verified = false;
  let loadingEngine = false;
  try {
    const files = await readLocalModel(selection, localVerification.signal, ({ asset, bytesDone, bytesTotal }) => {
      ui.dlBar.style.width = `${(100 * bytesDone / bytesTotal).toFixed(1)}%`;
      ui.dlStatus.textContent = `Verifying local ${asset} · ${Math.floor(100 * bytesDone / bytesTotal)}%`;
    });
    checkModelLoading();
    verified = true;
    localVerification = null;
    resumeModelLoad = null;
    // The worker keeps a ready model during layout and checksum validation.
    // Once it starts hydration it disposes of the superseded Wasm engine.
    releasePageMemoryForEngine();
    await initializeWorker();
    checkModelLoading();
    loadingEngine = true;
    await hydrateModel(files, selection);
  } catch (error) {
    const keptPrevious = error.previousEngineReady && previousReady && worker === previousWorker;
    if (loadingEngine && !keptPrevious) {
      retireWorker(error);
      clearStage();
      ui.dlStatus.textContent = error.name === "AbortError" ? "Local model loading stopped." : "Local model failed to load.";
    } else {
      ui.dlStatus.textContent = previousStatus;
      ui.dlBar.style.width = previousWidth;
      // A verification failure needs a corrected selection. Stop permits a retry
      // with the same immutable snapshots, without disturbing a working engine.
      if (!verified && error.name !== "AbortError") localCandidate = activeLocalModel;
      if (!previousReady && !verified && error.name === "AbortError") ui.dlStatus.textContent = "Local verification stopped.";
    }
    if (error.name !== "AbortError") showError(error);
    if (!engineReady || activeLocalModel) ui.loadModel.classList.remove("hidden");
  } finally {
    localVerification = null;
    loadingLocal = modelLoading = false;
    updateEngineControls();
  }
}

async function loadFromStore() {
  if (engineOccupied()) return;
  const previous = readyLocalModel();
  let hydrationStarted = false;
  modelLoading = true;
  modelLoadCancelled = false;
  if (!previous) engineReady = false;
  updateEngineControls();
  releasePageMemoryForEngine();
  ui.loadModel.classList.add("hidden");
  try {
    const files = await getModelFiles("cachedModel", ({ bytesDone, bytesTotal, phase, asset }) => {
      ui.dlBar.style.width = `${((bytesDone / bytesTotal) * 100).toFixed(1)}%`;
      ui.dlStatus.textContent = `${phase} ${asset ?? ""}: ${gigabytes(bytesDone)} / ${gigabytes(bytesTotal)} GB`;
    });
    hydrationStarted = true;
    await hydrateModel(files);
  } catch (error) {
    modelLoadingFailed(error, loadFromStore, previous, hydrationStarted);
  } finally {
    modelLoading = false;
    updateEngineControls();
  }
}

function updateVoiceCharacter() {
  voiceSelectionRevision++;
  const preset = PRESETS.find((p) => p.name === ui.voice.value);
  ui.voiceCharacter.textContent =
    ui.voice.value === "__cloned__" ? clonedName + (clonedUsesReference ? " · transcript-backed cloning" : "") : (preset?.character ?? "");
  // A different voice means a different preview: stop the picker's control if it is live
  // (which also refreshes it), otherwise just refresh it.
  if (activePreview?.button === ui.voicePreview) stopPreview();
  else updatePreviewControl();
  updateSavedVoiceControls();
}
ui.voice.addEventListener("change", () => {
  updateVoiceCharacter();
  rememberSavedSelection(ui.voice.value === "__cloned__" ? activeSavedVoiceId : null);
});

function selectClonedVoice(vector, name, { savedId = null, remember = true, pack = null, usesReference = false } = {}) {
  if (clonedPreview?.url) URL.revokeObjectURL(clonedPreview.url);
  clonedPreview = null;
  clonedVector = vector;
  clonedPack = pack;
  clonedUsesReference = usesReference;
  clonedName = [...name.trim()].slice(0, 40).join("") || "my voice";
  activeSavedVoiceId = savedId;
  ui.cloneName.value = clonedName;
  const option = [...ui.voice.options].find((entry) => entry.value === "__cloned__");
  option.disabled = false;
  option.textContent = clonedName;
  ui.voice.value = "__cloned__";
  updateVoiceCharacter();
  if (remember) rememberSavedSelection(savedId);
}

function updateSavedVoiceControls() {
  const occupied = voiceLibraryBusy || engineOccupied();
  const selectedClone = ui.voice.value === "__cloned__" && Boolean(clonedVector);
  ui.exportVoice.disabled = occupied || !selectedClone;
  ui.exportVoice.textContent = voiceExportBusy ? "Exporting voice…" : clonedPack ? "Export .ftvoice pack" : "Export .spk voice";
  ui.voiceExportProfile.disabled = occupied || !selectedClone || !clonedPack;
  ui.voiceExportNote.textContent = !selectedClone ? "Select a cloned or imported voice to export it."
    : !clonedPack ? "This voice exports a 4 KB voiceprint with no recording."
    : ui.voiceExportProfile.value === "minimal" ? "Minimal keeps the voiceprint, consent and provenance. It removes recordings, transcripts and speech codes, so it uses QUICK cloning."
    : ui.voiceExportProfile.value === "original" ? "Original exports the exact retained file, including any reference recording it contains."
    : clonedUsesReference ? "Private removes reference recordings while keeping transcripts and speech codes for quality cloning. Your saved original stays unchanged."
    : "Private keeps your QUICK voiceprint, consent and source identity without a reference recording. Your saved original stays unchanged.";
  const blocked = !voiceLibraryReady || occupied;
  const hasClone = voiceLibraryReady && selectedClone;
  ui.saveVoice.disabled = blocked || !hasClone;
  ui.savedVoices.disabled = blocked || ui.savedVoices.options.length < 2;
  ui.renameSavedVoice.disabled = blocked || !hasClone || !activeSavedVoiceId;
  ui.deleteSavedVoice.disabled = blocked || !hasClone || !activeSavedVoiceId;
  ui.savedVoices.value = hasClone && activeSavedVoiceId ? activeSavedVoiceId : "";
}

function showVoiceLibraryError(error) {
  ui.savedVoiceStatus.textContent = `${error.message ?? error} Your current voice can still be exported.`;
}

function renderSavedVoices(snapshot) {
  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent = snapshot.voices.length ? "Choose a saved voice…" : "No saved voices yet";
  ui.savedVoices.replaceChildren(placeholder);
  for (const voice of snapshot.voices) {
    const option = document.createElement("option");
    option.value = voice.id;
    option.textContent = voice.name;
    ui.savedVoices.appendChild(option);
  }
  if (activeSavedVoiceId && !snapshot.voices.some((voice) => voice.id === activeSavedVoiceId)) {
    activeSavedVoiceId = null;
  }
  updateSavedVoiceControls();
  savedCastVoiceNames = new Map(snapshot.voices.map(voice => [voice.id, voice.name]));
  renderCastVoiceChoices();
}

function renderCastVoiceChoices() {
  const previousCastVoice = ui.castVoice.value;
  castVoiceNames = new Map([...savedCastVoiceNames,
    ...[...sessionProjectVoices].map(([id, voice]) => [id, voice.name])]);
  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent = castVoiceNames.size ? "Choose a voice…" : "No saved or project voices yet";
  ui.castVoice.replaceChildren(placeholder);
  for (const [id, name] of castVoiceNames) {
    const option = document.createElement("option");
    option.value = id;
    option.textContent = name + (sessionProjectVoices.has(id) ? " · project" : "");
    ui.castVoice.appendChild(option);
  }
  ui.castVoice.value = castVoiceNames.has(previousCastVoice) ? previousCastVoice : "";
  ui.castVoice.disabled = !castVoiceNames.size;
  ui.castAssign.disabled = !castVoiceNames.size;
  renderCastBindings();
}

function renderCastBindings() {
  ui.castList.replaceChildren();
  for (const [role, id] of castBindings) {
    const item = document.createElement("li");
    item.textContent = `${role} → ${castVoiceNames.get(id) ?? "removed voice"} `;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "pg-chip";
    remove.textContent = "Remove";
    remove.setAttribute("aria-label", `Remove assignment for ${role}`);
    remove.addEventListener("click", () => {
      castBindings.delete(role);
      ui.castStatus.textContent = `Removed the assignment for ${role}.`;
      renderCastBindings();
      updatePronunciationPreview();
    });
    item.appendChild(remove);
    ui.castList.appendChild(item);
  }
}

ui.castAssign.addEventListener("click", () => {
  try {
    const role = ui.castRole.value.trim();
    assignCastRole(castBindings, role, ui.castVoice.value);
    renderCastBindings();
    ui.castStatus.textContent = `Assigned ${castVoiceNames.get(ui.castVoice.value)} to ${role}. This cast stays in this tab.`;
    updatePronunciationPreview();
  } catch (error) {
    ui.castStatus.textContent = error.message;
  }
});

function rememberSavedSelection(id) {
  if (!voiceLibraryReady) return;
  void voiceLibrary.select(id).catch(showVoiceLibraryError);
}

async function loadSavedVoices({ restore = false } = {}) {
  const revision = voiceSelectionRevision;
  try {
    const snapshot = await voiceLibrary.list();
    voiceLibraryReady = true;
    renderSavedVoices(snapshot);
    const selected = snapshot.voices.find((voice) => voice.id === snapshot.selectedId);
    // A late database open must never replace a voice the user or a shared URL selected.
    if (restore && revision === voiceSelectionRevision && selected) {
      selectClonedVoice(selected.vector, selected.name, {
        savedId: selected.id, remember: false, pack: selected.pack, usesReference: selected.usesReference,
      });
      ui.savedVoiceStatus.textContent = `Restored “${selected.name}” from this browser.`;
    } else if (restore && revision !== voiceSelectionRevision) {
      rememberSavedSelection(ui.voice.value === "__cloned__" ? activeSavedVoiceId : null);
    }
  } catch (error) {
    showVoiceLibraryError(error);
  } finally {
    updateSavedVoiceControls();
  }
}

async function changeSavedVoice(operation, apply, message) {
  if (!voiceLibraryReady || voiceLibraryBusy || engineOccupied()) return;
  const revision = voiceSelectionRevision;
  voiceLibraryBusy = true;
  updateSavedVoiceControls();
  try {
    const result = await operation();
    if (revision === voiceSelectionRevision) apply(result);
    renderSavedVoices(result);
    ui.savedVoiceStatus.textContent = message(result);
  } catch (error) {
    showVoiceLibraryError(error);
  } finally {
    voiceLibraryBusy = false;
    updateSavedVoiceControls();
  }
}

const useSavedVoice = ({ voice }) => {
  selectClonedVoice(voice.vector, voice.name, {
    savedId: voice.id, remember: false, pack: voice.pack, usesReference: voice.usesReference,
  });
};
ui.saveVoice.addEventListener("click", () => {
  if (ui.voice.value !== "__cloned__" || !clonedVector) return;
  const vector = new Float32Array(clonedVector);
  const recipe = { pack: clonedPack, usesReference: clonedUsesReference };
  const name = ui.cloneName.value.trim() || clonedName;
  void changeSavedVoice(
    () => voiceLibrary.save(name, vector, recipe), useSavedVoice,
    ({ voice, created }) => created ? `Saved “${voice.name}” in this browser.` : `This voice was already saved as “${voice.name}”.`,
  );
});
ui.savedVoices.addEventListener("change", () => {
  const id = ui.savedVoices.value;
  if (!id) return;
  void changeSavedVoice(
    () => voiceLibrary.select(id), useSavedVoice,
    ({ voice }) => `Selected “${voice.name}”.`,
  );
});
ui.renameSavedVoice.addEventListener("click", () => {
  const id = activeSavedVoiceId;
  if (!id) return;
  const name = ui.cloneName.value;
  void changeSavedVoice(
    () => voiceLibrary.rename(id, name), useSavedVoice,
    ({ voice }) => `Renamed to “${voice.name}”.`,
  );
});
ui.deleteSavedVoice.addEventListener("click", () => {
  const id = activeSavedVoiceId;
  if (!id || !confirm(`Delete “${clonedName}” from this browser's saved voices? Export the voice first if you want a backup.`)) return;
  void changeSavedVoice(
    () => voiceLibrary.remove(id),
    () => {
      if (clonedPreview?.url) URL.revokeObjectURL(clonedPreview.url);
      clonedPreview = null;
      clonedVector = null;
      clonedPack = null;
      clonedUsesReference = false;
      activeSavedVoiceId = null;
      ui.cloneName.value = "";
      const option = [...ui.voice.options].find((entry) => entry.value === "__cloned__");
      option.disabled = true;
      option.textContent = "my cloned voice";
      ui.voice.value = PRESETS[0].name;
      updateVoiceCharacter();
    },
    () => "Deleted the saved voice from this browser.",
  );
});
window.addEventListener("focus", () => {
  if (voiceLibraryReady && !voiceLibraryBusy) void loadSavedVoices();
});

ui.importVoice.addEventListener("click", () => ui.voiceFile.click());
ui.voiceFile.addEventListener("change", async () => {
  const file = ui.voiceFile.files[0];
  ui.voiceFile.value = ""; // A failed or previously imported file can be selected again.
  if (!file || engineOccupied()) return;
  clearError();
  const request = ++voiceSelectionRevision;
  try {
    const { vector, pack, usesReference } = await readVoiceFile(file, async (voicePack) => {
      await initializeWorker();
      const inspected = await call("inspectVoice", { voicePack });
      return { vector: new Float32Array(inspected.vector), usesReference: inspected.usesReference };
    });
    if (request !== voiceSelectionRevision || engineOccupied()) return;
    selectClonedVoice(vector, file.name.replace(/\.(?:spk|ftvoice)$/i, ""), { pack, usesReference });
    ui.recordStatus.textContent = usesReference
      ? `Imported “${clonedName}” with its reference transcript and speech codes.`
      : `Imported “${clonedName}”.`;
  } catch (error) {
    if (request === voiceSelectionRevision) showError(error);
  }
});

ui.voiceExportProfile.addEventListener("change", updateSavedVoiceControls);
ui.exportVoice.addEventListener("click", async () => {
  if (engineOccupied() || voiceLibraryBusy || ui.voice.value !== "__cloned__" || !clonedVector) return;
  clearError();
  const revision = voiceSelectionRevision;
  const name = clonedName;
  const packed = Boolean(clonedPack);
  const profile = packed ? ui.voiceExportProfile.value : "original";
  try {
    if (packed && (!(clonedPack instanceof Uint8Array) || !clonedPack.byteLength || clonedPack.byteLength > MAX_VOICE_FILE_BYTES)) {
      throw new Error("Choose a .ftvoice pack no larger than 64 MiB.");
    }
    if (!["private", "minimal", "original"].includes(profile)) throw new Error("Choose Private, Minimal or Original for the voice export.");
    // Snapshot before any await. Transfer only this owned copy: the selected voice
    // and saved library must retain the complete original recipe for synthesis.
    let bytes = packed ? clonedPack.slice() : encodeSpeakerVector(clonedVector);
    voiceExportBusy = true;
    updateEngineControls();
    ui.voiceExportStatus.textContent = `Preparing “${name}” for export…`;
    if (packed && profile !== "original") {
      const exported = await exportVoiceProfile(bytes, profile);
      if (!(exported.voicePack instanceof ArrayBuffer) || !exported.voicePack.byteLength || exported.voicePack.byteLength > MAX_VOICE_FILE_BYTES) {
        throw new Error("The converter returned an invalid voice export.");
      }
      bytes = new Uint8Array(exported.voicePack);
    }
    const blob = new Blob([bytes], { type: "application/octet-stream" });
    const url = URL.createObjectURL(blob);
    try {
      const link = document.createElement("a");
      link.href = url;
      link.download = (name.replace(/[^\p{L}\p{N} _-]/gu, "").trim() || "voice") +
        (packed && profile !== "original" ? `-${profile}` : "") + (packed ? ".ftvoice" : ".spk");
      link.click();
    }
    finally { setTimeout(() => URL.revokeObjectURL(url), 10_000); }
    ui.voiceExportStatus.textContent = `Exported “${name}”${packed ? ` · ${profile} profile` : ""}. Your current voice and saved original are unchanged.`;
  } catch (error) {
    ui.voiceExportStatus.textContent = `Could not export “${name}”. Your original voice is unchanged.`;
    if (revision === voiceSelectionRevision) {
      showError(error);
    }
  } finally {
    voiceExportBusy = false;
    updateEngineControls();
  }
});

// The voices section: one card per preset, plus a card for cloning your own. Picking a
// card selects that voice in the playground and jumps there.
function buildVoiceCards(presets) {
  if (!ui.voiceCards) return;
  const jumpToPlayground = (focusTarget) => {
    document.getElementById("playground").scrollIntoView();
    if (focusTarget) focusTarget.focus({ preventScroll: true });
  };
  for (const preset of presets) {
    const card = document.createElement("div");
    card.className = "pg-card rounded-2xl border border-white/5 bg-black/40 p-6";
    const name = document.createElement("div");
    name.className = "pg-voice-name";
    name.textContent = preset.name;
    const character = document.createElement("p");
    character.className = "pg-note pg-voice-char mb-3";
    character.textContent = preset.character ?? "";
    const use = document.createElement("button");
    use.className = "pg-btn";
    use.textContent = "Use this voice";
    use.addEventListener("click", () => {
      ui.voice.value = preset.name;
      updateVoiceCharacter();
      rememberSavedSelection(null);
      jumpToPlayground(ui.text);
    });
    // The clip plays right here, before the model exists: comparing eighteen voices must not
    // cost eighteen trips to the playground.
    const preview = makePreviewButton(preset.name);
    preview.addEventListener("click", () =>
      playPreview(preview, previewClipUrl(preset.name, SITE_VERSION)),
    );
    const actions = document.createElement("div");
    actions.className = "flex flex-wrap items-center gap-2";
    actions.append(preview, use);
    card.append(name, character, actions);
    ui.voiceCards.appendChild(card);
  }
  const cloneCard = document.createElement("div");
  cloneCard.className = "pg-card rounded-2xl border border-emerald-500/25 bg-black/40 p-6";
  const cloneName = document.createElement("div");
  cloneName.className = "pg-voice-name";
  cloneName.textContent = "your voice";
  const cloneNote = document.createElement("p");
  cloneNote.className = "pg-note pg-voice-char mb-3";
  cloneNote.textContent =
    "Read a short script into your microphone; the speaker encoder runs locally and the recording is discarded.";
  const cloneBtn = document.createElement("button");
  cloneBtn.className = "pg-btn";
  cloneBtn.textContent = "Clone it in the playground";
  cloneBtn.addEventListener("click", () => jumpToPlayground(ui.record));
  cloneCard.append(cloneName, cloneNote, cloneBtn);
  ui.voiceCards.appendChild(cloneCard);
}

function updateCharCount() {
  if (!ui.charCount) return;
  ui.charCount.textContent = `${ui.text.value.length} / ${ui.text.maxLength}`;
  updatePronunciationPreview();
}

function updatePronunciationPreview() {
  ui.pronunciationPreview.textContent = "";
  ui.pronunciationTrace.textContent = "";
  const scriptMode = ui.readSections.checked && ui.readingFormat.value === "jsonl";
  ui.passageStatus.textContent = "";
  if (!scriptMode && !ui.pronunciations.value) return;
  try {
    const draft = scriptMode
      ? preparePassageScript(ui.text.value, ui.pronunciations.value, ui.language.value, undefined, castBindings)
      : preparePronunciation(ui.text.value, ui.pronunciations.value, ui.text.maxLength);
    if (scriptMode) {
      const languages = [...new Set(draft.sections.map(section => section.language))].join(", ");
      ui.passageStatus.textContent = `${draft.passages.length} passages · ${draft.sections.length} sections · ${languages}`;
    }
    if (!ui.pronunciations.value) return;
    const { matches } = draft;
    const spoken = scriptMode ? draft.passages.map(p => `[${[p.language, p.voice].filter(Boolean).join(" · ")}] ${p.text}`).join("\n") : draft.text;
    // The browser tokenizer applies Unicode NFC before encoding.
    ui.pronunciationPreview.textContent = `Spoken text · ${spoken.normalize("NFC")}`;
    ui.pronunciationTrace.textContent = matches.length
      ? matches.map(({ surface, spoken, count }) => `${surface} → ${spoken} (×${count})`).join(" · ")
      : "No pronunciation entries match this text.";
  } catch (error) {
    if (scriptMode) ui.passageStatus.textContent = error.message;
    if (ui.pronunciations.value) ui.pronunciationTrace.textContent = error.message;
  }
}
ui.text.addEventListener("input", updateCharCount);
ui.pronunciations.addEventListener("input", updatePronunciationPreview);
function updateReadingLimit() {
  const scriptMode = ui.readSections.checked && ui.readingFormat.value === "jsonl";
  ui.readingFormatWrap.classList.toggle("hidden", !ui.readSections.checked);
  ui.passageHelp.classList.toggle("hidden", !scriptMode);
  ui.text.maxLength = scriptMode ? PASSAGE_SOURCE_LIMIT : ui.readSections.checked ? READING_TEXT_LIMIT : 600;
  updateCharCount();
}
ui.readSections.addEventListener("change", updateReadingLimit);
ui.readingFormat.addEventListener("change", updateReadingLimit);
ui.language.addEventListener("change", updatePronunciationPreview);
ui.passageExample.addEventListener("click", () => {
  ui.text.value = '{"text":"Hello, and welcome.","language":"en"}\n{"text":"Bonjour et bienvenue.","language":"fr","voice":"aria"}';
  updateCharCount();
  ui.text.focus();
});

// One-click sample texts, kept short so a first try returns quickly. At 0.31x real time a
// sentence is seconds of compute rather than the minutes the single-threaded build cost.
const SAMPLE_TEXTS = [
  PREVIEW_SENTENCE, // what every ▶ preview says, so Synthesize reproduces what was just heard
  "When sunlight strikes raindrops in the air, they act as a prism and form a rainbow.",
  "I am a voice model running in a browser tab, with no server behind me.",
];
{
  const samplesWrap = document.getElementById("samples");
  if (samplesWrap) {
    for (const sample of SAMPLE_TEXTS) {
      const chip = document.createElement("button");
      chip.className = "pg-chip";
      chip.style.cursor = "pointer";
      chip.textContent = `${sample.slice(0, 34)}…`;
      chip.title = sample;
      chip.addEventListener("click", () => {
        ui.text.value = ui.readSections.checked && ui.readingFormat.value === "jsonl"
          ? JSON.stringify({ text: sample }) : sample;
        updateCharCount();
        ui.text.focus();
      });
      samplesWrap.appendChild(chip);
    }
  }
}

ui.dice.addEventListener("click", () => {
  ui.seed.value = String(Math.floor(Math.random() * 100000));
});

// Ctrl+Enter / Cmd+Enter synthesizes from anywhere in the playground.
document.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && !ui.speak.disabled) {
    event.preventDefault();
    ui.speak.click();
  }
});

// Min/max envelope of the finished PCM, drawn once per synthesis.
function drawWaveform(samples) {
  const canvas = ui.waveCanvas;
  if (!canvas) return;
  const width = Math.max(300, Math.floor(canvas.clientWidth || canvas.parentElement.clientWidth));
  canvas.width = width * (window.devicePixelRatio || 1);
  canvas.height = 72 * (window.devicePixelRatio || 1);
  canvas.style.width = `${width}px`;
  canvas.style.height = "72px";
  const ctx = canvas.getContext("2d");
  ctx.scale(window.devicePixelRatio || 1, window.devicePixelRatio || 1);
  ctx.clearRect(0, 0, width, 72);
  const mid = 36;
  const perPixel = Math.max(1, Math.floor(samples.length / width));
  ctx.fillStyle = "rgba(52, 211, 153, 0.75)";
  for (let x = 0; x < width; x += 1) {
    let lo = 0;
    let hi = 0;
    const start = x * perPixel;
    for (let i = start; i < Math.min(start + perPixel, samples.length); i += 1) {
      if (samples[i] < lo) lo = samples[i];
      if (samples[i] > hi) hi = samples[i];
    }
    const top = mid - hi * 32;
    const bottom = mid - lo * 32;
    ctx.fillRect(x, top, 1, Math.max(1, bottom - top));
  }
  canvas.classList.remove("hidden");
}

// The download is 2 GB: never start it on a bare click. The first button only reveals the
// consent panel (size, storage location, resumability, removal); the download starts from
// explicit consent, and progress then reports rate and estimated time remaining from a
// rolling throughput window.
ui.chooseLocalModel.addEventListener("click", () => {
  if (!engineOccupied()) ui.modelFolder.click();
});
ui.modelFolder.addEventListener("change", () => {
  if (engineOccupied() || !ui.modelFolder.files?.length) return;
  try {
    return loadLocalModel(selectLocalModelFiles(ui.modelFolder.files));
  } catch (error) {
    showError(error);
  } finally {
    ui.modelFolder.value = "";
  }
});
ui.retryLocalModel.addEventListener("click", () => loadLocalModel(localCandidate));

ui.loadModel.addEventListener("click", () => {
  if (engineOccupied()) return;
  clearError();
  if (resumeModelLoad) {
    const retry = resumeModelLoad;
    resumeModelLoad = null;
    ui.loadModel.textContent = "Download & load model…";
    ui.loadModel.classList.add("hidden");
    return retry();
  }
  ui.consent.classList.remove("hidden");
  ui.loadModel.classList.add("hidden");
});

ui.consentNo.addEventListener("click", () => {
  ui.consent.classList.add("hidden");
  ui.loadModel.classList.remove("hidden");
});

ui.consentYes.addEventListener("click", downloadAndLoadModel);
async function downloadAndLoadModel() {
  if (engineOccupied()) return;
  const previous = readyLocalModel();
  let hydrationStarted = false;
  modelLoading = true;
  modelLoadCancelled = false;
  if (!previous) engineReady = false;
  updateEngineControls();
  releasePageMemoryForEngine();
  ui.consent.classList.add("hidden");
  ui.loadModel.classList.add("hidden");
  const samples = [];
  const eta = (bytesDone, bytesTotal) => {
    const now = performance.now();
    samples.push([now, bytesDone]);
    while (samples.length > 2 && now - samples[0][0] > 10_000) samples.shift();
    const [t0, b0] = samples[0];
    const rate = (bytesDone - b0) / Math.max(now - t0, 1) * 1000; // bytes/s
    if (rate < 1024) return "";
    const remaining = (bytesTotal - bytesDone) / rate;
    const minutes = Math.floor(remaining / 60);
    const seconds = Math.round(remaining % 60);
    const speed = rate >= 1024 ** 2 ? `${(rate / 1024 ** 2).toFixed(1)} MB/s` : `${(rate / 1024).toFixed(0)} kB/s`;
    return ` · ${speed} · ~${minutes ? `${minutes}m ` : ""}${seconds}s left`;
  };
  try {
    const files = await getModelFiles("download", ({ bytesDone, bytesTotal, phase, asset }) => {
      ui.dlBar.style.width = `${((bytesDone / bytesTotal) * 100).toFixed(1)}%`;
      const tail = phase === "downloading" ? eta(bytesDone, bytesTotal) : "";
      ui.dlStatus.textContent = `${phase} ${asset ?? ""}: ${gigabytes(bytesDone)} / ${gigabytes(bytesTotal)} GB${tail}`;
    });
    hydrationStarted = true;
    await hydrateModel(files);
  } catch (error) {
    modelLoadingFailed(error, downloadAndLoadModel, previous, hydrationStarted);
  } finally {
    modelLoading = false;
    updateEngineControls();
  }
}

ui.speak.addEventListener("click", () => synthesizeReading());
ui.resumeReading.addEventListener("click", () => {
  if (unfinishedReading) return synthesizeReading(unfinishedReading);
});

async function synthesizeReading(retry = null) {
  if (!engineReady || engineOccupied()) return;
  clearError();
  let spokenText;
  let passageScript = retry?.passageScript;
  if (!retry) {
    try {
      if (ui.readSections.checked && ui.readingFormat.value === "jsonl") {
        passageScript = preparePassageScript(ui.text.value, ui.pronunciations.value, ui.language.value, supportedLanguages, castBindings);
        spokenText = ui.text.value;
      } else {
        spokenText = preparePronunciation(ui.text.value, ui.pronunciations.value, ui.text.maxLength).text;
      }
    } catch (error) {
      showError(error);
      return;
    }
  }
  engineBusy = true;
  updateEngineControls();
  ui.stopSynthesis.classList.remove("hidden");
  ui.synthBar.style.width = "10%";
  const startedAt = performance.now();
  const reading = Boolean(retry) || ui.readSections.checked;
  const streaming = engineStreaming;
  const livePlayback = streaming && ui.playWhileGenerating.checked;
  let generatedSeconds = 0;
  if (reading || streaming) {
    stopPreview();
    ui.player.pause();
    readingController = new AbortController();
  }
  const ticker = reading ? null : setInterval(() => {
    const seconds = ((performance.now() - startedAt) / 1000).toFixed(0);
    // The engine reports its own team width at load; say what THIS session is actually running
    // rather than a figure baked in at authoring time, which is how the previous copy ended up
    // claiming "single-thread ... a couple of minutes" on a six-partition build ~6x faster.
    const how = engineThreads > 1 ? `${engineThreads} threads` : "single thread";
    ui.synthStatus.textContent = livePlayback
      ? `synthesizing… ${seconds}s · ${generatedSeconds.toFixed(1)}s of audio generated (${how})`
      : `synthesizing… ${seconds}s (${how})`;
    // Progress paced to the measured rate: roughly 3.2 s of compute per second of speech.
    ui.synthBar.style.width = `${Math.min(90, 10 + seconds * 8)}%`;
  }, 500);
  function publishRecording(result, language, interruption) {
    const { pcm, sampleRate, elapsedMs } = result;
    const samples = new Float32Array(pcm);
    setWavBlob(pcmToWavBlob(samples, sampleRate));
    lastSamples = samples;
    lastSampleRate = sampleRate;
    // This is the latest downloadable audio, which may be an explicitly marked
    // interrupted recording. Only complete runs qualify for conformance checks.
    globalThis.__fttsLastPcm = samples;
    globalThis.__fttsLastSampleRate = sampleRate;
    const requestedLanguages = passageScript
      ? [...new Set(passageScript.sections.map(section => section.language))] : [language];
    globalThis.__fttsLastRequestedLanguages = requestedLanguages;
    globalThis.__fttsLastLanguage = requestedLanguages.length === 1 ? requestedLanguages[0] : null;
    globalThis.__fttsLastRecordingComplete = !interruption;
    lastMp3Blob = null;
    drawWaveform(samples);
    ui.player.src = wavObjectUrl();
    setReadingCaptions(reading ? result.cues : [], sampleRate);
    ui.player.classList.remove("hidden");
    ui.playAgain.classList.remove("hidden");
    ui.download.classList.remove("hidden");
    ui.downloadMp3.classList.remove("hidden");
    const audioSeconds = samples.length / sampleRate;
    if (interruption) {
      const partial = result.completedSections < result.totalSections;
      const outcome = interruption.name === "AbortError" ? "stopped" : "interrupted";
      ui.synthStatus.textContent = `Synthesis ${outcome}. ${audioSeconds.toFixed(1)}s retained · ${result.completedSections} of ${result.totalSections} sections generated. ${partial ? "Partial recording" : "Recording"} ready to play or download.`;
      ui.synthBar.style.width = `${100 * result.completedSections / result.totalSections}%`;
      // Stop/error preserves the received audio, never starts a new playback.
      ui.player.pause();
      ui.player.load();
      ui.player.currentTime = (result.resumeSample ?? 0) / sampleRate;
      return;
    }
    ui.synthStatus.textContent = `${audioSeconds.toFixed(1)}s of audio in ${(elapsedMs / 1000).toFixed(1)}s (${(audioSeconds / (elapsedMs / 1000)).toFixed(2)}× real time)`;
    ui.synthBar.style.width = "100%";
    if (result.resumeSample != null) {
      // An interrupted audio device can resume on different speakers. Leave
      // playback under listener control with the finished WAV cued to the tail.
      ui.player.load();
      const resumeAt = result.resumeSample / sampleRate;
      ui.player.currentTime = resumeAt;
      ui.synthStatus.textContent += ` · ${retry ? "Reading resumed." : "Playback interrupted."} Press Play to continue at ${resumeAt.toFixed(1)}s.`;
    } else if (!result.played) ui.player.play().catch(() => {});
  }
  try {
    const payload = retry?.payload ?? {
      text: spokenText,
      seed: normalizeSynthesisSeed(ui.seed.value),
      language: passageScript?.sections[0].language ?? requireSynthesisLanguage(ui.language.value, supportedLanguages),
    };
    if (!retry) {
      if (!passageScript || passageScript.sections.some(section => !section.voice)) {
        if (ui.voice.value === "__cloned__" && clonedVector) {
          payload.voiceVector = clonedVector;
          payload.voicePack = clonedPack;
        } else {
          payload.voiceName = ui.voice.value;
        }
      }
      if (Number.isFinite(globalThis.__fttsPacketFrames)) payload.packetFrames = globalThis.__fttsPacketFrames;
      if (globalThis.__fttsDebugTaps) payload.debugTaps = true;
      if (globalThis.__fttsCanonicalNorm) payload.canonicalNorm = true;
    }
    let castVoices = retry?.castVoices;
    if (!retry && passageScript && (payload.voicePack || passageScript.sections.some(section => section.savedVoiceId))) {
      ui.synthStatus.textContent = "Checking the voices assigned to this reading…";
      castVoices = await loadPassageVoices(passageScript.sections, voiceLibrary,
        (voicePack, sections) => call("checkPassageVoice", { voicePack, sections }), readingController.signal,
        payload.voicePack, sessionProjectVoices);
    }
    if (!retry) unfinishedReading = null;
    const result = reading || streaming
      ? await readSections({
          text: payload.text,
          split: reading,
          passageSections: passageScript?.sections,
          resumeFrom: retry?.from,
          playWhileGenerating: livePlayback,
          streamPackets: streaming,
          signal: readingController.signal,
          synthesize: (text, onPacket, language, voice, savedVoiceId) => call("synthesize", {
            ...payload, text, language: language ?? payload.language,
            ...(voice ? { voiceName: savedVoiceId ? undefined : voice, voiceVector: undefined, voicePack: undefined } : {}),
            ...(savedVoiceId ? castVoices.get(savedVoiceId) : {}),
          }, [], onPacket),
          onAudio: (seconds) => { generatedSeconds = seconds; },
          onInterrupted: (recording, error) => {
            if (retry && recording.completedSections === retry.from.sections &&
                recording.pcm.byteLength <= retry.from.prefix.buffer.byteLength) return;
            unfinishedReading = recording.resumeFrom ? { payload, passageScript, castVoices, from: recording.resumeFrom, totalSections: recording.totalSections } : null;
            publishRecording(recording, payload.language, error);
          },
          onProgress: (done, total) => {
            if (done === total) clearInterval(ticker);
            ui.synthStatus.textContent = done === total ? "Finishing playback…" : reading
              ? `Generating section ${done + 1} of ${total}${passageScript ? " · " + passageScript.sections[done].language : ""}…`
              : "Generating speech…";
            ui.synthBar.style.width = `${100 * done / total}%`;
          },
        })
      : await call("synthesize", payload);
    unfinishedReading = null;
    publishRecording(result, payload.language);
  } catch (error) {
    if (retry && unfinishedReading === retry) {
      ui.synthStatus.textContent = `The previous recording is still available. Section ${retry.from.sections + 1} is ready to retry.`;
      ui.synthBar.style.width = `${100 * retry.from.sections / retry.totalSections}%`;
    }
    if (error.name !== "AbortError") showError(error);
  } finally {
    ui.stopSynthesis.classList.add("hidden");
    readingController = null;
    clearInterval(ticker);
    engineBusy = false;
    updateEngineControls();
  }
}

// The enrollment script, verbatim from the README: the "Please call Stella" elicitation
// paragraph (the phonetically densest part) plus the Rainbow Passage's opening for flowing
// prosody. The encoder pools over everything recorded with no truncation, but its voice
// information saturates well before a minute, so ~30 s of reading is the sweet spot; the
// Browser recording uses embedding-only cloning. Import a transcript-backed .ftvoice
// from native enrollment to use ICL conditioning without downloading codec-encoder weights.
const ENROLLMENT_SCRIPT =
  "Please call Stella. Ask her to bring these things with her from the store: six spoons " +
  "of fresh snow peas, five thick slabs of blue cheese, and maybe a snack for her brother " +
  "Bob. We also need a small plastic snake and a big toy frog for the kids. She can scoop " +
  "these things into three red bags, and we will go meet her Wednesday at the train " +
  "station.\n\nWhen the sunlight strikes raindrops in the air, they act as a prism and " +
  "form a rainbow. The rainbow is a division of white light into many beautiful colors.";

async function chooseWavInterval(file, info, signal) {
  const duration = info.frames / info.sampleRate;
  if (duration <= 60 && !ui.chooseWavExcerpt.checked) return { startSeconds: 0, endSeconds: duration };
  const generation = voiceRecorderGeneration;
  const current = () => generation === voiceRecorderGeneration && !signal.aborted;
  const check = () => {
    signal.throwIfAborted();
    if (!current()) throw new DOMException("Voice cloning cancelled.", "AbortError");
  };
  const auditioner = createReferenceAuditioner({
    file, info, signal,
    // The outer recorder owns the page and this audition owns engineBusy.
    // Rechecking the generic idle predicate here would reject our own work.
    isReady: () => current() && engineReady && !modelLoading && !cacheClearing,
    enroll: (pcm, operationSignal) => {
      operationSignal.throwIfAborted();
      check();
      return call("enroll", { pcm: pcm.buffer }, [pcm.buffer]);
    },
    synthesize: (voiceVector, operationSignal) => {
      operationSignal.throwIfAborted();
      check();
      return call("synthesize", {
        text: PREVIEW_SENTENCE, language: DEFAULT_SYNTHESIS_LANGUAGE,
        seed: 0, voiceVector, maxFrames: 375,
      });
    },
    onState: (state) => {
      const message = {
        reading: "Preparing the selected excerpt…",
        enrolling: "Cloning this excerpt…",
        synthesizing: "Generating the comparison sentence…",
      }[state];
      if (current() && message) ui.wavAuditionStatus.textContent = message;
    },
  });
  try {
    return await chooseReferenceInterval(file, info, {
      signal, ui,
      onCancel: () => cancelVoiceEnrollment(),
      audition: async (interval) => {
        check();
        if (referenceAudition || engineBusy) throw new Error("Wait for the current voice operation to finish.");
        const owner = { generation };
        referenceAudition = owner;
        engineBusy = true;
        updateEngineControls();
        try { return await auditioner.audition(interval); }
        finally {
          if (referenceAudition === owner) {
            referenceAudition = null;
            if (current()) {
              engineBusy = false;
              updateEngineControls();
            }
          }
        }
      },
    });
  } finally {
    auditioner.dispose();
  }
}

// Each recorder owns its callbacks. Cancellation can release the controls before
// a microphone prompt or file read settles, so an old owner must not publish a
// voice, clear a new operation's busy state, or replace its status afterward.
let voiceRecorderGeneration = 0;
let referenceAudition = null;

function makeVoiceRecorder() {
  const generation = ++voiceRecorderGeneration;
  const current = () => generation === voiceRecorderGeneration;
  let consentAttested = ui.cloneConsent.checked === true;
  return createVoiceRecorder({
    isReady: () => current() && engineReady && !engineBusy && !modelLoading && !cacheClearing,
    getUserMedia: (constraints) => navigator.mediaDevices.getUserMedia(constraints),
    createAudioContext: (options) => new AudioContext(options),
    readRecording: (file, { signal }) => readReferenceWav(file, {
      signal, chooseInterval: (info) => chooseWavInterval(file, info, signal),
    }),
    enroll: async (pcm, { signal } = {}) => {
      if (!current()) throw new DOMException("Voice cloning cancelled.", "AbortError");
      signal?.throwIfAborted();
      if (!consentAttested) throw new Error("Confirm that you have permission to clone this voice.");
      engineBusy = true;
      updateEngineControls();
      try {
        const result = await call("enroll", { pcm: pcm.buffer }, [pcm.buffer]);
        signal?.throwIfAborted();
        if (!current()) throw new DOMException("Voice cloning cancelled.", "AbortError");
        ui.recordStatus.textContent = "Saving your private voice recipe…";
        const { voicePack } = await createQuickVoicePack(new Float32Array(result.vector),
          result.sourcePcmSha256, result.sourceFrames, consentAttested, { signal });
        signal?.throwIfAborted();
        if (!current()) throw new DOMException("Voice cloning cancelled.", "AbortError");
        return { ...result, voicePack };
      } finally {
        if (current()) {
          engineBusy = false;
          updateEngineControls();
        }
      }
    },
    onState: (state) => {
      if (!current()) return;
      if (state === "acquiring" || state === "reading") consentAttested = ui.cloneConsent.checked === true;
      recordingState = state;
      ui.scriptWrap.classList.toggle("hidden", state !== "recording");
      if (state === "recording") {
        ui.script.textContent = ENROLLMENT_SCRIPT;
        ui.record.textContent = "⏹ Stop recording";
        ui.recordStatus.textContent = "recording… Read the script aloud, then press Stop.";
      } else if (state === "acquiring") {
        ui.record.textContent = "Waiting for microphone…";
        ui.recordStatus.textContent = "Allow microphone access to start recording.";
      } else if (state === "enrolling") {
        ui.record.textContent = "Cloning your voice…";
        ui.recordStatus.textContent = "computing your voice vector…";
      } else if (state === "reading") {
        ui.record.textContent = "Preparing recording…";
        ui.recordStatus.textContent = "Reading and preparing the WAV recording…";
      } else {
        ui.record.textContent = "🎙 Record & clone my voice";
        if (state === "disposed" || ui.recordStatus.textContent === "Reading and preparing the WAV recording…") {
          ui.recordStatus.textContent = "";
        }
      }
      updateEngineControls();
    },
    onProgress: (seconds) => {
      if (!current()) return;
      ui.recordStatus.textContent =
        `recording… ${Math.floor(seconds)}s / 60s. Read the script aloud, then press Stop.`;
    },
    onComplete: ({ vector, voicePack, warnings = [] }, recordingName) => {
      if (!current()) return;
      const speaker = new Float32Array(vector);
      encodeSpeakerVector(speaker);
      if (!(voicePack instanceof ArrayBuffer) || !voicePack.byteLength || voicePack.byteLength > MAX_VOICE_FILE_BYTES) {
        throw new Error("The converter returned an invalid private voice recipe.");
      }
      selectClonedVoice(speaker, ui.cloneName.value.trim() || recordingName || "my voice",
        { pack: new Uint8Array(voicePack), usesReference: false });
      ui.recordStatus.textContent = [`Cloned “${clonedName}” · QUICK private voice pack.`, ...warnings].join(" ");
    },
    onError: (error) => {
      if (!current()) return;
      ui.recordStatus.textContent = "";
      showError(error);
    },
  });
}

let voiceRecorder = makeVoiceRecorder();

function cancelVoiceEnrollment(recreate = true) {
  const active = recordingState !== "idle" && recordingState !== "disposed";
  if (recreate && !active) return;
  const previous = voiceRecorder;
  const auditioning = referenceAudition !== null;
  const enrolling = [...pending.keys()].some(key => key.startsWith("enroll:") ||
    (auditioning && key.startsWith("synthesize:")));
  const reason = new DOMException("Voice cloning cancelled.", "AbortError");
  ++voiceRecorderGeneration;
  referenceAudition = null;
  // The shipped encoder is synchronous and has no cooperative enrollment
  // checkpoint. Terminating its worker is the only bounded way to stop it.
  // An audition keeps that ownership through synthesis. Retire in-engine work
  // before releasing it; permission, recording and file preparation stay warm.
  if (enrolling) {
    retireWorker(reason);
    clearStage();
    ui.dlStatus.textContent = "Model unloaded. Load it again to speak.";
  }
  if (active || enrolling || auditioning) engineBusy = false;
  // dispose owns both live tracks and a permission result arriving later.
  // Do not let a slow AudioContext.close() hold the page controls hostage.
  void previous.dispose().catch(() => {});
  recordingState = recreate ? "idle" : "disposed";
  if (recreate) voiceRecorder = makeVoiceRecorder();
  ui.scriptWrap.classList.add("hidden");
  ui.record.textContent = "🎙 Record & clone my voice";
  updateEngineControls();
  if (active) {
    ui.recordStatus.textContent = enrolling
      ? "Voice cloning cancelled. Load the model again when you are ready."
      : "Voice cloning cancelled.";
  }
}

ui.cancelEnrollment.addEventListener("click", () => cancelVoiceEnrollment());
ui.cloneConsent.addEventListener("change", updateEngineControls);
ui.record.addEventListener("click", () => {
  clearError();
  if (voiceRecorder.state === "recording") void voiceRecorder.stop();
  else if (ui.cloneConsent.checked) void voiceRecorder.start();
  else showError(new Error("Confirm that you have permission to clone this voice."));
});
ui.cloneRecording.addEventListener("click", () => {
  if (ui.cloneConsent.checked) ui.recordingFile.click();
  else showError(new Error("Confirm that you have permission to clone this voice."));
});
ui.recordingFile.addEventListener("change", () => {
  const file = ui.recordingFile.files[0];
  ui.recordingFile.value = "";
  if (!file || engineOccupied()) return;
  clearError();
  if (!ui.cloneConsent.checked) {
    showError(new Error("Confirm that you have permission to clone this voice."));
    return;
  }
  void voiceRecorder.importFile(file);
});
// A permission prompt can resolve after navigation. Dispose owns that late
// stream too; a page restored from the back/forward cache gets a fresh controller.
window.addEventListener("pagehide", () => {
  stopSynthesis();
  stopModelLoading();
  cancelVoiceEnrollment(false);
});
window.addEventListener("pageshow", () => {
  if (voiceRecorder.state !== "disposed") return;
  recordingState = "idle";
  voiceRecorder = makeVoiceRecorder();
  updateEngineControls();
});

ui.download.addEventListener("click", () => {
  if (!lastWavBlob) return;
  const link = document.createElement("a");
  link.href = wavObjectUrl();
  link.download = "franken_tts.wav";
  link.click();
});

let captionCues = [];
let captionSampleRate = 24000;
let activeCaption = -1;
let latestSrt = "";

function setReadingCaptions(cues, sampleRate) {
  captionCues = cues;
  captionSampleRate = sampleRate;
  activeCaption = -1;
  latestSrt = readingSrt(cues, sampleRate);
  ui.downloadSrt.classList.toggle("hidden", !latestSrt);
  ui.readingTranscript.classList.toggle("hidden", !cues.length);
  ui.transcriptCues.replaceChildren();
  for (const cue of cues) {
    const row = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "pg-chip w-full text-left";
    const seconds = Math.floor(cue.startSample / sampleRate);
    const clock = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
    button.textContent = [clock, cue.voice, cue.text].filter(Boolean).join(" · ");
    button.addEventListener("click", () => {
      ui.player.currentTime = cue.startSample / sampleRate;
      ui.player.play().catch(showError);
    });
    row.appendChild(button);
    ui.transcriptCues.appendChild(row);
  }
  updateActiveCaption();
}

function updateActiveCaption() {
  const sample = ui.player.currentTime * captionSampleRate;
  const current = captionCues.findIndex(cue => sample >= cue.startSample && sample < cue.endSample);
  if (current === activeCaption) return;
  const rows = ui.transcriptCues.children;
  if (activeCaption >= 0) rows[activeCaption].firstElementChild.removeAttribute("aria-current");
  if (current >= 0) rows[current].firstElementChild.setAttribute("aria-current", "time");
  activeCaption = current;
}

ui.player.addEventListener("timeupdate", updateActiveCaption);
ui.player.addEventListener("seeked", updateActiveCaption);
ui.downloadSrt.addEventListener("click", () => {
  if (!latestSrt) return;
  const url = URL.createObjectURL(new Blob([latestSrt], { type: "application/x-subrip;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "franken_tts.srt";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
});

ui.playAgain.addEventListener("click", () => {
  ui.player.currentTime = 0;
  ui.player.play().catch(showError);
});

// MP3 export: the vendored lamejs encoder (LGPL, loaded as its own classic script) is
// fetched lazily on the first click, and each synthesis is encoded at most once.
let lameLoading = null;
function loadLame() {
  if (globalThis.lamejs) return Promise.resolve();
  lameLoading ??= new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = "vendor/lame.min.js";
    script.onload = () => resolve();
    script.onerror = () => {
      lameLoading = null;
      reject(new Error("failed to load the MP3 encoder"));
    };
    document.head.appendChild(script);
  });
  return lameLoading;
}

async function encodeMp3(samples, sampleRate) {
  const encoder = new globalThis.lamejs.Mp3Encoder(1, sampleRate, 128);
  const parts = [];
  const BLOCK = 1152; // one MPEG frame of samples
  const pcm = new Int16Array(BLOCK);
  for (let i = 0; i < samples.length; i += BLOCK) {
    // Yield a task, not only a microtask, so Stop and playback can keep running.
    // Convert one block at a time too: a long recording needs no second full PCM copy.
    if (i % (BLOCK * 8) === 0) await new Promise(resolve => setTimeout(resolve, 0));
    const count = Math.min(BLOCK, samples.length - i);
    for (let j = 0; j < count; j++) {
      pcm[j] = Math.max(-32768, Math.min(32767, Math.round(samples[i + j] * 32767)));
    }
    const chunk = encoder.encodeBuffer(pcm.subarray(0, count));
    if (chunk.length) parts.push(chunk);
  }
  const tail = encoder.flush();
  if (tail.length) parts.push(tail);
  return new Blob(parts, { type: "audio/mpeg" });
}

ui.downloadMp3.addEventListener("click", async () => {
  if (!lastSamples || mp3Exporting) return;
  mp3Exporting = true;
  // The click owns this recording even if another synthesis finishes while we yield.
  const samples = lastSamples;
  const sampleRate = lastSampleRate;
  const cached = lastMp3Blob;
  ui.downloadMp3.disabled = true;
  const originalLabel = ui.downloadMp3.textContent;
  ui.downloadMp3.textContent = "Encoding…";
  try {
    await loadLame();
    const blob = cached ?? await encodeMp3(samples, sampleRate);
    if (lastSamples === samples && lastSampleRate === sampleRate) lastMp3Blob = blob;
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "franken_tts.mp3";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
  } catch (error) {
    showError(error);
  } finally {
    mp3Exporting = false;
    ui.downloadMp3.disabled = false;
    ui.downloadMp3.textContent = originalLabel;
  }
});

// Share = a stateless URL. Everything needed to reproduce the utterance rides in the
// FRAGMENT (never sent to any server): text, seed, target language, and voice — a preset by
// name, or a custom clone as its full 1,024-float vector plus the name its owner gave it.
function base64UrlEncode(bytes) {
  let binary = "";
  for (const b of bytes) binary += String.fromCharCode(b);
  return btoa(binary).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, "");
}

function base64UrlDecode(text) {
  const binary = atob(text.replaceAll("-", "+").replaceAll("_", "/"));
  return Uint8Array.from(binary, (c) => c.charCodeAt(0));
}

function buildShareUrl() {
  const params = new URLSearchParams();
  params.set("v", "1");
  if (activeLocalModel || sharedLocalSource) params.set("model", "local");
  const scriptMode = ui.readSections.checked && ui.readingFormat.value === "jsonl";
  const draft = scriptMode
    ? preparePassageScript(ui.text.value, ui.pronunciations.value, ui.language.value, undefined, castBindings)
    : preparePronunciation(ui.text.value, ui.pronunciations.value, ui.text.maxLength);
  if (scriptMode && draft.passages.some(p => p.savedVoiceId)) {
    throw new Error("This reading uses a local cast. Download the generated audio to share it, or assign built-in voices before copying a link.");
  }
  const usesSelectedVoice = !scriptMode || draft.passages.some(p => !p.voice);
  if (usesSelectedVoice && ui.voice.value === "__cloned__" && clonedUsesReference) {
    throw new Error("This voice uses a reference transcript and speech codes. Export its .ftvoice pack to share the complete voice, or download the generated audio.");
  }
  if (scriptMode) params.set("fmt", "jsonl");
  // A dictionary can contain private names unrelated to the shared passage.
  if (draft.matches.length) params.set("pron", draft.matches.map(({ line }) => line).join("\n"));
  params.set("t", base64UrlEncode(new TextEncoder().encode(ui.text.value)));
  params.set("s", normalizeSynthesisSeed(ui.seed.value));
  params.set("lang", normalizeSynthesisLanguage(ui.language.value));
  if (ui.readSections.checked) params.set("read", "1");
  if (!usesSelectedVoice) {
    // An entirely preset-cast script never uses the selected private voice.
    params.set("voice", "matt");
  } else if (ui.voice.value === "__cloned__" && clonedVector) {
    params.set("vec", base64UrlEncode(encodeSpeakerVector(clonedVector)));
    params.set("name", encodeURIComponent(clonedName));
  } else {
    params.set("voice", ui.voice.value);
  }
  return `${location.origin}${location.pathname}#${params.toString()}`;
}

ui.share.addEventListener("click", async () => {
  try {
    const url = buildShareUrl();
    await navigator.clipboard.writeText(url);
    ui.synthStatus.textContent = "Share link copied with the text, applied pronunciations, seed, language and voice.";
  } catch (error) {
    showError(error);
  }
});

function applySharedFragment() {
  if (!location.hash.startsWith("#v=")) return;
  try {
    const params = new URLSearchParams(location.hash.slice(1));
    // Old links retain English. Reject invalid language values before applying any
    // part of a shared utterance, rather than silently speaking it in English.
    const language = normalizeSynthesisLanguage(params.get("lang"));
    const seed = normalizeSynthesisSeed(params.get("s"));
    const vec = params.get("vec");
    const sharedVector = vec === null ? null : decodeSpeakerVector(base64UrlDecode(vec));
    const sharedName = sharedVector ? decodeURIComponent(params.get("name") ?? "shared voice") : "";
    const encoded = params.get("t");
    const text = encoded === null ? ui.text.value : new TextDecoder().decode(base64UrlDecode(encoded));
    const dictionary = params.get("pron") ?? "";
    const reading = params.get("read") === "1";
    const format = params.get("fmt") ?? "text";
    if (format === "jsonl" && reading) preparePassageScript(text, dictionary, language);
    else if (format === "text") preparePronunciation(text, dictionary, reading ? READING_TEXT_LIMIT : 600);
    else throw new Error("Unsupported shared reading format.");
    ui.readingFormat.value = format;
    ui.text.value = text;
    ui.pronunciations.value = dictionary;
    if (dictionary) ui.pronunciationEditor.open = true;
    ui.readSections.checked = reading;
    ui.language.value = language;
    updateReadingLimit();
    ui.seed.value = seed;
    if (sharedVector) {
      selectClonedVoice(sharedVector, sharedName);
    } else if (params.get("voice")) {
      ui.voice.value = params.get("voice");
    }
    updateVoiceCharacter();
    sharedLocalSource = params.get("model") === "local";
    ui.synthStatus.textContent = sharedLocalSource
      ? "Shared utterance loaded. Choose the same local model folder to reproduce this reading."
      : "loaded a shared utterance. Load the model, then Synthesize.";
  } catch (error) {
    showError(`Cannot load the shared utterance: ${error.message}`);
  }
}

ui.clearCache.addEventListener("click", async () => {
  if (engineOccupied()) return;
  clearError();
  cacheClearing = true;
  resumeModelLoad = null;
  ui.loadModel.textContent = activeLocalModel ? "Use standard model…" : "Download & load model…";
  // A local worker reads File snapshots, so clearing OPFS cannot remove its cold rows.
  const keepLocal = Boolean(activeLocalModel);
  if (!keepLocal) retireWorker(new DOMException("Model cache is being cleared.", "AbortError"));
  try {
    await clearCache();
    ui.dlStatus.textContent = keepLocal ? "Standard model cache cleared. Local model ready to speak." : "Model cache cleared.";
    if (!keepLocal) ui.dlBar.style.width = "0%";
  } catch (error) {
    showError(error);
  } finally {
    cacheClearing = false;
    ui.loadModel.classList.remove("hidden");
    updateEngineControls();
  }
});

function pcmToWavBlob(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeString = (offset, text) => {
    for (let i = 0; i < text.length; i += 1) view.setUint8(offset + i, text.charCodeAt(i));
  };
  writeString(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i += 1) {
    view.setInt16(44 + i * 2, Math.max(-32768, Math.min(32767, Math.round(samples[i] * 32767))), true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

// Reading projects are explicit files, not background synthesis history. One
// owner holds the existing artifact-operation guard; cancelled/stale work can
// neither replace the draft nor release a newer operation's guard.
let readingProjectOperation = null;
let readingProjectSequence = 0;

function readingProjectDraftKey() {
  return JSON.stringify([ui.text.value, ui.readSections.checked, ui.readingFormat.value,
    ui.pronunciations.value, ui.language.value, ui.seed.value, ui.voice.value,
    ui.cloneName.value, [...castBindings]]);
}

function updateReadingProjectControls() {
  const blocked = engineOccupied() || voiceLibraryBusy;
  ui.exportReadingProject.disabled = blocked || !ui.readSections.checked;
  ui.importReadingProject.disabled = blocked;
  ui.cancelReadingProject.classList.toggle("hidden", !readingProjectOperation);
}

function cancelReadingProject(message = "Reading project operation cancelled.") {
  const owner = readingProjectOperation;
  if (!owner) return;
  readingProjectOperation = null;
  owner.controller.abort(new DOMException(message, "AbortError"));
  voiceExportBusy = false;
  ui.readingProjectStatus.textContent = message;
  updateEngineControls();
  updateReadingProjectControls();
}

async function withReadingProject(kind, work) {
  if (engineOccupied() || voiceLibraryBusy || readingProjectOperation) return;
  clearError();
  const owner = { controller: new AbortController(), revision: ++voiceSelectionRevision,
    draft: readingProjectDraftKey() };
  const check = () => {
    owner.controller.signal.throwIfAborted();
    if (readingProjectOperation !== owner || owner.revision !== voiceSelectionRevision ||
        owner.draft !== readingProjectDraftKey() || engineBusy || modelLoading || cacheClearing || recordingState !== "idle") {
      throw new DOMException("The reading changed while the project was being prepared.", "AbortError");
    }
  };
  readingProjectOperation = owner;
  voiceExportBusy = true;
  ui.readingProjectStatus.textContent = kind === "export" ? "Preparing the reading and its private voices…" : "Checking the reading project and every voice…";
  updateEngineControls();
  updateReadingProjectControls();
  try {
    await work(owner.controller.signal, check);
  } catch (error) {
    if (readingProjectOperation === owner) {
      ui.readingProjectStatus.textContent = error.name === "AbortError"
        ? error.message : `Could not ${kind === "export" ? "export" : "open"} the reading project. Your current reading and voices are unchanged.`;
      if (error.name !== "AbortError") showError(error);
    }
  } finally {
    if (readingProjectOperation === owner) {
      readingProjectOperation = null;
      voiceExportBusy = false;
      updateEngineControls();
      updateReadingProjectControls();
    }
  }
}

async function privateReadingVoice(bytes, { signal }) {
  const result = await exportVoiceProfile(bytes, "private", { signal });
  return new Uint8Array(result.voicePack);
}

ui.exportReadingProject.addEventListener("click", () => {
  if (!ui.readSections.checked) return;
  return withReadingProject("export", async (signal, check) => {
    // Capture the selection and cast before the library or converter can yield.
    // A selected saved voice wins over a concurrently renamed library snapshot.
    const selected = ui.voice.value === "__cloned__" && clonedVector
      ? { name: clonedName, vector: clonedVector, pack: clonedPack, usesReference: clonedUsesReference } : null;
    const selectedId = activeSavedVoiceId ?? [...sessionProjectVoices].find(([, voice]) =>
      voice.vector === clonedVector && voice.pack === clonedPack)?.[0] ?? "__selected__";
    const projectVoices = new Map(sessionProjectVoices);
    let saved;
    const input = {
      text: ui.text.value, format: ui.readingFormat.value, pronunciations: ui.pronunciations.value,
      language: ui.language.value, seed: ui.seed.value,
      modelSource: activeLocalModel || sharedLocalSource ? "local" : "standard",
      defaultVoice: selected ? { recipe: selectedId } : { preset: ui.voice.value },
      bindings: new Map(castBindings),
    };
    const blob = await exportReadingProject(input, {
      signal, privatePack: privateReadingVoice,
      resolveVoice: async id => {
        check();
        if (selected && id === selectedId) return selected;
        if (projectVoices.has(id)) return projectVoices.get(id);
        saved ??= voiceLibrary.list();
        const snapshot = await saved;
        check();
        return snapshot.voices.find(voice => voice.id === id);
      },
    });
    check();
    const url = URL.createObjectURL(blob);
    try {
      const link = document.createElement("a");
      link.href = url;
      link.download = "franken_tts.ftreading";
      link.click();
    } finally { setTimeout(() => URL.revokeObjectURL(url), 10_000); }
    ui.readingProjectStatus.textContent = "Reading project exported with its private voice recipes. The file includes voice identity and any reference transcripts or speech codes; it contains no source recordings.";
  });
});

function applyReadingProject(project) {
  // All asynchronous validation has finished. Build the complete new cast
  // first, then publish it synchronously without writing to the saved library.
  const prefix = `project-${++readingProjectSequence}-`;
  const ids = new Map([...project.voices.keys()].map((id, index) => [id, `${prefix}${index}`]));
  const voices = new Map([...project.voices].map(([id, voice]) => [ids.get(id), voice]));
  const bindings = new Map([...project.cast].map(([role, id]) => [role, ids.get(id)]));
  const selected = project.defaultVoice.recipe ? project.voices.get(project.defaultVoice.recipe) : null;
  stopPreview();
  sessionProjectVoices.clear();
  for (const [id, voice] of voices) sessionProjectVoices.set(id, voice);
  castBindings.clear();
  for (const [role, id] of bindings) castBindings.set(role, id);
  ui.text.value = project.text;
  ui.readingFormat.value = project.format;
  ui.readSections.checked = true;
  ui.pronunciations.value = project.pronunciations;
  ui.pronunciationEditor.open = Boolean(project.pronunciations);
  ui.language.value = project.language;
  ui.seed.value = project.seed;
  sharedLocalSource = project.modelSource === "local";
  unfinishedReading = null;
  if (selected) {
    selectClonedVoice(selected.vector, selected.name, {
      remember: false, pack: selected.pack, usesReference: selected.usesReference,
    });
  } else {
    ui.voice.value = project.defaultVoice.preset;
    updateVoiceCharacter();
  }
  renderCastVoiceChoices();
  updateReadingLimit();
  ui.castStatus.textContent = voices.size
    ? `${voices.size} project voice${voices.size === 1 ? "" : "s"} available in this tab. Saved voices are unchanged.`
    : "This project uses built-in voices.";
  ui.readingProjectStatus.textContent = `Opened the reading project${bindings.size ? ` with ${bindings.size} cast role${bindings.size === 1 ? "" : "s"}` : ""}. ` +
    (sharedLocalSource ? "Choose the matching local model folder before synthesizing." : "Load the model when you are ready to read.");
}

ui.importReadingProject.addEventListener("click", () => {
  if (!engineOccupied() && !voiceLibraryBusy) ui.readingProjectFile.click();
});
ui.readingProjectFile.addEventListener("change", () => {
  const file = ui.readingProjectFile.files[0];
  ui.readingProjectFile.value = "";
  if (!file) return;
  return withReadingProject("import", async (signal, check) => {
    const project = await readReadingProject(file, {
      signal, privatePack: privateReadingVoice,
      inspectPack: async voicePack => {
        check();
        await initializeWorker();
        check();
        const result = await call("inspectVoice", { voicePack });
        check();
        return { vector: new Float32Array(result.vector), usesReference: result.usesReference };
      },
    });
    check();
    applyReadingProject(project);
  });
});
ui.cancelReadingProject.addEventListener("click", () => cancelReadingProject());
for (const [element, event] of [
  [ui.text, "input"], [ui.pronunciations, "input"], [ui.seed, "input"], [ui.cloneName, "input"],
  [ui.voice, "change"], [ui.language, "change"], [ui.readSections, "change"], [ui.readingFormat, "change"],
  [ui.castAssign, "click"], [ui.castList, "click"], [ui.dice, "click"], [ui.passageExample, "click"],
]) {
  element.addEventListener(event, () => {
    cancelReadingProject("Project operation cancelled because the reading changed.");
    updateReadingProjectControls();
  });
}
window.addEventListener("pagehide", () => cancelReadingProject());
updateReadingProjectControls();

boot().catch((error) => {
  if (error.name !== "AbortError") showError(error);
});

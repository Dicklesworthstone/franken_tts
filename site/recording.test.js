import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { createVoiceLibrary } from "./voice-library.js";
import { encodeSpeakerVector, MAX_VOICE_FILE_BYTES } from "./voices.js";
import {
  createVoiceRecorder,
  RECORDING_SAMPLE_RATE,
  MIN_RECORDING_SAMPLES,
  MAX_RECORDING_SAMPLES,
} from "./recording.js";

function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

function fixture(options = {}) {
  const events = [], errors = [], completions = [], enrolled = [], timers = new Map();
  let nextTimer = 0, mediaCalls = 0, contextCalls = 0;
  const track = { stop: () => events.push("track:stop") };
  const stream = { getTracks: () => [track] };
  const source = {
    connect: () => events.push("source:connect"),
    disconnect: () => events.push("source:disconnect"),
  };
  const node = {
    onaudioprocess: null,
    connect: () => events.push("node:connect"),
    disconnect: () => events.push("node:disconnect"),
  };
  const context = {
    sampleRate: options.sampleRate ?? RECORDING_SAMPLE_RATE,
    state: options.suspended ? "suspended" : "running",
    destination: {},
    createMediaStreamSource: () => source,
    createScriptProcessor: () => {
      if (options.processorError) throw options.processorError;
      return node;
    },
    resume: () => options.resume?.promise ?? Promise.resolve(),
    close: () => {
      events.push("context:close");
      return options.close?.promise ?? Promise.resolve();
    },
  };
  const recorder = createVoiceRecorder({
    isReady: () => options.ready !== false,
    getUserMedia: () => {
      mediaCalls += 1;
      return options.permission?.promise ?? Promise.resolve(stream);
    },
    createAudioContext: () => { contextCalls += 1; return context; },
    createOfflineContext: options.createOfflineContext,
    readRecording: options.readRecording,
    enroll: (pcm) => {
      events.push("enroll");
      enrolled.push(pcm);
      return options.enrollment?.promise ?? Promise.resolve("voice");
    },
    onState: (state) => events.push("state:" + state),
    onProgress: (seconds) => events.push("progress:" + seconds),
    onComplete: (result) => completions.push(result),
    onError: (error) => errors.push(error),
    setTimer: (fn, ms) => { timers.set(++nextTimer, { fn, ms }); return nextTimer; },
    clearTimer: (id) => timers.delete(id),
  });
  return {
    recorder, events, errors, completions, enrolled, timers, node, stream, context,
    get mediaCalls() { return mediaCalls; },
    get contextCalls() { return contextCalls; },
    push: (pcm) => node.onaudioprocess?.({ inputBuffer: { getChannelData: () => pcm } }),
  };
}

test("recording refuses an unloaded or busy engine before asking for the microphone", async () => {
  const f = fixture({ ready: false });
  assert.equal(await f.recorder.start(), false);
  assert.equal(f.mediaCalls, 0);
  assert.equal(f.recorder.state, "idle");
  assert.match(f.errors[0].message, /Load the model/);
});

test("a pending permission prompt owns the session and rejects repeated start", async () => {
  const permission = deferred();
  const f = fixture({ permission });
  const first = f.recorder.start();
  assert.equal(f.recorder.state, "acquiring");
  assert.equal(await f.recorder.start(), false);
  assert.equal(f.mediaCalls, 1);
  permission.resolve(f.stream);
  assert.equal(await first, true);
  assert.equal(await f.recorder.start(), false);
  assert.equal(f.recorder.state, "recording");
  await f.recorder.dispose();
  assert.equal(f.events.filter((v) => v === "track:stop").length, 1);
  assert.equal(f.events.filter((v) => v === "context:close").length, 1);
});

test("normal enrollment copies samples, stops every media resource, and completes once", async () => {
  const f = fixture();
  await f.recorder.start();
  const samples = new Float32Array(MIN_RECORDING_SAMPLES).fill(0.25);
  f.push(samples);
  samples.fill(0.75); // AudioBuffer storage is reused by the browser.
  await f.recorder.stop();
  assert.equal(f.enrolled.length, 1);
  assert.equal(f.enrolled[0].length, MIN_RECORDING_SAMPLES);
  assert.equal(f.enrolled[0][0], 0.25);
  assert.equal(f.enrolled[0].at(-1), 0.25);
  assert.deepEqual(f.completions, ["voice"]);
  assert.deepEqual(f.errors, []);
  assert.equal(f.recorder.state, "idle");
  assert.equal(f.node.onaudioprocess, null);
  assert.equal(f.timers.size, 0);
  assert.ok(f.events.indexOf("track:stop") < f.events.indexOf("enroll"));
  assert.ok(f.events.indexOf("context:close") < f.events.indexOf("enroll"));
  assert.ok(f.events.includes("source:disconnect"));
  assert.ok(f.events.includes("node:disconnect"));
});

test("a short recording releases the microphone without starting enrollment", async () => {
  const f = fixture();
  await f.recorder.start();
  f.push(new Float32Array(MIN_RECORDING_SAMPLES - 1));
  await f.recorder.stop();
  assert.equal(f.enrolled.length, 0);
  assert.equal(f.recorder.state, "idle");
  assert.match(f.errors[0].message, /too short/);
  assert.ok(f.events.includes("track:stop"));
});

test("a model lost during recording is refused before sending the reference to the engine", async () => {
  const options = { ready: true };
  const f = fixture(options);
  await f.recorder.start();
  f.push(new Float32Array(MIN_RECORDING_SAMPLES));
  options.ready = false;
  await f.recorder.stop();
  assert.equal(f.enrolled.length, 0);
  assert.match(f.errors[0].message, /no longer ready/);
  assert.ok(f.events.includes("track:stop"));
  assert.equal(f.recorder.state, "idle");
});

test("sample count enforces sixty seconds even when background timers never fire", async () => {
  const f = fixture();
  await f.recorder.start();
  const lateCallback = f.node.onaudioprocess;
  f.push(new Float32Array(MAX_RECORDING_SAMPLES - 7).fill(0.25));
  f.push(new Float32Array(4096).fill(0.5));
  lateCallback({ inputBuffer: { getChannelData: () => new Float32Array(4096) } });
  await f.recorder.stop();
  assert.equal(f.enrolled.length, 1);
  assert.equal(f.enrolled[0].length, MAX_RECORDING_SAMPLES);
  assert.equal(f.enrolled[0][MAX_RECORDING_SAMPLES - 8], 0.25);
  assert.equal(f.enrolled[0].at(-1), 0.5);
  assert.ok(f.events.includes("progress:60"));
  assert.equal(f.timers.size, 0);
});

test("the wall-clock backstop stops a recording and stale timers cannot stop its successor", async () => {
  const f = fixture();
  await f.recorder.start();
  f.push(new Float32Array(MIN_RECORDING_SAMPLES));
  const oldTimer = [...f.timers.values()][0];
  assert.equal(oldTimer.ms, 60_000);
  oldTimer.fn();
  await f.recorder.stop();
  assert.equal(f.enrolled.length, 1);
  await f.recorder.start();
  oldTimer.fn();
  assert.equal(f.recorder.state, "recording");
  await f.recorder.dispose();
});

test("repeated stop during asynchronous close cannot submit duplicate enrollments", async () => {
  const close = deferred();
  const f = fixture({ close });
  await f.recorder.start();
  f.push(new Float32Array(MIN_RECORDING_SAMPLES));
  const first = f.recorder.stop();
  const second = f.recorder.stop();
  assert.equal(first, second);
  assert.equal(f.recorder.state, "enrolling");
  assert.equal(await f.recorder.start(), false);
  assert.equal(f.enrolled.length, 0);
  assert.ok(f.events.includes("track:stop"));
  close.resolve();
  await first;
  assert.equal(f.enrolled.length, 1);
});

test("permission rejection restores idle and never allocates an AudioContext", async () => {
  const permission = deferred();
  const f = fixture({ permission });
  const started = f.recorder.start();
  permission.reject(new Error("permission denied"));
  assert.equal(await started, false);
  assert.equal(f.contextCalls, 0);
  assert.equal(f.recorder.state, "idle");
  assert.match(f.errors[0].message, /permission denied/);
});

test("partial audio setup failure stops the acquired stream and closes its context", async () => {
  const f = fixture({ processorError: new Error("processor unavailable") });
  assert.equal(await f.recorder.start(), false);
  assert.equal(f.recorder.state, "idle");
  assert.ok(f.events.includes("source:disconnect"));
  assert.ok(f.events.includes("track:stop"));
  assert.ok(f.events.includes("context:close"));
  assert.match(f.errors[0].message, /processor unavailable/);
});

test("an unsupported capture rate fails before allocating a recording buffer", async () => {
  const f = fixture({ sampleRate: 384000 });
  assert.equal(await f.recorder.start(), false);
  assert.equal(f.enrolled.length, 0);
  assert.ok(f.events.includes("track:stop"));
  assert.ok(f.events.includes("context:close"));
  assert.match(f.errors[0].message, /Unsupported microphone sample rate/);
});

test("native-rate capture preserves duration and submits one resampled 24 kHz mono buffer", async () => {
  for (const [sourceRate, seconds] of [[44100, 3], [48000, 60]]) {
    let input;
    const createOfflineContext = (channels, length, outputRate) => {
      assert.equal(channels, 1);
      assert.equal(outputRate, RECORDING_SAMPLE_RATE);
      assert.equal(length, seconds * outputRate);
      const source = { connect() {}, start() {} };
      const inputBuffer = { getChannelData: () => input };
      return {
        createBuffer(channels, frames, rate) {
          assert.equal(channels, 1);
          assert.equal(rate, sourceRate);
          assert.equal(frames, seconds * sourceRate);
          input = new Float32Array(frames);
          return inputBuffer;
        },
        createBufferSource: () => source,
        async startRendering() {
          assert.equal(source.buffer, inputBuffer);
          assert.equal(input[0], 0.25);
          assert.equal(input.at(-1), 0.75);
          return { copyFromChannel: (target) => target.fill(0.5) };
        },
      };
    };
    const f = fixture({ sampleRate: sourceRate, createOfflineContext });
    assert.equal(await f.recorder.start(), true);
    f.push(Float32Array.of(0.25));
    // At the cap the last callback is only partially retained.
    const frames = seconds * sourceRate - 1 + (seconds === 60 ? 19 : 0);
    f.push(new Float32Array(frames).fill(0.75));
    await f.recorder.stop();
    assert.deepEqual(f.errors, []);
    assert.equal(f.enrolled.length, 1);
    assert.equal(f.enrolled[0].length, seconds * RECORDING_SAMPLE_RATE);
    assert.equal(f.enrolled[0].at(-1), 0.5);
    assert.ok(f.events.includes("progress:" + seconds));
  }
});

test("disposal during offline resampling suppresses stale enrollment", async () => {
  const rendering = deferred();
  const entered = deferred();
  const f = fixture({
    sampleRate: 48000,
    createOfflineContext: () => ({
      createBuffer: (_, length) => ({ getChannelData: () => new Float32Array(length) }),
      createBufferSource: () => ({ connect() {}, start() {} }),
      startRendering() { entered.resolve(); return rendering.promise; },
    }),
  });
  await f.recorder.start();
  f.push(new Float32Array(48000 * 3));
  const stopped = f.recorder.stop();
  await entered.promise;
  assert.ok(f.events.includes("track:stop"));
  await f.recorder.dispose();
  rendering.resolve({ copyFromChannel() {} });
  await stopped;
  assert.deepEqual(f.enrolled, []);
  assert.deepEqual(f.errors, []);
});

test("a failed AudioContext resume releases the microphone", async () => {
  const resume = deferred();
  const f = fixture({ suspended: true, resume });
  const started = f.recorder.start();
  await Promise.resolve();
  resume.reject(new Error("resume refused"));
  assert.equal(await started, false);
  assert.equal(f.node.onaudioprocess, null);
  assert.ok(f.events.includes("track:stop"));
  assert.ok(f.events.includes("context:close"));
  assert.equal(f.recorder.state, "idle");
});

test("navigation while permission is pending stops the late stream without publishing state", async () => {
  const permission = deferred();
  const f = fixture({ permission });
  const started = f.recorder.start();
  await f.recorder.dispose();
  permission.resolve(f.stream);
  assert.equal(await started, false);
  assert.equal(f.contextCalls, 0);
  assert.equal(f.events.filter((v) => v === "track:stop").length, 1);
  assert.equal(f.recorder.state, "disposed");
  assert.deepEqual(f.errors, []);
  assert.deepEqual(f.completions, []);
  assert.equal(await f.recorder.start(), false);
});

test("navigation while resume is pending releases resources and ignores the late resume", async () => {
  const resume = deferred();
  const f = fixture({ suspended: true, resume });
  const started = f.recorder.start();
  await Promise.resolve();
  await f.recorder.dispose();
  resume.resolve();
  assert.equal(await started, false);
  assert.equal(f.events.filter((v) => v === "track:stop").length, 1);
  assert.equal(f.events.filter((v) => v === "context:close").length, 1);
  assert.equal(f.node.onaudioprocess, null);
  assert.equal(f.recorder.state, "disposed");
});

test("navigation during asynchronous close prevents any enrollment from starting", async () => {
  const close = deferred();
  const f = fixture({ close });
  await f.recorder.start();
  f.push(new Float32Array(MIN_RECORDING_SAMPLES));
  const stopped = f.recorder.stop();
  await f.recorder.dispose();
  close.resolve();
  await stopped;
  assert.equal(f.enrolled.length, 0);
  assert.equal(f.recorder.state, "disposed");
});

test("navigation during enrollment ignores the eventual voice and keeps the controller disposed", async () => {
  const enrollment = deferred();
  const f = fixture({ enrollment });
  await f.recorder.start();
  f.push(new Float32Array(MIN_RECORDING_SAMPLES));
  const stopped = f.recorder.stop();
  for (let i = 0; i < 5; i += 1) await Promise.resolve();
  assert.equal(f.enrolled.length, 1);
  await f.recorder.dispose();
  enrollment.resolve("stale voice");
  await stopped;
  assert.deepEqual(f.completions, []);
  assert.deepEqual(f.errors, []);
  assert.equal(f.recorder.state, "disposed");
});

test("engine enrollment errors leave no live capture and permit a fresh recording", async () => {
  const enrollment = deferred();
  const f = fixture({ enrollment });
  await f.recorder.start();
  f.push(new Float32Array(MIN_RECORDING_SAMPLES));
  const stopped = f.recorder.stop();
  for (let i = 0; i < 5; i += 1) await Promise.resolve();
  enrollment.reject(new Error("engine refused reference"));
  await stopped;
  assert.match(f.errors[0].message, /engine refused reference/);
  assert.deepEqual(f.completions, []);
  assert.equal(f.recorder.state, "idle");
  assert.ok(f.events.includes("track:stop"));
  assert.equal(await f.recorder.start(), true);
  await f.recorder.dispose();
});

test("an imported recording uses the same enrollment lifecycle without microphone access", async () => {
  const reading = deferred();
  const f = fixture({ readRecording: () => reading.promise });
  const importing = f.recorder.importFile({ name: "reference.wav" });
  assert.equal(f.recorder.state, "reading");
  assert.equal(await f.recorder.start(), false);
  assert.equal(await f.recorder.importFile({}), false);
  reading.resolve({ pcm: new Float32Array(MIN_RECORDING_SAMPLES).fill(0.25), sampleRate: 24000 });
  assert.equal(await importing, true);
  assert.equal(f.mediaCalls, 0);
  assert.equal(f.contextCalls, 0);
  assert.equal(f.enrolled.length, 1);
  assert.equal(f.enrolled[0][0], 0.25);
  assert.equal(f.recorder.state, "idle");
  assert.deepEqual(f.completions, ["voice"]);
});

test("invalid recordings recover and a file arriving after navigation cannot replace the voice", async () => {
  const reading = deferred();
  let signal;
  const f = fixture({ readRecording: (_, options) => { signal = options.signal; return reading.promise; } });
  const importing = f.recorder.importFile({ name: "reference.wav" });
  await f.recorder.dispose();
  assert.equal(signal.aborted, true);
  reading.resolve({ pcm: new Float32Array(MIN_RECORDING_SAMPLES), sampleRate: 24000 });
  assert.equal(await importing, false);
  assert.equal(f.enrolled.length, 0);
  assert.equal(f.recorder.state, "disposed");
  assert.deepEqual(f.errors, []);

  const failed = fixture({ readRecording: () => { throw new Error("invalid WAV"); } });
  assert.equal(await failed.recorder.importFile({}), false);
  assert.equal(failed.recorder.state, "idle");
  assert.match(failed.errors[0].message, /invalid WAV/);
  assert.equal(await failed.recorder.start(), true);
  await failed.recorder.dispose();
});

test("file selection cannot submit an enrollment to an unloaded engine", async () => {
  const f = fixture({ ready: false, readRecording: assert.fail });
  assert.equal(await f.recorder.importFile({}), false);
  assert.equal(f.recorder.state, "idle");
  assert.equal(f.enrolled.length, 0);
});

// Execute the actual app control functions and event handler, with only DOM and
// OPFS deletion doubled. No copied state-machine implementation lives in this test.
const appSource = readFileSync(new URL("./app.js", import.meta.url), "utf8");
function appSection(startMarker, endMarker) {
  const start = appSource.indexOf(startMarker);
  assert.notEqual(start, -1, `Missing app fixture start: ${startMarker}`);
  const end = appSource.indexOf(endMarker, start + startMarker.length);
  assert.notEqual(end, -1, `Missing app fixture end: ${endMarker}`);
  return appSource.slice(start, end);
}

const controlsSource = appSection("// Keep readiness separate", "let worker = null;") + "\n" +
  appSection("function updateSavedVoiceControls()", "function showVoiceLibraryError(");
const workerState = appSection("let worker = null;", "// The last line of defense");
const retireSource = appSection("function retireWorker(", "function initializeWorker(");
const clearSource = appSection('ui.clearCache.addEventListener("click"', "function pcmToWavBlob(");
const previewSource = appSection("async function clonedPreviewUrl(", "/// The preview control beside");

function element() {
  const hidden = new Set(["hidden"]);
  return {
    disabled: false, textContent: "", title: "", value: "", options: [], style: {}, click: null,
    addEventListener(type, fn) { this[type] = fn; },
    classList: {
      remove: (value) => hidden.delete(value),
      add: (value) => hidden.add(value),
      contains: (value) => hidden.has(value),
      toggle(value, force) { if (force) hidden.add(value); else hidden.delete(value); },
    },
  };
}

function appFixture(clearCache = async () => {}) {
  const ui = Object.fromEntries([
    "speak", "resumeReading", "playWhileGenerating", "record", "cancelEnrollment", "cloneRecording", "importVoice", "loadModel", "cancelModelLoad", "clearCache", "consentYes",
    "recordStatus", "dlStatus", "dlBar", "synthStatus", "consent", "consentNo", "cloneConsent",
    "chooseLocalModel", "modelFolder", "retryLocalModel", "localModelStatus",
    "voice", "saveVoice", "savedVoices", "renameSavedVoice", "deleteSavedVoice",
    "exportVoice", "voiceExportProfile", "voiceExportNote", "voiceExportStatus",
  ].map((key) => [key, element()]));
  ui.cloneConsent.checked = true;
  const errors = [];
  const api = new Function("ui", "clearCache", "clearError", "showError", "createVoiceLibrary",
    [controlsSource, workerState, retireSource, clearSource].join("\n") + "\n" +
    "return {" +
    "setReady(value) { engineReady = value; updateEngineControls(); }," +
    "setBusy(value) { engineBusy = value; updateEngineControls(); }," +
    "setLoading(value) { modelLoading = value; updateEngineControls(); }," +
    "setRecording(value) { recordingState = value; updateEngineControls(); }," +
    "ready() { return engineReady; }" +
    "};",
  )(ui, clearCache, () => {}, (error) => errors.push(error), createVoiceLibrary);
  return { ui, errors, ...api };
}

test("page readiness enables recording only with an idle loaded engine", () => {
  const f = appFixture();
  assert.equal(f.ui.record.disabled, true);
  assert.equal(f.ui.cloneRecording.disabled, true);
  assert.match(f.ui.recordStatus.textContent, /Load the model/);
  f.setReady(true);
  assert.equal(f.ui.record.disabled, false);
  assert.equal(f.ui.cloneRecording.disabled, false);
  assert.equal(f.ui.speak.disabled, false);
  for (const state of ["acquiring", "recording", "reading", "enrolling"]) {
    f.setRecording(state);
    assert.equal(f.ui.record.disabled, state !== "recording");
    assert.equal(f.ui.speak.disabled, true);
    assert.equal(f.ui.cloneRecording.disabled, true);
    assert.equal(f.ui.clearCache.disabled, true);
    assert.equal(f.ui.loadModel.disabled, true);
    assert.equal(f.ui.consentYes.disabled, true);
  }
  f.setRecording("idle");
  f.setBusy(true);
  assert.equal(f.ui.record.disabled, true);
  assert.equal(f.ui.clearCache.disabled, true);
  f.setReady(false);
  f.setBusy(false);
  assert.equal(f.ui.record.disabled, true);
  assert.equal(f.ui.speak.disabled, true);
});

test("cache clearing refuses active work and exposes reload without reviving stale readiness", async () => {
  const deletion = deferred();
  let calls = 0;
  const f = appFixture(() => { calls += 1; return deletion.promise; });
  f.setReady(true);
  f.setBusy(true);
  await f.ui.clearCache.click();
  f.setBusy(false);
  f.setLoading(true);
  await f.ui.clearCache.click();
  f.setLoading(false);
  f.setRecording("recording");
  await f.ui.clearCache.click();
  f.setRecording("idle");
  assert.equal(calls, 0);
  const cleared = f.ui.clearCache.click();
  assert.equal(f.ready(), false);
  assert.equal(f.ui.record.disabled, true);
  assert.equal(f.ui.loadModel.disabled, true);
  await f.ui.clearCache.click();
  assert.equal(calls, 1);
  deletion.resolve();
  await cleared;
  assert.equal(f.ui.loadModel.disabled, false);
  assert.equal(f.ui.loadModel.classList.contains("hidden"), false);
  assert.equal(f.ui.speak.disabled, true);
  assert.equal(f.ui.record.disabled, true);
  assert.equal(f.ui.dlStatus.textContent, "Model cache cleared.");
});

test("cache deletion failure is reported and leaves a visible recovery control", async () => {
  const f = appFixture(async () => { throw new Error("OPFS busy"); });
  f.setReady(true);
  await f.ui.clearCache.click();
  assert.match(f.errors[0].message, /OPFS busy/);
  assert.equal(f.ui.loadModel.disabled, false);
  assert.equal(f.ui.loadModel.classList.contains("hidden"), false);
  assert.equal(f.ready(), false);
});

test("a preview reply cannot be cached under a replacement clone or revive readiness", async () => {
  const response = deferred();
  const f = appFixture();
  let submitted, urlCalls = 0;
  const api = new Function("ui", "call", "URL", "pcmToWavBlob",
    "PREVIEW_SENTENCE", "DEFAULT_SYNTHESIS_LANGUAGE", "createVoiceLibrary",
    controlsSource + "\n" +
    "clonedVector = new Float32Array([1]); clonedPack = Uint8Array.of(1); clonedName = 'one'; let clonedPreview = null;\n" +
    "const activePreview = { synthesizing: false };\n" + previewSource + "\n" +
    "return {" +
    "preview() { return clonedPreviewUrl(activePreview); }," +
    "activePreview," +
    "setReady(value) { engineReady = value; updateEngineControls(); }," +
    "replace() { clonedVector = new Float32Array([2]); }," +
    "cached() { return clonedPreview; }" +
    "};",
  )(f.ui, (type, payload) => { submitted = payload; return response.promise; },
    { createObjectURL: () => { urlCalls += 1; return "blob:test"; }, revokeObjectURL() {} },
    () => ({}), "preview", "english", createVoiceLibrary);
  api.setReady(true);
  const preview = api.preview();
  assert.equal(submitted.voiceVector[0], 1);
  assert.deepEqual(submitted.voicePack, Uint8Array.of(1));
  assert.equal(api.activePreview.synthesizing, true);
  api.replace();
  api.setReady(false);
  response.resolve({ pcm: new Float32Array([0.25]).buffer, sampleRate: 24000 });
  assert.equal(await preview, null);
  assert.equal(api.cached(), null);
  assert.equal(api.activePreview.synthesizing, false);
  assert.equal(urlCalls, 0);
  assert.equal(f.ui.speak.disabled, true);
  assert.equal(f.ui.record.disabled, true);
});


test("a worker watchdog invalidates readiness and late replies cannot revive recording", async () => {
  const f = appFixture();
  const timers = [];
  const workers = [];
  class TestWorker {
    messages = [];
    terminated = false;
    constructor() { workers.push(this); }
    postMessage(message) { this.messages.push(message); }
    terminate() { this.terminated = true; }
    reply(message) {
      const audio = message.type === "synthesize" ? { pcm: Float32Array.of(0.25).buffer, sampleRate: 24000 } : {};
      this.onmessage({ data: { ...message, ...audio, ok: true } });
    }
  }
  const api = new Function("ui", "Worker", "setTimeout", "clearTimeout",
    "recordStage", "clearStage", "updateLanguageChoices", "showError", "createVoiceLibrary",
    [
      "const SPEECH_SAMPLE_LIMIT = 24_000 * 60 * 5, location = {search: ''};",
      controlsSource,
      appSection("let worker = null;", "// ── crash breadcrumbs"),
      appSection("function handleWorkerMessage(", "// A worker that dies"),
      appSection("function retireWorker(", "function stopSynthesis("),
      "let engineRoute;",
      `return {
        call, pending, initializeWorker,
        setReady(value) { engineReady = value; updateEngineControls(); },
        setBusy(value) { engineBusy = value; updateEngineControls(); },
      };`,
    ].join("\n"),
  )(f.ui, TestWorker, (fn) => { timers.push(fn); return timers.length; },
    () => {}, () => {}, () => {}, () => {}, assert.fail, createVoiceLibrary);
  async function loadWorker() {
    const initialized = api.initializeWorker();
    const worker = workers.at(-1);
    assert.equal(worker.messages[0].type, "init");
    worker.reply(worker.messages[0]);
    await initialized;
    api.setReady(true);
    return worker;
  }

  const firstWorker = await loadWorker();
  api.setBusy(true);
  const result = assert.rejects(api.call("synthesize"), /stopped responding/);
  timers.at(-1)();
  await result;
  assert.equal(firstWorker.terminated, true);
  assert.equal(api.pending.size, 0);
  // This is the preview/synthesis finally path, which must not imply readiness.
  api.setBusy(false);
  assert.equal(f.ui.record.disabled, true);
  assert.equal(f.ui.speak.disabled, true);
  firstWorker.reply(firstWorker.messages.at(-1));
  assert.equal(f.ui.record.disabled, true);
  assert.equal(f.ui.speak.disabled, true);

  const replacement = await loadWorker();
  const next = api.call("synthesize");
  const retry = replacement.messages.at(-1);
  // A late message from the retired worker cannot settle a replacement call.
  firstWorker.reply(retry);
  assert.equal(api.pending.size, 1);
  replacement.reply(retry);
  await next;
  // A timer already cancelled by a successful reply cannot retire a healthy engine.
  timers.at(-1)();
  assert.equal(replacement.terminated, false);
  assert.equal(f.ui.record.disabled, false);
  assert.equal(f.ui.speak.disabled, false);
});

function modelLoadingFixture({ selectLocalModelFiles, readLocalModel, clearCache = async () => {}, search = "" } = {}) {
  const f = appFixture(clearCache);
  const timers = new Map(), workers = [];
  let nextTimer = 0;
  class TestWorker {
    messages = [];
    terminated = false;
    constructor(url) { this.url = url; workers.push(this); }
    postMessage(message) { this.messages.push(message); }
    terminate() { this.terminated = true; }
    reply(message, payload = {}) { this.onmessage({ data: { ...message, ok: true, ...payload } }); }
  }
  const api = new Function("ui", "Worker", "setTimeout", "clearTimeout", "showError", "createVoiceLibrary", "selectLocalModelFiles", "readLocalModel", "clearCache", "pageSearch",
    [
      "let clonedPreview = null, engineRoute = '', engineThreads = 1, hydrateTotalBytes = 0;",
      "const location = {search: pageSearch};",
      "const recordStage = () => {}, clearStage = () => {}, updateLanguageChoices = () => {};",
      "const clearError = () => {}, releasePageMemoryForEngine = () => {}, gigabytes = (n) => String(n);",
      controlsSource,
      appSection("let worker = null;", "// ── crash breadcrumbs"),
      appSection("function handleWorkerMessage(", "// A worker that dies"),
      appSection("function retireWorker(", "function stopSynthesis("),
      appSection("function stopModelLoading(", "function showError("),
      appSection("async function getModelFiles(", "function updateVoiceCharacter("),
      clearSource,
      appSection('ui.chooseLocalModel.addEventListener("click"', 'ui.speak.addEventListener("click"'),
      "return { autoLoad: loadFromStore, pending, ready: () => engineReady, active: () => activeLocalModel, checkpoint: () => unfinishedReading, saveCheckpoint: value => { unfinishedReading = value; } };",
    ].join("\n"),
  )(f.ui, TestWorker, (fn, ms) => { timers.set(++nextTimer, { fn, ms }); return nextTimer; },
    (id) => timers.delete(id), (error) => f.errors.push(error), createVoiceLibrary, selectLocalModelFiles, readLocalModel, clearCache, search);
  return { ...f, ...api, workers, timers };
}

const messageTurn = () => new Promise((resolve) => setImmediate(resolve));
const modelFiles = { fttsq: { bytes: 100 }, codec: { bytes: 40 }, vocab: "{}", merges: "", tokenizerConfig: "{}" };

test("model-load cancellation rejects a racing success and retries without stale readiness", async () => {
  const f = modelLoadingFixture();
  const loading = f.ui.consentYes.click();
  const old = f.workers.at(-1);
  old.reply(old.messages[0]);
  await messageTurn();
  const download = old.messages.at(-1);
  assert.equal(download.type, "download");
  assert.equal(f.ui.cancelModelLoad.classList.contains("hidden"), false);
  f.ui.cancelModelLoad.click();
  assert.deepEqual(old.messages.at(-1), { type: "cancelModel", requestId: download.requestId });
  assert.equal(f.ui.cancelModelLoad.disabled, true);
  assert.equal(f.ui.loadModel.disabled, true, "retry waits for the writer to release ownership");
  old.reply(download, { files: modelFiles }); // Success raced the user's cancellation.
  await loading;
  assert.equal(old.terminated, true);
  assert.equal(old.messages.some((message) => message.type === "load"), false);
  assert.equal(f.ready(), false);
  assert.equal(f.ui.speak.disabled, true);
  assert.equal(f.ui.record.disabled, true);
  assert.equal(f.ui.loadModel.disabled, false);
  assert.equal(f.ui.cancelModelLoad.classList.contains("hidden"), true);
  assert.match(f.ui.dlStatus.textContent, /Resume/);
  assert.equal(f.ui.loadModel.textContent, "Resume model load");
  assert.deepEqual(f.errors, []);
  assert.equal(f.timers.size, 0);

  const retry = f.ui.loadModel.click();
  const replacement = f.workers.at(-1);
  replacement.reply(replacement.messages[0]);
  await messageTurn();
  assert.equal(replacement.messages.at(-1).type, "download", "resume reuses the download consent");
  replacement.reply(replacement.messages.at(-1), { files: modelFiles });
  await messageTurn();
  const hydration = replacement.messages.at(-1);
  assert.equal(hydration.type, "load");
  old.reply(hydration, { threads: 6 });
  assert.equal(f.ready(), false, "retired worker cannot complete the new hydration");
  replacement.reply(hydration, { threads: 1 });
  await retry;
  assert.equal(f.ready(), true);
  assert.equal(f.ui.speak.disabled, false);
  assert.equal(f.timers.size, 0);
});

test("cancelling initialization prevents subsequent download and permits an offline-cache retry", async () => {
  const f = modelLoadingFixture();
  const loading = f.ui.consentYes.click();
  const old = f.workers.at(-1);
  f.ui.cancelModelLoad.click();
  await loading;
  assert.equal(old.terminated, true);
  assert.deepEqual(old.messages.map(({ type }) => type), ["init"]);
  assert.equal(f.ready(), false);
  assert.equal(f.ui.loadModel.disabled, false);
  assert.equal(f.timers.size, 0);
  old.reply(old.messages[0]);
  await messageTurn();
  assert.equal(old.messages.length, 1, "late initialization cannot start a cancelled download");

  const retry = f.autoLoad();
  const fresh = f.workers.at(-1);
  fresh.reply(fresh.messages[0]);
  await messageTurn();
  const cache = fresh.messages.at(-1);
  assert.equal(cache.type, "cachedModel");
  fresh.reply(cache, { files: modelFiles });
  await messageTurn();
  fresh.reply(fresh.messages.at(-1), { threads: 1 });
  await retry;
  assert.equal(f.ready(), true);
  assert.deepEqual(f.errors, []);
});

test("cancelling a wedged hydration has a bounded worker-retirement fallback", async () => {
  const f = modelLoadingFixture();
  const loading = f.autoLoad();
  const current = f.workers.at(-1);
  current.reply(current.messages[0]);
  await messageTurn();
  current.reply(current.messages.at(-1), { files: modelFiles });
  await messageTurn();
  const hydration = current.messages.at(-1);
  assert.equal(hydration.type, "load");
  f.ui.cancelModelLoad.click();
  const fallback = [...f.timers.values()].find(({ ms }) => ms === 10_000);
  assert.ok(fallback, "synchronous unresponsive code retains a finite hard-stop budget");
  fallback.fn();
  await loading;
  assert.equal(current.terminated, true);
  assert.equal(f.pending.size, 0);
  assert.equal(f.timers.size, 0);
  current.reply(hydration, { threads: 6 });
  assert.equal(f.ready(), false);
  assert.equal(f.ui.loadModel.disabled, false);
  assert.equal(f.ui.speak.disabled, true);
  assert.deepEqual(f.errors, []);

  const retry = f.ui.loadModel.click();
  const fresh = f.workers.at(-1);
  fresh.reply(fresh.messages[0]);
  await messageTurn();
  const cache = fresh.messages.at(-1);
  assert.equal(cache.type, "cachedModel", "resuming an offline load must stay offline");
  fresh.reply(cache, { ok: false, error: "Cached model needs repair" });
  await retry;
  assert.match(f.errors.at(-1).message, /needs repair/);
  f.ui.loadModel.click();
  assert.equal(f.ui.consent.classList.contains("hidden"), false, "network repair needs explicit consent");
  assert.ok(fresh.messages.every((message) => message.type !== "download"));
});

test("an OPFS commit failure racing Stop is surfaced to the user", async () => {
  const f = modelLoadingFixture();
  const loading = f.ui.consentYes.click();
  const worker = f.workers.at(-1);
  worker.reply(worker.messages[0]);
  await messageTurn();
  const download = worker.messages.at(-1);
  f.ui.cancelModelLoad.click();
  worker.reply(download, { ok: false, cancelled: false, error: "Storage quota exhausted on close" });
  await loading;
  assert.match(f.errors.at(-1).message, /quota exhausted/);
  assert.notEqual(f.ui.loadModel.textContent, "Resume model load");
  assert.equal(worker.terminated, true);
});

test("short WAVs retain direct cloning while long WAVs and explicit review use the reference chooser", async () => {
  const ui = { chooseWavExcerpt: { checked: false } };
  const delegated = [];
  const auditioners = [];
  const selection = { startSeconds: 17, endSeconds: 21.125 };
  const choose = new Function("ui", "chooseReferenceInterval", "createReferenceAuditioner",
    appSection("async function chooseWavInterval(", "function makeVoiceRecorder(") + "\nreturn chooseWavInterval;",
  )(ui, async (file, info, options) => {
    delegated.push({ file, info, options });
    options.signal.throwIfAborted();
    return selection;
  }, hooks => {
    const owner = { hooks, disposed: 0, dispose() { this.disposed++; } };
    auditioners.push(owner);
    return owner;
  });
  const file = { name: "voice.wav" };
  const short = { frames: 96000, sampleRate: 24000 };
  const sixty = { frames: 60 * 24000, sampleRate: 24000 };
  const long = { frames: 2400000, sampleRate: 24000 };
  const active = new AbortController();
  assert.deepEqual(await choose(file, short, active.signal), { startSeconds: 0, endSeconds: 4 });
  assert.deepEqual(await choose(file, sixty, active.signal), { startSeconds: 0, endSeconds: 60 });
  assert.equal(delegated.length, 0);
  assert.equal(auditioners.length, 0);
  assert.equal(await choose(file, long, active.signal), selection);
  assert.equal(delegated.length, 1);
  assert.equal(delegated[0].file, file);
  assert.equal(delegated[0].info, long);
  assert.equal(delegated[0].options.ui, ui);
  assert.equal(delegated[0].options.signal, active.signal);
  assert.equal(typeof delegated[0].options.audition, "function");
  assert.equal(typeof delegated[0].options.onCancel, "function");
  assert.equal(auditioners[0].disposed, 1);

  ui.chooseWavExcerpt.checked = true;
  assert.equal(await choose(file, short, active.signal), selection);
  assert.equal(delegated.at(-1).info, short);
  active.abort();
  await assert.rejects(choose(file, long, active.signal), { name: "AbortError" });
});

test("the selected voice keeps nonfatal enrollment warnings visible", () => {
  const ui = { cloneName: { value: "" }, cloneConsent: { checked: true }, recordStatus: {} };
  const selected = [];
  const events = new Function("createVoiceRecorder", "ui", "selectClonedVoice", "clonedName", "encodeSpeakerVector", "MAX_VOICE_FILE_BYTES",
    appSection("let voiceRecorderGeneration =", "let voiceRecorder = makeVoiceRecorder();") +
    "\nreturn makeVoiceRecorder();",
  )(hooks => hooks, ui, (_vector, name) => selected.push(name), "Local voice", encodeSpeakerVector, MAX_VOICE_FILE_BYTES);
  const vector = new Float32Array(1024).buffer;
  const voicePack = Uint8Array.of(70, 84, 86, 67, 69).buffer;
  events.onComplete({ vector, voicePack, warnings: ["The recording is clipped."] }, "Local voice");
  assert.deepEqual(selected, ["Local voice"]);
  assert.match(ui.recordStatus.textContent, /clipped/);
  events.onComplete({ vector, voicePack }, "Local voice");
  assert.equal(ui.recordStatus.textContent.includes("clipped"), false, "a clean clone clears the old warning");
});

test("local folder opens directly, preserves the cache and reloads its original snapshots after a worker failure", async () => {
  const selection = { name: "my-q8.fttsq" };
  const model = new File(["model"], selection.name);
  const codec = new File(["codec"], "model.safetensors");
  const files = { ...modelFiles, fttsq: { asset: "local-model.fttsq", bytes: model.size, file: model },
    codec: { asset: "local-codec.safetensors", bytes: codec.size, file: codec } };
  let reads = 0, clears = 0;
  const f = modelLoadingFixture({ selectLocalModelFiles: listing => {
    assert.equal(listing[0], model); return selection;
  }, readLocalModel: async (chosen, signal, progress) => {
    assert.equal(chosen, selection); assert.ok(!signal.aborted); reads++;
    progress({ asset: codec.name, bytesTotal: 10, bytesDone: 5 });
    return files;
  }, clearCache: async () => { clears++; } });
  Object.assign(f.ui.modelFolder, { files: [model], value: "/picked" });
  const first = f.ui.modelFolder.change();
  await messageTurn();
  const w = f.workers[0];
  w.reply(w.messages[0]);
  await messageTurn();
  assert.deepEqual(w.messages.map(m => m.type), ["init", "load"]);
  assert.equal(w.messages[1].fttsq.file, model);
  assert.equal(w.messages[1].codec.file, codec);
  assert.equal(f.ui.modelFolder.value, "");
  w.reply(w.messages[1], { threads: 3 });
  await first;
  assert.equal(f.ready(), true);
  assert.match(f.ui.localModelStatus.textContent, /my-q8\.fttsq/);
  assert.match(f.ui.dlStatus.textContent, /3 kernel threads/);
  await f.ui.clearCache.click();
  assert.equal(clears, 1);
  assert.equal(w.terminated, false);
  assert.equal(f.ready(), true);
  w.onerror({ message: "lost local engine" });
  assert.equal(f.ready(), false);
  assert.equal(f.ui.retryLocalModel.classList.contains("hidden"), false);
  const retry = f.ui.retryLocalModel.click(); await messageTurn();
  const next = f.workers[1]; next.reply(next.messages[0]); await messageTurn();
  assert.equal(next.messages[1].fttsq.file, model);
  next.reply(next.messages[1]); await retry;
  assert.equal(f.ready(), true);
  assert.equal(reads, 2);
});

test("an invalid, stopped or worker-refused local switch preserves the current engine and its partial reading", async () => {
  const one = { name: "first.fttsq" }, two = { name: "next.fttsq" };
  let read = async () => modelFiles;
  const f = modelLoadingFixture({
    selectLocalModelFiles: listing => listing[0],
    readLocalModel: (...args) => read(...args),
  });
  function pick(candidate) { f.ui.modelFolder.files = [candidate]; return f.ui.modelFolder.change(); }
  const first = pick(one); await messageTurn();
  const w = f.workers[0]; w.reply(w.messages[0]); await messageTurn();
  w.reply(w.messages[1]); await first;
  const checkpoint = { from: { sections: 1 } };
  f.saveCheckpoint(checkpoint);
  read = async () => { throw new Error("SHA-256 mismatch"); };
  await pick(two);
  assert.equal(f.active(), one);
  assert.equal(f.checkpoint(), checkpoint);
  assert.equal(w.messages.length, 2);
  read = async (_choice, signal) => new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason)));
  const stopped = pick(two);
  f.ui.cancelModelLoad.click(); await stopped;
  assert.equal(f.ready(), true);
  assert.equal(w.terminated, false);
  assert.equal(f.active(), one);
  assert.equal(w.messages.length, 2);
  read = async () => modelFiles;
  const invalid = f.ui.retryLocalModel.click(); await messageTurn();
  const request = w.messages.at(-1);
  w.reply(request, { ok: false, previousEngineReady: true, error: "invalid cold section" });
  await invalid;
  assert.equal(f.active(), one);
  assert.equal(f.ready(), true);
  assert.equal(f.checkpoint(), checkpoint);
  const cancelled = f.ui.retryLocalModel.click(); await messageTurn();
  const verifying = w.messages.at(-1); f.ui.cancelModelLoad.click();
  w.reply(verifying, { ok: false, cancelled: true, previousEngineReady: true });
  await cancelled;
  assert.equal(f.active(), one);
  const succeeds = f.ui.retryLocalModel.click(); await messageTurn(); w.reply(w.messages.at(-1)); await succeeds;
  assert.equal(f.active(), two);
  assert.equal(f.checkpoint(), null, "a reading cannot splice PCM from another model");
  const failsAfterDrop = pick(one); await messageTurn();
  w.reply(w.messages.at(-1), { ok: false, error: "hydration failed" }); await failsAfterDrop;
  assert.equal(f.active(), null);
  assert.equal(f.ready(), false);
  assert.equal(w.terminated, true);
});

test("only a typed threaded Q8 rejection retries serial once, reuses verified files and restores normal standard loading", async () => {
  const selection = { name: "q8.fttsq" };
  const files = { ...modelFiles,
    fttsq: { asset: "local-model.fttsq", bytes: 4, file: new File(["q8!!"], "q8.fttsq") },
    codec: { asset: "local-codec.safetensors", bytes: 4, file: new File(["abcd"], "codec") } };
  let reads = 0;
  const f = modelLoadingFixture({ selectLocalModelFiles: () => selection, readLocalModel: async () => { reads++; return files; } });
  f.ui.modelFolder.files = [files.fttsq.file];
  const loading = f.ui.modelFolder.change(); await messageTurn();
  const normal = f.workers[0];
  assert.doesNotMatch(normal.url, /serial=1/);
  normal.reply(normal.messages[0]); await messageTurn();
  normal.reply(normal.messages[1], { ok: false, retrySerialQ8: true, error: "Q8 cold embeddings require a compatible package" });
  await messageTurn();
  const serial = f.workers[1];
  assert.ok(normal.terminated); assert.match(serial.url, /[?&]serial=1(?:&|$)/);
  serial.reply(serial.messages[0]); await messageTurn();
  for (const key of ["fttsq", "codec", "vocab", "merges", "tokenizerConfig"]) {
    assert.equal(serial.messages[1][key], normal.messages[1][key]);
  }
  serial.reply(serial.messages[1], { threads: 1 }); await loading;
  assert.equal(reads, 1); assert.equal(f.ready(), true);
  assert.match(f.ui.dlStatus.textContent, /Serial Q8 compatibility/);
  assert.equal(f.errors.length, 0);

  const standard = f.ui.consentYes.click();
  assert.equal(serial.terminated, false, "the local engine survives replacement acquisition");
  assert.equal(f.workers.length, 2);
  await messageTurn();
  const download = serial.messages.at(-1);
  assert.equal(download.type, "download");
  serial.reply(download, { files: modelFiles }); await messageTurn();
  const preflight = serial.messages.at(-1);
  assert.equal(preflight.type, "load");
  assert.equal(preflight.freshWorker, true, "restore the normal route only after replacement validation");
  assert.equal(serial.terminated, false);
  assert.equal(f.active(), selection);
  serial.reply(preflight, { ok: false, retryFreshWorker: true, previousEngineReady: true,
    error: "Loading this model requires a fresh engine worker." });
  await messageTurn();
  assert.equal(serial.terminated, true);
  const restored = f.workers[2]; assert.doesNotMatch(restored.url, /serial=1/);
  restored.reply(restored.messages[0]); await messageTurn();
  const hydration = restored.messages[1];
  assert.equal(hydration.type, "load", "a fresh-worker handoff must not download again");
  assert.equal(hydration.freshWorker, false);
  for (const key of ["fttsq", "codec", "vocab", "merges", "tokenizerConfig"]) {
    assert.equal(hydration[key], preflight[key], "reuse the already selected replacement data");
  }
  restored.reply(hydration, { threads: 4 }); await standard;
  assert.equal(f.workers.flatMap(w => w.messages).filter(m => m.type === "download").length, 1);
  assert.equal(f.active(), null);
  assert.match(f.ui.dlStatus.textContent, /4 kernel threads/);
  assert.doesNotMatch(f.ui.dlStatus.textContent, /Serial Q8/);
});

test("a local Q8 compatibility retry respects Stop and cannot recurse or trigger from error text", async () => {
  for (const outcome of ["untagged", "cancel-original", "cancel-init", "cancel-serial-load", "serial-failed", "threaded-success"]) {
    let reads = 0;
    const f = modelLoadingFixture({ selectLocalModelFiles: () => ({ name: "q8.fttsq" }),
      readLocalModel: async () => { reads++; return modelFiles; } });
    f.ui.modelFolder.files = [{}];
    const loading = f.ui.modelFolder.change(); await messageTurn();
    const normal = f.workers[0]; normal.reply(normal.messages[0]); await messageTurn();
    const initial = normal.messages[1];
    if (outcome === "threaded-success") {
      normal.reply(initial, { threads: 4 }); await loading;
      assert.equal(f.workers.length, 1); assert.equal(f.ready(), true); continue;
    }
    if (outcome === "cancel-original") f.ui.cancelModelLoad.click();
    normal.reply(initial, { ok: false, error: "cold text embedding must be bf16 to be supplied row-wise: Q8",
      retrySerialQ8: outcome !== "untagged" });
    await messageTurn();
    if (outcome === "untagged" || outcome === "cancel-original") {
      assert.equal(f.workers.length, 1);
    } else {
      assert.equal(f.workers.length, 2);
      const serial = f.workers[1];
      if (outcome === "cancel-init") {
        f.ui.cancelModelLoad.click();
      } else {
        serial.reply(serial.messages[0]); await messageTurn();
        const request = serial.messages[1];
        if (outcome === "cancel-serial-load") {
          f.ui.cancelModelLoad.click();
          serial.reply(request); // A success racing Stop cannot publish readiness.
        } else serial.reply(request, { ok: false, retrySerialQ8: true, error: "serial failed" });
      }
    }
    await loading;
    assert.equal(f.ready(), false); assert.equal(reads, 1);
    assert.ok(f.workers.every(w => w.terminated));
    assert.ok(f.workers.length <= 2);
  }
});

test("explicit serial page selection applies to ordinary BF16 cache loads and worker restarts", async () => {
  for (const [search, expected] of [["?fullverify&serial=1", true], ["?serial=0", false], ["?serial=10", false], ["", false]]) {
    const f = modelLoadingFixture({ search });
    for (let attempt = 0; attempt < 2; attempt++) {
      const loading = f.autoLoad();
      assert.equal(f.workers.length, attempt + 1);
      const worker = f.workers.at(-1);
      assert.equal(new URL(worker.url, "https://example.test/").searchParams.get("serial"), expected ? "1" : null);
      worker.reply(worker.messages[0]); await messageTurn();
      assert.equal(worker.messages[1].type, "cachedModel");
      worker.reply(worker.messages[1], { files: modelFiles }); await messageTurn();
      worker.reply(worker.messages[2], { threads: expected ? 1 : 4 }); await loading;
      assert.equal(f.ready(), true);
      assert.equal(f.ui.dlStatus.textContent.includes("Serial engine requested"), expected);
      await f.ui.clearCache.click();
      assert.ok(worker.terminated);
    }
  }
});

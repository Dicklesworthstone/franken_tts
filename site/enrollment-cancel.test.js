// Page-owned voice-cloning cancellation, without model weights. Execute the
// production controls, request transport and recorder callbacks; replace only
// DOM, Worker and microphone ownership boundaries.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { encodeSpeakerVector, MAX_VOICE_FILE_BYTES } from "./voices.js";
import {
  createVoiceRecorder as realCreateVoiceRecorder, MIN_RECORDING_SAMPLES, RECORDING_SAMPLE_RATE,
} from "./recording.js";

const app = readFileSync(new URL("./app.js", import.meta.url), "utf8");
const html = readFileSync(new URL("./index.html", import.meta.url), "utf8");
function section(start, end) {
  const first = app.indexOf(start);
  const last = app.indexOf(end, first);
  assert.ok(first >= 0 && last > first, `production section: ${start}`);
  return app.slice(first, last);
}

function fixture({ closePending = false, recorderFactory = null, createPack } = {}) {
  const listeners = new Map();
  const nodes = new Map();
  const ui = new Proxy({}, { get(_target, key) {
    if (!nodes.has(key)) {
      const classes = new Set();
      const handlers = new Map();
      nodes.set(key, {
        textContent: "", value: "", style: {}, disabled: false, files: [],
        classList: {
          add: name => classes.add(name), remove: name => classes.delete(name),
          contains: name => classes.has(name),
          toggle(name, force) { if (force) classes.add(name); else classes.delete(name); },
        },
        addEventListener: (name, callback) => handlers.set(name, callback),
        click: () => handlers.get("click")?.(),
      });
    }
    return nodes.get(key);
  } });
  ui.cloneName.value = "My existing voice";
  ui.cloneConsent.checked = true;
  const packs = [];
  const createQuickVoicePack = async (vector, hash, frames, consent, options) => {
    packs.push({ vector, hash, frames, consent, signal: options.signal });
    return createPack ? createPack(vector, hash, frames, consent, options)
      : { voicePack: Uint8Array.of(70, 84, 86, 67, 69).buffer, profile: "private" };
  };
  const recorders = [];
  const createVoiceRecorder = callbacks => {
    const recorder = recorderFactory ? recorderFactory(callbacks) : {
      callbacks, state: "idle", disposed: 0,
      transition(state) { this.state = state; callbacks.onState(state); },
      async dispose() {
        this.disposed++;
        this.transition("disposed");
        if (closePending) await new Promise(() => {});
      },
      start() { this.transition("acquiring"); },
      stop() { this.transition("enrolling"); },
      importFile() { this.transition("reading"); },
    };
    recorders.push(recorder);
    return recorder;
  };
  const body = `
    let engineReady = true, engineBusy = false, engineStreaming = true;
    let modelLoading = false, cacheClearing = false, voiceExportBusy = false, voiceLibraryBusy = false, modelLoadCancelled = false;
    let recordingState = "idle", unfinishedReading = null, localCandidate = null;
    let activeLocalModel = null, workerInitialization = null, workerSerialMode = null;
    const RECORDING_NEEDS_MODEL = "Load the model before recording your voice.";
    const ENROLLMENT_SCRIPT = "A reference sentence.";
    const pending = new Map();
    let requestCounter = 0;
    const sent = [], errors = [], voices = [];
    let terminated = 0, clonedName = "My existing voice";
    const newWorker = () => ({
      postMessage: message => sent.push(message),
      terminate: () => terminated++,
    });
    let worker = newWorker();
    const updateSavedVoiceControls = () => {};
    const clearStage = () => {};
    const recordStage = () => {};
    const clearError = () => {};
    const showError = error => errors.push(error);
    const stopSynthesis = () => {};
    const stopModelLoading = () => {};
    const selectClonedVoice = (vector, name, options) => { clonedName = name; voices.push({vector, name, ...options}); };
    ${section("function engineOccupied()", "updateEngineControls();")}
    ${section("const CALL_CEILINGS_MS", "// Used by streaming packets")}
    ${section("function handleWorkerMessage(", "// A worker that dies")}
    ${section("function retireWorker(", "// Retiring an unresponsive engine")}
    ${section("let voiceRecorderGeneration =", 'ui.download.addEventListener("click"')}
    updateEngineControls();
    return {
      cancel: cancelVoiceEnrollment,
      get state() { return { engineReady, engineBusy, recordingState, pending: pending.size,
        terminated, clonedName, recorder: voiceRecorder }; },
      sent, errors, voices,
      readyAgain() { worker = newWorker(); engineReady = true; updateEngineControls(); },
      complete(vector) {
        const key = [...pending.keys()].find(key => key.startsWith("enroll:"));
        assert.ok(key, "an enrollment must own the result");
        handleWorkerMessage({ data: { type: "enroll", requestId: pending.get(key).requestId,
          ok: true, vector: vector.buffer, sourcePcmSha256: "a".repeat(64), sourceFrames: 72000 } });
      },
    };
  `;
  const run = new Function("ui", "createVoiceRecorder", "window", "assert", "createQuickVoicePack",
    "encodeSpeakerVector", "MAX_VOICE_FILE_BYTES", body);
  const api = run(ui, createVoiceRecorder, {
    addEventListener: (event, listener) => listeners.set(event, listener),
  }, assert, createQuickVoicePack, encodeSpeakerVector, MAX_VOICE_FILE_BYTES);
  return { api, ui, recorders, listeners, packs };
}

for (const stage of ["acquiring", "recording", "reading"]) {
  test(`Cancel during ${stage} releases the flow and preserves the warm engine`, () => {
    const f = fixture();
    const old = f.api.state.recorder;
    old.transition(stage);
    assert.equal(f.ui.cancelEnrollment.classList.contains("hidden"), false);
    assert.equal(f.ui.speak.disabled, true);
    f.ui.cancelEnrollment.click();
    assert.equal(old.disposed, 1);
    assert.equal(f.api.state.recordingState, "idle");
    assert.equal(f.api.state.engineReady, true);
    assert.equal(f.api.state.terminated, 0);
    assert.equal(f.ui.speak.disabled, false);
    assert.equal(f.ui.cancelEnrollment.classList.contains("hidden"), true);
    assert.equal(f.api.state.clonedName, "My existing voice");
    assert.equal(f.ui.scriptWrap.classList.contains("hidden"), true);
    // Cancel is idempotent; a fresh controller remains ready for a later try.
    f.ui.cancelEnrollment.click();
    assert.equal(f.recorders.length, 2);
    assert.equal(f.api.state.recorder.callbacks.isReady(), true);
  });
}

test("a stalled encoder is terminated immediately and its late finally cannot unlock a new enrollment", async () => {
  const f = fixture();
  const old = f.api.state.recorder;
  old.transition("enrolling");
  const first = old.callbacks.enroll(new Float32Array(3 * 24000));
  const rejected = assert.rejects(first, error => error.name === "AbortError");
  assert.equal(f.api.state.engineBusy, true);
  assert.equal(f.api.state.pending, 1);
  f.ui.cancelEnrollment.click();
  assert.equal(f.api.state.terminated, 1);
  assert.equal(f.api.state.pending, 0);
  assert.equal(f.api.state.engineReady, false);
  assert.equal(f.api.state.engineBusy, false);
  assert.equal(f.ui.speak.disabled, true);
  assert.equal(f.ui.loadModel.disabled, false);
  assert.match(f.ui.recordStatus.textContent, /Load the model again/);
  f.api.readyAgain();
  const current = f.api.state.recorder;
  current.transition("enrolling");
  const second = current.callbacks.enroll(new Float32Array(3 * 24000));
  await rejected;
  assert.equal(f.api.state.engineBusy, true, "old finally must not release the new worker owner");
  const vector = Float32Array.from({ length: 1024 }, () => 0.125);
  f.api.complete(vector);
  assert.deepEqual(new Float32Array((await second).vector), vector);
  assert.equal(f.api.state.engineBusy, false);
  assert.equal(f.api.state.engineReady, true);
});

test("late recorder callbacks cannot publish a cancelled voice or overwrite a new recording", async () => {
  const f = fixture();
  const old = f.api.state.recorder;
  old.transition("acquiring");
  f.api.cancel();
  f.api.state.recorder.transition("recording");
  const status = f.ui.recordStatus.textContent;
  old.callbacks.onComplete({ vector: new Float32Array(1024).buffer }, "stale voice");
  old.callbacks.onProgress(59);
  old.callbacks.onError(new Error("stale microphone failure"));
  old.transition("idle");
  assert.equal(f.api.state.recordingState, "recording");
  assert.equal(f.ui.recordStatus.textContent, status);
  assert.equal(f.api.voices.length, 0);
  assert.equal(f.api.errors.length, 0);
  assert.equal(old.callbacks.isReady(), false);
  await assert.rejects(old.callbacks.enroll(new Float32Array(3 * 24000)), { name: "AbortError" });
  assert.equal(f.api.sent.length, 0, "a stale permission/file completion must not submit new work");
  f.api.cancel();
});

test("a stalled audio-device close does not delay cancellation or a fresh attempt", () => {
  const f = fixture({ closePending: true });
  f.api.state.recorder.transition("recording");
  f.api.cancel();
  assert.equal(f.api.state.recordingState, "idle");
  assert.equal(f.ui.speak.disabled, false);
  f.ui.record.click();
  assert.equal(f.api.state.recordingState, "acquiring");
  assert.equal(f.api.state.terminated, 0);
  f.api.cancel();
});

test("navigation cancels encoder work and a restored page gets a fresh recorder", async () => {
  const f = fixture();
  const old = f.api.state.recorder;
  old.transition("enrolling");
  const rejected = assert.rejects(old.callbacks.enroll(new Float32Array(3 * 24000)), { name: "AbortError" });
  f.listeners.get("pagehide")();
  await rejected;
  assert.equal(f.api.state.terminated, 1);
  assert.equal(f.api.state.recordingState, "disposed");
  assert.equal(f.api.state.pending, 0);
  f.listeners.get("pageshow")();
  assert.notEqual(f.api.state.recorder, old);
  assert.equal(f.api.state.recordingState, "idle");
  assert.equal(f.api.state.recorder.callbacks.isReady(), false, "retired models must be loaded again");
  assert.equal(f.api.state.clonedName, "My existing voice");
});

test("Cancel is a visible action only during voice preparation", () => {
  assert.match(html, /id="cancel-enrollment"[^>]*type="button"[^>]*>Cancel cloning<\/button>/);
  const f = fixture();
  const recorder = f.api.state.recorder;
  f.api.cancel();
  assert.equal(f.api.state.recorder, recorder);
  assert.equal(recorder.disposed, 0);
  assert.equal(f.api.state.terminated, 0);
  assert.equal(f.ui.cancelEnrollment.classList.contains("hidden"), true);
  f.ui.recordStatus.textContent = "Cloned my existing voice.";
  f.listeners.get("pagehide")();
  f.listeners.get("pageshow")();
  assert.equal(f.ui.recordStatus.textContent, "Cloned my existing voice.");
  assert.equal(f.api.state.engineReady, true);
});

// These cases keep the actual recorder and page ownership logic together. Only
// permission, audio-device and file-I/O boundaries are controlled by the test.
function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

function recorderDevices({ closePending = false } = {}) {
  const permissions = [], reads = [], contexts = [], timers = new Set();
  const factory = callbacks => realCreateVoiceRecorder({
    ...callbacks,
    getUserMedia() {
      const pending = deferred();
      permissions.push(pending);
      return pending.promise;
    },
    createAudioContext() {
      const closing = deferred();
      const source = { connect() {}, disconnect() { this.disconnected = true; } };
      const node = { connect() {}, disconnect() { this.disconnected = true; } };
      const context = {
        state: "running", sampleRate: RECORDING_SAMPLE_RATE, destination: {},
        source, node, closing, closeCalls: 0,
        createMediaStreamSource: () => source,
        createScriptProcessor: () => node,
        close() {
          this.closeCalls++;
          return closePending ? closing.promise : Promise.resolve();
        },
      };
      contexts.push(context);
      return context;
    },
    readRecording(file, { signal }) {
      const pending = { ...deferred(), file, signal };
      reads.push(pending);
      return pending.promise;
    },
    setTimer(callback) { timers.add(callback); return callback; },
    clearTimer(callback) { timers.delete(callback); },
  });
  return { factory, permissions, reads, contexts, timers };
}

function microphoneStream() {
  const track = {
    readyState: "live", stops: 0,
    stop() { this.readyState = "ended"; this.stops++; },
  };
  return { track, getTracks: () => [track] };
}

const preparedRecording = () => ({
  pcm: new Float32Array(MIN_RECORDING_SAMPLES), sampleRate: RECORDING_SAMPLE_RATE,
});

test("real recorder releases a late permission stream without disturbing a new microphone owner", async () => {
  const devices = recorderDevices();
  const f = fixture({ recorderFactory: devices.factory });
  const old = f.api.state.recorder;
  const first = old.start();
  assert.equal(f.api.state.recordingState, "acquiring");
  f.ui.cancelEnrollment.click();
  assert.equal(old.state, "disposed", "dispose must invalidate ownership synchronously");
  assert.equal(f.ui.speak.disabled, false);
  const current = f.api.state.recorder;
  const second = current.start();
  const status = f.ui.recordStatus.textContent;
  const staleStream = microphoneStream();
  devices.permissions[0].resolve(staleStream);
  assert.equal(await first, false);
  assert.equal(staleStream.track.stops, 1);
  assert.equal(devices.contexts.length, 0, "a disposed permission result must not open an audio graph");
  assert.equal(f.api.state.recorder, current);
  assert.equal(f.api.state.recordingState, "acquiring");
  assert.equal(f.ui.recordStatus.textContent, status);
  const currentStream = microphoneStream();
  devices.permissions[1].resolve(currentStream);
  assert.equal(await second, true);
  assert.equal(f.api.state.recordingState, "recording");
  assert.equal(currentStream.track.stops, 0);
  f.ui.cancelEnrollment.click();
  assert.equal(currentStream.track.stops, 1);
  assert.equal(devices.timers.size, 0);
  assert.equal(f.api.state.engineReady, true);
  assert.equal(f.api.state.terminated, 0);
  assert.deepEqual(f.api.errors, []);
  assert.deepEqual(f.api.voices, []);
});

test("real recorder aborts a cancelled WAV read and ignores its late result during a new read", async () => {
  const devices = recorderDevices();
  const f = fixture({ recorderFactory: devices.factory });
  const old = f.api.state.recorder;
  const first = old.importFile({ name: "cancelled.wav" });
  assert.equal(devices.reads[0].signal.aborted, false);
  f.ui.cancelEnrollment.click();
  assert.equal(devices.reads[0].signal.aborted, true, "Cancel must reach the reader immediately");
  assert.equal(old.state, "disposed");
  const current = f.api.state.recorder;
  const second = current.importFile({ name: "current.wav" });
  devices.reads[0].resolve(preparedRecording());
  assert.equal(await first, false);
  assert.equal(f.api.state.recordingState, "reading");
  assert.equal(f.api.state.recorder, current);
  assert.equal(devices.reads[1].signal.aborted, false);
  assert.equal(f.api.sent.length, 0, "even an I/O source ignoring abort cannot submit stale enrollment");
  f.ui.cancelEnrollment.click();
  assert.equal(devices.reads[1].signal.aborted, true);
  devices.reads[1].resolve(preparedRecording());
  assert.equal(await second, false);
  assert.equal(f.api.state.engineReady, true);
  assert.equal(f.api.state.terminated, 0);
  assert.equal(f.api.sent.length, 0);
  assert.deepEqual(f.api.errors, []);
});

test("real recorder stops capture and releases controls before a stalled AudioContext close", async () => {
  const devices = recorderDevices({ closePending: true });
  const f = fixture({ recorderFactory: devices.factory });
  const old = f.api.state.recorder;
  const started = old.start();
  const stream = microphoneStream();
  devices.permissions[0].resolve(stream);
  assert.equal(await started, true);
  const audio = devices.contexts[0];
  assert.equal(typeof audio.node.onaudioprocess, "function");
  assert.equal(devices.timers.size, 1);
  f.ui.cancelEnrollment.click();
  assert.equal(old.state, "disposed");
  assert.equal(stream.track.readyState, "ended");
  assert.equal(stream.track.stops, 1);
  assert.equal(audio.source.disconnected, true);
  assert.equal(audio.node.disconnected, true);
  assert.equal(audio.node.onaudioprocess, null);
  assert.equal(audio.closeCalls, 1);
  assert.equal(devices.timers.size, 0);
  assert.equal(f.ui.speak.disabled, false);
  const next = f.api.state.recorder.start();
  assert.equal(f.api.state.recordingState, "acquiring");
  const status = f.ui.recordStatus.textContent;
  audio.closing.resolve();
  await Promise.resolve();
  assert.equal(f.api.state.recordingState, "acquiring");
  assert.equal(f.ui.recordStatus.textContent, status);
  f.ui.cancelEnrollment.click();
  const late = microphoneStream();
  devices.permissions[1].resolve(late);
  assert.equal(await next, false);
  assert.equal(late.track.stops, 1);
  assert.equal(f.api.state.engineReady, true);
  assert.equal(f.api.state.terminated, 0);
  assert.deepEqual(f.api.errors, []);
});

test("real recorder completes a fresh enrollment after cancelling a stalled worker", async () => {
  const devices = recorderDevices();
  const f = fixture({ recorderFactory: devices.factory });
  const old = f.api.state.recorder;
  const first = old.importFile({ name: "cancelled.wav" });
  devices.reads[0].resolve(preparedRecording());
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(f.api.state.recordingState, "enrolling");
  assert.equal(f.api.state.engineBusy, true);
  assert.equal(f.api.state.pending, 1);
  f.ui.cancelEnrollment.click();
  assert.equal(old.state, "disposed");
  assert.equal(f.api.state.terminated, 1);
  assert.equal(f.api.state.pending, 0);
  assert.equal(f.api.state.engineReady, false);
  assert.equal(f.api.state.engineBusy, false);
  assert.equal(f.api.state.clonedName, "My existing voice");
  assert.equal(await first, false);
  assert.deepEqual(f.api.voices, []);

  f.api.readyAgain();
  f.ui.cloneName.value = "Recovered voice";
  const second = f.api.state.recorder.importFile({ name: "current.wav" });
  devices.reads[1].resolve(preparedRecording());
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(f.api.state.engineBusy, true);
  assert.equal(f.api.state.pending, 1);
  const vector = new Float32Array(1024).fill(0.125);
  f.api.complete(vector);
  assert.equal(await second, true);
  assert.equal(f.api.state.recordingState, "idle");
  assert.equal(f.api.state.engineReady, true);
  assert.equal(f.api.state.engineBusy, false);
  assert.equal(f.api.state.pending, 0);
  assert.deepEqual(f.api.voices, [{ vector, name: "Recovered voice",
    pack: Uint8Array.of(70, 84, 86, 67, 69), usesReference: false }]);
  assert.equal(f.ui.recordStatus.textContent, "Cloned “Recovered voice” · QUICK private voice pack.");
  assert.equal(f.ui.speak.disabled, false);
  assert.deepEqual(f.api.errors, []);
});

test("recording permission is explicit and captured before asynchronous enrollment", async () => {
  const devices = recorderDevices();
  const f = fixture({ recorderFactory: devices.factory });
  f.ui.cloneConsent.checked = false;
  f.ui.record.click();
  assert.equal(devices.permissions.length, 0);
  assert.match(f.api.errors.at(-1).message, /permission to clone/);
  f.ui.cloneConsent.checked = true;
  const pending = f.api.state.recorder.importFile({ name: "reference.wav" });
  assert.equal(f.ui.cloneConsent.disabled, true);
  // Even a programmatic change cannot replace the answer captured at start.
  f.ui.cloneConsent.checked = false;
  devices.reads[0].resolve(preparedRecording());
  await new Promise(setImmediate);
  f.api.complete(new Float32Array(1024).fill(0.25));
  assert.equal(await pending, true);
  assert.equal(f.packs[0].consent, true);
  assert.equal(f.packs[0].hash, "a".repeat(64));
  assert.equal(f.packs[0].frames, 72000);
  assert.equal(f.api.voices[0].usesReference, false);
  assert.ok(f.api.voices[0].pack instanceof Uint8Array);
});

test("cancelling after encoding aborts recipe creation while preserving the warm engine and old voice", async () => {
  const devices = recorderDevices();
  const packing = deferred();
  const f = fixture({ recorderFactory: devices.factory, createPack(_vector, _hash, _frames, _consent, { signal }) {
    return new Promise((resolve, reject) => {
      signal.addEventListener("abort", () => reject(signal.reason), { once: true });
      packing.promise.then(resolve, reject);
    });
  } });
  const pending = f.api.state.recorder.importFile({ name: "reference.wav" });
  devices.reads[0].resolve(preparedRecording());
  await new Promise(setImmediate);
  f.api.complete(new Float32Array(1024).fill(0.25));
  await new Promise(setImmediate);
  assert.equal(f.packs.length, 1);
  assert.equal(f.api.state.pending, 0, "the encoder has already returned");
  assert.equal(f.api.state.engineBusy, true, "the recipe still owns enrollment");
  f.ui.cancelEnrollment.click();
  assert.equal(f.packs[0].signal.aborted, true);
  assert.equal(await pending, false);
  assert.equal(f.api.state.engineReady, true);
  assert.equal(f.api.state.terminated, 0);
  assert.equal(f.api.state.engineBusy, false);
  assert.equal(f.api.state.clonedName, "My existing voice");
  assert.equal(f.api.voices.length, 0);
  packing.resolve({ voicePack: Uint8Array.of(1, 2, 3).buffer });
  await new Promise(setImmediate);
  assert.equal(f.api.voices.length, 0, "late creation cannot publish the cancelled voice");
});

test("recipe failure cannot replace the selected voice and a retry can publish a complete pack", async () => {
  const devices = recorderDevices();
  let fail = true;
  const f = fixture({ recorderFactory: devices.factory, createPack() {
    if (fail) throw new Error("artifact module failed");
    return { voicePack: Uint8Array.of(70, 84, 86, 67, 69).buffer };
  } });
  for (let attempt = 0; attempt < 2; attempt++) {
    const pending = f.api.state.recorder.importFile({ name: "reference.wav" });
    devices.reads[attempt].resolve(preparedRecording());
    await new Promise(setImmediate);
    f.api.complete(new Float32Array(1024).fill(0.25));
    assert.equal(await pending, !fail);
    assert.equal(f.api.state.engineReady, true);
    assert.equal(f.api.state.engineBusy, false);
    if (fail) {
      assert.equal(f.api.voices.length, 0);
      assert.equal(f.api.state.clonedName, "My existing voice");
      assert.match(f.api.errors.at(-1).message, /artifact module failed/);
    } else {
      assert.equal(f.api.voices.length, 1);
      assert.ok(f.api.voices[0].pack instanceof Uint8Array);
    }
    fail = false;
  }
});

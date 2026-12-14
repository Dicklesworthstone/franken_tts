// Exercise the page's production chooser, worker transport and recorder-owner
// guards with the real audition helper. Model replies, the chooser UI and the
// main recorder's device boundary are controlled; no model weights are needed.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { createReferenceAuditioner as realCreateReferenceAuditioner } from "./reference-audition.js";
import { readReferenceWav } from "./reference-audio.js";
import { joinSpeech, SPEECH_SAMPLE_LIMIT } from "./reading.js";
import { PREVIEW_SENTENCE, encodeSpeakerVector, MAX_VOICE_FILE_BYTES } from "./voices.js";
import { DEFAULT_SYNTHESIS_LANGUAGE } from "./languages.js";

const app = readFileSync(new URL("./app.js", import.meta.url), "utf8");
const RATE = 24000;
const interval = start => ({ startSeconds: start, endSeconds: start + 3 });

function section(start, end) {
  const first = app.indexOf(start);
  const last = app.indexOf(end, first);
  assert.ok(first >= 0 && last > first, `production section: ${start}`);
  return app.slice(first, last);
}

function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

async function until(predicate) {
  for (let attempt = 0; attempt < 30; attempt++) {
    if (predicate()) return;
    await new Promise(setImmediate);
  }
  assert.fail("The expected page operation did not start.");
}

function reference() {
  const frames = RATE * 12;
  const bytes = Buffer.alloc(44 + frames * 2);
  bytes.write("RIFF");
  bytes.writeUInt32LE(bytes.length - 8, 4);
  bytes.write("WAVEfmt ", 8);
  bytes.writeUInt32LE(16, 16);
  bytes.writeUInt16LE(1, 20);
  bytes.writeUInt16LE(1, 22);
  bytes.writeUInt32LE(RATE, 24);
  bytes.writeUInt32LE(RATE * 2, 28);
  bytes.writeUInt16LE(2, 32);
  bytes.writeUInt16LE(16, 34);
  bytes.write("data", 36);
  bytes.writeUInt32LE(frames * 2, 40);
  for (let frame = 0; frame < frames; frame++) {
    bytes.writeInt16LE(Math.floor(frame / RATE) % 2 ? 12288 : 4096, 44 + frame * 2);
  }
  return { file: new File([bytes], "reference.wav"), info: { frames, sampleRate: RATE } };
}

function fixture({ read, streaming = true } = {}) {
  const nodes = new Map(), listeners = new Map(), sessions = [], helpers = [];
  const ui = new Proxy({}, { get(_target, key) {
    if (!nodes.has(key)) {
      const classes = new Set(), handlers = new Map();
      nodes.set(key, {
        value: "", textContent: "", checked: false, disabled: false, style: {}, files: [],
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
  ui.chooseWavExcerpt.checked = true;
  ui.cloneConsent.checked = true;
  ui.cloneName.value = "Existing voice";
  ui.voice.value = "__cloned__";
  ui.savedVoices.value = "saved-original";
  const preserved = {
    vector: new Float32Array(1024).fill(0.75), wav: new Blob(["previous WAV"]),
    samples: new Float32Array([0.1, 0.2]),
    unfinished: { from: { sections: 2 }, marker: "previous reading" },
  };
  const createVoiceRecorder = callbacks => ({
    callbacks, state: "idle", disposed: 0, controller: null,
    transition(state) { this.state = state; callbacks.onState(state); },
    async dispose() {
      this.disposed++;
      this.transition("disposed");
      this.controller?.abort(new DOMException("Voice cloning cancelled.", "AbortError"));
    },
    start() { this.transition("acquiring"); },
    stop() { this.transition("enrolling"); },
    importFile() { this.transition("reading"); },
  });
  const chooseReferenceInterval = (file, info, options) => {
    const selection = deferred();
    const session = { ...selection, file, info, options,
      audition(value) {
        assert.equal(typeof options.audition, "function", "the real page must provide audition transport");
        const result = options.audition(value);
        result.catch(() => {});
        return result;
      },
      cancel() {
        assert.equal(typeof options.onCancel, "function", "chooser Cancel must delegate to the page owner");
        options.onCancel();
      },
    };
    const aborted = () => selection.reject(options.signal.reason);
    if (options.signal.aborted) aborted();
    else options.signal.addEventListener("abort", aborted, { once: true });
    selection.promise.then(() => options.signal.removeEventListener("abort", aborted),
      () => options.signal.removeEventListener("abort", aborted));
    sessions.push(session);
    return selection.promise;
  };
  const createReferenceAuditioner = options => {
    const real = realCreateReferenceAuditioner({ ...options, ...(read ? { read } : {}) });
    const record = { options, owner: real, disposeCalls: 0 };
    helpers.push(record);
    return { audition: value => real.audition(value), dispose(reason) {
      record.disposeCalls++;
      real.dispose(reason);
    } };
  };
  const body = `
    let engineReady = true, engineBusy = false, engineStreaming = streaming;
    let modelLoading = false, cacheClearing = false, voiceExportBusy = false, voiceLibraryBusy = false, modelLoadCancelled = false;
    let recordingState = "idle", unfinishedReading = preserved.unfinished, localCandidate = null;
    let activeLocalModel = null, workerInitialization = null, workerSerialMode = null;
    let clonedVector = preserved.vector, clonedName = "Existing voice", activeSavedVoiceId = "saved-original";
    let lastWavBlob = preserved.wav, lastSamples = preserved.samples;
    const RECORDING_NEEDS_MODEL = "Load the model before recording your voice.";
    const ENROLLMENT_SCRIPT = "An enrollment script that must not become the audition sentence.";
    const pending = new Map();
    let requestCounter = 0, terminated = 0;
    const sent = [], voices = [], errors = [];
    const newWorker = () => ({
      postMessage: (message, transfer = []) => sent.push(structuredClone(message, { transfer })),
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
    const selectClonedVoice = (vector, name, options) => {
      clonedVector = vector; clonedName = name; activeSavedVoiceId = null;
      voices.push({ vector, name, ...options });
    };
    ${section("function engineOccupied()", "updateEngineControls();")}
    ${section("const CALL_CEILINGS_MS", "// Used by streaming packets")}
    ${section("function checkedWorkerSamples(", "// ── crash breadcrumbs")}
    ${section("function handleWorkerMessage(", "// A worker that dies")}
    ${section("function retireWorker(", "// Retiring an unresponsive engine")}
    ${section("async function chooseWavInterval(", 'ui.download.addEventListener("click"')}
    updateEngineControls();
    return {
      choose: chooseWavInterval, cancel: cancelVoiceEnrollment, sent, voices, errors,
      get state() { return { engineReady, engineBusy, recordingState, pending: pending.size,
        terminated, recorder: voiceRecorder, clonedVector, clonedName, activeSavedVoiceId,
        lastWavBlob, lastSamples, unfinishedReading, auditionOwner: referenceAudition }; },
      readyAgain() { worker = newWorker(); engineReady = true; engineStreaming = streaming; updateEngineControls(); },
      request(type) {
        const key = [...pending.keys()].find(key => key.startsWith(type + ":"));
        assert.ok(key, "a pending " + type + " request must own this reply");
        return sent.find(message => message.type === type && message.requestId === pending.get(key).requestId);
      },
      completeEnroll(vector) {
        const request = this.request("enroll");
        handleWorkerMessage({ data: { type: "enroll", requestId: request.requestId,
          ok: true, vector: vector.buffer, sourcePcmSha256: "a".repeat(64), sourceFrames: 72000 } });
      },
      async completeSynthesis(value = 0.2) {
        const request = this.request("synthesize");
        const pcm = new Float32Array(RATE).fill(value);
        if (request.stream) {
          await receiveSynthesisChunk({ type: "synthesisChunk", requestId: request.requestId,
            packetIndex: 0, pcm: pcm.buffer, sampleRate: RATE });
          handleWorkerMessage({ data: { type: "synthesize", requestId: request.requestId,
            ok: true, streamed: true, packetCount: 1, sampleRate: RATE } });
        } else {
          handleWorkerMessage({ data: { type: "synthesize", requestId: request.requestId,
            ok: true, pcm: pcm.buffer, sampleRate: RATE } });
        }
      },
      lateReply(data) { handleWorkerMessage({ data }); },
      cleanup() {
        cancelVoiceEnrollment(false);
        if (pending.size) retireWorker(new DOMException("Test finished.", "AbortError"));
      },
    };
  `;
  const run = new Function("ui", "createVoiceRecorder", "chooseReferenceInterval", "createReferenceAuditioner",
    "readReferenceWav", "window", "assert", "preserved", "streaming", "PREVIEW_SENTENCE",
    "DEFAULT_SYNTHESIS_LANGUAGE", "joinSpeech", "SPEECH_SAMPLE_LIMIT", "RATE", "createQuickVoicePack",
    "encodeSpeakerVector", "MAX_VOICE_FILE_BYTES", body);
  const api = run(ui, createVoiceRecorder, chooseReferenceInterval, createReferenceAuditioner,
    readReferenceWav, { addEventListener: (event, listener) => listeners.set(event, listener) },
    assert, preserved, streaming, PREVIEW_SENTENCE, DEFAULT_SYNTHESIS_LANGUAGE, joinSpeech, SPEECH_SAMPLE_LIMIT, RATE,
    async () => ({ voicePack: Uint8Array.of(70, 84, 86, 67, 69).buffer }), encodeSpeakerVector, MAX_VOICE_FILE_BYTES);
  return { api, ui, preserved, helpers, sessions, listeners,
    open(input = reference()) {
      const controller = new AbortController();
      api.state.recorder.controller = controller;
      api.state.recorder.transition("reading");
      const promise = api.choose(input.file, input.info, controller.signal);
      promise.catch(() => {});
      return { promise, controller, session: sessions.at(-1), ...input };
    },
  };
}

function assertPreserved(f) {
  const state = f.api.state;
  assert.equal(state.clonedVector, f.preserved.vector);
  assert.equal(state.clonedName, "Existing voice");
  assert.equal(state.activeSavedVoiceId, "saved-original");
  assert.equal(f.ui.voice.value, "__cloned__");
  assert.equal(f.ui.savedVoices.value, "saved-original");
  assert.equal(state.lastWavBlob, f.preserved.wav);
  assert.equal(state.lastSamples, f.preserved.samples);
  assert.equal(state.unfinishedReading, f.preserved.unfinished);
  assert.deepEqual(f.api.voices, []);
}

async function finishAudition(f, operation, value) {
  await until(() => f.api.sent.some(message => message.type === "enroll") && f.api.state.pending === 1);
  const request = f.api.request("enroll");
  const pcm = new Float32Array(request.pcm);
  const vector = new Float32Array(1024).fill(pcm[0]);
  f.api.completeEnroll(vector);
  await until(() => f.api.state.pending === 1 && f.api.sent.at(-1).type === "synthesize");
  const synthesis = f.api.request("synthesize");
  await f.api.completeSynthesis(value);
  const result = await operation;
  return { request, synthesis, result };
}

for (const streaming of [false, true]) {
  test(`two candidates use distinct references and identical fixed synthesis settings (${streaming ? "streamed" : "buffered"})`, async t => {
    const f = fixture({ streaming });
    t.after(() => f.api.cleanup());
    const opened = f.open();
    const first = await finishAudition(f, opened.session.audition(interval(0)), 0.1);
    assertPreserved(f);
    assert.equal(f.api.state.engineBusy, false);
    const second = await finishAudition(f, opened.session.audition(interval(1)), 0.3);
    assert.equal(new Float32Array(first.request.pcm)[0], 0.125);
    assert.equal(new Float32Array(second.request.pcm)[0], 0.375);
    for (const item of [first, second]) {
      assert.equal(item.synthesis.text, PREVIEW_SENTENCE);
      assert.equal(item.synthesis.seed, 0);
      assert.equal(item.synthesis.language, DEFAULT_SYNTHESIS_LANGUAGE);
      assert.equal(item.synthesis.maxFrames, 375);
      assert.equal(item.result.sampleRate, RATE);
      assert.equal(item.result.pcm.length, RATE);
      assert.equal(item.synthesis.voicePack, undefined);
    }
    assert.equal(first.synthesis.voiceVector[0], 0.125);
    assert.equal(second.synthesis.voiceVector[0], 0.375);
    assert.equal(first.synthesis.stream, streaming);
    assert.equal(second.synthesis.stream, streaming);
    assertPreserved(f);
    const beforeCache = f.api.sent.length;
    const cached = await opened.session.audition(interval(0));
    assert.equal(cached.pcm[0], first.result.pcm[0]);
    assert.equal(f.api.sent.length, beforeCache, "cached audition must not start another encoder or synthesizer");
    opened.session.resolve(interval(1));
    assert.deepEqual(await opened.promise, interval(1));
    assert.ok(f.helpers[0].disposeCalls > 0);
    await assert.rejects(f.helpers[0].owner.audition(interval(0)), { name: "AbortError" });
    assertPreserved(f);
  });
}

test("only ordinary final enrollment publishes the chosen voice", async t => {
  const f = fixture();
  t.after(() => f.api.cleanup());
  const opened = f.open();
  await finishAudition(f, opened.session.audition(interval(1)), 0.2);
  assertPreserved(f);
  opened.session.resolve(interval(1));
  await opened.promise;
  const recorder = f.api.state.recorder;
  recorder.transition("enrolling");
  const finalEnrollment = recorder.callbacks.enroll(new Float32Array(3 * RATE).fill(0.375));
  assert.equal(f.api.state.engineBusy, true);
  const vector = new Float32Array(1024).fill(0.5);
  f.api.completeEnroll(vector);
  recorder.callbacks.onComplete(await finalEnrollment, "chosen reference");
  assert.equal(f.api.voices.length, 1);
  assert.deepEqual(f.api.voices[0].vector, vector);
  assert.ok(f.api.voices[0].pack instanceof Uint8Array);
  assert.equal(f.api.voices[0].usesReference, false);
  assert.equal(f.api.state.engineBusy, false);
  assert.equal(f.api.state.lastWavBlob, f.preserved.wav);
  assert.equal(f.api.state.unfinishedReading, f.preserved.unfinished);
});

test("concurrent audition callbacks cannot steal an audition or another enrollment's busy ownership", async t => {
  const delayed = deferred();
  let reads = 0;
  const f = fixture({ read: () => { reads++; return delayed.promise; } });
  t.after(() => f.api.cleanup());
  const opened = f.open();
  const first = opened.session.audition(interval(0));
  const owner = f.api.state.auditionOwner;
  const status = f.ui.wavAuditionStatus.textContent;
  assert.ok(owner);
  await assert.rejects(opened.session.audition(interval(1)), /current voice operation/);
  assert.equal(f.api.state.auditionOwner, owner);
  assert.equal(f.api.state.engineBusy, true);
  assert.equal(f.ui.wavAuditionStatus.textContent, status);
  assert.equal(reads, 1);
  assert.equal(f.api.sent.length, 0);
  delayed.resolve({ pcm: new Float32Array(3 * RATE).fill(0.125), sampleRate: RATE });
  await finishAudition(f, first, 0.2);
  assert.equal(f.api.state.auditionOwner, null);
  assert.equal(f.api.state.engineBusy, false);

  // A different engine operation has no referenceAudition owner; its busy flag
  // alone must still prevent a newly invoked chooser callback from entering.
  const enrollment = f.api.state.recorder.callbacks.enroll(new Float32Array(3 * RATE));
  const request = f.api.request("enroll");
  await assert.rejects(opened.session.audition(interval(1)), /current voice operation/);
  assert.equal(f.api.state.engineBusy, true);
  assert.equal(f.api.state.auditionOwner, null);
  assert.equal(f.api.request("enroll"), request);
  assert.equal(reads, 1);
  f.api.completeEnroll(new Float32Array(1024).fill(0.2));
  await enrollment;
  opened.session.resolve(interval(0));
  await opened.promise;
  assertPreserved(f);
});

test("chooser Cancel retires an active audition synthesizer and stale finally cannot unlock new enrollment", async t => {
  const f = fixture();
  t.after(() => f.api.cleanup());
  const opened = f.open();
  const audition = opened.session.audition(interval(0));
  const rejected = assert.rejects(audition, { name: "AbortError" });
  const selectionRejected = assert.rejects(opened.promise, { name: "AbortError" });
  await until(() => f.api.sent.some(message => message.type === "enroll"));
  f.api.completeEnroll(new Float32Array(1024).fill(0.125));
  await until(() => f.api.sent.some(message => message.type === "synthesize"));
  const staleRequest = f.api.request("synthesize");
  assert.equal(f.api.state.engineBusy, true);
  opened.session.cancel();
  assert.equal(f.api.state.terminated, 1);
  assert.equal(f.api.state.engineReady, false);
  assert.equal(f.api.state.engineBusy, false);
  assert.equal(f.api.state.pending, 0);
  assert.equal(opened.controller.signal.aborted, true);
  assert.match(f.ui.recordStatus.textContent, /Load the model again/);

  f.api.readyAgain();
  const current = f.api.state.recorder;
  current.transition("enrolling");
  const next = current.callbacks.enroll(new Float32Array(3 * RATE));
  await Promise.all([rejected, selectionRejected]);
  assert.equal(f.api.state.engineBusy, true, "the old audition finally must not release the new engine owner");
  assert.equal(f.api.state.pending, 1);
  f.api.lateReply({ type: "synthesize", requestId: staleRequest.requestId, ok: true,
    pcm: new Float32Array(RATE).buffer, sampleRate: RATE });
  assert.equal(f.api.state.pending, 1, "late audio must not settle a new enrollment");
  assertPreserved(f);
  f.api.completeEnroll(new Float32Array(1024).fill(0.2));
  await next;
  assert.equal(f.api.state.engineBusy, false);
});

test("pre-engine audition cancellation aborts the read, releases busy state and preserves the warm model", async t => {
  const delayed = deferred();
  let readSignal;
  const f = fixture({ read: (_file, { signal }) => { readSignal = signal; return delayed.promise; } });
  t.after(() => f.api.cleanup());
  const opened = f.open();
  const audition = opened.session.audition(interval(0));
  const rejected = assert.rejects(audition, { name: "AbortError" });
  const selectionRejected = assert.rejects(opened.promise, { name: "AbortError" });
  assert.equal(f.api.state.engineBusy, true);
  assert.equal(f.api.state.pending, 0);
  opened.session.cancel();
  assert.equal(readSignal.aborted, true);
  assert.equal(f.api.state.engineReady, true);
  assert.equal(f.api.state.terminated, 0);
  assert.equal(f.api.state.engineBusy, false);
  assert.equal(f.ui.speak.disabled, false);
  await Promise.all([rejected, selectionRejected]);
  delayed.resolve({ pcm: new Float32Array(3 * RATE), sampleRate: RATE });
  await new Promise(setImmediate);
  assert.equal(f.api.sent.length, 0, "a late read cannot submit stale encoder work");
  assert.equal(f.api.state.engineReady, true);
  assertPreserved(f);
});

test("section Cancel during audition encoding delegates to the same owner and retires the worker", async t => {
  const f = fixture();
  t.after(() => f.api.cleanup());
  const opened = f.open();
  const rejected = assert.rejects(opened.session.audition(interval(0)), { name: "AbortError" });
  const selectionRejected = assert.rejects(opened.promise, { name: "AbortError" });
  await until(() => f.api.sent.some(message => message.type === "enroll"));
  f.ui.cancelEnrollment.click();
  await Promise.all([rejected, selectionRejected]);
  assert.equal(f.api.state.terminated, 1);
  assert.equal(f.api.state.pending, 0);
  assert.equal(f.api.state.engineBusy, false);
  assert.equal(f.api.state.engineReady, false);
  assert.equal(f.api.sent.filter(message => message.type === "synthesize").length, 0);
  assertPreserved(f);
});

test("closing without audition disposes the helper and default short imports bypass it", async t => {
  const f = fixture();
  t.after(() => f.api.cleanup());
  const opened = f.open();
  assert.equal(f.helpers.length, 1);
  opened.session.resolve(interval(0));
  await opened.promise;
  assert.equal(f.helpers[0].disposeCalls, 1);
  assert.equal(f.api.state.auditionOwner, null);
  assert.equal(f.api.sent.length, 0);
  f.ui.chooseWavExcerpt.checked = false;
  const direct = f.open();
  assert.deepEqual(await direct.promise, { startSeconds: 0, endSeconds: 12 });
  assert.equal(f.helpers.length, 1);
  assert.equal(f.sessions.length, 1);
  assertPreserved(f);
});

test("queued play events from paused audio cannot stop newer playback while live play still takes ownership", () => {
  const audio = name => {
    const handlers = new Map();
    return {
      name, paused: true, pauses: 0,
      addEventListener: (type, callback) => handlers.set(type, callback),
      pause() { this.paused = true; this.pauses++; },
      queuePlay() {
        this.paused = false;
        // A media task stays queued even if pause() runs before its delivery.
        return () => handlers.get("play")?.();
      },
    };
  };
  const previewAudio = audio("preset or cloned-voice preview");
  const ui = { player: audio("main recording"), wavPreview: audio("source excerpt"),
    wavAuditionPreview: audio("audition comparison") };
  const all = [previewAudio, ui.player, ui.wavPreview, ui.wavAuditionPreview];
  let previewStops = 0, synthesisStops = 0;
  const stopPreview = () => { previewStops++; previewAudio.pause(); };
  const stopSynthesis = () => { synthesisStops++; };
  new Function("previewAudio", "ui", "stopPreview", "stopSynthesis", "readingController",
    section('previewAudio.addEventListener("play"', "/// The cloned voice's preview URL"))(
    previewAudio, ui, stopPreview, stopSynthesis, { activeReading: true });

  for (const [old, current] of [
    [ui.player, previewAudio],
    [ui.wavPreview, previewAudio],
    [ui.wavAuditionPreview, ui.player],
    [previewAudio, ui.wavAuditionPreview],
  ]) {
    for (const player of all) player.paused = true;
    const stalePlay = old.queuePlay();
    old.pause();
    const currentPlay = current.queuePlay();
    const before = { previewStops, synthesisStops, pauses: all.map(player => player.pauses) };
    stalePlay();
    assert.equal(current.paused, false, `stale ${old.name} play must not stop ${current.name}`);
    assert.equal(previewStops, before.previewStops, "a stale event must not dismiss a newer voice preview");
    assert.equal(synthesisStops, before.synthesisStops, "a stale main-player event must not cancel current synthesis");
    assert.deepEqual(all.map(player => player.pauses), before.pauses);
    currentPlay();
    assert.equal(current.paused, false);
  }

  // Verify the guards preserve each production handler's live-play behavior.
  // playPreview() pauses the main player before playback; its media handler
  // separately owns the two reference players checked here.
  for (const [current, targets] of [
    [previewAudio, [ui.wavPreview, ui.wavAuditionPreview]],
    [ui.player, [previewAudio, ui.wavPreview, ui.wavAuditionPreview]],
    [ui.wavPreview, [previewAudio, ui.player]],
    [ui.wavAuditionPreview, [previewAudio, ui.player]],
  ]) {
    for (const player of all) player.paused = false;
    current.queuePlay()();
    assert.equal(current.paused, false);
    for (const target of targets) assert.equal(target.paused, true, `${current.name} must pause ${target.name}`);
  }
  assert.ok(synthesisStops > 0, "a live main-player event still cancels unfinished synthesis");
});

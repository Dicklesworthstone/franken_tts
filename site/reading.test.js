import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { readSections, readingSections, readingSrt, SPEECH_SAMPLE_LIMIT } from "./reading.js";
import { requireSynthesisLanguage } from "./languages.js";
import { normalizeSynthesisSeed } from "./synthesis-seed.js";
import { preparePronunciation } from "./pronunciation.js";
import { preparePassageScript, loadPassageVoices, assignCastRole } from "./passage-script.js";

// Exercise the production click handlers with their actual text preparer.
function synthesisHandler(...parameters) {
  return new Function("preparePronunciation", "preparePassageScript", "loadPassageVoices", "setReadingCaptions", "normalizeSynthesisSeed", "sessionProjectVoices", ...parameters)
    .bind(null, preparePronunciation, preparePassageScript, loadPassageVoices, () => {}, normalizeSynthesisSeed, new Map());
}

function deferred() {
  let resolve;
  const promise = new Promise((yes) => { resolve = yes; });
  return { resolve, promise };
}

function playback() {
  const buffers = [];
  const sources = [];
  const startTimes = [];
  const started = [deferred(), deferred(), deferred()];
  const context = {
    state: "running", destination: {}, closed: false,
    createBuffer(channels, length, rate) {
      assert.equal(channels, 1);
      assert.equal(rate, 24000);
      const samples = new Float32Array(length);
      return { samples, copyToChannel: (pcm) => samples.set(pcm) };
    },
    createBufferSource() {
      const source = {
        connect() {}, disconnect() {},
        stop() { source.stopped = true; },
        start(at) {
          startTimes.push(at);
          buffers.push([...source.buffer.samples]);
          sources.push(source);
          started[sources.length - 1]?.resolve();
        },
      };
      return source;
    },
    async close() { this.closed = true; },
  };
  return { context, buffers, sources, started, startTimes };
}

const packet = (...values) => ({ pcm: Float32Array.from(values).buffer, sampleRate: 24000, elapsedMs: 2 });
const noop = () => {};

test("reading splits at multilingual sentence and paragraph boundaries within bounded Unicode sections", () => {
  assert.deepEqual(readingSections('A value of 3.14.  “Yes!”\n你好。次です！'), ['A value of 3.14.', '“Yes!”', '你好。', '次です！']);
  const unspaced = 'x'.repeat(599) + '🧡'.repeat(5);
  const sections = readingSections(unspaced);
  assert.equal(sections.join(""), unspaced);
  assert.ok(sections.every((s) => s.length <= 600 && s.isWellFormed()));
  assert.throws(() => readingSections(" "), /Enter text/);
  assert.throws(() => readingSections("x".repeat(6001)), /6000/);
  assert.throws(() => readingSections("あ。".repeat(101)), /100 sections/);
});

test("plays the first section before the second resolves and joins the exact samples used in playback", async () => {
  const audio = playback();
  const second = deferred();
  const requested = [];
  const secondRequested = deferred();
  const progress = [];
  const reading = readSections({
    text: "First. Second. Third.", signal: new AbortController().signal,
    createContext: () => audio.context,
    onProgress: (done, total) => progress.push([done, total]),
    synthesize: (text, emit) => {
      assert.equal(emit, undefined, "default reading plays completed sentences even with streaming transport");
      requested.push(text);
      if (text === "Second.") { secondRequested.resolve(); return second.promise; }
      return text === "First." ? packet(0.25, 0.125) : packet(0.5);
    },
  });
  await secondRequested.promise;
  assert.deepEqual(audio.buffers, [[0.25, 0.125]]);
  second.resolve(packet(-0.25));
  await Promise.resolve();
  assert.deepEqual(requested, ["First.", "Second."]);
  assert.equal(audio.sources.length, 1);
  audio.sources[0].onended();
  await audio.started[1].promise;
  audio.sources[1].onended();
  await audio.started[2].promise;
  audio.sources[2].onended();
  const out = await reading;
  assert.equal(out.played, true);
  assert.equal(out.resumeSample, null);
  assert.equal(out.sampleRate, 24000);
  assert.equal(out.elapsedMs, 6);
  assert.deepEqual([...new Float32Array(out.pcm)], audio.buffers.flat());
  assert.deepEqual(progress, [[0,3], [1,3], [2,3], [3,3]]);
  assert.equal(audio.context.closed, true);
});

test("stop during final playback releases the context without waiting for an ended event", async () => {
  const audio = playback();
  const stop = new AbortController();
  const reading = readSections({
    text: "Read.", signal: stop.signal, createContext: () => audio.context,
    onProgress: noop, synthesize: () => packet(0.25),
  });
  await audio.started[0].promise;
  stop.abort();
  await assert.rejects(reading, { name: "AbortError" });
  assert.equal(audio.sources[0].onended, null);
  assert.equal(audio.context.closed, true);
});

test("a suspended context still yields a complete recording without waiting for autoplay", async () => {
  const context = { state: "suspended", resume: () => new Promise(noop), close: async () => {} };
  const result = await readSections({
    text: "One. Two.", signal: new AbortController().signal, createContext: () => context,
    onProgress: noop, synthesize: () => packet(0.5),
  });
  assert.equal(result.played, false);
  assert.equal(result.resumeSample, null);
  assert.deepEqual([...new Float32Array(result.pcm)], [0.5, 0.5]);
});

test("a failed or oversized section preserves only earlier validated audio and still rejects", async () => {
  for (const result of [
    { pcm: new ArrayBuffer(0), sampleRate: 24000 },
    { pcm: new ArrayBuffer(4), sampleRate: 48000 },
    { pcm: new ArrayBuffer(3), sampleRate: 24000 },
    packet(Number.NaN),
    packet(Number.POSITIVE_INFINITY),
    { pcm: new ArrayBuffer((24000 * 60 * 5 + 1) * 4), sampleRate: 24000 },
  ]) {
    const audio = playback();
    const saved = [];
    const reading = readSections({
      text: "One. Two.", signal: new AbortController().signal, createContext: () => audio.context,
      onProgress: noop, synthesize: (text) => text === "One." ? packet(1) : result,
      onInterrupted: (recording, error) => saved.push({ recording, error }),
    });
    await assert.rejects(reading, /invalid reading audio|exceeds five minutes/);
    assert.equal(audio.sources[0].onended, null);
    assert.equal(audio.context.closed, true);
    assert.equal(saved.length, 1);
    assert.deepEqual([...new Float32Array(saved[0].recording.pcm)], [1]);
    assert.equal(saved[0].recording.completedSections, 1);
    assert.equal(saved[0].recording.totalSections, 2);
    assert.equal(saved[0].recording.interrupted, true);
  }
});

test("live packets play before synthesis completes, bound queued audio, and preserve the final tail", async () => {
  const audio = playback();
  const secondQueued = deferred();
  let completed = false;
  const reading = readSections({
    text: "One whole utterance.", split: false, playWhileGenerating: true, signal: new AbortController().signal,
    createContext: () => audio.context, onProgress: noop,
    synthesize: async (text, emit) => {
      assert.equal(text, "One whole utterance.");
      await emit(packet(0.25, -0.5));
      await emit(packet(0.125));
      secondQueued.resolve();
      await emit(packet(-0.25));
      completed = true;
      return { sampleRate: 24000, elapsedMs: 7, streamed: true };
    },
  });
  await secondQueued.promise;
  assert.equal(completed, false);
  assert.deepEqual(audio.buffers, [[0.25, -0.5], [0.125]]);
  audio.sources[0].onended();
  await audio.started[2].promise;
  assert.deepEqual(audio.buffers, [[0.25, -0.5], [0.125], [-0.25]]);
  assert.deepEqual(audio.startTimes, [0, 2 / 24000, 3 / 24000]);
  audio.sources[1].onended();
  audio.sources[2].onended();
  const result = await reading;
  assert.equal(completed, true);
  assert.equal(result.played, true);
  assert.equal(result.elapsedMs, 7);
  assert.deepEqual([...new Float32Array(result.pcm)], [0.25, -0.5, 0.125, -0.25]);
  assert.equal(audio.context.closed, true);
});

test("large live packets queue at most two seconds and Stop releases producer backpressure", async () => {
  const audio = playback();
  const stop = new AbortController();
  let accepted = false;
  const reading = readSections({
    text: "Read.", split: false, playWhileGenerating: true, signal: stop.signal,
    createContext: () => audio.context, onProgress: noop,
    synthesize: async (text, emit) => {
      await emit({ pcm: new Float32Array(24000 * 5).buffer, sampleRate: 24000 });
      accepted = true;
      return { elapsedMs: 1, streamed: true };
    },
  });
  await audio.started[1].promise;
  assert.equal(accepted, false);
  assert.equal(audio.sources.length, 2);
  assert.ok(audio.buffers.every((samples) => samples.length === 24000));
  stop.abort();
  await assert.rejects(reading, { name: "AbortError" });
  assert.equal(accepted, false);
  assert.ok(audio.sources.every((source) => source.stopped && source.onended === null));
  assert.equal(audio.context.closed, true);
});

test("an interrupted audio device releases live backpressure and keeps the complete download", async () => {
  const audio = playback();
  const secondQueued = deferred();
  const reading = readSections({
    text: "Read.", split: false, playWhileGenerating: true, signal: new AbortController().signal,
    createContext: () => audio.context, onProgress: noop,
    synthesize: async (text, emit) => {
      await emit(packet(0.25));
      await emit(packet(0.5));
      secondQueued.resolve();
      await emit(packet(0.75));
      return { elapsedMs: 1, streamed: true };
    },
  });
  await secondQueued.promise;
  audio.context.state = "suspended";
  audio.context.onstatechange();
  const result = await reading;
  assert.deepEqual([...new Float32Array(result.pcm)], [0.25, 0.5, 0.75]);
  assert.equal(audio.sources.length, 2);
  assert.ok(audio.sources.every((source) => source.stopped));
  assert.equal(result.played, false);
  assert.equal(result.resumeSample, 0, "queued but unheard packets do not advance the replay");
});

test("interruption records the audible sample through clock gaps and excludes queued future audio", async () => {
  const audio = playback();
  audio.context.currentTime = 10;
  const reading = readSections({
    text: "Read.", split: false, playWhileGenerating: true, signal: new AbortController().signal,
    createContext: () => audio.context, onProgress: noop,
    synthesize: async (_text, emit) => {
      const frames = new Float32Array(24000);
      await emit({ pcm: frames.buffer, sampleRate: 24000 });
      audio.sources[0].onended();
      audio.context.currentTime = 14; // three seconds of wall-clock silence between packets
      await emit({ pcm: frames.buffer, sampleRate: 24000 });
      await emit({ pcm: frames.buffer, sampleRate: 24000 });
      audio.context.currentTime = 14.25;
      audio.context.state = "interrupted";
      audio.context.onstatechange();
      await emit({ pcm: frames.buffer, sampleRate: 24000 });
      return { elapsedMs: 7, streamed: true };
    },
  });
  const result = await reading;
  assert.deepEqual(audio.startTimes, [10, 14, 15]);
  assert.equal(result.played, false);
  assert.equal(result.resumeSample, 30000);
  assert.equal(result.pcm.byteLength, 4 * 24000 * 4);
});

test("an engine error after live audio never publishes a successful partial recording", async () => {
  const audio = playback();
  const reading = readSections({
    text: "Read.", split: false, playWhileGenerating: true, signal: new AbortController().signal,
    createContext: () => audio.context, onProgress: noop,
    synthesize: async (text, emit) => {
      await emit(packet(0.25));
      throw new Error("frame cap reached");
    },
  });
  await assert.rejects(reading, /frame cap reached/);
  assert.equal(audio.sources[0].stopped, true);
  assert.equal(audio.context.closed, true);
});

for (const qualityVoice of [false, true]) {
test(`the page snapshots ${qualityVoice ? "a full quality voice" : "a preset"}, language and seed across sections`, async () => {
  const app = readFileSync(new URL("./app.js", import.meta.url), "utf8");
  const start = app.indexOf('ui.speak.addEventListener("click"');
  const end = app.indexOf("// The enrollment script", start);
  assert.ok(start >= 0 && end > start);
  const ui = { readingFormat: { value: "text" }, pronunciations: { value: "One=First\nTwo=Second" } };
  for (const id of ["speak", "resumeReading", "stopSynthesis", "synthBar", "readSections", "playWhileGenerating", "player", "text",
    "language", "voice", "seed", "synthStatus", "playAgain", "download", "downloadMp3"]) {
    ui[id] = {
      style: {}, classList: { add: noop, remove: noop },
      addEventListener: (type, fn) => { ui[id][type] = fn; },
    };
  }
  ui.readSections.checked = true;
  ui.text.value = "One. Two.";
  ui.text.maxLength = 6000;
  ui.language.value = "french";
  ui.voice.value = qualityVoice ? "__cloned__" : "matt";
  ui.seed.value = "18446744073709551615";
  ui.player.pause = noop;
  let replays = 0;
  ui.player.play = async () => { replays++; };
  const audio = playback();
  const requests = [];
  const samples = [];
  const errors = [];
  const vector = new Float32Array(1024).fill(0.25);
  const pack = Uint8Array.of(1, 2, 3, 4);
  const run = synthesisHandler("ui", "readSections", "call", "showError", "setWavBlob", "noop", "globalThis", "clonedVector", "clonedPack",
    `const engineReady = true, engineOccupied = () => false, engineThreads = 1, engineStreaming = false,
      clearError = noop, updateEngineControls = noop, stopPreview = noop, drawWaveform = noop,
      requireSynthesisLanguage = (v) => v, supportedLanguages = ["french"], wavObjectUrl = () => "blob:final",
      pcmToWavBlob = (s) => [...s];
    let unfinishedReading = null, readingController, engineBusy, lastSamples, lastSampleRate, lastMp3Blob;` + app.slice(start, end));
  run(ui, (args) => readSections({ ...args, createContext: () => audio.context }), async (type, payload) => {
    requests.push({ type, ...payload });
    ui.pronunciations.value = "Two=Changed mid-reading";
    ui.voice.value = "aria";
    ui.language.value = "english";
    ui.seed.value = "31";
    return packet(requests.length / 4);
  }, (e) => errors.push(e), (s) => samples.push(s), noop, {}, vector, pack);
  const click = ui.speak.click();
  await audio.started[0].promise;
  assert.deepEqual(samples, []);
  audio.sources[0].onended();
  await audio.started[1].promise;
  audio.sources[1].onended();
  await click;
  assert.deepEqual(errors, []);
  assert.deepEqual(requests.map((r) => [r.type,r.text,r.voiceName,r.language,r.seed]), [
    ["synthesize","First.",qualityVoice ? undefined : "matt","french","18446744073709551615"],
    ["synthesize","Second.",qualityVoice ? undefined : "matt","french","18446744073709551615"],
  ]);
  for (const request of requests) {
    assert.equal(request.voiceVector, qualityVoice ? vector : undefined);
    assert.equal(request.voicePack, qualityVoice ? pack : undefined);
  }
  assert.deepEqual(samples, [[0.25, 0.5]]);
  assert.equal(replays, 0);
});
}

test("default single-utterance playback waits for complete audio even when the engine can stream", async () => {
  const app = readFileSync(new URL("./app.js", import.meta.url), "utf8");
  const start = app.indexOf('ui.speak.addEventListener("click"');
  const end = app.indexOf("// The enrollment script", start);
  const ui = { readingFormat: { value: "text" }, pronunciations: { value: "" } };
  for (const id of ["speak", "resumeReading", "stopSynthesis", "synthBar", "readSections", "playWhileGenerating", "player", "text",
    "language", "voice", "seed", "synthStatus", "playAgain", "download", "downloadMp3"]) {
    ui[id] = {
      style: {}, classList: { add: noop, remove: noop }, checked: false,
      addEventListener: (type, fn) => { ui[id][type] = fn; },
    };
  }
  Object.assign(ui.text, { value: "One whole utterance.", maxLength: 600 });
  ui.language.value = "english";
  ui.voice.value = "matt";
  ui.seed.value = "0";
  let plays = 0;
  let audioContexts = 0;
  ui.player.pause = noop;
  ui.player.play = async () => { plays++; };
  const completion = deferred();
  const received = deferred();
  const published = [];
  const run = synthesisHandler("ui", "call", "noop", "setWavBlob", "readSections", "showError", "globalThis",
    `const engineReady = true, engineOccupied = () => false, engineThreads = 1, engineStreaming = true,
      clearError = noop, updateEngineControls = noop, stopPreview = noop, drawWaveform = noop,
      requireSynthesisLanguage = (v) => v, supportedLanguages = ["english"], wavObjectUrl = () => "blob:final",
      pcmToWavBlob = (s) => [...s];
    let unfinishedReading = null, readingController, engineBusy, lastSamples, lastSampleRate, lastMp3Blob, clonedVector;` + app.slice(start, end));
  run(ui, async (type, payload, transfer, emit) => {
    assert.equal(type, "synthesize");
    assert.equal(payload.text, "One whole utterance.");
    assert.equal(typeof emit, "function", "default playback still retains incoming packets");
    await emit(packet(0.25));
    await emit(packet(0.5));
    received.resolve();
    return completion.promise;
  }, noop, (samples) => published.push(samples),
  (options) => readSections({ ...options, createContext: () => {
    audioContexts++;
    return { state: "suspended", resume: async () => {}, close: async () => {} };
  } }), assert.fail, {});
  const speech = ui.speak.click();
  await received.promise;
  assert.equal(plays, 0);
  assert.equal(audioContexts, 0);
  assert.deepEqual(published, []);
  completion.resolve({ ...packet(0.25, 0.5), streamed: true });
  await speech;
  assert.equal(plays, 1);
  assert.equal(audioContexts, 0);
  assert.deepEqual(published, [[0.25, 0.5]], "terminal buffered PCM must not duplicate delivered packets");
});

test("stopping a reading retires a generating worker and keeps a warm worker during playback alone", () => {
  const app = readFileSync(new URL("./app.js", import.meta.url), "utf8");
  const start = app.indexOf("function stopSynthesis()");
  const end = app.indexOf("ui.stopSynthesis.addEventListener", start);
  assert.ok(start >= 0 && end > start);
  const stop = new Function("pending", "readingController", "retireWorker", "clearStage", "ui",
    app.slice(start, end) + "\nstopSynthesis();");
  for (const generating of [false, true]) {
    const controller = new AbortController();
    let retired = 0;
    const pending = generating ? new Map([["synthesize:1", {}]]) : new Map();
    const ui = { synthStatus: {}, synthBar: { style: {} }, dlStatus: { textContent: "ready" } };
    stop(pending, controller, () => { retired++; }, noop, ui);
    assert.equal(controller.signal.aborted, true);
    assert.equal(controller.signal.reason.name, "AbortError");
    assert.equal(retired, Number(generating));
    assert.equal(ui.synthStatus.textContent, "Synthesis stopped.");
    assert.equal(ui.dlStatus.textContent === "ready", !generating);
  }
});

test("the page cues a partly played reading at the unheard tail and waits for an explicit Play", async () => {
  const app = readFileSync(new URL("./app.js", import.meta.url), "utf8");
  const start = app.indexOf('ui.speak.addEventListener("click"');
  const end = app.indexOf("// The enrollment script", start);
  const ui = { readingFormat: { value: "text" }, pronunciations: { value: "" } };
  for (const id of ["speak", "resumeReading", "stopSynthesis", "synthBar", "readSections", "playWhileGenerating", "player", "text",
    "language", "voice", "seed", "synthStatus", "playAgain", "download", "downloadMp3"]) {
    ui[id] = { style: {}, classList: { add: noop, remove: noop }, addEventListener: (type, fn) => { ui[id][type] = fn; } };
  }
  Object.assign(ui.text, { value: "Read.", maxLength: 600 });
  ui.readSections.checked = true;
  ui.player.pause = noop;
  ui.player.load = () => { assert.equal(ui.player.src, "blob:final"); ui.player.currentTime = 0; };
  ui.player.play = assert.fail;
  const run = synthesisHandler("ui", "readSections", "noop", "showError", "globalThis",
    `const engineReady = true, engineOccupied = () => false, engineThreads = 1, engineStreaming = true,
      clearError = noop, updateEngineControls = noop, stopPreview = noop, drawWaveform = noop,
      requireSynthesisLanguage = () => "english", supportedLanguages = ["english"], wavObjectUrl = () => "blob:final",
      setWavBlob = noop, pcmToWavBlob = noop;
    let unfinishedReading = null, readingController, engineBusy, lastSamples, lastSampleRate, lastMp3Blob;` + app.slice(start, end));
  const result = { pcm: new Float32Array(48000).buffer, sampleRate: 24000, elapsedMs: 4,
    played: false, resumeSample: 30000 };
  run(ui, async () => result, noop, assert.fail, {});
  await ui.speak.click();
  assert.equal(ui.player.currentTime, 1.25);
  assert.match(ui.synthStatus.textContent, /Press Play to continue/);
});

const silentPlayback = () => ({ state: "suspended", resume: async () => {}, close: async () => {} });

test("Stop during final playback recovers the complete generated recording without succeeding", async () => {
  const audio = playback();
  audio.context.currentTime = 10;
  const controller = new AbortController();
  const recovered = [];
  const reason = new DOMException("Stopped by the listener", "AbortError");
  const reading = readSections({
    text: "One.", signal: controller.signal, createContext: () => audio.context,
    onProgress: noop, synthesize: () => packet(...new Array(24000).fill(0.25)),
    onInterrupted: (recording, error) => recovered.push({ recording, error }),
  });
  await audio.started[0].promise;
  audio.context.currentTime = 10.25;
  controller.abort(reason);
  await assert.rejects(reading, (error) => error === reason);
  assert.equal(recovered.length, 1);
  const { recording, error } = recovered[0];
  assert.equal(error, reason);
  assert.equal(recording.interrupted, true);
  assert.equal(recording.completedSections, 1);
  assert.equal(recording.totalSections, 1);
  assert.equal(recording.pcm.byteLength, 24000 * 4);
  assert.equal(recording.resumeSample, 6000);
  assert.equal(recording.played, false);
  assert.equal(audio.context.closed, true);
});

test("a stopped live reading saves finished sections and the received part of its current section", async () => {
  const controller = new AbortController();
  const reason = new DOMException("Stop", "AbortError");
  const recovered = [];
  const requested = [];
  const reading = readSections({
    text: "One. Two. Three.", signal: controller.signal, playWhileGenerating: true,
    createContext: silentPlayback, onProgress: noop,
    onAudio: (seconds) => { if (seconds === 3 / 24000) controller.abort(reason); },
    synthesize: async (text, emit) => {
      requested.push(text);
      await emit(text === "One." ? packet(0.25, -0.25) : packet(0.5));
      return { elapsedMs: 4, streamed: true };
    },
    onInterrupted: (recording, error) => recovered.push({ recording, error }),
  });
  await assert.rejects(reading, (error) => error === reason);
  assert.deepEqual(requested, ["One.", "Two."]);
  assert.equal(recovered.length, 1);
  assert.equal(recovered[0].error, reason);
  assert.deepEqual([...new Float32Array(recovered[0].recording.pcm)], [0.25, -0.25, 0.5]);
  assert.equal(recovered[0].recording.completedSections, 1);
  assert.equal(recovered[0].recording.totalSections, 3);
  assert.equal(recovered[0].recording.elapsedMs, 4);
});

test("live backpressure cancellation preserves the whole received packet, including its unheard tail", async () => {
  const audio = playback();
  const controller = new AbortController();
  const recovered = [];
  const samples = new Float32Array(24000 * 5).fill(0.25);
  const reading = readSections({
    text: "One.", split: false, playWhileGenerating: true, signal: controller.signal,
    createContext: () => audio.context, onProgress: noop,
    synthesize: async (_text, emit) => {
      await emit({ pcm: samples.buffer, sampleRate: 24000 });
      return { elapsedMs: 4, streamed: true };
    },
    onInterrupted: (recording) => recovered.push(recording),
  });
  await audio.started[1].promise;
  controller.abort();
  await assert.rejects(reading, { name: "AbortError" });
  assert.equal(recovered.length, 1);
  assert.deepEqual(new Float32Array(recovered[0].pcm), samples);
  assert.equal(recovered[0].completedSections, 0);
  assert.equal(recovered[0].totalSections, 1);
  assert.equal(audio.sources.length, 2);
  assert.ok(audio.sources.every((source) => source.stopped));
});

test("late packets after rejection or completion cannot mutate or republish a recording", async () => {
  for (const fail of [false, true]) {
    let deliver;
    const originalError = new Error("model failed");
    const recovered = [];
    const reading = readSections({
      text: "One.", split: false, playWhileGenerating: true, signal: new AbortController().signal,
      createContext: silentPlayback, onProgress: noop,
      synthesize: async (_text, emit) => {
        deliver = emit;
        await emit(packet(0.25));
        if (fail) throw originalError;
        return { elapsedMs: 1, streamed: true };
      },
      onInterrupted: (recording, error) => recovered.push({ recording, error }),
    });
    let result;
    if (fail) {
      await assert.rejects(reading, (error) => error === originalError);
      result = recovered[0].recording;
      assert.equal(recovered[0].error, originalError);
    } else {
      result = await reading;
      assert.equal(result.interrupted, false);
      assert.equal(result.completedSections, 1);
    }
    await assert.rejects(deliver(packet(0.5)), /reading has ended/);
    assert.deepEqual([...new Float32Array(result.pcm)], [0.25]);
    assert.equal(recovered.length, Number(fail));
  }
});

test("a five-minute recording survives the next packet being refused without exceeding its cap", async () => {
  const recovered = [];
  const reading = readSections({
    text: "One.", split: false, playWhileGenerating: true, signal: new AbortController().signal,
    createContext: silentPlayback, onProgress: noop,
    synthesize: async (_text, emit) => {
      await emit({ pcm: new Float32Array(SPEECH_SAMPLE_LIMIT).buffer, sampleRate: 24000 });
      await emit(packet(0.25));
    },
    onInterrupted: (recording) => recovered.push(recording),
  });
  await assert.rejects(reading, /exceeds five minutes/);
  assert.equal(recovered.length, 1);
  assert.equal(recovered[0].pcm.byteLength, SPEECH_SAMPLE_LIMIT * 4);
  assert.equal(recovered[0].completedSections, 0);
});

test("zero-audio failure never recovers a previous run and a failing recovery callback preserves the original error", async () => {
  const controller = new AbortController();
  const recovered = [];
  const options = {
    text: "One.", signal: controller.signal, createContext: silentPlayback, onProgress: noop,
    onInterrupted: (recording) => recovered.push(recording),
  };
  const first = await readSections({ ...options, synthesize: () => packet(0.25) });
  assert.deepEqual([...new Float32Array(first.pcm)], [0.25]);
  const originalError = new Error("model failed before audio");
  await assert.rejects(readSections({
    ...options, synthesize: () => { throw originalError; },
  }), (error) => error === originalError);
  await assert.rejects(readSections({
    ...options, synthesize: () => packet(Number.NaN),
  }), /invalid reading audio/);
  controller.abort();
  await assert.rejects(readSections({
    ...options, synthesize: assert.fail,
  }), { name: "AbortError" });
  assert.deepEqual(recovered, []);
  let recoveryAttempts = 0;
  await assert.rejects(readSections({
    text: "One. Two.", signal: new AbortController().signal, createContext: silentPlayback, onProgress: noop,
    synthesize: (text) => { if (text === "Two.") throw originalError; return packet(0.5); },
    onInterrupted: () => { recoveryAttempts++; throw new Error("cannot create a download"); },
  }), (error) => error === originalError);
  assert.equal(recoveryAttempts, 1);
});

for (const outcome of ["stop", "error", "no-audio", "default-stop", "default-error", "default-empty-stop"]) {
  const single = outcome.startsWith("default");
  const stopped = outcome.endsWith("stop");
  const noAudio = outcome === "no-audio" || outcome === "default-empty-stop";
  test(`the page ${noAudio ? "keeps earlier audio on empty " + outcome : "publishes received audio after " + outcome + " without autoplay"}`, async () => {
    const app = readFileSync(new URL("./app.js", import.meta.url), "utf8");
    const start = app.indexOf('ui.speak.addEventListener("click"');
    const end = app.indexOf("// The enrollment script", start);
    const ui = { readingFormat: { value: "text" }, pronunciations: { value: "" } };
    for (const id of ["speak", "resumeReading", "stopSynthesis", "synthBar", "readSections", "playWhileGenerating", "player", "text",
      "language", "voice", "seed", "synthStatus", "playAgain", "download", "downloadMp3"]) {
      const hidden = new Set(["hidden"]);
      ui[id] = {
        style: {}, classList: { add: (name) => hidden.add(name), remove: (name) => hidden.delete(name), contains: (name) => hidden.has(name) },
        addEventListener: (type, fn) => { ui[id][type] = fn; },
      };
    }
    Object.assign(ui.text, { value: "One. Two. Three.", maxLength: 6000 });
    ui.readSections.checked = !single;
    ui.language.value = "french";
    ui.voice.value = "matt";
    ui.seed.value = "17";
    ui.player.pause = noop;
    ui.player.load = noop;
    let plays = 0;
    ui.player.play = async () => { plays++; };
    const published = [];
    const errors = [];
    const globals = { __fttsLastPcm: Float32Array.of(-1), __fttsLastRecordingComplete: true };
    const run = synthesisHandler("ui", "readSections", "call", "showError", "setWavBlob", "noop", "globalThis",
      `const engineReady = true, engineOccupied = () => false, engineThreads = 1, engineStreaming = true,
        clearError = noop, updateEngineControls = noop, stopPreview = noop, drawWaveform = noop,
        requireSynthesisLanguage = (v) => v, supportedLanguages = ["french"], wavObjectUrl = () => "blob:recovered",
        pcmToWavBlob = (s) => [...s];
      let unfinishedReading = null, readingController, engineBusy, lastSamples = Float32Array.of(-1), lastSampleRate = 48000, lastMp3Blob = "previous";`
      + app.slice(start, end)
      + "\nreturn { stop: () => { readingController.abort(); return readingController.signal.reason; }, state: () => ({ lastSamples, lastSampleRate, lastMp3Blob, engineBusy }) };");
    const failure = new Error("neural inference failed");
    let controls;
    controls = run(ui, (options) => readSections({ ...options, createContext: silentPlayback }), async (_type, payload, _transfer, emit) => {
      if (noAudio) throw stopped ? controls.stop() : failure;
      if (single) await emit(packet(0.25, -0.25));
      else if (payload.text === "One.") return packet(0.25, -0.25);
      if (stopped) throw controls.stop();
      throw failure;
    }, (error) => errors.push(error), (samples) => published.push(samples), noop, globals);
    await ui.speak.click();
    assert.equal(plays, 0);
    assert.equal(controls.state().engineBusy, false);
    if (noAudio) {
      assert.deepEqual(published, []);
      assert.deepEqual([...globals.__fttsLastPcm], [-1]);
      assert.equal(controls.state().lastMp3Blob, "previous");
    } else {
      assert.deepEqual(published, [[0.25, -0.25]]);
      assert.deepEqual([...globals.__fttsLastPcm], [0.25, -0.25]);
      assert.equal(globals.__fttsLastRecordingComplete, false);
      assert.equal(globals.__fttsLastLanguage, "french");
      assert.equal(controls.state().lastSampleRate, 24000);
      assert.equal(controls.state().lastMp3Blob, null);
      assert.equal(ui.player.src, "blob:recovered");
      assert.equal(ui.player.currentTime, 0);
      assert.match(ui.synthStatus.textContent, stopped ? /Synthesis stopped/ : /Synthesis interrupted/);
      assert.match(ui.synthStatus.textContent, single ? /0 of 1 sections generated/ : /1 of 3 sections generated/);
      assert.match(ui.synthStatus.textContent, /Partial recording ready to play or download/);
      assert.doesNotMatch(ui.synthStatus.textContent, /real time/);
      assert.equal(ui.download.classList.contains("hidden"), false);
      assert.equal(ui.downloadMp3.classList.contains("hidden"), false);
    }
    assert.deepEqual(errors, stopped ? [] : [failure]);
  });
}

test("packet collection stays silent until each section succeeds and retains an interrupted next section", async () => {
  const audio = playback();
  const recovered = [];
  const requested = [];
  const failure = new Error("failed midway through section two");
  const reading = readSections({
    text: "One. Two. Three.", streamPackets: true, signal: new AbortController().signal,
    createContext: () => audio.context, onProgress: noop,
    synthesize: async (text, emit) => {
      requested.push(text);
      if (text === "One.") {
        await emit(packet(0.25));
        await emit(packet(-0.25));
        assert.deepEqual(audio.buffers, [], "partial section is collected without live playback");
        return { elapsedMs: 2, streamed: true };
      }
      assert.deepEqual(audio.buffers, [[0.25, -0.25]], "the completed first section plays during the next generation");
      await emit(packet(0.5));
      assert.equal(audio.buffers.length, 1, "an incomplete second section must not play");
      throw failure;
    },
    onInterrupted: (recording, error) => recovered.push({ recording, error }),
  });
  await assert.rejects(reading, (error) => error === failure);
  assert.deepEqual(requested, ["One.", "Two."]);
  assert.equal(recovered.length, 1);
  assert.equal(recovered[0].error, failure);
  assert.deepEqual([...new Float32Array(recovered[0].recording.pcm)], [0.25, -0.25, 0.5]);
  assert.equal(recovered[0].recording.completedSections, 1);
  assert.equal(recovered[0].recording.totalSections, 3);
  assert.equal(audio.sources[0].stopped, true);
  assert.equal(audio.context.closed, true);
});

test("default streaming reading preserves absolute heard offsets across joined sections and clock gaps", async () => {
  const audio = playback();
  audio.context.currentTime = 10;
  const controller = new AbortController();
  const recovered = [];
  const halfSecond = (value) => ({ pcm: new Float32Array(12000).fill(value).buffer, sampleRate: 24000 });
  const reading = readSections({
    text: "One. Two.", streamPackets: true, signal: controller.signal,
    createContext: () => audio.context, onProgress: noop,
    synthesize: async (text, emit) => {
      if (text === "One.") {
        await emit(halfSecond(0.25));
        await emit(halfSecond(0.5));
      } else {
        audio.sources[0].onended();
        audio.context.currentTime = 14;
        await emit(halfSecond(0.75));
        await emit(halfSecond(-0.5));
      }
      return { elapsedMs: 2, streamed: true };
    },
    onInterrupted: (recording) => recovered.push(recording),
  });
  await audio.started[1].promise;
  audio.context.currentTime = 14.25;
  controller.abort();
  await assert.rejects(reading, { name: "AbortError" });
  assert.deepEqual(audio.startTimes, [10, 14]);
  assert.equal(recovered.length, 1);
  assert.equal(recovered[0].completedSections, 2);
  assert.equal(recovered[0].totalSections, 2);
  assert.equal(recovered[0].resumeSample, 30000);
  const samples = new Float32Array(recovered[0].pcm);
  assert.equal(samples.length, 48000);
  assert.deepEqual([samples[0], samples[12000], samples[24000], samples[36000]], [0.25, 0.5, 0.75, -0.5]);
});

test("a section's closed packet callback cannot append stale audio while the next section is active", async () => {
  let previous;
  const result = await readSections({
    text: "One. Two.", streamPackets: true, signal: new AbortController().signal,
    createContext: silentPlayback, onProgress: noop,
    synthesize: async (text, emit) => {
      if (text === "One.") previous = emit;
      else await assert.rejects(previous(packet(0.75)), /reading has ended/);
      await emit(text === "One." ? packet(0.25) : packet(0.5));
      // Some transports provide a redundant final buffer. Already received
      // packets are authoritative and must be retained only once.
      return { ...packet(-1), elapsedMs: 2, streamed: true };
    },
  });
  assert.deepEqual([...new Float32Array(result.pcm)], [0.25, 0.5]);
  assert.equal(result.completedSections, 2);
  assert.equal(result.totalSections, 2);
  assert.equal(result.interrupted, false);
});

test("collect-only input still accepts a legacy buffered response without opening an audio context", async () => {
  let contexts = 0;
  const result = await readSections({
    text: "One.", split: false, streamPackets: true, signal: new AbortController().signal,
    createContext: () => { contexts++; return silentPlayback(); }, onProgress: noop,
    synthesize: async (_text, emit) => {
      assert.equal(typeof emit, "function");
      return packet(0.25, 0.5);
    },
  });
  assert.deepEqual([...new Float32Array(result.pcm)], [0.25, 0.5]);
  assert.equal(contexts, 0);
  assert.equal(result.completedSections, 1);
  assert.equal(result.played, false);
  assert.equal(result.resumeSample, null);
});

test("an asynchronous recovery failure is handled before the original error is rethrown", async () => {
  const original = new Error("synthesis failed");
  const started = deferred();
  const release = deferred();
  let recoveryFinished = false;
  let settled = false;
  const reading = readSections({
    text: "One. Two.", signal: new AbortController().signal, createContext: silentPlayback, onProgress: noop,
    synthesize: (text) => { if (text === "Two.") throw original; return packet(0.25); },
    onInterrupted: async (recording, error) => {
      assert.equal(error, original);
      assert.deepEqual([...new Float32Array(recording.pcm)], [0.25]);
      started.resolve();
      await release.promise;
      recoveryFinished = true;
      throw new Error("download failed asynchronously");
    },
  });
  const outcome = reading.then(
    () => { settled = true; return { succeeded: true }; },
    (error) => { settled = true; return { error }; },
  );
  await started.promise;
  await Promise.resolve();
  const settledBeforeRecovery = settled;
  release.resolve();
  const result = await outcome;
  assert.equal(settledBeforeRecovery, false, "reading must await the held recovery callback");
  assert.equal(result.error, original);
  assert.equal(recoveryFinished, true);
});

test("resuming joins completed sections to regenerated speech and replaces a partial tail exactly once", async () => {
  const text = "One. Two. Three.";
  const options = { text, streamPackets: true, signal: new AbortController().signal, createContext: silentPlayback, onProgress: noop };
  let partial;
  await assert.rejects(readSections({
    ...options,
    synthesize: async (section, emit) => {
      await emit(packet(section === "One." ? 0.25 : -1));
      if (section === "Two.") throw new Error("interrupted");
      return { elapsedMs: 2 };
    },
    onInterrupted: (recording) => { partial = recording; },
  }), /interrupted/);
  assert.deepEqual([...new Float32Array(partial.pcm)], [0.25, -1]);
  assert.equal(partial.resumeFrom.prefix.buffer, partial.pcm);
  const requests = [];
  const result = await readSections({
    ...options, resumeFrom: partial.resumeFrom,
    synthesize: async (section, emit) => {
      requests.push(section);
      await emit(packet(section === "Two." ? 0.5 : 0.75));
      return { elapsedMs: 3 };
    },
  });
  assert.deepEqual(requests, ["Two.", "Three."]);
  assert.deepEqual([...new Float32Array(result.pcm)], [0.25, 0.5, 0.75]);
  assert.equal(result.elapsedMs, 8);
  assert.equal(result.completedSections, 3);
  assert.equal(result.resumeSample, 1);
  assert.equal(result.resumeFrom, null);
  await assert.rejects(readSections({ ...options, text: "Other. Text.", resumeFrom: partial.resumeFrom }), /does not match/);
});

for (const mode of ["plain reading", "preset cast", "local cast"]) {
test(`resume preserves the ${mode} through failed retries and edited settings`, async () => {
  const scriptMode = mode !== "plain reading";
  const local = mode === "local cast";
  const ui = { readingFormat: { value: scriptMode ? "jsonl" : "text" }, pronunciations: { value: "1=One\n2=Two" } };
  for (const id of ["speak", "resumeReading", "stopSynthesis", "synthBar", "readSections", "playWhileGenerating",
    "player", "text", "language", "voice", "seed", "synthStatus", "playAgain", "download", "downloadMp3"]) {
    ui[id] = { style: {}, classList: { add: noop, remove: noop }, addEventListener(type, fn) { this[type] = fn; } };
  }
  Object.assign(ui.player, { pause: noop, load: noop, play: assert.fail });
  const source = local ? '{"text":"1.","language":"fr","voice":"leo"}\n{"text":"2.","voice":"Guide","language":"ja"}'
    : scriptMode ? '{"text":"1.","language":"fr","voice":"leo"}\n{"text":"2."}' : "1. 2.";
  Object.assign(ui.text, { value: source, maxLength: 6000 });
  ui.language.value = local ? "korean" : "japanese"; // The local script overrides every language.
  ui.voice.value = "__cloned__";
  ui.seed.value = "23";
  ui.readSections.checked = true;
  const requests = [];
  const published = [];
  let attempt = 0;
  const app = readFileSync(new URL("./app.js", import.meta.url), "utf8");
  const start = app.indexOf('ui.speak.addEventListener("click"');
  const end = app.indexOf("// The enrollment script", start);
  const castBindings = new Map();
  if (local) {
    assignCastRole(castBindings, "leo", "first-voice");
    assignCastRole(castBindings, "Guide", "second-voice");
  }
  const pack = Uint8Array.of(1, 2);
  const vector = new Float32Array(1024).fill(0.125);
  const voices = [{ id: "first-voice", vector }, { id: "second-voice", pack }];
  const run = synthesisHandler("ui", "readSections", "call", "noop", "setWavBlob", "globalThis", "castBindings", "voiceLibrary", "requireSynthesisLanguage", "showError",
    `const clonedPack = "test-quality-pack", clonedVector = [0.75];
    const engineReady = true, engineOccupied = () => false, engineThreads = 1, engineStreaming = true,
      clearError = noop, updateEngineControls = noop, stopPreview = noop, drawWaveform = noop,
      supportedLanguages = ["french", "japanese"], wavObjectUrl = () => "blob:reading",
      pcmToWavBlob = (s) => [...s];
    let unfinishedReading = null, readingController, engineBusy, lastSamples, lastSampleRate, lastMp3Blob;` +
    app.slice(start, end) + "\nreturn () => unfinishedReading;");
  const globals = {};
  const errors = [];
  let refuseDefaultPack = mode === "preset cast";
  const checkpoint = run(ui, (opts) => readSections({ ...opts, createContext: silentPlayback }), async (_type, p, _transfer, emit) => {
    if (_type === "checkPassageVoice") {
      assert.deepEqual(p, { voicePack: local ? pack : "test-quality-pack", sections: [{ text: "Two.", language: "japanese" }] });
      assert.equal(requests.length, 0);
      if (refuseDefaultPack) throw new Error("ICL prompt exceeds context");
      return;
    }
    requests.push([p.text, p.language, p.seed, p.voiceName, p.voiceVector, p.voicePack]);
    if (p.text === "Two." && ++attempt < 3) {
      if (attempt === 1) await emit(packet(-1, -1));
      else await emit(packet(-1));
      throw new Error("interrupted");
    }
    return packet(p.text === "One." ? 0.25 : 0.5);
  }, noop, (samples) => published.push(samples), globals, castBindings, { list: async () => {
    assert.ok(local, "an inherited default voice does not require access to the saved library");
    return { voices };
  } }, requireSynthesisLanguage, error => errors.push(error.message));
  if (refuseDefaultPack) {
    await ui.speak.click();
    assert.deepEqual(requests, []);
    assert.equal(checkpoint(), null);
    assert.match(errors.at(-1), /selected default voice.*ICL prompt exceeds context/);
    refuseDefaultPack = false;
  }
  await ui.speak.click();
  const saved = checkpoint();
  assert.equal(saved.from.sections, 1);
  assert.equal(ui.text.value, source, "synthesis must preserve the editable original");
  if (scriptMode) {
    ui.text.value += '\n{"text":"unsupported","language":"korean"}';
    await ui.speak.click();
    assert.equal(requests.length, 2, "a later unsupported language must fail before the first worker request");
    assert.equal(checkpoint(), saved);
    ui.text.value = source;
  }
  if (local) {
    castBindings.set("Guide", "deleted-id");
    voices.length = 0;
    await ui.speak.click();
    assert.equal(requests.length, 2, "a deleted voice on a new reading must fail before playback");
    assert.equal(checkpoint(), saved);
  }
  ui.pronunciations.value = "malformed current draft";
  await ui.speak.click();
  assert.equal(checkpoint(), saved, "invalid new pronunciation preserves the previous recording");
  ui.text.value = "Edited.";
  ui.voice.value = "aria";
  ui.seed.value = "42";
  ui.language.value = "english";
  ui.readSections.checked = false;
  ui.readingFormat.value = "text";
  await ui.resumeReading.click();
  assert.equal(checkpoint(), saved);
  assert.deepEqual(published, [[0.25, -1, -1]]);
  await ui.resumeReading.click();
  assert.equal(checkpoint(), null);
  assert.deepEqual(published[1], [0.25, 0.5]);
  assert.deepEqual(requests, ["One.", "Two.", "Two.", "Two."].map((s, i) =>
    [s, scriptMode && i === 0 ? "french" : "japanese", "23", ...(local ? i === 0 ? [undefined, vector, undefined] : [undefined, undefined, pack]
      : scriptMode && i === 0 ? ["leo", undefined, undefined] : [undefined, [0.75], "test-quality-pack"])]));
  assert.deepEqual(globals.__fttsLastRequestedLanguages, scriptMode ? ["french", "japanese"] : ["japanese"]);
  assert.equal(globals.__fttsLastLanguage, scriptMode ? null : "japanese");
});
}

test("the page rejects non-finite worker audio before acknowledging, accumulating or publishing it", async () => {
  const app = readFileSync(new URL("./app.js", import.meta.url), "utf8");
  const start = app.indexOf("function checkedWorkerSamples(");
  const end = app.indexOf("// ── crash breadcrumbs", start);
  const replyStart = app.indexOf("function handleWorkerMessage(");
  const replyEnd = app.indexOf("function retireWorker(", replyStart);
  assert.ok(start >= 0 && end > start && replyEnd > replyStart);
  const fixture = new Function("pending", "worker", "SPEECH_SAMPLE_LIMIT", "clearStage",
    app.slice(start, end) + app.slice(replyStart, replyEnd) +
    "\nreturn { chunk: receiveSynthesisChunk, reply: (data) => handleWorkerMessage({data}) };");
  for (const invalid of [NaN, Infinity, -Infinity]) {
    for (const streaming of [false, true]) {
      const events = [];
      const messages = [];
      const entry = { streaming, chunks: [], sampleCount: 0, packetCount: 0,
        resolve: () => assert.fail("invalid audio published"), reject: error => events.push(error) };
      const pending = new Map([["synthesize:9", entry]]);
      const { chunk, reply } = fixture(pending, { postMessage: (msg) => messages.push(msg) }, 8, noop);
      if (streaming) {
        await chunk({ requestId: 9, packetIndex: 0, ...packet(0.25, -0.25) });
        await chunk({ requestId: 9, packetIndex: 1, ...packet(0.5, invalid) });
        assert.deepEqual(messages.map(msg => msg.ok), [true, false]);
        assert.deepEqual(entry.chunks.map(samples => [...samples]), [[0.25, -0.25]]);
        assert.equal(entry.sampleCount, 2);
        assert.equal(entry.packetCount, 1);
      }
      reply({ ok: true, type: "synthesize", requestId: 9, ...packet(0.25, invalid) });
      assert.equal(events.length, 1);
      assert.match(events[0].message, streaming ? /non-finite.*sample 3/ : /non-finite.*sample 1/);
      assert.equal(pending.size, 0);
    }
  }
});

test("buffered synthesis applies the same format and duration limits before making a recording", () => {
  const app = readFileSync(new URL("./app.js", import.meta.url), "utf8");
  const checked = new Function("SPEECH_SAMPLE_LIMIT",
    app.slice(app.indexOf("function checkedWorkerSamples("), app.indexOf("async function receiveSynthesisChunk(")) +
    "\nreturn checkedWorkerSamples;")(2);
  assert.throws(() => checked({ ...packet(1), sampleRate: 8000 }, 0), /invalid speech audio/);
  assert.throws(() => checked({ pcm: new ArrayBuffer(3), sampleRate: 24000 }, 0), /invalid speech audio/);
  assert.throws(() => checked(packet(), 0), /invalid speech audio/);
  assert.throws(() => checked(packet(1, 2, 3), 0), /five minutes/);
  assert.deepEqual([...checked(packet(-0.25, 0.25), 0)], [-0.25, 0.25]);
});

test("JSONL uses CLI language names, aliases, Auto and the selected default, with pronunciation scoped to each row", () => {
  const source = [
    '{"text":"X Y. Next!","language":" FR "}', "", '{"text":"X","language":"ja"}',
    '{"text":"Y","language":null}', '{"text":"é🙂","language":"auto"}', '{"text":"Hi."}',
  ].join("\r\n");
  const script = preparePassageScript(source, "X Y=spoken\nspoken=never", "german");
  assert.deepEqual(script.sections, [
    { text: "spoken.", language: "french" }, { text: "Next!", language: "french" },
    { text: "X", language: "japanese" }, { text: "Y", language: "german" },
    { text: "é🙂", language: "auto" }, { text: "Hi.", language: "german" },
  ]);
  assert.equal(script.passages.length, 5);
  assert.deepEqual(script.matches.map(({ line, count }) => [line, count]), [["X Y=spoken", 1]]);
  const escaped = JSON.stringify({ text: 'The key "text": means “words”, not {"language":"fr"}.', language: "en" });
  assert.equal(preparePassageScript(escaped, "", "auto").sections[0].language, "english");
});

test("JSONL rejects unknown, duplicate, empty and malformed later rows at their physical line", () => {
  for (const line of [
    '{"text":"hello","voice":"./personal.ftvoice"}', '{"text":"x","voice":42}', '{"text":"x","voice":"leo","voice":"aria"}',
    '{"text":"hello","language":"xx"}', '{"text":" "}', '{"language":"fr"}',
    '{"text":"ok","lang":"fr"}', '{"text":42}', '{"text":"a","te\\u0078t":"b"}',
    '{"text":"a","language":"en","language":"fr"}', '{"text":"x","language":42}',
    '{"text":"\\u0000"}', '{"text":"\\ud800"}', '{"text":[{}],"text":"later"}',
    '["nested"]', 'null', 'false', 'broken',
  ]) {
    assert.throws(() => preparePassageScript('{"text":"ok"}\n\n' + line, "", "english"), /Passage line 3/);
  }
  assert.throws(() => preparePassageScript(" \n ", "", "auto"), /at least one/);
  assert.throws(() => preparePassageScript('{"text":"A"}\n{"text":"B","language":"fr"}', "", "en", ["english"]),
    /line 2: This speech engine cannot synthesize french/);
});

test("JSONL enforces combined source, spoken text, section count and wire limits before synthesis", () => {
  const row = text => JSON.stringify({ text });
  assert.throws(() => preparePassageScript(" ".repeat(65537), "", "en"), /65536/);
  assert.throws(() => preparePassageScript(row("a".repeat(3500)) + "\n" + row("b".repeat(2501)), "", "en"), /line 2.*6000/);
  const expand = "X=" + "b".repeat(1000);
  assert.throws(() => preparePassageScript(row("XXX") + "\n" + row("XXXX"), expand, "en"), /line 2.*6000/);
  const full = preparePassageScript(row("XXXX") + "\n" + row("A".repeat(3000)), expand + "\nAAA=z", "en");
  assert.equal(full.passages.map(p => p.text.length).join(","), "4000,1000");
  assert.throws(() => preparePassageScript(Array(101).fill(row("one")).join("\n"), "", "en"), /line 101.*100 sections/);
});

test("a retry prefix cannot be joined to the same JSON source with changed languages", async () => {
  let prefix;
  const source = '{"text":"one"}\n{"text":"two"}';
  const options = { text: source, signal: new AbortController().signal, createContext: silentPlayback, onProgress: noop,
    passageSections: preparePassageScript(source, "", "fr").sections,
    synthesize: text => { if (text === "two") throw new Error("interrupted"); return packet(0.25); },
    onInterrupted: recording => { prefix = recording.resumeFrom; },
  };
  await assert.rejects(readSections(options), /interrupted/);
  assert.equal(prefix.sections, 1);
  await assert.rejects(readSections({ ...options, resumeFrom: prefix,
    passageSections: preparePassageScript(source, "", "de").sections, synthesize: assert.fail,
  }), /does not match/);
});

test("script roles are explicit and bounded, and only assignments used by a passage participate", () => {
  const cast = new Map();
  for (const invalid of ["", "default", "../voice", "é", "a".repeat(65), 42]) {
    assert.throws(() => assignCastRole(cast, invalid, "saved-id"), /role/);
  }
  assert.throws(() => assignCastRole(cast, "narrator", ""), /Choose a saved voice/);
  for (let i = 0; i < 15; i++) assignCastRole(cast, "speaker-" + i, "unused");
  assignCastRole(cast, "__proto__", "old");
  assignCastRole(cast, "__proto__", "first-voice");
  assert.throws(() => assignCastRole(cast, "overflow", "other"), /16/);
  const source = '{"text":"Hello.","voice":"__proto__"}\n{"text":"Goodbye.","voice":"aria"}';
  assert.throws(() => preparePassageScript(source, "", "en"), /line 1: Unknown passage voice/);
  const script = preparePassageScript(source, "", "en", undefined, cast);
  assert.deepEqual(script.sections.map(s => s.savedVoiceId), ["first-voice", undefined]);
});

for (const streamed of [true, false]) {
test(`timed subtitles retain only complete sections and regenerate the abandoned tail (${streamed ? "stream" : "buffered"})`, async () => {
  const section = (length) => ({ pcm: new Float32Array(length).buffer, sampleRate: 24000, elapsedMs: 1 });
  const source = '{"text":"R&D GPU.","voice":"aria"}\n{"text":"はい。","language":"ja","voice":"Ann"}\n{"text":"3 < 5."}';
  const prepared = preparePassageScript(source, "GPU=gee pee you", "en", undefined, new Map([["Ann", "private-id"]]));
  const options = { text: source, passageSections: prepared.sections, streamPackets: streamed, onProgress: noop,
    signal: new AbortController().signal, createContext: silentPlayback };
  let interrupted;
  await assert.rejects(readSections({ ...options, onInterrupted: recording => { interrupted = recording; },
    synthesize: async (text, emit) => {
      if (text.startsWith("R&D")) return section(24001);
      if (emit) await emit(section(12001));
      throw new Error("stopped mid-section");
    },
  }), /stopped mid-section/);
  assert.equal(interrupted.pcm.byteLength / 4, streamed ? 36002 : 24001);
  assert.deepEqual(interrupted.cues, [{ text: "R&D gee pee you.", voice: "aria", language: "english", startSample: 0, endSample: 24001 }]);
  const prefix = "1\n00:00:00,000 --> 00:00:01,000\nR&amp;D gee pee you.\n\n";
  assert.equal(readingSrt(interrupted.cues, 24000), prefix);
  const result = await readSections({ ...options, resumeFrom: interrupted.resumeFrom, synthesize: async (text, emit) => {
    const audio = section(text === "はい。" ? 24023 : 48000);
    if (!emit) return audio;
    await emit(audio);
    return { elapsedMs: 1 };
  } });
  assert.deepEqual(result.cues.map(cue => [cue.startSample, cue.endSample]), [[0, 24001], [24001, 48024], [48024, 96024]]);
  assert.equal(result.pcm.byteLength / 4, result.cues.at(-1).endSample);
  assert.equal(readingSrt(result.cues, 24000), prefix +
    "2\n00:00:01,000 --> 00:00:02,001\nはい。\n\n3\n00:00:02,001 --> 00:00:04,001\n3 &lt; 5.\n\n");
  for (const sectionEnds of [[], [-1], [24000]]) {
    await assert.rejects(readSections({ ...options, resumeFrom: { ...interrupted.resumeFrom, sectionEnds },
      synthesize: assert.fail }), /invalid section timings/);
  }
});
}

test("the replay transcript follows the player, seeks at sample boundaries, downloads literal SRT, and clears on replacement", async () => {
  const app = readFileSync(new URL("./app.js", import.meta.url), "utf8");
  const start = app.indexOf("let captionCues =");
  const end = app.indexOf('ui.playAgain.addEventListener(', start);
  const element = () => ({
    children: [], attrs: {}, hidden: false,
    get firstElementChild() { return this.children[0]; },
    classList: { toggle(name, hidden) { this.hidden = hidden; } },
    addEventListener(type, fn) { this[type] = fn; }, appendChild(child) { this.children.push(child); },
    setAttribute(key, value) { this.attrs[key] = value; }, removeAttribute(key) { delete this.attrs[key]; },
    replaceChildren() { this.children = []; },
  });
  let link, blob, played = 0;
  const document = { createElement(name) {
    const node = element();
    if (name === "a") { link = node; node.click = () => { node.clicked = true; }; }
    return node;
  } };
  const ui = { player: element(), transcriptCues: element(), readingTranscript: element(), downloadSrt: element() };
  ui.player.currentTime = 0;
  ui.player.play = async () => { played++; };
  const setCaptions = new Function("ui", "document", "readingSrt", "URL", "setTimeout", "showError",
    app.slice(start, end) + "\nreturn setReadingCaptions;")(ui, document, readingSrt,
    { createObjectURL(value) { blob = value; return "blob:subtitles"; } }, noop, assert.fail);
  const rate = 24000;
  const first = { text: "Wait.\n\nEncore!", startSample: 0, endSample: 24001, voice: "A" };
  const second = { text: "<b>終わり &amp;.</b>", startSample: 24001, endSample: 48000 };
  setCaptions([first, second], rate);
  const [a, b] = ui.transcriptCues.children.map(row => row.firstElementChild);
  assert.equal(a.attrs["aria-current"], "time");
  assert.match(b.textContent, /<b>終わり/);
  b.click();
  assert.equal(played, 1);
  assert.equal(ui.player.currentTime, 24001 / rate);
  ui.player.seeked();
  assert.equal(b.attrs["aria-current"], "time");
  assert.equal(a.attrs["aria-current"], undefined);
  ui.player.currentTime = 2;
  ui.player.timeupdate();
  assert.equal(b.attrs["aria-current"], undefined, "an unfinished tail has no matching subtitle");
  ui.downloadSrt.click();
  assert.ok(link.clicked);
  assert.equal(link.download, "franken_tts.srt");
  assert.equal(link.href, "blob:subtitles");
  assert.equal(await blob.text(), "1\n00:00:00,000 --> 00:00:01,000\nWait. Encore!\n\n" +
    "2\n00:00:01,000 --> 00:00:02,000\n&lt;b&gt;終わり &amp;amp;.&lt;/b&gt;\n\n");
  setCaptions([], rate);
  assert.equal(ui.transcriptCues.children.length, 0);
  assert.ok(ui.downloadSrt.classList.hidden);
  assert.ok(ui.readingTranscript.classList.hidden);
  link = null;
  ui.downloadSrt.click();
  assert.equal(link, null);
});

test("MP3 export yields bounded tasks for Stop while preserving exact real LAME bytes", async () => {
  const app = readFileSync(new URL("./app.js", import.meta.url), "utf8");
  const vendor = readFileSync(new URL("./vendor/lame.min.js", import.meta.url), "utf8");
  const lamejs = new Function(vendor + "\nreturn lamejs;")();
  const samples = Float32Array.from({ length: 24000 * 2 + 131 }, (_, i) =>
    [-2, -1, -0.5, -1 / 32767, 0, 1 / 32767, 0.25, 0.5, 1, 2][i % 10]);
  // The previous whole-recording conversion is the independent encoding baseline.
  const reference = new lamejs.Mp3Encoder(1, 24000, 128);
  const pcm = Int16Array.from(samples, value => Math.max(-32768, Math.min(32767, Math.round(value * 32767))));
  const expected = [];
  for (let i = 0; i < pcm.length; i += 1152) expected.push(reference.encodeBuffer(pcm.subarray(i, i + 1152)));
  expected.push(reference.flush());

  let packets = 0;
  const turns = [];
  const stop = new AbortController();
  const start = app.indexOf("async function encodeMp3(");
  const end = app.indexOf('ui.downloadMp3.addEventListener(', start);
  assert.ok(start >= 0 && end > start);
  const encode = new Function("globalThis", "setTimeout", app.slice(start, end) + "\nreturn encodeMp3;")({
    lamejs: { Mp3Encoder: function (...args) {
      const encoder = new lamejs.Mp3Encoder(...args);
      return {
        encodeBuffer(block) { packets++; return encoder.encodeBuffer(block); },
        flush: () => encoder.flush(),
      };
    } },
  }, (resume, delay) => setTimeout(() => {
    turns.push(packets);
    if (packets > 0) stop.abort(new DOMException("Stop dispatched during export", "AbortError"));
    resume();
  }, delay));
  const blob = await encode(samples, 24000);
  assert.equal(blob.type, "audio/mpeg");
  assert.deepEqual(new Uint8Array(await blob.arrayBuffer()),
    new Uint8Array(await new Blob(expected).arrayBuffer()));
  assert.ok(stop.signal.aborted, "an actual task must run between encoding blocks");
  assert.ok(turns.length > 2, "yielding only before encoding does not keep Stop responsive");
  turns.push(packets);
  assert.ok(turns.every((count, i) => count - (turns[i - 1] ?? 0) <= 8));
  assert.equal(packets, Math.ceil(samples.length / 1152), "the final partial block is preserved");
});

function mp3DownloadFixture(samples, { load = async () => {}, encode } = {}) {
  const app = readFileSync(new URL("./app.js", import.meta.url), "utf8");
  const stateStart = app.indexOf("let lastSamples =");
  const stateEnd = app.indexOf("let supportedLanguages =", stateStart);
  const start = app.indexOf('ui.downloadMp3.addEventListener(');
  const end = app.indexOf("// Share =", start);
  const button = { disabled: false, textContent: "Download MP3", addEventListener(type, handler) { this[type] = handler; } };
  const downloads = [], errors = [], blobs = new Map();
  const state = new Function("ui", "loadLame", "encodeMp3", "URL", "document", "setTimeout", "showError", "samples",
    app.slice(stateStart, stateEnd) + app.slice(start, end) + `
      lastSamples = samples;
      return {
        replace(samples, rate) { lastSamples = samples; lastSampleRate = rate; lastMp3Blob = null; },
        cached: () => lastMp3Blob,
        exporting: () => mp3Exporting,
      };`)(
    { downloadMp3: button }, load, encode,
    { createObjectURL(blob) { const url = `blob:mp3-${blobs.size}`; blobs.set(url, blob); return url; } },
    { createElement() { return { click() { downloads.push({ blob: blobs.get(this.href), name: this.download }); } }; } },
    noop, error => errors.push(error), samples,
  );
  return { ...state, button, downloads, errors, click: () => button.click() };
}

for (const phase of ["loading", "encoding"]) {
  test(`MP3 download keeps its recording across replacement during ${phase} and refuses concurrent exports`, async () => {
    const waiting = deferred();
    const original = Float32Array.of(0.25), replacement = Float32Array.of(-0.5);
    const oldBlob = new Blob(["original MP3"]), newBlob = new Blob(["replacement MP3"]);
    const calls = [];
    const fixture = mp3DownloadFixture(original, {
      load: () => phase === "loading" ? waiting.promise : Promise.resolve(),
      encode: (samples, rate) => {
        calls.push({ samples, rate });
        return samples === original
          ? phase === "encoding" ? waiting.promise : Promise.resolve(oldBlob)
          : Promise.resolve(newBlob);
      },
    });
    const pending = fixture.click();
    await Promise.resolve();
    fixture.replace(replacement, 48000);
    assert.ok(fixture.button.disabled && fixture.exporting());
    await fixture.click(); // Also guard programmatic clicks while the button is disabled.
    assert.equal(calls.length, phase === "encoding" ? 1 : 0);
    assert.equal(fixture.downloads.length, 0);
    waiting.resolve(oldBlob);
    await pending;
    assert.deepEqual(calls[0], { samples: original, rate: 24000 });
    assert.deepEqual(fixture.downloads, [{ blob: oldBlob, name: "franken_tts.mp3" }]);
    assert.equal(fixture.cached(), null, "an old export cannot populate a newer recording's cache");
    assert.equal(fixture.button.disabled, false);
    assert.equal(fixture.button.textContent, "Download MP3");
    assert.equal(fixture.exporting(), false);
    await fixture.click();
    assert.deepEqual(calls[1], { samples: replacement, rate: 48000 });
    assert.equal(fixture.cached(), newBlob);
    await fixture.click();
    assert.equal(calls.length, 2, "the current recording reuses its completed encoding");
    assert.equal(fixture.downloads.at(-1).blob, newBlob);
    assert.deepEqual(fixture.errors, []);
  });
}

test("failed MP3 loading or encoding releases export ownership and can be retried", async () => {
  for (const phase of ["loading", "encoding"]) {
    const failure = new Error(`MP3 ${phase} failed`);
    const blob = new Blob(["retry MP3"]);
    let failed = false;
    const attempt = step => {
      if (step === phase && !failed) { failed = true; return Promise.reject(failure); }
      return Promise.resolve(blob);
    };
    const fixture = mp3DownloadFixture(Float32Array.of(0.25), {
      load: () => attempt("loading"), encode: () => attempt("encoding"),
    });
    await fixture.click();
    assert.deepEqual(fixture.errors, [failure]);
    assert.equal(fixture.downloads.length, 0);
    assert.equal(fixture.cached(), null);
    assert.equal(fixture.exporting(), false);
    assert.equal(fixture.button.disabled, false);
    assert.equal(fixture.button.textContent, "Download MP3");
    await fixture.click();
    assert.deepEqual(fixture.downloads, [{ blob, name: "franken_tts.mp3" }]);
  }
});

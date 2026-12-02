import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { readSections, readingSections } from "./reading.js";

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

test("a failed or oversized section stops playback and cannot publish a partial replay", async () => {
  for (const result of [
    { pcm: new ArrayBuffer(0), sampleRate: 24000 },
    { pcm: new ArrayBuffer(4), sampleRate: 48000 },
    { pcm: new ArrayBuffer((24000 * 60 * 5 + 1) * 4), sampleRate: 24000 },
  ]) {
    const audio = playback();
    const reading = readSections({
      text: "One. Two.", signal: new AbortController().signal, createContext: () => audio.context,
      onProgress: noop, synthesize: (text) => text === "One." ? packet(1) : result,
    });
    await assert.rejects(reading, /invalid reading audio|exceeds five minutes/);
    assert.equal(audio.sources[0].onended, null);
    assert.equal(audio.context.closed, true);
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
  const ui = {};
  for (const id of ["speak", "stopSynthesis", "synthBar", "readSections", "playWhileGenerating", "player", "text",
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
  ui.seed.value = "17";
  ui.player.pause = noop;
  let replays = 0;
  ui.player.play = async () => { replays++; };
  const audio = playback();
  const requests = [];
  const samples = [];
  const errors = [];
  const vector = new Float32Array(1024).fill(0.25);
  const pack = Uint8Array.of(1, 2, 3, 4);
  const run = new Function("ui", "readSections", "call", "showError", "setWavBlob", "noop", "globalThis", "clonedVector", "clonedPack",
    `const engineReady = true, engineOccupied = () => false, engineThreads = 1, engineStreaming = false,
      clearError = noop, updateEngineControls = noop, stopPreview = noop, drawWaveform = noop,
      requireSynthesisLanguage = (v) => v, supportedLanguages = ["french"], wavObjectUrl = () => "blob:final",
      pcmToWavBlob = (s) => [...s];
    let readingController, engineBusy, lastSamples, lastSampleRate, lastMp3Blob;` + app.slice(start, end));
  run(ui, (args) => readSections({ ...args, createContext: () => audio.context }), async (type, payload) => {
    requests.push({ type, ...payload });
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
    ["synthesize","One.",qualityVoice ? undefined : "matt","french",17],
    ["synthesize","Two.",qualityVoice ? undefined : "matt","french",17],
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
  const ui = {};
  for (const id of ["speak", "stopSynthesis", "synthBar", "readSections", "playWhileGenerating", "player", "text",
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
  ui.player.play = async () => { plays++; };
  const completion = deferred();
  const published = [];
  const run = new Function("ui", "call", "noop", "setWavBlob", "readSections", "showError", "globalThis",
    `const engineReady = true, engineOccupied = () => false, engineThreads = 1, engineStreaming = true,
      clearError = noop, updateEngineControls = noop, stopPreview = noop, drawWaveform = noop,
      requireSynthesisLanguage = (v) => v, supportedLanguages = ["english"], wavObjectUrl = () => "blob:final",
      pcmToWavBlob = (s) => [...s];
    let readingController, engineBusy, lastSamples, lastSampleRate, lastMp3Blob, clonedVector;` + app.slice(start, end));
  run(ui, (type, payload, transfer, emit) => {
    assert.equal(type, "synthesize");
    assert.equal(payload.text, "One whole utterance.");
    assert.equal(emit, undefined);
    return completion.promise;
  }, noop, (samples) => published.push(samples), assert.fail, assert.fail, {});
  const speech = ui.speak.click();
  assert.equal(plays, 0);
  assert.deepEqual(published, []);
  completion.resolve(packet(0.25, 0.5));
  await speech;
  assert.equal(plays, 1);
  assert.deepEqual(published, [[0.25, 0.5]]);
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
  const ui = {};
  for (const id of ["speak", "stopSynthesis", "synthBar", "readSections", "playWhileGenerating", "player", "text",
    "language", "voice", "seed", "synthStatus", "playAgain", "download", "downloadMp3"]) {
    ui[id] = { style: {}, classList: { add: noop, remove: noop }, addEventListener: (type, fn) => { ui[id][type] = fn; } };
  }
  Object.assign(ui.text, { value: "Read.", maxLength: 600 });
  ui.readSections.checked = true;
  ui.player.pause = noop;
  ui.player.load = () => { assert.equal(ui.player.src, "blob:final"); ui.player.currentTime = 0; };
  ui.player.play = assert.fail;
  const run = new Function("ui", "readSections", "noop", "showError", "globalThis",
    `const engineReady = true, engineOccupied = () => false, engineThreads = 1, engineStreaming = true,
      clearError = noop, updateEngineControls = noop, stopPreview = noop, drawWaveform = noop,
      requireSynthesisLanguage = () => "english", supportedLanguages = ["english"], wavObjectUrl = () => "blob:final",
      setWavBlob = noop, pcmToWavBlob = noop;
    let readingController, engineBusy, lastSamples, lastSampleRate, lastMp3Blob;` + app.slice(start, end));
  const result = { pcm: new Float32Array(48000).buffer, sampleRate: 24000, elapsedMs: 4,
    played: false, resumeSample: 30000 };
  run(ui, async () => result, noop, assert.fail, {});
  await ui.speak.click();
  assert.equal(ui.player.currentTime, 1.25);
  assert.match(ui.synthStatus.textContent, /Press Play to continue/);
});

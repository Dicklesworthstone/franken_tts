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
        start() {
          buffers.push([...source.buffer.samples]);
          sources.push(source);
          started[sources.length - 1]?.resolve();
        },
      };
      return source;
    },
    async close() { this.closed = true; },
  };
  return { context, buffers, sources, started };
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
    synthesize: (text) => {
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

test("the page snapshots voice, language and seed across sections and publishes one complete replay", async () => {
  const app = readFileSync(new URL("./app.js", import.meta.url), "utf8");
  const start = app.indexOf('ui.speak.addEventListener("click"');
  const end = app.indexOf("// The enrollment script", start);
  assert.ok(start >= 0 && end > start);
  const ui = {};
  for (const id of ["speak", "stopSynthesis", "synthBar", "readSections", "player", "text",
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
  ui.voice.value = "matt";
  ui.seed.value = "17";
  ui.player.pause = noop;
  let replays = 0;
  ui.player.play = async () => { replays++; };
  const audio = playback();
  const requests = [];
  const samples = [];
  const errors = [];
  const run = new Function("ui", "readSections", "call", "showError", "setWavBlob", "noop", "globalThis",
    `const engineReady = true, engineOccupied = () => false, engineThreads = 1,
      clearError = noop, updateEngineControls = noop, stopPreview = noop, drawWaveform = noop,
      requireSynthesisLanguage = (v) => v, supportedLanguages = ["french"], wavObjectUrl = () => "blob:final",
      pcmToWavBlob = (s) => [...s];
    let readingController, engineBusy, lastSamples, lastSampleRate, lastMp3Blob, clonedVector;` + app.slice(start, end));
  run(ui, (args) => readSections({ ...args, createContext: () => audio.context }), async (type, payload) => {
    requests.push({ type, ...payload });
    ui.voice.value = "aria";
    ui.language.value = "english";
    ui.seed.value = "31";
    return packet(requests.length / 4);
  }, (e) => errors.push(e), (s) => samples.push(s), noop, {});
  const click = ui.speak.click();
  await audio.started[0].promise;
  assert.deepEqual(samples, []);
  audio.sources[0].onended();
  await audio.started[1].promise;
  audio.sources[1].onended();
  await click;
  assert.deepEqual(errors, []);
  assert.deepEqual(requests.map((r) => [r.type,r.text,r.voiceName,r.language,r.seed]), [
    ["synthesize","One.","matt","french",17], ["synthesize","Two.","matt","french",17],
  ]);
  assert.deepEqual(samples, [[0.25, 0.5]]);
  assert.equal(replays, 0);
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

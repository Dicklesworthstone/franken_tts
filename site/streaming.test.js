// Exercise the production worker and page protocol without model weights.
import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { Worker as ThreadWorker } from "node:worker_threads";
import { createHash } from "node:crypto";
import * as hashing from "./sha256.js";
import { engineSynthesisLanguages, requireSynthesisLanguage } from "./languages.js";
import { normalizeSynthesisSeed } from "./synthesis-seed.js";
import { joinSpeech } from "./reading.js";

const workerSource = readFileSync(new URL("./engine-worker.js", import.meta.url), "utf8")
  .replace('import { engineSynthesisLanguages, requireSynthesisLanguage } from "./languages.js?v=@SITEV@";', "")
  .replace('import { normalizeSynthesisSeed } from "./synthesis-seed.js?v=@SITEV@";', "")
  .replace('import { CODEC_DECODER_SHAPES } from "./codec-layout.js?v=@SITEV@";', "")
  .replace("} = await import(PKG);", "} = dependencies;")
  .replaceAll('await import("./sha256.js?v=@SITEV@")', "hashing")
  .replaceAll("import.meta.url", '"https://worker.test/engine-worker.js"');
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

function deferred() {
  let resolve;
  const promise = new Promise((yes) => { resolve = yes; });
  return { promise, resolve };
}

async function workerFixture(generate, locks, {
  voicePacks = true, cancellationProbe = true, encodeVoice, onCheck, expectedMaxFrames = 0,
} = {}) {
  const replies = [], waiting = [], timers = [];
  const voices = [], probes = [];
  const observed = { rowLookups: [], synthesis: [], presetLookups: 0, storageOpens: 0 };
  let calls = 0;
  const self = {
    crossOriginIsolated: false,
    postMessage(message, transfer) {
      replies.push(message);
      if (message.type === "synthesisChunk") assert.deepEqual(transfer, [message.pcm]);
      for (const waiter of waiting) {
        if (waiter.matches(message)) waiter.resolve(message);
      }
    },
  };
  class Voice {
    constructor(bytes) {
      if (bytes[0] === 0) throw new Error("invalid reference digest");
      this.bytes = bytes.slice();
      this.freed = false;
      voices.push(this);
    }
    speaker_vector() { return new Float32Array(1024).fill(0.25); }
    uses_reference() { return this.bytes[0] === 1; }
    free() { assert.equal(this.freed, false); this.freed = true; }
  }
  class Engine {
    set_cancellation_probe(probe) {
      assert.ok(probe === undefined || typeof probe === "function");
      this.shouldCancel = probe;
      probes.push(probe);
    }
    enroll(pcm) { return encodeVoice(pcm); }
    text_row_ids(text) {
      observed.rowLookups.push({ route: "quick", text });
      return [7];
    }
    text_row_ids_for_voice(text, voice, language, maxFrames) {
      observed.rowLookups.push({ route: "quality", text, maxFrames });
      onCheck?.(text);
      assert.ok(voice instanceof Voice);
      assert.equal(voice.freed, false);
      assert.equal(language, "english");
      assert.equal(maxFrames, expectedMaxFrames);
      if (text === "oversized reference") throw new Error("ICL prompt exceeds memory budget");
      return [3, 7];
    }
    async synthesize_stream(text, voice, seed, cap, rows, packetFrames, language, emit) {
      calls++;
      observed.synthesis.push({ route: "quick-stream", maxFrames: cap });
      assert.equal(cap, expectedMaxFrames);
      assert.equal(rows.length, 4);
      assert.equal(language, "english");
      return generate(text, emit, this, seed);
    }
    async synthesize_voice_stream(text, voice, seed, cap, rows, packetFrames, language, emit) {
      calls++;
      observed.synthesis.push({ route: "quality-stream", maxFrames: cap });
      assert.equal(cap, expectedMaxFrames);
      assert.ok(voice instanceof Voice);
      assert.equal(rows.length, 8, "reference and target cold rows must both be fetched");
      assert.equal(language, "english");
      assert.equal(voice.freed, false);
      try { await generate(text, emit, this, seed); }
      finally { assert.equal(voice.freed, false, "the voice must outlive the pending synthesis"); }
    }
    synthesize_with_text_rows(text, voice, seed, cap, rows, packetFrames, language) {
      calls++;
      observed.synthesis.push({ route: "quick-buffered", maxFrames: cap });
      assert.equal(cap, expectedMaxFrames);
      assert.equal(rows.length, 4);
      assert.equal(language, "english");
      return Float32Array.of(0.125, -0.25);
    }
    synthesize_voice_with_text_rows(text, voice, seed, cap, rows, packetFrames, language) {
      calls++;
      observed.synthesis.push({ route: "quality-buffered", maxFrames: cap });
      assert.equal(cap, expectedMaxFrames);
      assert.ok(voice instanceof Voice);
      assert.equal(voice.freed, false);
      assert.equal(rows.length, 8);
      assert.equal(language, "english");
      return Float32Array.of(0.125, -0.25);
    }
  }
  if (!cancellationProbe) delete Engine.prototype.set_cancellation_probe;
  const navigator = {
    userAgent: "serial-worker-test",
    locks,
    storage: { async getDirectory() {
      observed.storageOpens++;
      return { async getFileHandle() {
        return { async createSyncAccessHandle() {
          return { getSize: () => 32, read: (view) => view.length, close() {} };
        } };
      } };
    } },
  };
  const evaluate = new AsyncFunction(
    "dependencies", "self", "navigator", "WebAssembly", "fetch", "URL", "performance", "console",
    "engineSynthesisLanguages", "requireSynthesisLanguage", "normalizeSynthesisSeed", "setTimeout", "clearTimeout", "hashing",
    workerSource + `
      engine = new WasmEngine();
      coldLayout = { asset: "test.fttsq", rowBase: 0, rowBytes: 4, rowCount: 8 };
      return {
        request(data) { self.onmessage({ data }); return queue; },
        send(data) { self.onmessage({ data }); },
      };`,
  );
  const worker = await evaluate({
    WasmEngine: Engine,
    WasmVoice: voicePacks ? Voice : undefined,
    default: async () => ({ memory: { buffer: new ArrayBuffer(8) } }),
    presets: () => "[]", preset_vector: () => {
      observed.presetLookups++;
      return new Float32Array(1024);
    },
    int8_route: () => "test", synthesis_languages: () => '["english"]',
  }, self, navigator, { compileStreaming: async () => ({}) }, async () => ({}), URL,
  performance, { error() {} }, engineSynthesisLanguages, requireSynthesisLanguage, normalizeSynthesisSeed,
  (fn, ms) => {
    if (ms < 60_000) return setTimeout(fn, ms);
    const timer = { fn, ms, active: true };
    timers.push(timer);
    return timer;
  }, (timer) => {
    if (typeof timer?.fn === "function") timer.active = false;
    else clearTimeout(timer);
  }, hashing);
  await worker.request({ type: "init", requestId: 0 });
  assert.equal(replies.find((reply) => reply.type === "init").streaming, true);
  return {
    ...worker, replies, timers, voices, probes, observed, get calls() { return calls; },
    waitFor(matches) {
      const received = replies.find(matches);
      if (received) return Promise.resolve(received);
      return new Promise((resolve) => waiting.push({ matches, resolve }));
    },
  };
}

const request = (id, text = "test") => ({ type: "synthesize", requestId: id, text, stream: true });
const ack = (id, index, ok = true) => ({ type: "synthesisAck", requestId: id, packetIndex: index, ok });
const packetFor = (id, index) => (reply) => reply.type === "synthesisChunk" &&
  reply.requestId === id && reply.packetIndex === index;
const resultFor = (worker, id) => worker.replies.find((reply) => reply.type === "synthesize" && reply.requestId === id);

test("streaming preserves every u64 seed bit for preset and quality voices", async () => {
  const seeds = [];
  const worker = await workerFixture(async (_text, emit, _engine, seed) => {
    seeds.push(seed);
    await emit(Float32Array.of(0.25));
  });
  for (const [index, voicePack] of [undefined, Uint8Array.of(1)].entries()) {
    const id = index + 1;
    const finished = worker.request({ ...request(id), seed: "18446744073709551615", voicePack });
    await worker.waitFor(packetFor(id, 0));
    worker.send(ack(id, 0));
    await finished;
    assert.equal(resultFor(worker, id).ok, true);
  }
  assert.deepEqual(seeds, [18446744073709551615n, 18446744073709551615n]);
});

test("omitted and zero frame limits preserve default admission for every synthesis route", async () => {
  for (const maxFrames of [undefined, 0]) {
    for (const stream of [false, true]) {
      for (const quality of [false, true]) {
        const worker = await workerFixture(async () => {});
        const data = { ...request(1), stream };
        if (maxFrames !== undefined) data.maxFrames = maxFrames;
        if (quality) data.voicePack = Uint8Array.of(1);
        await worker.request(data);
        assert.equal(resultFor(worker, 1).ok, true);
        assert.deepEqual(worker.observed.synthesis, [{
          route: `${quality ? "quality" : "quick"}-${stream ? "stream" : "buffered"}`,
          maxFrames: 0,
        }]);
        assert.deepEqual(worker.observed.rowLookups, [quality
          ? { route: "quality", text: "test", maxFrames: 0 }
          : { route: "quick", text: "test" }]);
        assert.equal(worker.calls, 1);
        assert.ok(worker.voices.every(voice => voice.freed));
      }
    }
  }
});

test("explicit frame limits reach QUICK and QUALITY generation and the matching QUALITY admission", async () => {
  for (const maxFrames of [1, 375, 3750]) {
    for (const stream of [false, true]) {
      for (const quality of [false, true]) {
        const worker = await workerFixture(async () => {}, undefined, { expectedMaxFrames: maxFrames });
        const data = { ...request(1), stream, maxFrames };
        if (quality) data.voicePack = Uint8Array.of(1);
        await worker.request(data);
        assert.equal(resultFor(worker, 1).ok, true);
        assert.deepEqual(worker.observed.synthesis, [{
          route: `${quality ? "quality" : "quick"}-${stream ? "stream" : "buffered"}`,
          maxFrames,
        }]);
        assert.deepEqual(worker.observed.rowLookups, [quality
          ? { route: "quality", text: "test", maxFrames }
          : { route: "quick", text: "test" }]);
        assert.equal(worker.calls, 1);
        assert.ok(worker.voices.every(voice => voice.freed));
      }
    }
  }
});

test("invalid frame limits fail before voice import, tokenization, cold-row reads or generation", async () => {
  for (const maxFrames of [-1, 0.5, NaN, Infinity, "375", null, 3751]) {
    const worker = await workerFixture(() => assert.fail("invalid budgets cannot start generation"));
    let id = 0;
    for (const stream of [false, true]) {
      for (const quality of [false, true]) {
        const data = { ...request(++id), stream, maxFrames };
        if (quality) data.voicePack = Uint8Array.of(1);
        await worker.request(data);
        assert.equal(resultFor(worker, id).ok, false);
        assert.match(resultFor(worker, id).error, /maxFrames.*integer.*0.*3750/);
      }
    }
    assert.deepEqual(worker.observed, {
      rowLookups: [], synthesis: [], presetLookups: 0, storageOpens: 0,
    });
    assert.equal(worker.voices.length, 0);
    assert.equal(worker.calls, 0);
  }
});

test("worker delivers the first packet early and waits for each exact acknowledgement including the tail", async () => {
  let reached = 0;
  const worker = await workerFixture(async (text, emit) => {
    for (const samples of [[0.25, -0.5], [0.125], [-0.25]]) {
      reached++;
      await emit(Float32Array.from(samples));
    }
  });
  const finished = worker.request(request(1));
  const first = await worker.waitFor(packetFor(1, 0));
  assert.deepEqual([...new Float32Array(first.pcm)], [0.25, -0.5]);
  assert.equal(resultFor(worker, 1), undefined);
  worker.send(ack(99, 0));
  worker.send(ack(1, 1));
  await tick();
  assert.equal(reached, 1);
  worker.send(ack(1, 0));
  await worker.waitFor(packetFor(1, 1));
  assert.equal(reached, 2);
  worker.send(ack(1, 1));
  await worker.waitFor(packetFor(1, 2));
  worker.send(ack(1, 2));
  await finished;
  assert.equal(resultFor(worker, 1).ok, true);
  assert.equal(resultFor(worker, 1).packetCount, 3);
  assert.equal(resultFor(worker, 1).pcm, undefined);
  assert.ok(worker.timers.every((timer) => !timer.active));
});

test("cancellation releases a waiting packet and the same engine accepts the next utterance", async () => {
  const worker = await workerFixture(async (text, emit) => {
    await emit(Float32Array.of(0.25));
    if (text === "cancel") assert.fail("a cancelled packet must not resume generation");
  });
  const stopped = worker.request(request(1, "cancel"));
  await worker.waitFor(packetFor(1, 0));
  worker.send({ type: "cancelSynthesis", requestId: 1 });
  await stopped;
  assert.equal(resultFor(worker, 1).cancelled, true);
  assert.equal(resultFor(worker, 1).ok, false);
  const next = worker.request(request(2));
  await worker.waitFor(packetFor(2, 0));
  worker.send(ack(1, 0));
  worker.send({ type: "cancelSynthesis", requestId: 1 });
  await tick();
  assert.equal(resultFor(worker, 2), undefined);
  worker.send(ack(2, 0));
  await next;
  assert.equal(resultFor(worker, 2).ok, true);
  assert.equal(worker.calls, 2);
});

test("an empty frame update yields a task so serial builds cancel before the first PCM packet", async () => {
  let continued = false;
  const worker = await workerFixture(async (text, emit) => {
    await emit(new Float32Array());
    continued = true;
  });
  const stopped = worker.request(request(1));
  setTimeout(() => worker.send({ type: "cancelSynthesis", requestId: 1 }), 0);
  await stopped;
  assert.equal(continued, false);
  assert.equal(resultFor(worker, 1).cancelled, true);
  assert.equal(worker.replies.some((reply) => reply.type === "synthesisChunk"), false);
});

test("a shared Stop flag interrupts synchronous generation before its message and preserves warm reuse", async () => {
  const firstFlag = new Int32Array(new SharedArrayBuffer(4));
  const secondFlag = new Int32Array(new SharedArrayBuffer(4));
  const worker = await workerFixture(async (text, emit, engine) => {
    assert.equal(engine.shouldCancel(), false);
    if (text === "synchronous") {
      Atomics.store(firstFlag, 0, 1);
      assert.equal(engine.shouldCancel(), true, "no worker message has been dispatched");
      throw new Error("guarded generation interrupted");
    }
    await emit(Float32Array.of(0.25));
  });
  await worker.request({ ...request(1, "synchronous"), cancelBuffer: firstFlag.buffer });
  assert.equal(resultFor(worker, 1).cancelled, true);
  assert.equal(resultFor(worker, 1).ok, false);
  assert.equal(worker.probes.length, 2);
  assert.equal(worker.probes[1], undefined, "interrupted generation clears the Wasm probe");

  const next = worker.request({ ...request(2, "next"), cancelBuffer: secondFlag.buffer });
  await worker.waitFor(packetFor(2, 0));
  Atomics.store(firstFlag, 0, 1);
  worker.send({ type: "cancelSynthesis", requestId: 1 });
  assert.equal(worker.probes[2](), false, "a stale Stop cannot affect the next request");
  worker.send(ack(2, 0));
  await next;
  assert.equal(resultFor(worker, 2).ok, true);
  assert.equal(worker.probes.length, 4);
  assert.equal(worker.probes[3], undefined, "successful generation also clears the probe");
});

test("an atomic Stop crosses a synchronously blocked real worker and keeps its engine reusable", { timeout: 8000 }, async t => {
  const firstFlag = new Int32Array(new SharedArrayBuffer(4));
  const nextFlag = new SharedArrayBuffer(4);
  const thread = new ThreadWorker(`
    const assert = require("node:assert/strict");
    const { parentPort, workerData } = require("node:worker_threads");
    const workerSource = workerData.source;
    const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
    (async () => {
      const { engineSynthesisLanguages, requireSynthesisLanguage } = await import(workerData.languages);
      const { normalizeSynthesisSeed } = await import(workerData.seeds);
      const hashing = await import(workerData.hashing);
      const workerFixture = ${workerFixture.toString()};
      const worker = await workerFixture(async (text, emit, engine) => {
        assert.equal(engine.shouldCancel(), false);
        if (text === "blocked") {
          const parked = new Int32Array(new SharedArrayBuffer(4));
          const deadline = performance.now() + 5000;
          parentPort.postMessage({ blocked: true });
          // This loop never dispatches a worker message or awaits a Promise.
          while (!engine.shouldCancel()) {
            if (performance.now() > deadline) throw new Error("atomic Stop was not observed");
            Atomics.wait(parked, 0, 0, 1);
          }
          throw new Error("guarded synchronous work interrupted");
        }
        await emit(Float32Array.of(0.25));
      });
      await worker.request({ type: "synthesize", requestId: 1, text: "blocked", stream: true,
        cancelBuffer: workerData.firstFlag });
      const stopped = worker.replies.find(reply => reply.type === "synthesize" && reply.requestId === 1);
      assert.equal(stopped.cancelled, true, "synchronous work must observe the parent flag");
      const next = worker.request({ type: "synthesize", requestId: 2, text: "next", stream: true,
        cancelBuffer: workerData.nextFlag });
      await worker.waitFor(reply => reply.type === "synthesisChunk" && reply.requestId === 2);
      worker.send({ type: "synthesisAck", requestId: 2, packetIndex: 0, ok: true });
      await next;
      const completed = worker.replies.find(reply => reply.type === "synthesize" && reply.requestId === 2);
      parentPort.postMessage({ stopped, completed, calls: worker.calls,
        firstCleared: worker.probes[1] === undefined, nextCleared: worker.probes[3] === undefined });
    })();
  `, { eval: true, workerData: {
    source: workerSource,
    languages: new URL("./languages.js", import.meta.url).href,
    seeds: new URL("./synthesis-seed.js", import.meta.url).href,
    hashing: new URL("./sha256.js", import.meta.url).href,
    firstFlag: firstFlag.buffer, nextFlag,
  } });
  t.after(() => thread.terminate());
  const result = await new Promise((resolve, reject) => {
    thread.on("message", message => {
      if (message.blocked) Atomics.store(firstFlag, 0, 1);
      else resolve(message);
    });
    thread.once("error", reject);
    thread.once("exit", code => { if (code) reject(new Error(`worker exited with ${code}`)); });
  });
  assert.equal(result.stopped.cancelled, true);
  assert.equal(result.stopped.ok, false);
  assert.equal(result.completed.ok, true);
  assert.equal(result.calls, 2);
  assert.equal(result.firstCleared, true);
  assert.equal(result.nextCleared, true);
  assert.equal(Atomics.load(new Int32Array(nextFlag), 0), 0);
});

test("shared cancellation refuses queued work before voice import and clears probes on early errors", async () => {
  const flag = new Int32Array(new SharedArrayBuffer(4));
  Atomics.store(flag, 0, 1);
  const worker = await workerFixture(() => assert.fail("must not generate"));
  await worker.request({ ...request(1), voicePack: Uint8Array.of(1), cancelBuffer: flag.buffer });
  assert.equal(resultFor(worker, 1).cancelled, true);
  assert.equal(worker.voices.length, 0, "already-stopped work cannot allocate an imported voice");
  assert.equal(worker.calls, 0);
  assert.equal(worker.probes[1], undefined);

  const healthyFlag = new SharedArrayBuffer(4);
  await worker.request({ ...request(2, "oversized reference"), voicePack: Uint8Array.of(1), cancelBuffer: healthyFlag });
  assert.equal(resultFor(worker, 2).ok, false);
  assert.equal(resultFor(worker, 2).cancelled, false);
  assert.match(resultFor(worker, 2).error, /memory budget/);
  assert.equal(worker.voices[0].freed, true);
  assert.equal(worker.probes.length, 4);
  assert.equal(worker.probes[3], undefined, "admission failure cannot retain a request callback");
});

test("a Stop racing a synchronous failure remains cancellation without another engine checkpoint", async () => {
  for (const failed of [false, true]) {
    const flag = new Int32Array(new SharedArrayBuffer(4));
    const worker = await workerFixture((_text, _emit, engine) => {
      assert.equal(engine.shouldCancel(), false);
      Atomics.store(flag, 0, 1);
      if (failed) throw new Error("injected codec failure before the next checkpoint");
    });
    await worker.request({ ...request(1), cancelBuffer: flag.buffer });
    assert.equal(resultFor(worker, 1).cancelled, true);
    assert.equal(resultFor(worker, 1).ok, false);
    assert.equal(worker.probes.at(-1), undefined);
  }
});

test("old engines and invalid shared flags retain message cancellation without installing a probe", async () => {
  for (const [cancellationProbe, cancelBuffer] of [
    [false, new SharedArrayBuffer(4)],
    [true, undefined],
    [true, new ArrayBuffer(4)],
    [true, new SharedArrayBuffer(0)],
    [true, new SharedArrayBuffer(8)],
  ]) {
    const worker = await workerFixture(async (_text, emit) => {
      await emit(Float32Array.of(0.25));
      assert.fail("a cancelled packet must not resume generation");
    }, undefined, { cancellationProbe });
    const stopped = worker.request({ ...request(1), cancelBuffer });
    await worker.waitFor(packetFor(1, 0));
    worker.send({ type: "cancelSynthesis", requestId: 1 });
    await stopped;
    assert.equal(resultFor(worker, 1).cancelled, true);
    assert.deepEqual(worker.probes, []);
  }
});

test("Stop aborts a cold-row cache lock wait without discarding the warm engine", async () => {
  const waiting = deferred();
  let blocked = true;
  const locks = {
    request(name, { signal }, operation) {
      assert.equal(name, "ftts-model-cache");
      if (!blocked) return operation();
      waiting.resolve();
      return new Promise((resolve, reject) => {
        signal.addEventListener("abort", () => reject(signal.reason), { once: true });
      });
    },
  };
  const worker = await workerFixture(async (text, emit) => emit(Float32Array.of(0.25)), locks);
  const cancelled = worker.request(request(1));
  await waiting.promise;
  worker.send({ type: "cancelSynthesis", requestId: 1 });
  await cancelled;
  assert.equal(worker.calls, 0);
  assert.equal(resultFor(worker, 1).cancelled, true);
  blocked = false;
  const recovered = worker.request(request(2));
  await worker.waitFor(packetFor(2, 0));
  worker.send(ack(2, 0));
  await recovered;
  assert.equal(worker.calls, 1);
  assert.equal(resultFor(worker, 2).ok, true);
});

test("consumer refusal and abandoned-consumer timeout fail the utterance and release the worker queue", async () => {
  const worker = await workerFixture(async (text, emit) => emit(Float32Array.of(0.25)));
  const refused = worker.request(request(1));
  await worker.waitFor(packetFor(1, 0));
  worker.send({ ...ack(1, 0, false), error: "audio output failed" });
  await refused;
  assert.match(resultFor(worker, 1).error, /audio output failed/);
  const abandoned = worker.request(request(2));
  await worker.waitFor(packetFor(2, 0));
  const timer = worker.timers.at(-1);
  assert.ok(timer.ms >= 60_000);
  timer.fn();
  await abandoned;
  assert.match(resultFor(worker, 2).error, /stopped responding/);
  assert.equal(timer.active, false);
  const recovered = worker.request(request(3));
  await worker.waitFor(packetFor(3, 0));
  worker.send(ack(3, 0));
  await recovered;
  assert.equal(resultFor(worker, 3).ok, true);
});

test("Stop can withdraw a queued utterance without cancelling the active speaker", async () => {
  const worker = await workerFixture(async (text, emit) => {
    if (text === "first") await emit(Float32Array.of(0.25));
  });
  const first = worker.request(request(1, "first"));
  await worker.waitFor(packetFor(1, 0));
  const queued = worker.request({ ...request(2, "withdrawn"), voicePack: Uint8Array.of(1) });
  worker.send({ type: "cancelSynthesis", requestId: 2 });
  assert.equal(resultFor(worker, 2)?.cancelled, true, "withdrawal settles before the active utterance releases the queue");
  worker.send({ type: "cancelSynthesis", requestId: 2 });
  worker.send(ack(1, 0));
  await Promise.all([first, queued]);
  assert.equal(resultFor(worker, 1).ok, true);
  assert.equal(resultFor(worker, 2).cancelled, true);
  assert.equal(worker.voices.length, 0, "the withdrawn voice never entered Wasm");
  assert.equal(worker.calls, 1);
  assert.equal(worker.replies.filter(reply => reply.type === "synthesize" && reply.requestId === 2).length, 1);
});

test("Stop during cast preflight releases the voice before checking the rest of a reading", async () => {
  const first = deferred();
  const checked = [];
  const worker = await workerFixture(assert.fail, undefined, { onCheck(text) {
    checked.push(text);
    first.resolve();
  } });
  const preflight = id => worker.request({ type: "checkPassageVoice", requestId: id, voicePack: Uint8Array.of(1),
    sections: ["first", "second", "third"].map(text => ({ text, language: "english" })) });
  const stopped = preflight(1);
  await first.promise;
  worker.send({ type: "cancelSynthesis", requestId: 1 });
  await stopped;
  assert.deepEqual(checked, ["first"]);
  assert.equal(worker.replies.find(r => r.type === "checkPassageVoice" && r.requestId === 1).cancelled, true);
  assert.equal(worker.voices[0].freed, true);
  await preflight(2);
  assert.deepEqual(checked.slice(1), ["first", "second", "third"]);
  assert.equal(worker.voices[1].freed, true);
});

test("voice inspection validates without model inference and frees only its own handle", async () => {
  const worker = await workerFixture(() => assert.fail("inspection is not synthesis"));
  await worker.request({ type: "inspectVoice", requestId: 1, voicePack: Uint8Array.of(1, 2) });
  const inspected = worker.replies.find((reply) => reply.type === "inspectVoice");
  assert.equal(inspected.ok, true);
  assert.equal(inspected.usesReference, true);
  assert.deepEqual(new Float32Array(inspected.vector), new Float32Array(1024).fill(0.25));
  assert.equal(worker.voices[0].freed, true);
  assert.equal(worker.calls, 0);
});

test("cast admission uses the loaded tokenizer for every section without decoding or reading weights", async () => {
  const worker = await workerFixture(assert.fail, { request: assert.fail });
  const check = (id, ...texts) => worker.request({ type: "checkPassageVoice", requestId: id,
    voicePack: Uint8Array.of(1), sections: texts.map(text => ({ text, language: "english" })) });
  await check(1, "first", "second");
  await check(2, "first", "oversized reference");
  const replies = worker.replies.filter(reply => reply.type === "checkPassageVoice");
  assert.equal(replies[0].ok, true);
  assert.equal(replies[1].ok, false);
  assert.match(replies[1].error, /memory budget/);
  assert.equal(worker.calls, 0);
  assert.equal(worker.voices.length, 2);
  assert.ok(worker.voices.every(voice => voice.freed));
});

test("quality synthesis fetches transcript rows, retains the complete voice through backpressure and frees it", async () => {
  const worker = await workerFixture(async (text, emit) => emit(Float32Array.of(0.25)));
  const done = worker.request({ ...request(1), voicePack: Uint8Array.of(1, 2), voiceVector: new Float32Array(1024) });
  await worker.waitFor(packetFor(1, 0));
  assert.equal(worker.voices[0].freed, false);
  worker.send(ack(1, 0));
  await done;
  assert.equal(worker.voices[0].freed, true);
  assert.equal(resultFor(worker, 1).ok, true);
  assert.equal(worker.calls, 1);
});

test("cancel during reference priming frees the quality voice and preserves the warm worker", async () => {
  const worker = await workerFixture(async (text, emit) => {
    if (text === "prime") {
      await emit(new Float32Array());
      assert.fail("reference priming should stop before generated speech");
    }
    await emit(Float32Array.of(0.25));
  });
  const done = worker.request({ ...request(1, "prime"), voicePack: Uint8Array.of(1) });
  setTimeout(() => worker.send({ type: "cancelSynthesis", requestId: 1 }), 0);
  await done;
  assert.equal(resultFor(worker, 1).cancelled, true);
  assert.equal(worker.voices[0].freed, true);
  assert.equal(worker.replies.some((reply) => reply.type === "synthesisChunk"), false);
  const next = worker.request(request(2));
  await worker.waitFor(packetFor(2, 0));
  worker.send(ack(2, 0));
  await next;
  assert.equal(resultFor(worker, 2).ok, true);
});

test("invalid or unsupported packs fail instead of silently switching to the supplied vector", async () => {
  for (const voicePacks of [true, false]) {
    const worker = await workerFixture(() => assert.fail("must not synthesize"), undefined, { voicePacks });
    await worker.request({ ...request(1), voicePack: Uint8Array.of(0), voiceVector: new Float32Array(1024) });
    assert.equal(resultFor(worker, 1).ok, false);
    assert.match(resultFor(worker, 1).error, voicePacks ? /digest/ : /does not support/);
    assert.equal(worker.calls, 0);
  }
});

test("voice handles are released on early admission refusal and buffered completion", async () => {
  const worker = await workerFixture(() => assert.fail("must use buffered synthesis"));
  await worker.request({ ...request(1, "oversized reference"), voicePack: Uint8Array.of(1) });
  assert.match(resultFor(worker, 1).error, /memory budget/);
  assert.equal(worker.voices[0].freed, true);
  assert.equal(worker.calls, 0);
  await worker.request({ ...request(2), stream: false, voicePack: Uint8Array.of(1) });
  assert.equal(resultFor(worker, 2).ok, true);
  assert.deepEqual([...new Float32Array(resultFor(worker, 2).pcm)], [0.125, -0.25]);
  assert.equal(worker.voices[1].freed, true);
});

const appSource = readFileSync(new URL("./app.js", import.meta.url), "utf8");
function section(begin, end) {
  const first = appSource.indexOf(begin), last = appSource.indexOf(end, first);
  assert.ok(first >= 0 && last > first, begin);
  return appSource.slice(first, last);
}

function pageFixture(onPacket, sampleLimit = 16, { isolated = false, shared = true } = {}) {
  const messages = [], retired = [], cancelledFlags = [];
  const worker = { postMessage(message) {
    if (message.type === "cancelSynthesis") {
      const buffer = messages.find(item => item.type === "synthesize" && item.requestId === message.requestId)?.cancelBuffer;
      if (buffer) cancelledFlags.push(Atomics.load(new Int32Array(buffer), 0));
    }
    messages.push(message);
  } };
  const evaluate = new Function("worker", "SPEECH_SAMPLE_LIMIT", "joinSpeech", "onPacket", "retired", "globalThis", "SharedArrayBuffer", `
    const pending = new Map(), CALL_CEILINGS_MS = {}, engineStreaming = true;
    let requestCounter = 0, readingController = null;
    const ui = { synthBar: { style: {} }, synthStatus: {}, dlStatus: {} };
    const recordStage = () => {}, clearStage = () => {}, retireWorker = error => retired.push(error);
    ${section("function call(", "// ── crash breadcrumbs")}
    ${section("function handleWorkerMessage(", "// A worker that dies")}
    ${section("function stopSynthesis()", "ui.stopSynthesis.addEventListener")}
    return {
      speak: () => call("synthesize", {}, [], onPacket),
      preflight: () => call("checkPassageVoice"),
      receive: receiveSynthesisChunk, reply: data => handleWorkerMessage({data}),
      stop: stopSynthesis, pending,
    };`);
  return { ...evaluate(worker, sampleLimit, joinSpeech, onPacket, retired,
    { crossOriginIsolated: isolated }, shared ? SharedArrayBuffer : undefined), messages, retired, cancelledFlags };
}

const chunk = (id, index, samples) => ({
  type: "synthesisChunk", requestId: id, packetIndex: index,
  pcm: Float32Array.from(samples).buffer, sampleRate: 24000,
});
const complete = (id, count) => ({ type: "synthesize", requestId: id, ok: true, streamed: true, packetCount: count });

test("page withholds the acknowledgement until playback accepts the packet and refuses duplicate audio", async () => {
  const ready = deferred();
  const played = [];
  const page = pageFixture(async (packet) => { played.push(packet); await ready.promise; });
  const output = page.speak();
  const receiving = page.receive(chunk(1, 0, [0.25]));
  assert.equal(page.messages.length, 1);
  ready.resolve();
  await receiving;
  assert.deepEqual(page.messages.at(-1), ack(1, 0));
  await page.receive(chunk(1, 0, [0.5]));
  assert.equal(page.messages.at(-1).ok, false);
  page.reply(complete(1, 1));
  await assert.rejects(output, /out of order/);
  assert.equal(played.length, 1);
});

test("page collects exact PCM for previews, bounds retained samples, and ignores stale utterances", async () => {
  const page = pageFixture(undefined, 3);
  const first = page.speak();
  await page.receive(chunk(1, 0, [0.25, -0.5]));
  await page.receive(chunk(1, 1, [0.125]));
  page.reply(complete(1, 2));
  assert.deepEqual([...new Float32Array((await first).pcm)], [0.25, -0.5, 0.125]);
  const second = page.speak();
  await page.receive(chunk(1, 2, [0.75]));
  await page.receive(chunk(2, 0, [0.5, 0.25]));
  await page.receive(chunk(2, 1, [0.125, -0.5]));
  assert.equal(page.messages.at(-1).ok, false);
  page.reply(complete(2, 2));
  await assert.rejects(second, /exceeds five minutes/);
});

test("page cancellation stops playback immediately and rejects a racing success without retiring the warm engine", async () => {
  const ready = deferred();
  const page = pageFixture(() => ready.promise);
  const output = page.speak();
  const receiving = page.receive(chunk(1, 0, [0.25]));
  page.stop();
  assert.deepEqual(page.messages.at(-1), { type: "cancelSynthesis", requestId: 1 });
  ready.resolve();
  await receiving;
  assert.equal(page.messages.at(-1).ok, false);
  page.reply(complete(1, 1));
  await assert.rejects(output, { name: "AbortError" });
  assert.equal(page.retired.length, 0);
  assert.equal(page.pending.size, 0);
});

test("the page cancels cast preflight and keeps its worker after a racing success", async () => {
  const page = pageFixture();
  const pending = page.preflight();
  page.stop();
  assert.deepEqual(page.messages.at(-1), { type: "cancelSynthesis", requestId: 1 });
  page.reply({ type: "checkPassageVoice", ok: true, requestId: 1 });
  await assert.rejects(pending, { name: "AbortError" });
  assert.equal(page.pending.size, 0);
  assert.equal(page.retired.length, 0);
});

test("the page gives each utterance its own shared flag and stores Stop before posting it", async () => {
  const page = pageFixture(undefined, 16, { isolated: true });
  const first = page.speak();
  const firstFlag = new Int32Array(page.messages[0].cancelBuffer);
  assert.ok(firstFlag.buffer instanceof SharedArrayBuffer);
  assert.equal(firstFlag.byteLength, 4);
  assert.equal(Atomics.load(firstFlag, 0), 0);
  page.stop();
  assert.equal(Atomics.load(firstFlag, 0), 1);
  assert.deepEqual(page.cancelledFlags, [1], "Stop is visible before its message is dispatched");
  page.reply({ type: "synthesize", requestId: 1, ok: false, cancelled: true });
  await assert.rejects(first, { name: "AbortError" });

  const second = page.speak();
  const secondFlag = new Int32Array(page.messages.at(-1).cancelBuffer);
  assert.notEqual(secondFlag.buffer, firstFlag.buffer);
  assert.equal(Atomics.load(secondFlag, 0), 0);
  Atomics.store(firstFlag, 0, 1);
  assert.equal(Atomics.load(secondFlag, 0), 0, "an old flag cannot stop a later utterance");
  await page.receive(chunk(2, 0, [0.25]));
  page.reply(complete(2, 1));
  assert.deepEqual([...new Float32Array((await second).pcm)], [0.25]);
  assert.equal(page.retired.length, 0);
});

test("pages without cross-origin isolation or shared storage keep the existing Stop protocol", async () => {
  for (const capabilities of [{ isolated: false }, { isolated: true, shared: false }]) {
    const page = pageFixture(undefined, 16, capabilities);
    const pending = page.speak();
    assert.equal(Object.hasOwn(page.messages[0], "cancelBuffer"), false);
    page.stop();
    assert.deepEqual(page.messages.at(-1), { type: "cancelSynthesis", requestId: 1 });
    page.reply({ type: "synthesize", requestId: 1, ok: false, cancelled: true });
    await assert.rejects(pending, { name: "AbortError" });
    assert.equal(page.retired.length, 0);
  }
});

test("enrollment rejects unusable audio and validates encoder output before returning a clone", async () => {
  let calls = 0;
  let vector = new Float32Array(1024).fill(0.125);
  const worker = await workerFixture(assert.fail, undefined, { encodeVoice() { calls++; return vector; } });
  let id = 0;
  const enroll = async pcm => {
    await worker.request({ type: "enroll", requestId: ++id, pcm: pcm.buffer });
    return worker.replies.find(r => r.type === "enroll" && r.requestId === id);
  };
  const length = 3 * 24000;
  for (const pcm of [new Float32Array(length - 1), new Float32Array(length),
    new Float32Array(length).fill(0.1), new Float32Array(length).fill(0.25).fill(NaN, length - 1)]) {
    const result = await enroll(pcm);
    assert.equal(result.ok, false);
    assert.equal(result.vector, undefined);
    assert.match(result.error, /3–60|No speech activity|non-finite/);
  }
  assert.equal(calls, 0, "bad references never enter the encoder");
  const quiet = Float32Array.from({ length }, (_, i) =>
    i % 12000 < 8000 ? 0.0007 * Math.sin(i * Math.PI / 20) : 0);
  const accepted = await enroll(quiet);
  assert.equal(accepted.ok, true);
  assert.deepEqual(accepted.warnings, []);
  assert.equal(new Float32Array(accepted.vector).length, 1024);
  const sourceBytes = Buffer.alloc(quiet.length * 4);
  for (let index = 0; index < quiet.length; index++) sourceBytes.writeFloatLE(quiet[index], index * 4);
  assert.equal(accepted.sourceFrames, quiet.length);
  assert.equal(accepted.sourcePcmSha256, createHash("sha256").update(sourceBytes).digest("hex"));

  const noisy = Float32Array.from({ length }, (_, i) => i % 12000 < 8000 ? 0.04 : 0.01);
  const noise = await enroll(noisy);
  assert.equal(noise.ok, true);
  assert.match(noise.warnings.join(" "), /speech-to-noise/);
  quiet.fill(1, 0, 150); // Above the native 0.1% clipping-warning threshold.
  const clipped = await enroll(quiet);
  assert.equal(clipped.ok, true);
  assert.match(clipped.warnings.join(" "), /clipped/);

  for (vector of [new Float32Array(1023), new Float32Array(1024).fill(Infinity)]) {
    const result = await enroll(quiet);
    assert.equal(result.ok, false);
    assert.match(result.error, /invalid voice vector/);
    assert.equal(result.vector, undefined);
  }
  assert.equal(calls, 5);
});

test("enrollment provenance identifies input PCM before an encoder modifies its view", async () => {
  const pcm = Float32Array.from({ length: 72001 }, (_, i) =>
    i % 12000 < 8000 ? 0.001 * Math.sin(i * Math.PI / 20) : -0);
  const bytes = Buffer.alloc(pcm.length * 4);
  for (let i = 0; i < pcm.length; i++) bytes.writeFloatLE(pcm[i], i * 4);
  const expected = createHash("sha256").update(bytes).digest("hex");
  const worker = await workerFixture(assert.fail, undefined, { encodeVoice(input) {
    input.fill(0);
    return new Float32Array(1024).fill(0.25);
  } });
  await worker.request({ type: "enroll", requestId: 91, pcm: pcm.buffer });
  const result = worker.replies.find(reply => reply.type === "enroll" && reply.requestId === 91);
  assert.equal(result.ok, true);
  assert.equal(result.sourceFrames, 72001);
  assert.equal(result.sourcePcmSha256, expected);
  assert.ok(pcm.every(value => value === 0));
});

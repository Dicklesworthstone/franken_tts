// Exercise the production worker inbox and model-load ordering with small virtual
// OPFS files and fake Wasm boundaries. No model weights or browser memory limits
// are certified here; the contract is that parked teams never enter hydration.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { CODEC_DECODER_SHAPES } from "./codec-layout.js";
import { engineSynthesisLanguages, requireSynthesisLanguage } from "./languages.js";
import { normalizeSynthesisSeed } from "./synthesis-seed.js";

const source = readFileSync(new URL("./engine-worker.js", import.meta.url), "utf8");
const executable = source
  .replace('import { engineSynthesisLanguages, requireSynthesisLanguage } from "./languages.js?v=@SITEV@";', "")
  .replace('import { CODEC_DECODER_SHAPES } from "./codec-layout.js?v=@SITEV@";', "")
  .replace('import { normalizeSynthesisSeed } from "./synthesis-seed.js?v=@SITEV@";', "")
  .replace("} = await import(PKG);", "} = dependencies;")
  .replaceAll("import.meta.url", '"https://worker.test/engine-worker.js"');
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;

function modelFiles(name, hotBytes = 4096) {
  const coldBytes = 151936 * 2048 * 2;
  const directory = new TextEncoder().encode(JSON.stringify({
    sections: [{ name: "cold", access_class: "COLD_TEXT_EMBEDDING", offset: hotBytes, length: coldBytes }],
    tensors: [{ name: "talker.model.text_embedding.weight", section: "cold", dtype: "bf16",
      shape: [151936, 2048], offset: 0, length: coldBytes }],
  }));
  const artifact = new Uint8Array(hotBytes);
  artifact.set([70, 84, 84, 83, 81, 0, 0, 0]);
  const view = new DataView(artifact.buffer);
  view.setUint32(8, 1, true);
  view.setBigUint64(12, BigInt(directory.length), true);
  artifact.set(directory, 20);
  const codecHeader = new TextEncoder().encode(JSON.stringify({
    "decoder.fixture": { dtype: "F32", shape: [1], data_offsets: [0, 4] },
  }));
  const codec = new Uint8Array(8 + codecHeader.length + 4);
  new DataView(codec.buffer).setBigUint64(0, BigInt(codecHeader.length), true);
  codec.set(codecHeader, 8);
  return {
    fttsq: { asset: `${name}.fttsq`, bytes: hotBytes + coldBytes },
    codec: { asset: `${name}.safetensors`, bytes: codec.length },
    vocab: "{}", merges: "", tokenizerConfig: "{}",
    entries: [
      [`${name}.fttsq`, { size: hotBytes + coldBytes, bytes: artifact }],
      [`${name}.safetensors`, { size: codec.length, bytes: codec }],
    ],
  };
}

async function makeWorker({ threaded = true, shared = threaded, failedWorker = 0,
  constructorFailure = 0, messageFailure = 0 } = {}) {
  const replies = [];
  const files = new Map();
  const metrics = { width: 1, staged: 0, models: [], workers: [], arms: [], reads: [], locks: 0, open: 0 };
  let constructed = 0;
  let teamInstalled = false;
  let cancelAtArm = false;
  let cancelAtRead = null;
  let requestId = 0;
  const self = {
    crossOriginIsolated: threaded,
    postMessage(message) { replies.push(message); },
  };
  const cancel = () => self.onmessage({ data: { type: "cancelModel", requestId } });
  const root = {
    async getFileHandle(name) {
      const file = files.get(name);
      if (!file) throw new DOMException("Missing fixture: " + name, "NotFoundError");
      return {
        async createSyncAccessHandle() {
          metrics.open++;
          return {
            getSize: () => file.size,
            read(view, { at }) {
              metrics.reads.push(name);
              view.fill(0);
              view.set(file.bytes.subarray(at, at + view.length));
              if (cancelAtRead === name) {
                cancelAtRead = null;
                cancel();
              }
              return view.length;
            },
            close() { metrics.open--; },
          };
        },
      };
    },
  };
  const navigator = {
    userAgent: "Chrome/contract-test", hardwareConcurrency: 4,
    storage: { getDirectory: async () => root },
    locks: {
      async request(_name, options, operation) {
        metrics.locks++;
        try { return await (operation ?? options)(); }
        finally { metrics.locks--; }
      },
    },
  };
  class KernelWorker {
    constructor() {
      constructed++;
      if (constructed === constructorFailure) throw new Error("Worker resource limit");
      metrics.workers.push(this);
    }
    postMessage({ index }) {
      if (index === messageFailure) throw new DOMException("Could not clone module", "DataCloneError");
      queueMicrotask(() => this.onmessage({ data: { ready: index !== failedWorker } }));
    }
    terminate() { this.terminated = true; }
  }
  class ModelStaging {
    constructor() {
      assert.equal(metrics.width, 1, "hydration cannot allocate into memory with a parked kernel team");
      metrics.staged++;
      this.bytes = 0;
    }
    reserve_fttsq_hot_prefix() {}
    push_fttsq(bytes) { this.bytes += bytes.length; }
    filled() { return this.bytes; }
    finish_artifact() {}
    push_codec_tensor(_name, bytes) { this.bytes += bytes.length; }
    finish_codec() {}
    free() { this.freed = true; }
  }
  class WasmEngine {
    static from_staging(staging) {
      staging.consumed = true;
      const model = new WasmEngine();
      metrics.models.push(model);
      return model;
    }
    free() { this.freed = true; }
    text_row_ids() { return []; }
    synthesize_with_text_rows() {
      assert.equal(this.freed, undefined, "the retained model must remain usable");
      return Float32Array.of(0.125);
    }
  }
  const dependencies = {
    default: async ({ memory }) => ({ memory: shared ? memory : { buffer: new ArrayBuffer(64) } }),
    WasmEngine, ModelStaging,
    presets: () => "[]", preset_vector: () => Float32Array.of(1), int8_route: () => "fixture",
    publish_team_block() {},
    arm_worker_team(width) {
      metrics.arms.push(width);
      if (width === 1) {
        assert.ok(metrics.workers.every(worker => worker.terminated), "all spawned workers must retire before serial fallback");
      } else {
        assert.equal(metrics.workers.filter(worker => !worker.terminated).length, width - 1);
      }
      // Mirror Rust's OnceLock: a previously installed team cannot be replaced.
      if (!teamInstalled) { metrics.width = width; teamInstalled = true; }
      if (cancelAtArm) { cancelAtArm = false; cancel(); }
    },
    worker_team_width: () => metrics.width,
  };
  const evaluate = new AsyncFunction(
    "dependencies", "self", "navigator", "WebAssembly", "Worker", "fetch", "console",
    "engineSynthesisLanguages", "requireSynthesisLanguage", "CODEC_DECODER_SHAPES", "normalizeSynthesisSeed",
    executable + "\nreturn data => { self.onmessage({ data }); return queue; };",
  );
  const dispatch = await evaluate(
    dependencies, self, navigator,
    { compileStreaming: async () => ({}), Memory: class { constructor() { this.buffer = new SharedArrayBuffer(64); } } },
    KernelWorker, async () => ({}), { error() {} },
    engineSynthesisLanguages, requireSynthesisLanguage, CODEC_DECODER_SHAPES, normalizeSynthesisSeed,
  );
  const request = async (data) => {
    requestId++;
    await dispatch({ ...data, requestId });
    const reply = replies.findLast(message => message.requestId === requestId && message.type === data.type);
    assert.ok(reply, "every request must receive a terminal reply");
    assert.equal(metrics.open, 0, "model file handles must be closed before replying");
    assert.equal(metrics.locks, 0, "cache ownership must be released before replying");
    return reply;
  };
  assert.equal((await request({ type: "init" })).ok, true);
  return {
    metrics, files,
    install(model) { for (const [name, file] of model.entries) files.set(name, file); },
    load(model, options = {}) {
      const { entries: _entries, ...payload } = model;
      return request({ type: "load", ...payload, ...options });
    },
    speak: () => request({ type: "synthesize", text: "A retained model still speaks." }),
    cancelAtArm() { cancelAtArm = true; },
    cancelAtRead(name) { cancelAtRead = name; },
  };
}

test("an armed threaded model requests fresh memory after preflight and remains usable", async () => {
  const worker = await makeWorker();
  const first = modelFiles("first");
  const larger = modelFiles("larger", 8192);
  worker.install(first); worker.install(larger);
  assert.equal((await worker.load(first)).threads, 3);
  const reads = worker.metrics.reads.length;
  const reply = await worker.load(larger);
  assert.equal(reply.ok, false);
  assert.equal(reply.retryFreshWorker, true);
  assert.equal(reply.previousEngineReady, true);
  assert.ok(worker.metrics.reads.slice(reads).includes(larger.codec.asset), "codec preflight must precede the handoff");
  assert.equal(worker.metrics.staged, 1);
  assert.equal(worker.metrics.models[0].freed, undefined);
  assert.equal(worker.metrics.width, 3);
  assert.equal((await worker.speak()).ok, true);

  const fresh = await makeWorker();
  fresh.install(larger);
  const retried = await fresh.load(larger);
  assert.equal(retried.ok, true);
  assert.equal(retried.threads, 3, "the fresh model must report its actual team width");
});

test("bad replacement metadata fails before a fresh-worker handoff or model disposal", async () => {
  const worker = await makeWorker();
  const first = modelFiles("first"), bad = modelFiles("bad");
  worker.install(first); worker.install(bad);
  await worker.load(first);
  worker.files.get(bad.codec.asset).bytes[8] = 0xff;
  const reply = await worker.load(bad);
  assert.equal(reply.ok, false);
  assert.equal(reply.retryFreshWorker, undefined);
  assert.equal(reply.previousEngineReady, true);
  assert.equal(worker.metrics.staged, 1);
  assert.equal((await worker.speak()).ok, true);
});

for (const [name, options] of [
  ["serial build", { threaded: false }],
  ["threaded build with unshared instantiated memory", { shared: false }],
  ["failed kernel-worker startup", { failedWorker: 2 }],
  ["a later kernel-worker constructor throwing", { constructorFailure: 2 }],
  ["a later kernel-worker initialization message throwing", { messageFailure: 2 }],
]) {
  test(`${name} replaces a model in place without requesting a new worker`, async () => {
    const worker = await makeWorker(options);
    const first = modelFiles("first"), next = modelFiles("next");
    worker.install(first); worker.install(next);
    assert.equal((await worker.load(first)).threads, 1);
    const reply = await worker.load(next);
    assert.equal(reply.ok, true);
    assert.equal(reply.threads, 1);
    assert.equal(reply.retryFreshWorker, undefined);
    assert.equal(worker.metrics.staged, 2);
    assert.equal(worker.metrics.models[0].freed, true);
    assert.equal((await worker.speak()).ok, true);
    if (options.failedWorker || options.constructorFailure || options.messageFailure) {
      assert.ok(worker.metrics.workers.length > 0, "a failure must exercise cleanup of an earlier worker");
      assert.ok(worker.metrics.workers.every(worker => worker.terminated));
      assert.deepEqual(worker.metrics.arms, [1], "a failed startup must never arm a partial team");
    }
  });
}

test("cancellation after arming retains the fresh-memory requirement without a model", async () => {
  const worker = await makeWorker();
  const first = modelFiles("first");
  worker.install(first);
  worker.cancelAtArm();
  const stopped = await worker.load(first);
  assert.equal(stopped.cancelled, true);
  assert.equal(stopped.previousEngineReady, undefined);
  assert.equal(worker.metrics.width, 3);
  assert.equal(worker.metrics.models[0].freed, true);
  const retried = await worker.load(first);
  assert.equal(retried.retryFreshWorker, true);
  assert.equal(retried.previousEngineReady, undefined);
  assert.equal(worker.metrics.staged, 1);
});

test("a requested engine-route reset waits for preflight and preserves the serial model", async () => {
  const worker = await makeWorker({ threaded: false });
  const first = modelFiles("first"), next = modelFiles("next");
  worker.install(first); worker.install(next);
  await worker.load(first);
  const reply = await worker.load(next, { freshWorker: true });
  assert.equal(reply.retryFreshWorker, true);
  assert.equal(reply.previousEngineReady, true);
  assert.equal(worker.metrics.staged, 1);
  assert.equal((await worker.speak()).ok, true);
});

test("cancellation during replacement preflight preserves the model without a handoff", async () => {
  const worker = await makeWorker();
  const first = modelFiles("first"), next = modelFiles("next");
  worker.install(first); worker.install(next);
  await worker.load(first);
  worker.cancelAtRead(next.codec.asset);
  const reply = await worker.load(next);
  assert.equal(reply.cancelled, true);
  assert.equal(reply.retryFreshWorker, undefined);
  assert.equal(reply.previousEngineReady, true);
  assert.equal(worker.metrics.staged, 1);
  assert.equal((await worker.speak()).ok, true);
});

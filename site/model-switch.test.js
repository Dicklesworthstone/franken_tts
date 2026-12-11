// Execute the production page's model-loading and worker-reply paths with a
// controlled Worker transport. No model weights, Wasm, audio or device claims.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = readFileSync(new URL("./app.js", import.meta.url), "utf8");
function productionFunction(name) {
  const match = new RegExp(`^(?:async )?function ${name}\\(`, "m").exec(source);
  assert.ok(match, `production function ${name} exists`);
  const end = source.indexOf("\n}", match.index);
  assert.notEqual(end, -1, `production function ${name} has its closing brace`);
  return source.slice(match.index, end + 2);
}

const functions = [
  "engineOccupied", "call", "handleWorkerMessage", "retireWorker", "initializeWorker",
  "stopModelLoading", "checkModelLoading", "readyLocalModel", "modelLoadingFailed",
  "getModelFiles", "hydrateModel", "loadLocalModel", "loadFromStore", "downloadAndLoadModel",
].map(productionFunction).join("\n");

const files = Object.freeze({
  fttsq: Object.freeze({ asset: "new.fttsq", bytes: 128, file: new Blob(["artifact snapshot"]) }),
  codec: Object.freeze({ asset: "codec.safetensors", bytes: 64, file: new Blob(["codec snapshot"]) }),
  vocab: "original vocabulary", merges: "original merges", tokenizerConfig: "original configuration",
});

function element() {
  const classes = new Set();
  return {
    textContent: "", disabled: false, style: { width: "100%" },
    classList: {
      add(name) { classes.add(name); },
      remove(name) { classes.delete(name); },
      contains(name) { return classes.has(name); },
      toggle(name, enabled) { if (enabled) classes.add(name); else classes.delete(name); },
    },
  };
}

async function page(t, { mode = null, search = "", warm = true, respond } = {}) {
  const workers = [], messages = [], errors = [], revoked = [], sourceReads = [];
  const oldSource = { name: "my-local-model" };
  const previousReading = { from: { sections: 1 } };
  const previousPreview = { url: "blob:previous-voice-preview" };
  let nextWorker = 0;
  class Worker {
    constructor(url) {
      this.id = ++nextWorker;
      this.url = url;
      this.terminated = false;
      workers.push(this);
    }
    terminate() { this.terminated = true; }
    postMessage(data) {
      messages.push({ worker: this, data });
      const reply = (result) => {
        this.onmessage?.({ data: { type: data.type, requestId: data.requestId, ...result } });
      };
      queueMicrotask(() => {
        if (data.type === "init") {
          reply({ ok: true, streaming: true, route: "fixture-route", languages: ["english"] });
        } else if (data.type === "cancelModel") {
          const request = messages.find(entry => entry.worker === this && entry.data.requestId === data.requestId &&
            ["download", "cachedModel", "load"].includes(entry.data.type));
          assert.ok(request, "Stop targets a pending model operation");
          this.onmessage?.({ data: {
            type: request.data.type, requestId: data.requestId, ok: false, cancelled: true,
            error: "Model loading stopped.", ...(request.data.type === "load" ? { previousEngineReady: true } : {}),
          } });
        } else {
          Promise.resolve().then(() => respond?.({ worker: this, data, reply, messages })).catch((error) => {
            reply({ ok: false, error: String(error) });
          });
        }
      });
    }
  }
  const ui = new Proxy({}, {
    get(target, key) { return target[key] ??= element(); },
  });
  class PageURL extends URL {
    static revokeObjectURL(url) { revoked.push(url); }
  }
  const evaluate = new Function("Worker", "ui", "location", "URL", "errors", "oldSource",
    "previousReading", "previousPreview", "sourceReads", "files", `
    let worker = null, workerInitialization = null, workerSerialMode = null;
    let engineReady = false, engineStreaming = false, engineBusy = false, modelLoading = false;
    let modelLoadCancelled = false, resumeModelLoad = null, localVerification = null, loadingLocal = false;
    let activeLocalModel = null, lastModelSource = null, localCandidate = null, sharedLocalSource = false;
    let cacheClearing = false, voiceExportBusy = false, recordingState = "idle", unfinishedReading = previousReading;
    let clonedPreview = previousPreview, engineThreads = 6, engineRoute = "fixture-route";
    let hydrateTotalBytes = 0, requestCounter = 0;
    const pending = new Map();
    const CALL_CEILINGS_MS = { init: 120000, load: 120000 };
    const gigabytes = (bytes) => String(bytes / 1024 ** 3);
    function updateEngineControls() { ui.speak.disabled = !engineReady || engineOccupied(); }
    function updateLanguageChoices() {}
    function recordStage() {}
    function clearStage() {}
    function showError(error) { errors.push(error); }
    function clearError() {}
    function releasePageMemoryForEngine() {}
    async function readLocalModel(selection, signal) {
      signal.throwIfAborted(); sourceReads.push(selection); return files;
    }
    ${functions}
    return {
      async warm(mode) {
        await initializeWorker(mode === "q8-compatibility");
        engineReady = true;
        activeLocalModel = lastModelSource = localCandidate = oldSource;
        sharedLocalSource = true;
        ui.loadModel.textContent = "Use standard model…";
        ui.dlStatus.textContent = "Model loaded - 6 kernel threads. Ready to speak.";
      },
      download: downloadAndLoadModel, cached: loadFromStore, local: loadLocalModel, stop: stopModelLoading,
      state() { return {
        worker, workerSerialMode, engineReady, engineStreaming, engineThreads, engineRoute,
        modelLoading, activeLocalModel, lastModelSource, localCandidate, sharedLocalSource,
        unfinishedReading, clonedPreview, resumeModelLoad, pending: pending.size,
      }; },
      close() { retireWorker(new Error("test completed")); },
    };
  `);
  const api = evaluate(Worker, ui, { search }, PageURL, errors, oldSource,
    previousReading, previousPreview, sourceReads, files);
  if (warm) await api.warm(mode);
  t.after(() => api.close());
  return { api, ui, workers, messages, errors, revoked, oldSource, previousReading, previousPreview, sourceReads };
}

async function until(predicate) {
  for (let turn = 0; turn < 100; turn++) {
    if (predicate()) return;
    await new Promise(resolve => setImmediate(resolve));
  }
  assert.fail("expected model transition did not occur");
}

function assertWarm(p, originalWorker) {
  const state = p.api.state();
  assert.equal(state.worker, originalWorker);
  assert.equal(originalWorker.terminated, false);
  assert.equal(state.engineReady, true);
  assert.equal(state.activeLocalModel, p.oldSource);
  assert.equal(state.lastModelSource, p.oldSource);
  assert.equal(state.localCandidate, p.oldSource);
  assert.equal(state.sharedLocalSource, true);
  assert.equal(state.unfinishedReading, p.previousReading);
  assert.equal(state.clonedPreview, p.previousPreview);
  assert.equal(state.engineThreads, 6);
  assert.equal(state.engineRoute, "fixture-route");
  assert.deepEqual(p.revoked, []);
}

test("a failed standard download keeps the local engine, cold source and saved reading", async (t) => {
  let fail;
  const p = await page(t, { mode: "q8-compatibility", respond({ data, reply }) {
    assert.equal(data.type, "download");
    fail = () => reply({ ok: false, error: "network unavailable" });
  } });
  const oldWorker = p.api.state().worker;
  const running = p.api.download();
  await until(() => fail);
  assertWarm(p, oldWorker);
  assert.equal(p.api.state().modelLoading, true);
  assert.equal(p.ui.speak.disabled, true, "retained engine is not used concurrently with loading");
  fail();
  await running;
  assertWarm(p, oldWorker);
  assert.equal(p.api.state().workerSerialMode, "q8-compatibility");
  assert.equal(p.ui.speak.disabled, false);
  assert.equal(p.ui.dlBar.style.width, "100%");
  assert.match(p.ui.dlStatus.textContent, /still ready to speak/);
  assert.match(p.errors[0].message, /network unavailable/);
  assert.equal(p.workers.length, 1);
});

test("Stop during download retains the warm local engine and offers a resumable switch", async (t) => {
  const p = await page(t, { respond() {} });
  const oldWorker = p.api.state().worker;
  const running = p.api.download();
  await until(() => p.messages.some(({ data }) => data.type === "download"));
  p.api.stop();
  await running;
  assertWarm(p, oldWorker);
  assert.equal(p.api.state().resumeModelLoad, p.api.download);
  assert.equal(p.api.state().pending, 0);
  assert.equal(p.ui.loadModel.textContent, "Resume switch to standard model");
  assert.match(p.ui.dlStatus.textContent, /Model switch stopped/);
  assert.deepEqual(p.errors, []);
});

test("cache verification failures preserve local readiness without starting hydration", async (t) => {
  const p = await page(t, { respond({ data, reply }) {
    assert.equal(data.type, "cachedModel");
    reply({ ok: false, error: "Cached model needs repair" });
  } });
  const oldWorker = p.api.state().worker;
  await p.api.cached();
  assertWarm(p, oldWorker);
  assert.equal(p.messages.filter(({ data }) => data.type === "load").length, 0);
  assert.match(p.errors[0].message, /needs repair/);
});

test("replacement preflight failure keeps a serial Q8 local model instead of resetting it early", async (t) => {
  const p = await page(t, { mode: "q8-compatibility", respond({ data, reply }) {
    if (data.type === "download") reply({ ok: true, files });
    else {
      assert.equal(data.freshWorker, true, "standard route is requested after preflight");
      reply({ ok: false, previousEngineReady: true, error: "invalid decoder inventory" });
    }
  } });
  const oldWorker = p.api.state().worker;
  await p.api.download();
  assertWarm(p, oldWorker);
  assert.equal(p.api.state().workerSerialMode, "q8-compatibility");
  assert.match(p.errors[0].message, /decoder inventory/);
});

test("Stop during replacement preflight preserves the previous engine when the worker confirms it", async (t) => {
  const p = await page(t, { respond({ data, reply }) {
    if (data.type === "download") reply({ ok: true, files });
  } });
  const oldWorker = p.api.state().worker;
  const running = p.api.download();
  await until(() => p.messages.some(({ data }) => data.type === "load"));
  p.api.stop();
  await running;
  assertWarm(p, oldWorker);
  assert.deepEqual(p.errors, []);
});

test("a verified fresh-worker handoff restores the standard route and reuses the exact selected data", async (t) => {
  let loads = 0;
  const p = await page(t, { mode: "q8-compatibility", respond({ data, reply }) {
    if (data.type === "download") reply({ ok: true, files });
    else if (++loads === 1) reply({ ok: false, previousEngineReady: true, retryFreshWorker: true, error: "fresh memory required" });
    else reply({ ok: true, threads: 6 });
  } });
  const oldWorker = p.api.state().worker;
  await p.api.download();
  const attempts = p.messages.filter(({ data }) => data.type === "load");
  assert.equal(attempts.length, 2);
  assert.equal(oldWorker.terminated, true);
  assert.equal(p.workers.length, 2);
  assert.equal(attempts[0].data.freshWorker, true);
  assert.equal(attempts[1].data.freshWorker, false);
  for (const { data } of attempts) {
    for (const key of ["fttsq", "codec", "vocab", "merges", "tokenizerConfig"]) assert.equal(data[key], files[key]);
  }
  const state = p.api.state();
  assert.equal(state.workerSerialMode, null);
  assert.equal(state.engineReady, true);
  assert.equal(state.activeLocalModel, null);
  assert.equal(state.lastModelSource, null);
  assert.equal(state.localCandidate, null);
  assert.equal(state.sharedLocalSource, false);
  assert.equal(state.unfinishedReading, null);
  assert.deepEqual(p.revoked, [p.previousPreview.url]);
  assert.equal(p.messages.filter(({ data }) => data.type === "download").length, 1);
  assert.deepEqual(p.errors, []);
});

test("requested serial mode survives a fresh-worker handoff", async (t) => {
  let loads = 0;
  const p = await page(t, { search: "?serial=1", respond({ data, reply }) {
    if (data.type === "download") reply({ ok: true, files });
    else if (++loads === 1) reply({ ok: false, retryFreshWorker: true, previousEngineReady: true, error: "fresh memory required" });
    else reply({ ok: true, threads: 1 });
  } });
  await p.api.download();
  assert.equal(p.api.state().workerSerialMode, "requested");
  assert.equal(p.api.state().engineThreads, 1);
  assert.ok(p.workers.every(worker => worker.url.endsWith("&serial=1")));
});

test("threaded local replacement and its Q8 fallback each retry at most once with one file selection", async (t) => {
  let loads = 0;
  const p = await page(t, { respond({ reply }) {
    loads++;
    if (loads === 1) reply({ ok: false, retryFreshWorker: true, previousEngineReady: true, error: "parked kernel team" });
    else if (loads === 2) reply({ ok: false, retrySerialQ8: true, error: "cold text embedding must be bf16 to be supplied row-wise: Q8" });
    else reply({ ok: true, threads: 1 });
  } });
  const selection = { name: "next-local-model" };
  await p.api.local(selection);
  assert.equal(loads, 3);
  assert.deepEqual(p.sourceReads, [selection]);
  assert.equal(p.api.state().activeLocalModel, selection);
  assert.equal(p.api.state().workerSerialMode, "q8-compatibility");
  assert.equal(p.api.state().engineReady, true);
  assert.equal(p.workers.length, 3);
  for (const { data } of p.messages.filter(({ data }) => data.type === "load")) {
    for (const key of ["fttsq", "codec", "vocab", "merges", "tokenizerConfig"]) assert.equal(data[key], files[key]);
  }
  assert.deepEqual(p.errors, []);
});

test("fresh-worker requests without a surviving old engine are forwarded and cannot restart forever", async (t) => {
  let loads = 0;
  const p = await page(t, { warm: false, respond({ data, reply }) {
    if (data.type === "download") reply({ ok: true, files });
    else {
      loads++;
      reply({ ok: false, retryFreshWorker: true, error: "parked kernel team after failed load" });
    }
  } });
  await p.api.download();
  assert.equal(loads, 2);
  assert.equal(p.workers.length, 2);
  assert.equal(p.api.state().engineReady, false);
  assert.equal(p.api.state().worker, null);
  assert.equal(p.errors.length, 1);
});

test("a post-replacement failure never revives stale local readiness", async (t) => {
  const p = await page(t, { respond({ data, reply }) {
    if (data.type === "download") reply({ ok: true, files });
    else reply({ ok: false, error: "hydration failed after replacing the previous engine" });
  } });
  const oldWorker = p.api.state().worker;
  await p.api.download();
  assert.equal(oldWorker.terminated, true);
  assert.equal(p.api.state().worker, null);
  assert.equal(p.api.state().engineReady, false);
  assert.equal(p.api.state().activeLocalModel, null);
  assert.equal(p.ui.speak.disabled, true);
  assert.match(p.errors[0].message, /hydration failed/);
});

test("cancelled preflight handoffs cannot trigger a fresh-worker retry", async (t) => {
  let finish;
  const p = await page(t, { respond({ data, reply }) {
    if (data.type === "download") reply({ ok: true, files });
    else finish = () => reply({ ok: false, cancelled: true, previousEngineReady: true,
      retryFreshWorker: true, error: "stopped at handoff" });
  } });
  const oldWorker = p.api.state().worker;
  const running = p.api.download();
  await until(() => finish);
  finish();
  await running;
  assertWarm(p, oldWorker);
  assert.equal(p.workers.length, 1);
  assert.deepEqual(p.errors, []);
});

test("Stop wins a fresh-worker handoff already posted by the worker", async (t) => {
  let handoff;
  const p = await page(t, { respond({ data, reply }) {
    if (data.type === "download") reply({ ok: true, files });
    else handoff = () => reply({ ok: false, previousEngineReady: true,
      retryFreshWorker: true, error: "fresh memory required" });
  } });
  const oldWorker = p.api.state().worker;
  const running = p.api.download();
  await until(() => handoff);
  p.api.stop();
  // Deliver the pre-cancellation reply before the queued cancellation receipt.
  handoff();
  await running;
  assertWarm(p, oldWorker);
  assert.equal(p.workers.length, 1);
  assert.equal(p.api.state().resumeModelLoad, p.api.download);
  assert.match(p.ui.loadModel.textContent, /Resume switch to standard model/);
  assert.match(p.ui.dlStatus.textContent, /Model switch stopped/);
  assert.deepEqual(p.errors, []);
});

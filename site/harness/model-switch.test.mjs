// Run the real page, engine worker, kernel workers and their message protocol in
// Chromium. Only the model acquisition/hash and Wasm boundaries are fixtures.
// Sparse local Files exercise snapshot ownership without real model weights;
// this does not certify synthesis quality, Wasm memory growth or device limits.
import assert from "node:assert/strict";
import { closeSync, mkdtempSync, mkdirSync, openSync, ftruncateSync, writeSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { serve } from "./serve.mjs";

const coldBytes = 151936 * 2048 * 2;
function model(name, hotBytes, marker) {
  const directory = Buffer.from(JSON.stringify({
    sections: [{ name: "cold", access_class: "COLD_TEXT_EMBEDDING", offset: hotBytes,
      length: coldBytes, sha256: "0".repeat(64) }],
    tensors: [{ name: "talker.model.text_embedding.weight", section: "cold", dtype: "bf16",
      shape: [151936, 2048], offset: 0, length: coldBytes }],
  }));
  const artifact = Buffer.alloc(hotBytes + 1);
  artifact.set([70, 84, 84, 83, 81, 0, 0, 0]);
  artifact.writeUInt32LE(1, 8);
  artifact.writeBigUInt64LE(BigInt(directory.length), 12);
  artifact.set(directory, 20);
  artifact[hotBytes - 1] = marker;
  artifact[hotBytes] = marker;
  const header = Buffer.from(JSON.stringify({
    "decoder.fixture": { dtype: "F32", shape: [1], data_offsets: [0, 4] },
  }));
  const codec = Buffer.alloc(8 + header.length + 4);
  codec.writeBigUInt64LE(BigInt(header.length));
  codec.set(header, 8);
  return {
    fttsq: { asset: `${name}.fttsq`, bytes: hotBytes + coldBytes },
    codec: { asset: `${name}.safetensors`, bytes: codec.length },
    vocab: "{}", merges: "", tokenizerConfig: "{}",
    entries: [
      [`${name}.fttsq`, { size: hotBytes + coldBytes, bytes: [...artifact] }],
      [`${name}.safetensors`, { size: codec.length, bytes: [...codec] }],
    ],
  };
}
const local = model("local", 4096, 11);
const standard = model("standard", 8192, 22);
const payload = ({ entries: _entries, ...files }) => files;
const fixtureDir = mkdtempSync(path.join(os.tmpdir(), "ftts-model-switch-"));
const localDir = path.join(fixtureDir, "fixture-local");
mkdirSync(localDir);
for (const [name, entry] of local.entries) {
  const fd = openSync(path.join(localDir, name), "w");
  try {
    writeSync(fd, Buffer.from(entry.bytes));
    ftruncateSync(fd, entry.size);
  } finally { closeSync(fd); }
}

const wasmFixture = `
  let memory, width = 1, installed = false;
  // This module is evaluated inside the actual engine worker before startTeam.
  // Fix its CPU count so a one-core test runner still exercises parked workers;
  // changing only the page's Navigator would leave WorkerNavigator unchanged.
  Object.defineProperty(navigator, "hardwareConcurrency", { value: 4 });
  const files = new Map(${JSON.stringify(standard.entries)});
  const root = {
    async getFileHandle(name) {
      const file = files.get(name);
      if (!file) throw Error("Unexpected OPFS source: " + name);
      return { async createSyncAccessHandle() {
        return {
          getSize: () => file.size,
          read(view, { at }) {
            view.fill(0);
            view.set(file.bytes.slice(at, at + view.length));
            return view.length;
          },
          close() {},
        };
      } };
    },
  };
  Object.defineProperty(navigator.storage, "getDirectory", { value: async () => root });
  export default async function init(options) {
    memory = options.memory ?? new WebAssembly.Memory({ initial: 1 });
    return { memory };
  }
  export function initSync(options) { memory = options.memory; return { memory }; }
  export function publish_team_block() {}
  export function arm_worker_team(next) {
    if (!installed) { width = next; installed = true; }
  }
  export function worker_team_width() { return width; }
  export function worker_loop_entry() {
    Atomics.wait(new Int32Array(memory.buffer), 0, 0);
  }
  export const presets = () => "[]";
  export const preset_vector = () => Float32Array.of(1);
  export const int8_route = () => "browser-fixture";
  export const synthesis_languages = () => '["english"]';
  export class ModelStaging {
    constructor() {
      if (width > 1) throw Error("Hydration entered memory with a parked team");
      this.bytes = 0;
    }
    reserve_fttsq_hot_prefix() {}
    push_fttsq(bytes) { this.marker = bytes.at(-1); this.bytes += bytes.length; }
    filled() { return this.bytes; }
    finish_artifact() {}
    push_codec_tensor(_name, bytes) { this.bytes += bytes.length; }
    finish_codec() {}
    free() { this.freed = true; }
  }
  export class WasmEngine {
    static from_staging(staging) {
      const engine = new WasmEngine();
      engine.marker = staging.marker;
      return engine;
    }
    free() { this.freed = true; }
    text_row_ids() { return [0]; }
    synthesize_with_text_rows(_text, _voice, _seed, _frames, rows) {
      if (this.freed) throw Error("The page reused a retired engine");
      if (rows.length !== 4096 || rows[0] !== this.marker) throw Error("Cold row source changed");
      return Float32Array.of(this.marker / 100, -this.marker / 100);
    }
  }
`;
const localFixture = `
  const model = ${JSON.stringify(payload(local))};
  export function selectLocalModelFiles(files) {
    const entries = [...files];
    const fttsq = entries.find(file => file.name === model.fttsq.asset);
    const codec = entries.find(file => file.name === model.codec.asset);
    if (!fttsq || !codec) throw Error("Missing fixture selection");
    return { name: "fixture-local", fttsq, codec };
  }
  export async function readLocalModel(selection, signal) {
    signal.throwIfAborted();
    return { ...model,
      fttsq: { ...model.fttsq, file: selection.fttsq },
      codec: { ...model.codec, file: selection.codec },
    };
  }
`;
const loaderFixture = `
  export const cachedBytes = async () => 0;
  export const clearCache = async () => {};
  export async function ensureModel(progress, { signal }) {
    const { mode } = await (await fetch("/__model-switch-mode", { signal })).json();
    signal.throwIfAborted();
    progress({ phase: "fixture download", bytesDone: 1, bytesTotal: 2 });
    if (mode === "fail") throw Error("Fixture replacement download failed");
    if (mode === "wait") {
      await new Promise((resolve, reject) => {
        signal.addEventListener("abort", () => reject(signal.reason), { once: true });
        if (signal.aborted) reject(signal.reason);
      });
    }
    return ${JSON.stringify(payload(standard))};
  }
`;
const siteDir = fileURLToPath(new URL("../", import.meta.url));
const { server, port } = await serve({ siteDir, modelFiles: {} });
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
try {
  for (const serial of [false, true]) {
    const context = await browser.newContext();
    const page = await context.newPage();
    const pageErrors = [];
    page.on("pageerror", error => pageErrors.push(error.message));
    let mode = "fail";
    let downloads = 0;
    const packages = [];
    await context.route("**/__model-switch-mode", route => {
      downloads++;
      return route.fulfill({ contentType: "application/json", body: JSON.stringify({ mode }) });
    });
    await context.route("**/loader.js*", route => route.fulfill({ contentType: "text/javascript", body: loaderFixture }));
    await context.route("**/local-model.js*", route => route.fulfill({ contentType: "text/javascript", body: localFixture }));
    await context.route("**/sha256.js*", route => route.fulfill({ contentType: "text/javascript", body: `
      export async function digestBlob(blob) {
        if (blob.size !== ${coldBytes}) throw Error("Unexpected hash boundary");
        return "0".repeat(64);
      }
    ` }));
    await context.route(/\/pkg(?:-serial)?\/ftts_wasm\.js/, route => {
      packages.push(new URL(route.request().url()).pathname);
      return route.fulfill({ contentType: "text/javascript", body: wasmFixture });
    });
    await context.route(/\/pkg(?:-serial)?\/ftts_wasm_bg\.wasm/, route => route.fulfill({
      contentType: "application/wasm", body: Buffer.from([0, 97, 115, 109, 1, 0, 0, 0]),
    }));
    await page.addInitScript(() => {
      const OriginalWorker = window.Worker;
      window.__modelWorkers = [];
      window.Worker = class extends OriginalWorker {
        constructor(url, options) {
          super(url, options);
          if (!String(url).includes("engine-worker.js")) return;
          const record = { url: String(url), requests: [], replies: [], terminated: false };
          this.record = record;
          window.__modelWorkers.push(record);
          this.addEventListener("message", ({ data }) => {
            if (["load", "download", "init"].includes(data.type)) record.replies.push({
              type: data.type, ok: data.ok, cancelled: data.cancelled, threads: data.threads,
              retryFreshWorker: data.retryFreshWorker, previousEngineReady: data.previousEngineReady,
            });
          });
        }
        postMessage(data, ...rest) {
          this.record?.requests.push({ type: data.type, fttsq: data.fttsq?.asset,
            codec: data.codec?.asset, freshWorker: data.freshWorker });
          return super.postMessage(data, ...rest);
        }
        terminate() {
          if (this.record) this.record.terminated = true;
          return super.terminate();
        }
      };
    });
    await page.goto(`http://127.0.0.1:${port}/${serial ? "?serial=1" : ""}#v=1&model=local`);
    await page.waitForFunction(() => document.getElementById("dl-status").textContent.includes("Choose the matching local"));
    assert.equal(await page.evaluate(() => crossOriginIsolated), true);
    await page.locator("#model-folder").setInputFiles(localDir);
    await ready();
    assert.match(await page.locator("#local-model-status").textContent(), /Using local model · fixture-local/);
    assert.equal(await page.locator("#load-model").textContent(), "Use standard model…");
    await synthesize(0.11);
    const firstPlayback = await page.locator("#player").getAttribute("src");

    // Download failure leaves both the working engine and its local row source.
    await switchStandard();
    await page.waitForFunction(() => document.getElementById("error").textContent.includes("Fixture replacement download failed"));
    await ready();
    assert.match(await page.locator("#local-model-status").textContent(), /fixture-local/);
    assert.match(await page.locator("#dl-status").textContent(), /still ready/);
    assert.equal(await page.locator("#player").getAttribute("src"), firstPlayback);
    assert.equal(await page.evaluate(() => window.__modelWorkers.length), 1);
    await synthesize(0.11);

    // Stop travels through the real worker's cancellation inbox and AbortSignal.
    mode = "wait";
    await switchStandard();
    await page.waitForFunction(() => document.getElementById("dl-status").textContent.includes("fixture download"));
    assert.equal(await page.locator("#speak").isDisabled(), true);
    await page.locator("#cancel-model-load").click();
    await ready();
    assert.match(await page.locator("#load-model").textContent(), /Resume switch to standard model/);
    assert.match(await page.locator("#dl-status").textContent(), /Model switch stopped/);
    assert.match(await page.locator("#local-model-status").textContent(), /fixture-local/);
    assert.equal(await page.locator("#error").isVisible(), false);
    assert.equal(await page.evaluate(() => window.__modelWorkers.length), 1);
    await synthesize(0.11);

    // Resume downloads once; the real worker requests a fresh lifetime only
    // after validating the replacement, then the page reuses its exact metadata.
    mode = "success";
    await page.locator("#load-model").click();
    await ready();
    assert.equal(await page.locator("#local-model-status").textContent(), "");
    assert.equal(await page.locator("#load-model").isVisible(), false);
    assert.equal(await page.locator("#cancel-model-load").isVisible(), false);
    assert.equal(await page.locator("#choose-local-model").isEnabled(), true);
    assert.equal(await page.locator("#error").isVisible(), false);
    const workers = await page.evaluate(() => window.__modelWorkers);
    assert.equal(downloads, 3, "fresh-worker retry must not download again");
    const attempts = workers.flatMap(worker => worker.requests.filter(request => request.type === "load"));
    assert.deepEqual(attempts.map(request => request.fttsq), serial
      ? [local.fttsq.asset, standard.fttsq.asset]
      : [local.fttsq.asset, standard.fttsq.asset, standard.fttsq.asset]);
    if (serial) {
      assert.equal(workers.length, 1, "an explicitly serial engine can safely replace in place");
      assert.ok(workers.every(worker => new URL(worker.url, page.url()).searchParams.get("serial") === "1"));
      assert.ok(packages.every(name => name.startsWith("/pkg-serial/")));
      assert.match(await page.locator("#dl-status").textContent(), /Serial engine requested/);
    } else {
      assert.equal(workers.length, 2, "a parked team needs exactly one fresh engine");
      assert.equal(workers[0].terminated, true);
      assert.equal(workers[1].terminated, false);
      assert.equal(workers[0].replies.filter(reply => reply.retryFreshWorker).length, 1);
      assert.equal(workers[0].replies.find(reply => reply.retryFreshWorker).previousEngineReady, true);
      assert.ok(workers[1].replies.some(reply => reply.type === "load" && reply.ok && reply.threads > 1));
      assert.deepEqual(attempts[1], attempts[2], "handoff must reuse the selected model metadata");
    }
    await synthesize(0.22);
    assert.deepEqual(pageErrors, []);
    console.log(`ok: ${serial ? "requested serial" : "threaded"} local-to-standard failure, Stop/resume, cold source and replacement lifecycle`);
    await context.close();

    async function ready() {
      await page.waitForFunction(() => !document.getElementById("speak").disabled);
    }
    async function switchStandard() {
      await page.locator("#load-model").click();
      await page.locator("#consent-yes").click();
    }
    async function synthesize(expected) {
      const previous = await page.locator("#player").getAttribute("src");
      await page.locator("#text").fill("A retained model still has its original cold rows.");
      await page.locator("#speak").click();
      await page.waitForFunction(before => {
        const player = document.getElementById("player");
        return player.getAttribute("src") && player.getAttribute("src") !== before;
      }, previous);
      assert.ok(Math.abs(await page.evaluate(() => window.__fttsLastPcm[0]) - expected) < 1e-6);
      await ready();
    }
  }
} finally {
  await browser.close();
  server.close();
}

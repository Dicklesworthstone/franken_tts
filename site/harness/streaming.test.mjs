// Real page, Worker, OPFS and WebAudio. Only checkpoint construction and neural
// inference are replaced with deterministic packets, so this needs no model.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { serve } from "./serve.mjs";

const siteDir = fileURLToPath(new URL("../", import.meta.url));
const original = readFileSync(new URL("../engine-worker.js", import.meta.url), "utf8");
const bindings = `} = {
  default: async () => ({memory: new WebAssembly.Memory({initial: 1})}),
  presets: () => "[]", preset_vector: () => new Float32Array(1024),
  int8_route: () => "test", synthesis_languages: () => '["english"]',
  WasmEngine: class {
    set_cancellation_probe(probe) { this.shouldCancel = probe; }
    text_row_ids() { return [0]; }
    async synthesize_stream(text, voice, seed, cap, rows, packetFrames, language, emit) {
      stage("fixture-start-" + text);
      if (text === "blocked-prefill" || text === "blocked-frame") {
        if (typeof this.shouldCancel !== "function") throw new Error("shared cancellation probe was not installed");
        if (text === "blocked-frame") await emit(new Float32Array(1920).fill(0.25));
        const parked = new Int32Array(new SharedArrayBuffer(4));
        const deadline = performance.now() + 8000;
        stage("fixture-blocked-" + text);
        // No task turn or Promise await here: cancelSynthesis cannot be
        // dispatched until the page's atomic flag interrupts this operation.
        while (!this.shouldCancel()) {
          if (performance.now() > deadline) throw new Error("synchronous Stop was not observed");
          Atomics.wait(parked, 0, 0, 1);
        }
        stage("fixture-stopped-" + text);
        throw new Error("guarded generation interrupted");
      }
      const cancelledByTest = text.startsWith("cancel");
      for (let i = 0; i < (cancelledByTest ? 2 : 3); i++) {
        await emit(new Float32Array());
        await emit(new Float32Array(1920).fill((i % 3 + 1) / 8));
        if (["fail-live", "fail-buffered", "read fail."].includes(text)) throw new Error("fixture synthesis failed");
      }
      stage("fixture-ready-" + text);
      // Keep the requested cancellation race open until the actual Stop control
      // arrives, without accumulating fake PCM or depending on browser speed.
      while (cancelledByTest) await emit(new Float32Array());
      stage("fixture-complete-" + text);
    }
  }
};`;
const messageHandler = "async function handleMessage({ data }, speechSignal) {";
const modelBoundary = `${messageHandler}
  if (data.type === "download") {
    reply("download", {ok: true, requestId: data.requestId, files: {fttsq: {bytes: 32}, codec: {bytes: 4}}});
    return;
  }
  if (data.type === "load") {
    const root = await navigator.storage.getDirectory();
    const handle = await root.getFileHandle("stream-fixture.bin", {create: true});
    const access = await handle.createSyncAccessHandle();
    access.write(new Uint8Array(32));
    access.close();
    coldLayout = {asset: "stream-fixture.bin", rowBase: 0, rowBytes: 4, rowCount: 8};
    engine = new WasmEngine();
    reply("load", {ok: true, requestId: data.requestId, threads: 1});
    return;
  }
`;
assert.equal(original.split("} = await import(PKG);").length, 2);
assert.equal(original.split(messageHandler).length, 2);
const workerBody = original.replace("} = await import(PKG);", bindings)
  .replace(messageHandler, modelBoundary);

const { server, port } = await serve({ siteDir, modelFiles: {} });
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
try {
  for (const userAgent of [undefined, "Mozilla/5.0 (iPhone) AppleWebKit/605.1.15 Version/18 Safari/604.1"]) {
    const context = await browser.newContext(userAgent ? { userAgent } : {});
    let workers = 0;
    await context.route("**/engine-worker.js*", async (route) => {
      workers++;
      const response = await route.fetch();
      await route.fulfill({ response, contentType: "text/javascript", body: workerBody });
    });
    await context.route("**/ftts_wasm_bg.wasm*", async (route) => {
      const response = await route.fetch();
      await route.fulfill({ response, contentType: "application/wasm", body: Buffer.from([0,97,115,109,1,0,0,0]) });
    });
    await context.addInitScript(() => {
      window.__testPlayback = [];
      window.__testElementPlayback = 0;
      const play = HTMLMediaElement.prototype.play;
      HTMLMediaElement.prototype.play = function (...args) {
        window.__testElementPlayback++;
        return play.apply(this, args);
      };
      const start = AudioBufferSourceNode.prototype.start;
      AudioBufferSourceNode.prototype.start = function (...args) {
        window.__testPlayback.push(this.buffer.length);
        return start.apply(this, args);
      };
    });
    const page = await context.newPage();
    const errors = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await page.goto(`http://127.0.0.1:${port}/`);
    await page.locator("#load-model").click();
    await page.locator("#consent-yes").click();
    try {
      await page.waitForFunction(() => !document.getElementById("speak").disabled);
    } catch (error) {
      const state = await page.evaluate(() => ({
        error: document.getElementById("error").textContent,
        status: document.getElementById("dl-status").textContent,
        stages: window.__fttsStages,
      }));
      throw new Error(JSON.stringify({ ...state, pageErrors: errors }), { cause: error });
    }
    const speak = async (text) => {
      await page.locator("#text").fill(text);
      await page.locator("#speak").click();
    };
    assert.equal(await page.locator("#play-while-generating").isChecked(), false);
    await speak("first");
    await page.waitForFunction(() => window.__fttsLastPcm?.length === 5760);
    const previous = await page.locator("#player").getAttribute("src");
    assert.equal(await page.evaluate(() => window.__testPlayback.length), 0,
      "default playback waits for the completed recording");
    for (const text of ["blocked-prefill", "blocked-frame"]) {
      const before = await page.locator("#player").getAttribute("src");
      await speak(text);
      await page.waitForFunction(text => window.__fttsStages.includes("fixture-blocked-" + text), text);
      await page.locator("#stop-synthesis").click();
      await page.waitForFunction(() => !document.getElementById("speak").disabled &&
        document.getElementById("stop-synthesis").classList.contains("hidden"), undefined, { timeout: 5000 });
      assert.equal(await page.evaluate(text => window.__fttsStages.includes("fixture-stopped-" + text), text), true);
      assert.equal(await page.locator("#load-model").isVisible(), false);
      assert.equal(workers, 1, "synchronous Stop must retain the initialized worker");
      if (text === "blocked-prefill") {
        assert.equal(await page.locator("#player").getAttribute("src"), before);
      } else {
        assert.equal(await page.evaluate(() => window.__fttsLastPcm.length), 1920);
        assert.equal(await page.evaluate(() => window.__fttsLastRecordingComplete), false);
      }
    }
    await speak("cancel-buffered");
    await page.waitForFunction(() => window.__fttsStages.includes("fixture-ready-cancel-buffered"));
    assert.equal(await page.evaluate(() => window.__testPlayback.length), 0);
    await page.locator("#stop-synthesis").click();
    await page.waitForFunction(() => !document.getElementById("speak").disabled &&
      document.getElementById("stop-synthesis").classList.contains("hidden"));
    const bufferedPartial = await page.locator("#player").getAttribute("src");
    assert.notEqual(bufferedPartial, previous);
    assert.match(await page.locator("#synth-status").textContent(), /Synthesis stopped.*0 of 1 sections generated.*Partial recording ready/);
    assert.equal(await page.evaluate(() => window.__fttsLastRecordingComplete), false);
    assert.deepEqual(await page.evaluate(() => [
      window.__fttsLastPcm.length, window.__fttsLastPcm[0], window.__fttsLastPcm[1920],
    ]), [3840, 0.125, 0.25]);
    assert.equal(await page.evaluate(() => window.__testPlayback.length), 0,
      "collecting recoverable default audio never starts WebAudio playback");
    assert.equal(await page.evaluate(() => window.__testElementPlayback), 1,
      "default Stop must not automatically replay its partial recording");
    await speak("fail-buffered");
    await page.waitForFunction(() => !document.getElementById("speak").disabled &&
      document.getElementById("error").textContent.includes("fixture synthesis failed"));
    const bufferedFailed = await page.locator("#player").getAttribute("src");
    assert.notEqual(bufferedFailed, bufferedPartial);
    assert.match(await page.locator("#synth-status").textContent(), /Synthesis interrupted.*0 of 1 sections generated.*Partial recording ready/);
    assert.equal(await page.evaluate(() => window.__fttsLastPcm.length), 1920);
    assert.equal(await page.evaluate(() => window.__fttsLastRecordingComplete), false);
    assert.equal(await page.evaluate(() => window.__testPlayback.length), 0);
    assert.equal(await page.evaluate(() => window.__testElementPlayback), 1);
    await page.locator("#play-while-generating").check();
    await speak("cancel-live");
    await page.waitForFunction(() => window.__fttsStages.includes("fixture-ready-cancel-live"));
    assert.ok(await page.evaluate(() => window.__testPlayback.length > 0));
    const playsBeforeStop = await page.evaluate(() => window.__testElementPlayback);
    assert.equal(await page.evaluate(() => window.__fttsStages.includes("fixture-complete-cancel-live")), false);
    await page.locator("#stop-synthesis").click();
    await page.waitForFunction(() => !document.getElementById("speak").disabled &&
      document.getElementById("stop-synthesis").classList.contains("hidden"));
    const interrupted = await page.locator("#player").getAttribute("src");
    assert.notEqual(interrupted, bufferedFailed);
    assert.equal(await page.locator("#load-model").isVisible(), false);
    assert.match(await page.locator("#synth-status").textContent(), /Synthesis stopped.*0 of 1 sections generated.*Partial recording ready/);
    assert.equal(await page.evaluate(() => window.__fttsLastRecordingComplete), false);
    assert.deepEqual(await page.evaluate(() => [
      window.__fttsLastPcm.length, window.__fttsLastPcm[0], window.__fttsLastPcm[1920],
    ]), [3840, 0.125, 0.25]);
    assert.equal(await page.evaluate(() => window.__testElementPlayback), playsBeforeStop,
      "recovered audio is downloadable but never automatically replayed");
    assert.equal(await page.locator("#download").isVisible(), true);
    assert.equal(await page.locator("#download-mp3").isVisible(), true);
    await speak("fail-live");
    await page.waitForFunction(() => !document.getElementById("speak").disabled &&
      document.getElementById("error").textContent.includes("fixture synthesis failed"));
    const failed = await page.locator("#player").getAttribute("src");
    assert.notEqual(failed, interrupted);
    assert.match(await page.locator("#synth-status").textContent(), /Synthesis interrupted.*0 of 1 sections generated.*Partial recording ready/);
    assert.equal(await page.evaluate(() => window.__fttsLastRecordingComplete), false);
    assert.equal(await page.evaluate(() => window.__fttsLastPcm.length), 1920);
    assert.equal(await page.evaluate(() => window.__testElementPlayback), playsBeforeStop);
    await page.locator("#play-while-generating").uncheck();
    await page.locator("#read-sections").check();
    await speak("read first. read fail.");
    await page.waitForFunction(() => !document.getElementById("speak").disabled &&
      document.getElementById("error").textContent.includes("fixture synthesis failed"));
    const readingFailed = await page.locator("#player").getAttribute("src");
    assert.notEqual(readingFailed, failed);
    assert.match(await page.locator("#synth-status").textContent(), /Synthesis interrupted.*1 of 2 sections generated.*Partial recording ready/);
    assert.equal(await page.evaluate(() => window.__fttsLastRecordingComplete), false);
    assert.deepEqual(await page.evaluate(() => [
      window.__fttsLastPcm.length, window.__fttsLastPcm[0],
      window.__fttsLastPcm[1920], window.__fttsLastPcm[3840], window.__fttsLastPcm[5760],
    ]), [7680, 0.125, 0.25, 0.375, 0.125]);
    assert.equal(await page.evaluate(() => window.__testElementPlayback), playsBeforeStop);
    await page.locator("#read-sections").uncheck();
    await page.locator("#play-while-generating").check();
    await speak("after");
    await page.waitForFunction((previous) => document.getElementById("player").src !== previous, readingFailed);
    assert.equal(await page.evaluate(() => window.__fttsLastRecordingComplete), true);
    assert.equal(workers, 1, "Stop must preserve the initialized worker and loaded model");
    const samples = await page.evaluate(() => [
      window.__fttsLastPcm.length, window.__fttsLastPcm[0],
      window.__fttsLastPcm[1920], window.__fttsLastPcm[3840],
    ]);
    assert.deepEqual(samples, [5760, 0.125, 0.25, 0.375]);
    assert.deepEqual(errors, []);
    await context.close();
  }
  console.log("ok: synchronous prefill/frame Stop, recoverable buffered/live Stop and failure, partial current reading sections, honest completion and warm engine reuse through desktop and serial browser routes");
} finally {
  await browser.close();
  server.close();
}

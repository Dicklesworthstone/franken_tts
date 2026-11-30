// Exercise the real page and worker lifecycle without model weights. The worker
// parks synchronously exactly where an in-progress Wasm call cannot process messages.
import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { serve } from "./serve.mjs";
import { PREVIEW_SENTENCE } from "../voices.js";

const siteDir = fileURLToPath(new URL("../", import.meta.url));
const { server, port } = await serve({ siteDir, modelFiles: {} });
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
try {
  const page = await browser.newPage();
  const context = page.context();
  let workers = 0;
  await context.route("**/engine-worker.js*", async (route) => {
    workers++;
    const response = await route.fetch();
    await route.fulfill({ response, contentType: "text/javascript", body: `
      let initialized = false;
      self.onmessage = ({data}) => {
        const {type, requestId} = data;
        const reply = fields => postMessage({type, requestId, ok: true, ...fields});
        if (type === "init") {
          initialized = true;
          reply({languages: ["english"]});
        } else if (!initialized) {
          throw Error("engine used before initialization");
        } else if (type === "download") {
          reply({files: {codec: {bytes: 4}, fttsq: {bytes: 4}}});
        } else if (type === "load") {
          reply({threads: 1});
        } else if (data.text === "park" || data.text === ${JSON.stringify(PREVIEW_SENTENCE)}) {
          const stage = data.text === "park" ? "parked-fixture" : "parked-clone-preview";
          postMessage({type: "stage", stage});
          Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0);
        } else if (data.text === "crash") {
          throw Error("intentional engine crash");
        } else {
          reply({pcm: Float32Array.of(0.25, -0.25).buffer, sampleRate: 24000, elapsedMs: 1});
        }
      };` });
  });
  const vector = Buffer.alloc(1024 * 4).toString("base64url");
  await page.goto(`http://127.0.0.1:${port}/#v=1&vec=${vector}`);
  async function load() {
    await page.locator("#load-model").click();
    await page.locator("#consent-yes").click();
    await page.waitForFunction(() => !document.getElementById("speak").disabled);
  }
  async function speak(text) {
    await page.locator("#text").fill(text);
    await page.locator("#speak").click();
  }
  await load();
  await speak("first");
  await page.waitForFunction(() => window.__fttsLastPcm?.length === 2);
  const playback = await page.locator("#player").getAttribute("src");
  await speak("park");
  await page.waitForFunction(() => window.__fttsStages?.includes("parked-fixture"));
  // Dismissing a preview while the ordinary utterance owns the worker must
  // not interrupt that utterance.
  await page.locator("#player").dispatchEvent("play");
  assert.equal(await page.locator("#stop-synthesis").isVisible(), true);
  await page.locator("#stop-synthesis").click();
  await page.waitForFunction(() => document.getElementById("speak").disabled &&
    document.getElementById("stop-synthesis").classList.contains("hidden"));
  assert.equal(await page.locator("#player").getAttribute("src"), playback);
  assert.equal(await page.locator("#synth-status").textContent(), "Synthesis stopped.");
  await load();
  await page.locator("#voice-preview").click();
  await page.waitForFunction(() => window.__fttsStages?.includes("parked-clone-preview"));
  await page.locator("#voice").selectOption("matt");
  await page.waitForFunction(() => document.getElementById("synth-status").textContent === "Synthesis stopped." &&
    !document.getElementById("load-model").disabled);
  assert.equal(await page.locator("#player").getAttribute("src"), playback);
  await load();
  await speak("crash");
  await page.waitForFunction(() => document.getElementById("error").textContent.includes("intentional engine crash"));
  await load();
  await speak("recovered");
  await page.waitForFunction((previous) => document.getElementById("player").src !== previous, playback);
  assert.equal(workers, 4);
  console.log("ok: cancelled a parked worker, preserved playback, recovered from a crash and synthesized again");
} finally {
  await browser.close();
  server.close();
}

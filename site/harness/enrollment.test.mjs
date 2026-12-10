// Real page, recorder, WAV reader and microphone tracks. Only microphone
// permission timing and the neural-engine worker are replaced. No model needed.
// Run: CHROMIUM_PATH=/path/to/chromium node site/harness/enrollment.test.mjs
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { serve } from "./serve.mjs";

function referenceWav() {
  const rate = 24000, frames = 4 * rate;
  const wav = Buffer.alloc(44 + frames * 2);
  wav.write("RIFF", 0); wav.writeUInt32LE(wav.length - 8, 4); wav.write("WAVEfmt ", 8);
  wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(rate, 24); wav.writeUInt32LE(rate * 2, 28);
  wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34);
  wav.write("data", 36); wav.writeUInt32LE(frames * 2, 40);
  for (let i = 0; i < frames; i++) {
    const amplitude = i % rate < rate * 0.7 ? 6000 : 50;
    wav.writeInt16LE(Math.round(amplitude * Math.sin(2 * Math.PI * 220 * i / rate)), 44 + i * 2);
  }
  return { name: "reference.wav", mimeType: "audio/wav", buffer: wav };
}

function voiceBytes(value) {
  const bytes = Buffer.alloc(4096);
  for (let i = 0; i < 1024; i++) bytes.writeFloatLE(value, i * 4);
  return bytes;
}

const siteDir = fileURLToPath(new URL("../", import.meta.url));
const { server, port } = await serve({ siteDir, modelFiles: {} });
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
try {
  const context = await browser.newContext();
  let workers = 0;
  await context.route("**/engine-worker.js*", async (route) => {
    const index = ++workers;
    const response = await route.fetch();
    await route.fulfill({ response, contentType: "text/javascript", body: `
      let initialized = false, enrollments = 0;
      self.onmessage = ({ data }) => {
        const { type, requestId } = data;
        const reply = fields => postMessage({ type, requestId, ok: true, ...fields });
        if (type === "init") {
          initialized = true;
          reply({ languages: ["english"] });
        } else if (!initialized) {
          throw Error("engine used before initialization");
        } else if (type === "download") {
          reply({ files: { codec: { bytes: 4 }, fttsq: { bytes: 4 } } });
        } else if (type === "load") {
          reply({ threads: 1 });
        } else if (type === "enroll") {
          enrollments++;
          if (${index} === 1 || (${index} === 2 && enrollments === 2)) {
            postMessage({ type: "stage", stage: "parked-enrollment-${index}-" + enrollments });
            // Deliberately cannot process a cancellation message. Only the page
            // terminating this real Worker can release the stalled operation.
            Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0);
          }
          reply({ vector: new Float32Array(1024).fill(${index} / 4).buffer, warnings: [] });
        } else if (type === "synthesize") {
          reply({ pcm: Float32Array.of(0.125, -0.125).buffer, sampleRate: 24000, elapsedMs: 1 });
        } else throw Error("unexpected fixture request: " + type);
      };` });
  });
  await context.addInitScript(() => {
    window.__pendingMicrophones = [];
    window.__permissionTracks = [];
    window.__permissionContexts = [];
    Object.defineProperty(navigator.mediaDevices, "getUserMedia", {
      configurable: true,
      value: () => new Promise((resolve, reject) => {
        window.__pendingMicrophones.push({ resolve, reject });
      }),
    });
    window.__grantMicrophone = (index) => {
      // A real audio track lets the assertion observe actual MediaStream track
      // lifetime. No microphone device or permission UI is required by the test.
      const audio = new AudioContext();
      const destination = audio.createMediaStreamDestination();
      window.__permissionContexts[index] = audio;
      window.__permissionTracks[index] = destination.stream.getAudioTracks()[0];
      window.__pendingMicrophones[index].resolve(destination.stream);
    };
    const NativeWorker = window.Worker;
    window.__engineTerminations = 0;
    window.Worker = class extends NativeWorker {
      constructor(url, options) {
        super(url, options);
        this.isEngineFixture = String(url).includes("engine-worker.js");
      }
      terminate() {
        if (this.isEngineFixture) window.__engineTerminations++;
        return super.terminate();
      }
    };
  });
  const page = await context.newPage();
  page.setDefaultTimeout(10000);
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  const initialVoice = voiceBytes(0.25);
  const share = new URLSearchParams({ v: "1", vec: initialVoice.toString("base64url"), name: "Existing voice" });
  await page.goto(`http://127.0.0.1:${port}/#${share}`);
  assert.equal(await page.evaluate(() => crossOriginIsolated), true, "the shipped headers must enable the parked-worker fixture");
  async function load() {
    await page.locator("#load-model").click();
    await page.locator("#consent-yes").click();
    await page.waitForFunction(() => !document.getElementById("speak").disabled);
  }
  async function exportedVoice() {
    const downloading = page.waitForEvent("download");
    await page.locator("#export-voice").click();
    return readFile(await (await downloading).path());
  }
  async function grantAndRelease(index) {
    await page.evaluate(index => window.__grantMicrophone(index), index);
    await page.waitForFunction(index => window.__permissionTracks[index]?.readyState === "ended", index);
    await page.evaluate(index => window.__permissionContexts[index].close(), index);
  }
  const wav = referenceWav();
  await load();
  await page.locator("#text").fill("Keep this playable recording.");
  await page.locator("#speak").click();
  await page.waitForFunction(() => window.__fttsLastPcm?.length === 2);
  const playback = await page.locator("#player").getAttribute("src");

  // Cancel a permission prompt while it is unresolved. Its late real stream
  // belongs to the disposed recorder and must never start a new recording.
  await page.locator("#record").click();
  await page.waitForFunction(() => window.__pendingMicrophones.length === 1);
  await page.locator("#cancel-enrollment").click();
  await page.waitForFunction(() => !document.getElementById("speak").disabled);
  await grantAndRelease(0);
  assert.equal(await page.locator("#record-status").textContent(), "Voice cloning cancelled.");
  assert.equal(await page.locator("#cancel-enrollment").isVisible(), false);
  assert.equal(await page.evaluate(() => window.__engineTerminations), 0);
  assert.equal(workers, 1);

  // Exercise the actual pagehide/pageshow handlers while permission is pending.
  // A new prompt after restoration must survive the previous prompt's result.
  await page.locator("#record").click();
  await page.waitForFunction(() => window.__pendingMicrophones.length === 2);
  await page.evaluate(() => {
    dispatchEvent(new PageTransitionEvent("pagehide", { persisted: true }));
    dispatchEvent(new PageTransitionEvent("pageshow", { persisted: true }));
  });
  await page.locator("#record").click();
  await page.waitForFunction(() => window.__pendingMicrophones.length === 3);
  const waiting = await page.locator("#record-status").textContent();
  await grantAndRelease(1);
  assert.equal(await page.locator("#record-status").textContent(), waiting);
  assert.equal(await page.locator("#cancel-enrollment").isVisible(), true);
  await page.locator("#cancel-enrollment").click();
  await grantAndRelease(2);
  assert.equal(await page.evaluate(() => window.__engineTerminations), 0);

  // This WAV uses the real bounded parser and recorder's enrollment transition.
  // Once the fake neural call parks, the first Cancel must retire its worker.
  await page.locator("#recording-file").setInputFiles(wav);
  await page.waitForFunction(() => window.__fttsStages?.includes("parked-enrollment-1-1"));
  const cancelledAt = Date.now();
  await page.locator("#cancel-enrollment").click();
  await page.waitForFunction(() => window.__engineTerminations === 1 &&
    !document.getElementById("load-model").disabled &&
    document.getElementById("cancel-enrollment").classList.contains("hidden"), undefined, { timeout: 2000 });
  assert.ok(Date.now() - cancelledAt < 2000, "first Cancel must finish within two seconds");
  assert.equal(await page.locator("#speak").isDisabled(), true);
  assert.equal(await page.locator("#voice").inputValue(), "__cloned__");
  assert.equal(await page.locator("#voice-character").textContent(), "Existing voice");
  assert.deepEqual(await exportedVoice(), initialVoice);
  assert.equal(await page.locator("#player").getAttribute("src"), playback);
  assert.deepEqual(await page.evaluate(() => Array.from(window.__fttsLastPcm)), [0.125, -0.125]);

  await load();
  await page.locator("#clone-name").fill("Recovered voice");
  await page.locator("#recording-file").setInputFiles(wav);
  await page.waitForFunction(() => document.getElementById("record-status").textContent.includes("Cloned “Recovered voice”") &&
    !document.getElementById("speak").disabled);
  assert.deepEqual(await exportedVoice(), voiceBytes(0.5));
  assert.equal(workers, 2, "one fresh worker must serve the successful retry");

  // Navigation while the encoder is parked also terminates it. Restoration
  // must not leave the recorder disposed or allow stale callbacks to overwrite
  // the successful voice and previously playable recording.
  await page.locator("#recording-file").setInputFiles(wav);
  await page.waitForFunction(() => window.__fttsStages?.includes("parked-enrollment-2-2"));
  await page.evaluate(() => {
    dispatchEvent(new PageTransitionEvent("pagehide", { persisted: true }));
    dispatchEvent(new PageTransitionEvent("pageshow", { persisted: true }));
  });
  await page.waitForFunction(() => window.__engineTerminations === 2 && !document.getElementById("load-model").disabled);
  assert.equal(await page.locator("#cancel-enrollment").isVisible(), false);
  assert.equal(await page.locator("#voice-character").textContent(), "Recovered voice");
  assert.equal(await page.locator("#player").getAttribute("src"), playback);
  await load();
  await page.locator("#clone-name").fill("Restored page voice");
  await page.locator("#recording-file").setInputFiles(wav);
  await page.waitForFunction(() => document.getElementById("record-status").textContent.includes("Cloned “Restored page voice”") &&
    !document.getElementById("speak").disabled);
  assert.deepEqual(await exportedVoice(), voiceBytes(0.75));
  assert.equal(workers, 3);
  assert.deepEqual(errors, []);
  console.log("ok: late microphone tracks released, parked enrollment cancelled on first press, voices/audio preserved, fresh enrollment and restored-page ownership verified");
} finally {
  await browser.close();
  server.close();
}

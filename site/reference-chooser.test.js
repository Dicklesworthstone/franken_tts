import test from "node:test";
import assert from "node:assert/strict";
import { chooseReferenceInterval } from "./reference-chooser.js";

function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

async function settled() {
  await new Promise((resolve) => setImmediate(resolve));
}

class Element extends EventTarget {
  constructor(tagName = "div") {
    super();
    this.tagName = tagName.toUpperCase();
    this.children = [];
    this.attributes = new Map();
    this.value = "";
    this.textContent = "";
    this.disabled = false;
    this.currentTime = 0;
    this.paused = true;
    this.playCalls = 0;
    this.pauseCalls = 0;
    this.loadCalls = 0;
    const classes = new Set();
    this.classList = {
      add: (...values) => values.forEach((value) => classes.add(value)),
      remove: (...values) => values.forEach((value) => classes.delete(value)),
      contains: (value) => classes.has(value),
      toggle: (value, force) => {
        const enabled = force === undefined ? !classes.has(value) : force;
        if (enabled) classes.add(value);
        else classes.delete(value);
        return enabled;
      },
    };
    this.ownerDocument = { createElement: (name) => new Element(name) };
  }

  get valueAsNumber() { return this.value.trim() === "" ? NaN : Number(this.value); }
  set valueAsNumber(value) { this.value = String(value); }
  focus() { this.focused = true; }
  appendChild(child) { this.children.push(child); return child; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  setAttribute(name, value) { this.attributes.set(name, String(value)); }
  removeAttribute(name) {
    this.attributes.delete(name);
    if (name === "src") this.src = "";
  }
  getAttribute(name) { return this.attributes.get(name) ?? null; }
  click() { if (!this.disabled) this.dispatchEvent(new Event("click")); }
  pause() { this.paused = true; this.pauseCalls++; }
  play() { this.paused = false; this.playCalls++; this.dispatchEvent(new Event("play")); return Promise.resolve(); }
  load() { this.loadCalls++; }
}

function candidate(start = 18.125, end = 24.125) {
  return {
    startSeconds: start,
    endSeconds: end,
    startFrame: Math.round(start * 24000),
    endFrame: Math.round(end * 24000),
    durationSeconds: end - start,
    score: 0.88,
    activeSeconds: 4.8,
    activeFraction: 0.8,
    rmsDbfs: -17,
    peak: 0.5,
    clippedFraction: 0,
  };
}

function fixture({ duration = 120, analyze, read, audition, onCancel } = {}) {
  const names = [
    "wavExcerpt", "wavDuration", "wavPreview", "wavStart", "wavEnd",
    "wavUse", "wavCancel", "wavError", "wavFind", "wavScanStatus",
    "wavCandidates", "wavListen",
    "wavAudition", "wavAuditionGroup", "wavAuditionPreview", "wavAuditionStatus",
  ];
  const ui = Object.fromEntries(names.map((name) => [name, new Element(name.endsWith("Preview") ? "audio" : "div")]));
  ui.wavExcerpt.classList.add("hidden");
  const file = { name: "my-recording.wav", size: 44 + duration * 24000 * 2 };
  const info = { frames: duration * 24000, sampleRate: 24000, channels: 1 };
  const controller = new AbortController();
  const scans = [];
  const reads = [];
  const urls = [];
  const revoked = [];
  const result = chooseReferenceInterval(file, info, {
    signal: controller.signal,
    ui,
    audition,
    onCancel,
    analyze: async (source, options) => {
      const pending = deferred();
      scans.push({ file: source, ...options, pending });
      return analyze ? analyze(source, options) : pending.promise;
    },
    read: async (source, options) => {
      const interval = await options.chooseInterval(info);
      reads.push({ file: source, ...options, interval });
      return read ? read(source, options) : {
        pcm: new Float32Array(Math.round((interval.endSeconds - interval.startSeconds) * info.sampleRate)),
        sampleRate: info.sampleRate,
      };
    },
    createObjectURL: (blob) => {
      assert.ok(blob instanceof Blob, "preview URLs must refer to bounded audio, never the original long file");
      const url = `blob:excerpt-${urls.length + 1}`;
      urls.push({ blob, url });
      return url;
    },
    revokeObjectURL: (url) => revoked.push(url),
  });
  // Keep deliberately deferred cancellation from becoming an unhandled rejection
  // before a test reaches the assertion on the original promise.
  void result.catch(() => {});
  let completed = false;
  void result.then(() => { completed = true; }, () => { completed = true; });
  const scanResult = (candidates = [], extra = {}) => ({
    info,
    candidates,
    analyzedFrames: info.frames,
    analyzedSeconds: duration,
    limited: false,
    warnings: [],
    ...extra,
  });
  return {
    ui, file, info, controller, scans, reads, urls, revoked, result, scanResult,
    completed: () => completed,
    setInterval: (start, end) => {
      ui.wavStart.value = String(start);
      ui.wavEnd.value = String(end);
      ui.wavStart.dispatchEvent(new Event("input"));
      ui.wavEnd.dispatchEvent(new Event("input"));
    },
    close: async () => {
      ui.wavCancel.click();
      await assert.rejects(result, { name: "AbortError" });
    },
  };
}

test("opening a reference chooser scans for suggestions while preserving the manual starting interval", async () => {
  const f = fixture();
  await settled();
  assert.equal(f.ui.wavExcerpt.classList.contains("hidden"), false);
  assert.equal(f.ui.wavStart.valueAsNumber, 0);
  assert.equal(f.ui.wavEnd.valueAsNumber, 30);
  assert.match(f.ui.wavDuration.textContent, /my-recording\.wav/);
  assert.equal(f.scans.length, 1);
  assert.equal(f.scans[0].file, f.file);
  assert.equal(f.urls.length, 0);
  assert.equal(f.reads.length, 0);

  f.scans[0].pending.resolve(f.scanResult([candidate()]));
  await settled();
  assert.equal(f.ui.wavCandidates.children.length, 1);
  assert.equal(f.ui.wavStart.valueAsNumber, 0);
  assert.equal(f.ui.wavEnd.valueAsNumber, 30);
  assert.equal(f.completed(), false);
  await f.close();
});

test("choosing a suggestion retains its exact sample interval and still requires Clone excerpt", async () => {
  const f = fixture();
  await settled();
  const choice = candidate(18 + 1 / 24000, 24 + 1 / 24000);
  f.scans[0].pending.resolve(f.scanResult([choice]));
  await settled();
  f.ui.wavCandidates.children[0].click();
  assert.equal(f.ui.wavStart.valueAsNumber, choice.startSeconds);
  assert.equal(f.ui.wavEnd.valueAsNumber, choice.endSeconds);
  assert.equal(f.completed(), false);
  assert.equal(f.reads.length, 0, "choosing a suggestion does not start enrollment or decode a preview");

  f.ui.wavUse.click();
  assert.deepEqual(await f.result, { startSeconds: choice.startSeconds, endSeconds: choice.endSeconds });
  assert.equal(f.ui.wavExcerpt.classList.contains("hidden"), true);
});

test("late scan results never overwrite a manual interval", async () => {
  const f = fixture();
  await settled();
  f.setInterval(42.25, 51.75);
  f.scans[0].pending.resolve(f.scanResult([candidate()]));
  await settled();
  assert.equal(f.ui.wavStart.valueAsNumber, 42.25);
  assert.equal(f.ui.wavEnd.valueAsNumber, 51.75);
  assert.equal(f.ui.wavCandidates.children.length, 1);
  f.ui.wavUse.click();
  assert.deepEqual(await f.result, { startSeconds: 42.25, endSeconds: 51.75 });
});

test("scan failure leaves explicit manual cloning usable", async () => {
  const f = fixture();
  await settled();
  f.setInterval(32, 41);
  f.scans[0].pending.reject(new Error("Cannot read this part of the recording."));
  await settled();
  assert.match(f.ui.wavScanStatus.textContent, /Cannot read|failed|could not|unable/i);
  assert.equal(f.ui.wavStart.valueAsNumber, 32);
  assert.equal(f.ui.wavEnd.valueAsNumber, 41);
  assert.equal(f.completed(), false);
  f.ui.wavUse.click();
  assert.deepEqual(await f.result, { startSeconds: 32, endSeconds: 41 });
});

test("silence or a limited scan cannot invent a recommendation or prevent manual selection", async () => {
  const f = fixture({ duration: 900 });
  await settled();
  f.scans[0].pending.resolve(f.scanResult([], {
    analyzedFrames: 600 * 24000,
    analyzedSeconds: 600,
    limited: true,
    warnings: ["Only the first 600 seconds were analyzed."],
  }));
  await settled();
  assert.equal(f.ui.wavCandidates.children.length, 0);
  assert.match(f.ui.wavScanStatus.textContent, /600|first|limit/i);
  f.setInterval(750, 762);
  f.ui.wavUse.click();
  assert.deepEqual(await f.result, { startSeconds: 750, endSeconds: 762 });
});

test("invalid manual intervals are refused before any read and can be corrected", async () => {
  const f = fixture();
  await settled();
  for (const [start, end] of [[0, 2], [0, 61], [-1, 10], [115, 121], [10, 3], [NaN, 12]]) {
    f.setInterval(start, end);
    f.ui.wavUse.click();
    await settled();
    assert.equal(f.completed(), false);
    assert.ok(f.ui.wavError.textContent.length > 0);
    assert.equal(f.reads.length, 0);
  }
  f.setInterval(10, 13);
  f.ui.wavUse.click();
  assert.deepEqual(await f.result, { startSeconds: 10, endSeconds: 13 });
});

test("Listen decodes only the chosen interval and creates a bounded playable WAV", async () => {
  const f = fixture();
  await settled();
  f.setInterval(90.125, 96.125);
  f.ui.wavListen.click();
  await settled();
  assert.equal(f.reads.length, 1);
  assert.equal(f.reads[0].file, f.file);
  assert.deepEqual(f.reads[0].interval, { startSeconds: 90.125, endSeconds: 96.125 });
  assert.equal(f.urls.length, 1);
  const buffer = await f.urls[0].blob.arrayBuffer();
  const view = new DataView(buffer);
  const text = new TextDecoder().decode(new Uint8Array(buffer));
  assert.equal(text.slice(0, 4), "RIFF");
  assert.equal(text.slice(8, 12), "WAVE");
  assert.equal(view.getUint32(24, true), 24000);
  assert.equal(view.getUint32(40, true) / view.getUint16(32, true), 6 * 24000);
  assert.ok(f.urls[0].blob.size < f.file.size / 10);
  assert.equal(f.ui.wavPreview.src, f.urls[0].url);
  assert.equal(f.ui.wavPreview.playCalls, 1);
  assert.equal(f.completed(), false);
  await f.close();
  assert.deepEqual(f.revoked, [f.urls[0].url]);
  assert.equal(f.ui.wavPreview.paused, true);
});

test("changing the interval retires the old preview and the next Listen uses the new bounds", async () => {
  const f = fixture();
  await settled();
  f.setInterval(30, 36);
  f.ui.wavListen.click();
  await settled();
  assert.equal(f.urls.length, 1);
  f.setInterval(60, 66);
  assert.ok(f.revoked.includes(f.urls[0].url));
  assert.equal(f.ui.wavPreview.paused, true);
  f.ui.wavListen.click();
  await settled();
  assert.equal(f.urls.length, 2);
  assert.deepEqual(f.reads[1].interval, { startSeconds: 60, endSeconds: 66 });
  f.ui.wavUse.click();
  await f.result;
  assert.deepEqual(new Set(f.revoked), new Set(f.urls.map(({ url }) => url)));
});

test("a failed preview keeps manual selection available without replacing it", async () => {
  const f = fixture({ read: async () => { throw new Error("The WAV recording contains a non-finite audio sample."); } });
  await settled();
  f.setInterval(15, 21);
  f.ui.wavListen.click();
  await settled();
  assert.match(f.ui.wavError.textContent, /non-finite/);
  assert.equal(f.urls.length, 0);
  assert.equal(f.ui.wavListen.disabled, false);
  f.ui.wavUse.click();
  assert.deepEqual(await f.result, { startSeconds: 15, endSeconds: 21 });
});

test("restarting discovery ignores stale results and only offers candidates from the new scan", async () => {
  const f = fixture();
  await settled();
  f.ui.wavFind.click();
  await settled();
  assert.equal(f.scans.length, 2);
  assert.equal(f.scans[0].signal.aborted, true);
  f.scans[1].pending.resolve(f.scanResult([candidate(60, 66)]));
  await settled();
  f.scans[0].pending.resolve(f.scanResult([candidate(9, 15), candidate(21, 27)]));
  await settled();
  assert.equal(f.ui.wavCandidates.children.length, 1);
  f.ui.wavCandidates.children[0].click();
  assert.equal(f.ui.wavStart.valueAsNumber, 60);
  assert.equal(f.ui.wavEnd.valueAsNumber, 66);
  await f.close();
});

test("closing aborts pending scan and preview and quarantines both late results", async () => {
  const preview = deferred();
  const f = fixture({ read: () => preview.promise });
  await settled();
  f.setInterval(10, 16);
  f.ui.wavListen.click();
  await settled();
  f.controller.abort(new DOMException("Voice cloning cancelled.", "AbortError"));
  await assert.rejects(f.result, { name: "AbortError" });
  assert.equal(f.scans[0].signal.aborted, true);
  assert.equal(f.reads[0].signal.aborted, true);
  f.scans[0].pending.resolve(f.scanResult([candidate()]));
  preview.resolve({ pcm: new Float32Array(6 * 24000), sampleRate: 24000 });
  await settled();
  assert.equal(f.ui.wavExcerpt.classList.contains("hidden"), true);
  assert.equal(f.ui.wavCandidates.children.length, 0);
  assert.equal(f.urls.length, 0);
  assert.equal(f.ui.wavPreview.playCalls, 0);
});

test("closing detaches old listeners from reusable chooser controls", async () => {
  const f = fixture();
  await settled();
  await f.close();
  f.ui.wavFind.click();
  f.ui.wavListen.click();
  f.ui.wavUse.click();
  await settled();
  assert.equal(f.scans.length, 1);
  assert.equal(f.reads.length, 0);
  assert.equal(f.urls.length, 0);
});

test("cloned auditions lock the chosen interval until generation settles, including late scan results", async () => {
  const pending = deferred();
  const choices = [];
  const f = fixture({ audition: (choice) => { choices.push(choice); return pending.promise; } });
  await settled();
  f.setInterval(9.125, 15.125);
  f.ui.wavAudition.click();
  assert.equal(f.ui.wavStart.disabled, true);
  assert.equal(f.ui.wavEnd.disabled, true);
  assert.equal(f.ui.wavUse.disabled, true);
  assert.equal(f.ui.wavCancel.disabled, false);
  f.scans[0].pending.resolve(f.scanResult([candidate(60, 66)]));
  await settled();
  const suggestion = f.ui.wavCandidates.children[0];
  assert.equal(suggestion.disabled, true);
  suggestion.dispatchEvent(new Event("click"));
  f.ui.wavUse.dispatchEvent(new Event("click"));
  f.ui.wavAudition.dispatchEvent(new Event("click"));
  assert.equal(f.completed(), false);
  assert.equal(choices.length, 1);
  assert.equal(f.ui.wavStart.valueAsNumber, 9.125);
  pending.resolve({ pcm: new Float32Array(24000), sampleRate: 24000 });
  await settled();
  assert.equal(f.ui.wavAuditionPreview.playCalls, 1);
  assert.equal(f.ui.wavUse.disabled, false);
  assert.equal(suggestion.disabled, false);
  assert.match(f.ui.wavAuditionStatus.textContent, /9\.13.*15\.13/);
  assert.equal(f.completed(), false, "hearing an audition never accepts its voice");
  const oldUrl = f.ui.wavAuditionPreview.src;
  suggestion.click();
  assert.ok(f.revoked.includes(oldUrl));
  assert.equal(f.ui.wavAuditionStatus.textContent, "");
  f.ui.wavUse.click();
  assert.deepEqual(await f.result, { startSeconds: 60, endSeconds: 66 });
});

test("a failed cloned audition leaves the same interval available for correction or explicit cloning", async () => {
  const f = fixture({ audition: async () => { throw new Error("No speech activity detected."); } });
  await settled();
  f.setInterval(12, 18);
  f.ui.wavAudition.click();
  await settled();
  assert.match(f.ui.wavAuditionStatus.textContent, /No speech activity/);
  assert.equal(f.ui.wavAudition.disabled, false);
  assert.equal(f.ui.wavStart.disabled, false);
  assert.equal(f.urls.length, 0);
  f.ui.wavUse.click();
  assert.deepEqual(await f.result, { startSeconds: 12, endSeconds: 18 });
});

test("Cancel releases audition controls and quarantines a late generated sample", async () => {
  const pending = deferred();
  let cancelled = 0;
  const f = fixture({ audition: () => pending.promise, onCancel: () => { cancelled++; } });
  await settled();
  f.ui.wavAudition.click();
  await f.close();
  assert.equal(cancelled, 1);
  assert.equal(f.ui.wavUse.disabled, false);
  pending.resolve({ pcm: new Float32Array(24000), sampleRate: 24000 });
  await settled();
  assert.equal(f.urls.length, 0);
  assert.equal(f.ui.wavAuditionPreview.playCalls, 0);
  assert.equal(f.ui.wavAuditionStatus.textContent, "");
  f.ui.wavAudition.click();
  assert.equal(cancelled, 1, "closed controls cannot invoke their old owner");
});

test("source and cloned playback are separate bounded players and pause one another", async () => {
  const f = fixture({ audition: async () => ({ pcm: new Float32Array(48000), sampleRate: 24000 }) });
  await settled();
  f.setInterval(42, 48);
  f.ui.wavAudition.click();
  await settled();
  assert.equal(f.ui.wavAuditionPreview.paused, false);
  const cloneUrl = f.ui.wavAuditionPreview.src;
  f.ui.wavListen.click();
  await settled();
  assert.equal(f.ui.wavAuditionPreview.paused, true);
  assert.equal(f.ui.wavPreview.paused, false);
  assert.equal(f.ui.wavAuditionPreview.src, cloneUrl);
  f.ui.wavAuditionPreview.dispatchEvent(new Event("play"));
  assert.equal(f.ui.wavPreview.paused, false, "a queued event from the old paused clone cannot stop the source");
  await f.ui.wavAuditionPreview.play();
  assert.equal(f.ui.wavPreview.paused, true);
  f.ui.wavPreview.dispatchEvent(new Event("play"));
  assert.equal(f.ui.wavAuditionPreview.paused, false, "a queued event from the old paused source cannot stop the clone");
  assert.equal(f.urls.length, 2);
  await f.close();
  assert.deepEqual(new Set(f.revoked), new Set(f.urls.map(({ url }) => url)));
});

test("pending autoplay does not lock a completed audition and its late failure cannot label another interval", async () => {
  const playing = deferred();
  const f = fixture({ audition: async () => ({ pcm: new Float32Array(24000), sampleRate: 24000 }) });
  f.ui.wavAuditionPreview.play = () => playing.promise;
  await settled();
  f.setInterval(15, 21);
  f.ui.wavAudition.click();
  await settled();
  assert.equal(f.ui.wavUse.disabled, false);
  assert.equal(f.ui.wavStart.disabled, false);
  f.setInterval(75, 81);
  playing.reject(new Error("Playback interrupted."));
  await settled();
  assert.equal(f.ui.wavAuditionStatus.textContent, "");
  f.ui.wavUse.click();
  assert.deepEqual(await f.result, { startSeconds: 75, endSeconds: 81 });
});

test("autoplay refusal retains the generated sample for explicit Play and keeps cloning available", async () => {
  const f = fixture({ audition: async () => ({ pcm: new Float32Array(24000), sampleRate: 24000 }) });
  f.ui.wavAuditionPreview.play = async () => { throw new Error("Playback permission is required."); };
  await settled();
  f.ui.wavAudition.click();
  await settled();
  assert.match(f.ui.wavAuditionStatus.textContent, /sample ready.*Press Play/);
  assert.equal(f.ui.wavAuditionPreview.src, f.urls[0].url);
  assert.equal(f.ui.wavUse.disabled, false);
  await f.close();
});

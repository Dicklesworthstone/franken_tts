import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { encodeSpeakerVector } from "./voices.js";

const { createQuickVoicePack, exportVoiceProfile } = await import("./voice-export.js?v=export-test%2B1");
const MAX_VOICE_FILE_BYTES = 64 * 1024 * 1024;

function clientFixture({ createError, postError, scheduleError, signal } = {}) {
  const workers = [], timers = [];
  const options = {
    signal,
    timeoutMs: 37,
    createWorker(url, config) {
      if (createError) throw createError;
      const worker = {
        url, config, terminated: 0,
        terminate() { this.terminated++; },
        postMessage(data, transfer) {
          assert.equal(typeof this.onmessage, "function");
          assert.equal(typeof this.onerror, "function");
          assert.equal(typeof this.onmessageerror, "function");
          assert.equal(timers.at(-1).cleared, false, "watchdog is armed before ownership transfer");
          if (postError) throw postError;
          this.transfer = transfer;
          this.posted = structuredClone(data, { transfer });
        },
      };
      workers.push(worker);
      return worker;
    },
    schedule(callback, duration) {
      if (scheduleError) throw scheduleError;
      const timer = { callback, duration, cleared: false };
      timers.push(timer);
      return timer;
    },
    unschedule(timer) { timer.cleared = true; },
  };
  return {
    workers, timers,
    start: (...args) => exportVoiceProfile(args.length ? args[0] : Uint8Array.of(1, 2, 3), args.length > 1 ? args[1] : "private", options),
    startQuick: (vector = new Float32Array(1024).fill(0.25), hash = "a".repeat(64), frames = 72000, consent = true) =>
      createQuickVoicePack(vector, hash, frames, consent, options),
    reply(data = {}, index = workers.length - 1) {
      workers[index].onmessage({ data: { type: "exportVoice", requestId: 1, ok: true,
        voicePack: Uint8Array.of(5, 6).buffer, profile: "private", ...data } });
    },
  };
}

function assertCleaned(f, index = 0) {
  const worker = f.workers[index];
  assert.equal(worker.terminated, 1);
  assert.equal(worker.onmessage, null);
  assert.equal(worker.onerror, null);
  assert.equal(worker.onmessageerror, null);
  assert.equal(f.timers[index].cleared, true);
}

test("client transfers only its owned snapshot and creates a versioned module worker", async () => {
  const source = Uint8Array.of(1, 2, 3);
  const snapshot = source.slice();
  const f = clientFixture();
  const pending = f.start(snapshot);
  assert.equal(snapshot.byteLength, 0);
  assert.deepEqual(source, Uint8Array.of(1, 2, 3));
  assert.deepEqual(f.workers[0].posted.voicePack, source);
  assert.equal(f.workers[0].posted.type, "exportVoice");
  assert.equal(f.workers[0].posted.requestId, 1);
  assert.equal(f.workers[0].posted.profile, "private");
  assert.ok(f.workers[0].url.pathname.endsWith("/voice-export-worker.js"));
  assert.equal(f.workers[0].url.searchParams.get("v"), "export-test+1");
  assert.deepEqual(f.workers[0].config, { type: "module" });
  assert.equal(f.timers[0].duration, 37);
  f.reply();
  const result = await pending;
  assert.deepEqual([...new Uint8Array(result.voicePack)], [5, 6]);
  assert.equal(result.profile, "private");
  assertCleaned(f);
});

test("fresh Quick voices retain their vector while an owned snapshot creates a private recipe", async () => {
  const vector = new Float32Array(1024).fill(0.25);
  vector[0] = -0;
  const f = clientFixture();
  const pending = f.startQuick(vector, "b".repeat(64), 96001, false);
  const posted = f.workers[0].posted;
  assert.equal(posted.type, "createQuickVoice");
  assert.equal(posted.profile, "private");
  assert.equal(posted.sourcePcmSha256, "b".repeat(64));
  assert.equal(posted.sourceFrames, 96001);
  assert.equal(posted.consentAttested, false, "false is preserved rather than promoted to attested");
  assert.deepEqual(posted.vector, vector);
  assert.equal(vector.byteLength, 4096, "the original encoder output was not transferred");
  assert.equal(f.workers[0].transfer[0].byteLength, 0);
  f.reply({ type: "createQuickVoice" });
  assert.equal((await pending).profile, "private");
  assert.deepEqual(vector, posted.vector);
  assertCleaned(f);
});

test("Quick artifact input is validated before worker construction", async () => {
  const vector = new Float32Array(1024).fill(0.25);
  const invalid = [
    [new Float32Array(1023), "a".repeat(64), 72000, true],
    [new Float32Array(1024).fill(NaN), "a".repeat(64), 72000, true],
    [vector, "A".repeat(64), 72000, true],
    [vector, "a".repeat(63), 72000, true],
    ...[71999, 1440001, 72000.5, NaN, Infinity].map(frames => [vector, "a".repeat(64), frames, true]),
    [vector, "a".repeat(64), 72000, 1],
  ];
  for (const args of invalid) {
    const f = clientFixture();
    await assert.rejects(f.startQuick(...args), /finite speaker|recording identity|consent record/);
    assert.equal(f.workers.length, 0);
    assert.equal(vector.byteLength, 4096);
  }
});

test("cancelling artifact creation terminates its worker and ignores a late result", async () => {
  const cancellation = new AbortController();
  const f = clientFixture({ signal: cancellation.signal });
  const pending = f.startQuick();
  const late = f.workers[0].onmessage;
  cancellation.abort(new DOMException("Stop cloning", "AbortError"));
  await assert.rejects(pending, { name: "AbortError" });
  assertCleaned(f);
  late({ data: { type: "createQuickVoice", requestId: 1, ok: true,
    voicePack: Uint8Array.of(9).buffer, profile: "private" } });
  assert.equal(f.workers[0].terminated, 1);
  const cancelled = clientFixture({ signal: cancellation.signal });
  await assert.rejects(cancelled.startQuick(), { name: "AbortError" });
  assert.equal(cancelled.workers.length, 0);
});

test("client copies subviews and shared backing before transfer", async () => {
  const backings = [Uint8Array.of(99, 1, 2, 88)];
  if (typeof SharedArrayBuffer !== "undefined") {
    const shared = new Uint8Array(new SharedArrayBuffer(4));
    shared.set([99, 1, 2, 88]);
    backings.push(shared);
  }
  for (const backing of backings) {
    const f = clientFixture();
    const pending = f.start(backing.subarray(1, 3), "minimal");
    assert.deepEqual([...f.workers[0].posted.voicePack], [1, 2]);
    assert.deepEqual([...backing], [99, 1, 2, 88]);
    f.reply({ profile: "minimal" });
    await pending;
    assertCleaned(f);
  }
});

test("client rejects invalid input and profiles before creating a worker", async () => {
  for (const bytes of [undefined, [], new ArrayBuffer(8), new Uint8Array(), new Uint8Array(MAX_VOICE_FILE_BYTES + 1)]) {
    const f = clientFixture();
    await assert.rejects(f.start(bytes), /64 MiB/);
    assert.equal(f.workers.length, 0);
    assert.equal(f.timers.length, 0);
  }
  for (const profile of ["portable", "original", "PRIVATE", ""]) {
    const f = clientFixture();
    await assert.rejects(f.start(Uint8Array.of(1), profile), /private or minimal/);
    assert.equal(f.workers.length, 0);
  }
});

test("client cleans up rejected conversions and matching malformed output", async () => {
  const invalid = [
    { ok: false, error: "corrupt digest" },
    { profile: "minimal" },
    { voicePack: new Uint8Array(4) },
    { voicePack: new ArrayBuffer(0) },
    { voicePack: new ArrayBuffer(MAX_VOICE_FILE_BYTES + 1) },
  ];
  for (const response of invalid) {
    const f = clientFixture();
    const pending = f.start();
    f.reply(response);
    await assert.rejects(pending, /corrupt digest|invalid voice export/);
    assertCleaned(f);
  }
});

test("client ignores unrelated replies until its matching result arrives", async () => {
  const f = clientFixture();
  const pending = f.start();
  f.reply({ type: "load" });
  f.reply({ requestId: 2 });
  assert.equal(f.workers[0].terminated, 0);
  assert.equal(f.timers[0].cleared, false);
  f.reply();
  await pending;
  assertCleaned(f);
});

test("client handles worker construction, scheduling and post failures", async () => {
  const construction = clientFixture({ createError: new Error("constructor failed") });
  await assert.rejects(construction.start(), /constructor failed/);
  assert.equal(construction.workers.length, 0);
  const scheduling = clientFixture({ scheduleError: new Error("schedule failed") });
  await assert.rejects(scheduling.start(), /schedule failed/);
  assert.equal(scheduling.workers[0].terminated, 1);
  assert.equal(scheduling.workers[0].onmessage, null);
  const post = clientFixture({ postError: new Error("post failed") });
  await assert.rejects(post.start(), /post failed/);
  assertCleaned(post);
});

test("client cleans up worker crashes and unreadable messages", async () => {
  for (const event of ["error", "messageerror"]) {
    const f = clientFixture();
    const pending = f.start();
    let prevented = false;
    if (event === "error") f.workers[0].onerror({ message: "worker crashed", preventDefault() { prevented = true; } });
    else f.workers[0].onmessageerror();
    await assert.rejects(pending, /worker crashed|worker response/);
    assert.equal(prevented, event === "error");
    assertCleaned(f);
  }
});

test("client times out once, rejects late results and preserves the original bytes", async () => {
  const original = Uint8Array.of(1, 2, 3);
  const f = clientFixture();
  const pending = f.start(original.slice());
  const late = f.workers[0].onmessage;
  f.timers[0].callback();
  await assert.rejects(pending, /timed out.*original voice is unchanged/);
  late({ data: { type: "exportVoice", requestId: 1, ok: true,
    voicePack: Uint8Array.of(9).buffer, profile: "private" } });
  f.timers[0].callback();
  assertCleaned(f);
  assert.deepEqual(original, Uint8Array.of(1, 2, 3));
});

test("each export owns a fresh worker and cleans it up independently", async () => {
  const f = clientFixture();
  const first = f.start();
  const second = f.start(Uint8Array.of(4), "minimal");
  assert.equal(f.workers.length, 2);
  f.reply({ profile: "minimal" }, 1);
  await second;
  assert.equal(f.workers[0].terminated, 0);
  assertCleaned(f, 1);
  f.reply({}, 0);
  await first;
  assertCleaned(f, 0);
});

const appSource = readFileSync(new URL("./app.js", import.meta.url), "utf8");
const occupiedStart = appSource.indexOf("function engineOccupied()");
const occupiedEnd = appSource.indexOf("\n}", occupiedStart) + 2;
const exportStart = appSource.indexOf('ui.voiceExportProfile.addEventListener("change"');
const exportEnd = appSource.indexOf("\n// The voices section:", exportStart);
assert.ok(occupiedStart >= 0 && occupiedEnd > occupiedStart);
assert.ok(exportStart >= 0 && exportEnd > exportStart, "run the actual production export handler");

function pageFixture({ pack = Uint8Array.of(70, 84, 86, 67, 69), profile = "private",
  convert = async (_bytes, selected) => ({ voicePack: Uint8Array.of(7, 8, 9).buffer, profile: selected }),
  state = {} } = {}) {
  const vector = new Float32Array(1024).fill(0.25);
  const calls = [], downloads = [], errors = [], timers = [], revoked = [];
  const urls = new Map();
  const element = (value = "") => ({ value, textContent: "", disabled: false, listeners: {},
    addEventListener(type, callback) { this.listeners[type] = callback; },
    click() { return this.listeners.click?.(); },
  });
  const ui = { voice: element("__cloned__"), voiceExportProfile: element(profile),
    exportVoice: element(), voiceExportStatus: element() };
  const urlApi = {
    createObjectURL(blob) { const url = `blob:export-${urls.size}`; urls.set(url, blob); return url; },
    revokeObjectURL(url) { revoked.push(url); },
  };
  const document = { createElement(tag) {
    assert.equal(tag, "a");
    return { href: "", download: "", click() {
      downloads.push({ name: this.download, blob: urls.get(this.href), url: this.href });
    } };
  } };
  const evaluate = new Function("ui", "convert", "document", "URL", "Blob", "setTimeout", "encodeSpeakerVector",
    "sourcePack", "sourceVector", "state", "calls", "errors", `
    const MAX_VOICE_FILE_BYTES = 64 * 1024 * 1024;
    let engineBusy = state.engineBusy ?? false, modelLoading = state.modelLoading ?? false;
    let cacheClearing = state.cacheClearing ?? false, recordingState = state.recordingState ?? "idle";
    let voiceLibraryBusy = state.voiceLibraryBusy ?? false, voiceExportBusy = false;
    let voiceSelectionRevision = 1, clonedName = "Alice / voice";
    let clonedPack = sourcePack, clonedVector = sourceVector;
    const worker = { identity: "warm engine" }, unfinishedReading = { next: 3 };
    let engineReady = true, engineStreaming = true;
    function initializeWorker() { throw new Error("export touched main initialization"); }
    function retireWorker() { throw new Error("export retired the warm engine"); }
    function call() { throw new Error("export used the main engine queue"); }
    function clearError() { errors.length = 0; }
    function showError(error) { errors.push(error); }
    function updateSavedVoiceControls() {}
    function updateEngineControls() { ui.exportVoice.disabled = engineOccupied(); }
    function exportVoiceProfile(bytes, profile) { calls.push({ bytes, profile }); return convert(bytes, profile); }
    ${appSource.slice(occupiedStart, occupiedEnd)}
    ${appSource.slice(exportStart, exportEnd)}
    return {
      current: () => ({ pack: clonedPack, vector: clonedVector, worker, unfinishedReading,
        engineReady, engineStreaming, voiceExportBusy }),
      changeName(value) { clonedName = value; },
      changeRevision() { voiceSelectionRevision++; },
    };
  `);
  const page = evaluate(ui, convert, document, urlApi, Blob,
    (callback, duration) => { timers.push({ callback, duration }); }, encodeSpeakerVector,
    pack, vector, state, calls, errors);
  return { ...page, ui, calls, downloads, errors, timers, revoked, sourcePack: pack, sourceVector: vector };
}

function assertWarmState(f, before) {
  const after = f.current();
  assert.equal(after.pack, before.pack);
  assert.equal(after.vector, before.vector);
  assert.equal(after.worker, before.worker);
  assert.equal(after.unfinishedReading, before.unfinishedReading);
  assert.equal(after.engineReady, true);
  assert.equal(after.engineStreaming, true);
  assert.equal(after.voiceExportBusy, false);
}

test("page exports Private and Minimal using owned snapshots and preserves the warm engine", async () => {
  for (const profile of ["private", "minimal"]) {
    const f = pageFixture({ profile });
    const before = f.current(), original = f.sourcePack.slice();
    await f.ui.exportVoice.click();
    assert.equal(f.calls.length, 1);
    assert.equal(f.calls[0].profile, profile);
    assert.notEqual(f.calls[0].bytes.buffer, f.sourcePack.buffer);
    assert.deepEqual(f.calls[0].bytes, original);
    assert.deepEqual(f.sourcePack, original);
    assert.equal(f.downloads.length, 1);
    assert.equal(f.downloads[0].name, `Alice  voice-${profile}.ftvoice`);
    assert.deepEqual([...new Uint8Array(await f.downloads[0].blob.arrayBuffer())], [7, 8, 9]);
    assert.equal(f.errors.length, 0);
    assert.equal(f.ui.exportVoice.disabled, false);
    assert.match(f.ui.voiceExportStatus.textContent, /saved original are unchanged/);
    assertWarmState(f, before);
    assert.equal(f.timers[0].duration, 10_000);
    f.timers[0].callback();
    assert.deepEqual(f.revoked, [f.downloads[0].url]);
  }
});

test("Original profile exports exact bytes without starting conversion", async () => {
  const f = pageFixture({ profile: "original", convert: () => { throw new Error("must stay offline"); } });
  const before = f.current(), original = f.sourcePack.slice();
  await f.ui.exportVoice.click();
  assert.equal(f.calls.length, 0);
  assert.equal(f.errors.length, 0);
  assert.equal(f.downloads[0].name, "Alice  voice.ftvoice");
  assert.deepEqual(new Uint8Array(await f.downloads[0].blob.arrayBuffer()), original);
  assertWarmState(f, before);
});

test("raw speakers retain the offline .spk export path regardless of selected profile", async () => {
  const f = pageFixture({ pack: null, profile: "minimal", convert: () => { throw new Error("must stay offline"); } });
  const before = f.current();
  await f.ui.exportVoice.click();
  assert.equal(f.calls.length, 0);
  assert.equal(f.errors.length, 0);
  assert.equal(f.downloads[0].name, "Alice  voice.spk");
  assert.deepEqual(new Uint8Array(await f.downloads[0].blob.arrayBuffer()), encodeSpeakerVector(f.sourceVector));
  assertWarmState(f, before);
});

test("page freezes the requested name/profile and blocks duplicate exports while conversion runs", async () => {
  let release;
  const f = pageFixture({ convert: () => new Promise(resolve => { release = resolve; }) });
  const before = f.current();
  const pending = f.ui.exportVoice.click();
  assert.equal(f.current().voiceExportBusy, true);
  assert.equal(f.ui.exportVoice.disabled, true);
  await f.ui.exportVoice.click();
  assert.equal(f.calls.length, 1);
  f.ui.voiceExportProfile.value = "original";
  f.changeName("Changed voice");
  release({ voicePack: Uint8Array.of(4).buffer, profile: "private" });
  await pending;
  assert.equal(f.downloads[0].name, "Alice  voice-private.ftvoice");
  assertWarmState(f, before);
});

test("conversion failures retain source, reading and warm engine and clear the busy guard", async () => {
  const f = pageFixture({ convert: async () => { throw new Error("corrupt reference digest"); } });
  const before = f.current(), original = f.sourcePack.slice();
  await f.ui.exportVoice.click();
  assert.equal(f.downloads.length, 0);
  assert.match(f.errors[0].message, /corrupt reference digest/);
  assert.match(f.ui.voiceExportStatus.textContent, /original voice is unchanged/);
  assert.deepEqual(f.sourcePack, original);
  assertWarmState(f, before);
});

test("page refuses invalid input/profile and malformed conversion output before download", async () => {
  for (const pack of [new Uint8Array(), new ArrayBuffer(3), new Uint8Array(MAX_VOICE_FILE_BYTES + 1)]) {
    const f = pageFixture({ pack });
    await f.ui.exportVoice.click();
    assert.equal(f.calls.length, 0);
    assert.equal(f.downloads.length, 0);
    assert.match(f.errors[0].message, /64 MiB/);
    assert.equal(f.current().voiceExportBusy, false);
  }
  const profile = pageFixture({ profile: "portable" });
  await profile.ui.exportVoice.click();
  assert.equal(profile.calls.length, 0);
  assert.equal(profile.downloads.length, 0);
  assert.match(profile.errors[0].message, /Private, Minimal or Original/);
  for (const voicePack of [new ArrayBuffer(0), new Uint8Array(4), new ArrayBuffer(MAX_VOICE_FILE_BYTES + 1)]) {
    const f = pageFixture({ convert: async () => ({ voicePack }) });
    await f.ui.exportVoice.click();
    assert.equal(f.downloads.length, 0);
    assert.match(f.errors[0].message, /invalid voice export/);
    assert.equal(f.current().voiceExportBusy, false);
  }
});

test("engine activity and library changes keep the page export guard active", async () => {
  for (const state of [{ engineBusy: true }, { modelLoading: true }, { cacheClearing: true },
    { recordingState: "enrolling" }, { voiceLibraryBusy: true }]) {
    const f = pageFixture({ state });
    await f.ui.exportVoice.click();
    assert.equal(f.calls.length, 0);
    assert.equal(f.downloads.length, 0);
    assert.equal(f.errors.length, 0);
  }
  const f = pageFixture();
  f.ui.voice.value = "matt";
  await f.ui.exportVoice.click();
  assert.equal(f.calls.length, 0);
  assert.equal(f.downloads.length, 0);
});

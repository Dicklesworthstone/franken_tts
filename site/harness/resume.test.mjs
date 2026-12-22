// Download-resume contract test for site/loader.js, in plain Node.
//
// Run:  node site/harness/resume.test.mjs
//
// This exists because the resume path shipped with zero coverage, and the one bug that
// mattered — a `removeEntry` at the wrong nesting depth deleting every partial download —
// was invisible to both the browser harness (which always downloads clean) and the Rust
// suites. The loader's collaborators (OPFS, fetch) are mocked; the loader itself, the
// manifest wiring, the range arithmetic, and the real streaming SHA-256 all run for real.
//
// Scenarios:
//   A. a shorter-than-manifest partial survives and resumes from its own length
//   B. a full-length file with wrong bytes is cleared and redownloaded
//   C. a longer-than-manifest stale file is cleared and redownloaded
//   D. a corrupted download fails the digest gate, is cleared, and the error names it

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { registerHooks } from "node:module";

// ---------------------------------------------------------------- test manifest fixture
//
// Deterministic content, real digests. CHUNK_BYTES is tiny so one file spans many ranges.
const CONTENT = Uint8Array.from({ length: 1000 }, (_, i) => (i * 31 + 7) & 0xff);
const sha256hex = (bytes) => createHash("sha256").update(bytes).digest("hex");

const FIXTURE = {
  CHUNK_BYTES: 64,
  ENDPOINT_BYTES: 16,
  MODEL_FILES: [
    {
      key: "fttsq",
      asset: "test.bin",
      bytes: CONTENT.length,
      sha256: sha256hex(CONTENT),
      head: sha256hex(CONTENT.subarray(0, 16)),
      tail: sha256hex(CONTENT.subarray(CONTENT.length - 16)),
      text: false,
    },
  ],
};
FIXTURE.TOTAL_BYTES = CONTENT.length;

const fixtureUrl = `data:text/javascript,${encodeURIComponent(
  `const F = ${JSON.stringify(FIXTURE)};` +
    "export const MODEL_FILES = F.MODEL_FILES;" +
    "export const TOTAL_BYTES = F.TOTAL_BYTES;" +
    "export const CHUNK_BYTES = F.CHUNK_BYTES;" +
    "export const ENDPOINT_BYTES = F.ENDPOINT_BYTES;",
)}`;

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith("./model-manifest.js")) {
      return { url: fixtureUrl, shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
});

// ------------------------------------------------------------------------- OPFS mock
//
// Just enough of the OPFS surface for loader.js: named byte buffers, positional writable
// streams (`keepExistingData` honored), and removal. No sync access handles, so the loader
// exercises its main-thread `createWritable` path.
function makeBlob(bytes) {
  return {
    size: bytes.length,
    async arrayBuffer() {
      return bytes.slice().buffer;
    },
    async text() {
      return new TextDecoder().decode(bytes);
    },
    slice(start, end) {
      return makeBlob(bytes.subarray(start, end));
    },
  };
}

function makeStore({ syncWrites = false } = {}) {
  const files = new Map(); // name -> Uint8Array
  const removed = [];
  const modelWrites = [];
  const openWriters = new Set();
  const root = {
    async getFileHandle(name, options = {}) {
      if (!files.has(name)) {
        if (!options.create) throw new DOMException(`NotFound: ${name}`, "NotFoundError");
        files.set(name, new Uint8Array(0));
      }
      return {
        createSyncAccessHandle: !syncWrites ? undefined : async () => {
          const writer = Symbol(name);
          openWriters.add(writer);
          let contents = files.get(name).slice();
          return {
            write(bytes, { at }) {
              modelWrites.push(at);
              const next = new Uint8Array(Math.max(contents.length, at + bytes.length));
              next.set(contents);
              next.set(bytes, at);
              contents = next;
              return bytes.length;
            },
            flush() { files.set(name, contents.slice()); },
            close() { openWriters.delete(writer); },
          };
        },
        async getFile() {
          return makeBlob(files.get(name));
        },
        async createWritable({ keepExistingData = false } = {}) {
          const writer = Symbol(name);
          openWriters.add(writer);
          let buffer = keepExistingData ? files.get(name).slice() : new Uint8Array(0);
          return {
            async write(payload) {
              // loader.js uses {type:"write", position, data}; writeVerified uses a string.
              if (typeof payload === "string") {
                buffer = new TextEncoder().encode(payload);
                return;
              }
              const { position, data } = payload;
              modelWrites.push(position);
              const incoming = new Uint8Array(
                data instanceof ArrayBuffer ? new Uint8Array(data) : data,
              );
              if (position + incoming.length > buffer.length) {
                const grown = new Uint8Array(position + incoming.length);
                grown.set(buffer);
                buffer = grown;
              }
              buffer.set(incoming, position);
            },
            async close() {
              files.set(name, buffer);
              openWriters.delete(writer);
            },
          };
        },
      };
    },
    async removeEntry(name) {
      if (!files.has(name)) throw new DOMException(`NotFound: ${name}`, "NotFoundError");
      files.delete(name);
      removed.push(name);
    },
  };
  return { root, files, removed, modelWrites, openWriters };
}

// ---------------------------------------------------------------------- fetch mock
function installFetch(content, log) {
  globalThis.fetch = async (url, { headers = {} } = {}) => {
    const range = headers.Range ?? headers.range;
    assert.ok(range, `every model fetch must be a range request (got none for ${url})`);
    const match = /bytes=(\d+)-(\d+)/.exec(range);
    assert.ok(match, `unparseable Range: ${range}`);
    const start = Number(match[1]);
    const end = Math.min(Number(match[2]), content.length - 1);
    log.push([start, end]);
    const body = content.subarray(start, end + 1);
    return new Response(body, {
      status: 206,
      headers: { "Content-Range": `bytes ${start}-${end}/${content.length}` },
    });
  };
}

// -------------------------------------------------------------------------- scenarios
let store;
Object.defineProperty(globalThis, "navigator", {
  configurable: true,
  value: { storage: { getDirectory: async () => store.root } },
});

const { ensureModel, clearCache } = await import("../loader.js?v=resume-test");
const quiet = () => {};

// A: a partial survives and resumes from its own length.
{
  store = makeStore();
  const ranges = [];
  installFetch(CONTENT, ranges);
  store.files.set("test.bin", CONTENT.slice(0, 300));
  const out = await ensureModel(quiet);
  assert.deepEqual(store.removed, [], "A: the partial must never be deleted");
  assert.equal(ranges[0][0], 300, `A: first range must start at the partial's length, got ${ranges[0][0]}`);
  assert.deepEqual(store.files.get("test.bin"), CONTENT, "A: resumed file must be complete");
  assert.equal(out.fttsq.bytes, CONTENT.length, "A: loader must report the file");
  console.log("PASS  A: partial download resumes from its own length");
}

// B: full-length wrong bytes → cleared and redownloaded.
{
  store = makeStore();
  const ranges = [];
  installFetch(CONTENT, ranges);
  // Corrupt inside the HEAD endpoint window: the cached-file fast path verifies endpoints
  // only (DISC-004's documented tradeoff — a middle flip is invisible to it by design), so
  // this is the corruption class the fast path promises to catch.
  const wrong = CONTENT.slice();
  wrong[5] ^= 0xff;
  store.files.set("test.bin", wrong);
  await ensureModel(quiet);
  assert.deepEqual(store.removed, ["test.bin"], "B: the corrupt full-length file must be cleared");
  assert.equal(ranges[0][0], 0, "B: the redownload must start from zero");
  assert.deepEqual(store.files.get("test.bin"), CONTENT, "B: redownloaded file must be correct");
  console.log("PASS  B: corrupt full-length file is cleared and redownloaded");
}

// C: longer than the manifest (stale) → cleared and redownloaded.
{
  store = makeStore();
  const ranges = [];
  installFetch(CONTENT, ranges);
  const stale = new Uint8Array(1200);
  stale.set(CONTENT);
  store.files.set("test.bin", stale);
  await ensureModel(quiet);
  assert.deepEqual(store.removed, ["test.bin"], "C: the stale longer file must be cleared");
  assert.deepEqual(store.files.get("test.bin"), CONTENT, "C: redownloaded file must be correct");
  console.log("PASS  C: stale longer-than-manifest file is cleared and redownloaded");
}

// D: a corrupting transport fails the digest gate loudly and clears the file.
{
  store = makeStore();
  const ranges = [];
  const corrupted = CONTENT.slice();
  corrupted[123] ^= 0xff;
  installFetch(corrupted, ranges);
  await assert.rejects(
    () => ensureModel(quiet),
    /digest mismatch/,
    "D: a wrong digest must reject",
  );
  assert.ok(store.removed.includes("test.bin"), "D: the failed download must be cleared for retry");
  console.log("PASS  D: digest gate clears a corrupted download and reports it");
}

// A mirror error cannot append a wrong or incomplete range, exhaust the heap,
// or leave the caller repeatedly requesting an empty range.
for (const [offset, status, contentRange, size, expected, expectedAttempts = 1] of [
  [0, 404, null, 0, /HTTP 404/],
  [0, 200, null, 1000, /expected bytes 0-63/],
  [300, 200, null, 1000, /expected bytes 300-363/],
  [300, 206, "bytes 0-63/1000", 64, /expected bytes 300-363/],
  [300, 206, "bytes 300-363/1000", 0, /expected 64 bytes, received 0/, 3],
  [300, 206, "bytes 300-363/1000", 11, /expected 64 bytes, received 11/, 3],
  [300, 206, "bytes 300-363/1000", 65, /response exceeds 64 bytes/],
]) {
  store = makeStore();
  store.files.set("test.bin", CONTENT.slice(0, offset));
  let calls = 0;
  globalThis.fetch = async () => {
    calls++;
    return new Response(new Uint8Array(size), {
      status,
      headers: contentRange ? { "Content-Range": contentRange } : {},
    });
  };
  await assert.rejects(() => ensureModel(quiet), expected);
  assert.equal(calls, expectedAttempts);
  assert.deepEqual(store.files.get("test.bin"), CONTENT.slice(0, offset));
  const ranges = [];
  installFetch(CONTENT, ranges);
  await ensureModel(quiet);
  assert.equal(ranges[0][0], offset);
}
console.log("PASS  E: rejected range responses preserve a resumable prefix");

// The strict verification switch must override a previous verification marker.
{
  store = makeStore();
  installFetch(CONTENT, []);
  await ensureModel(quiet);
  store.files.get("test.bin")[500] ^= 0xff;
  globalThis.location = { search: "?fullverify" };
  const strict = await import("../loader.js?v=strict-resume-test");
  await strict.ensureModel(quiet);
  assert.deepEqual(store.removed, ["test.bin"]);
  assert.deepEqual(store.files.get("test.bin"), CONTENT);
  console.log("PASS  F: fullverify detects interior damage with a matching marker");
}

// A worker that flushed the final range but died before comparing the full
// hash cannot accidentally promote a damaged interior on the next visit.
{
  store = makeStore();
  const corrupt = CONTENT.slice();
  corrupt[500] ^= 0xff;
  store.files.set("test.bin", corrupt);
  store.files.set("verified.json", new TextEncoder().encode(
    JSON.stringify({ "test.bin": { downloading: true } }),
  ));
  installFetch(CONTENT, []);
  await ensureModel(quiet);
  assert.deepEqual(store.removed, ["test.bin"]);
  assert.deepEqual(store.files.get("test.bin"), CONTENT);
  console.log("PASS  G: crash after final write forces verification before use");
}

// The next network request may never return. Earlier ranges must already be
// durable while the worker and its open file handle are still alive.
{
  store = makeStore({ syncWrites: true });
  installFetch(CONTENT, []);
  const rangedFetch = globalThis.fetch;
  let attempts = 0;
  globalThis.fetch = async (url, options) => {
    if (options.headers.Range === "bytes=64-127") {
      attempts++;
      assert.deepEqual(store.files.get("test.bin"), CONTENT.slice(0, 64));
      throw new Error("network interrupted");
    }
    return rangedFetch(url, options);
  };
  await assert.rejects(() => ensureModel(quiet), /network interrupted/);
  assert.equal(attempts, 3, "H: transient failures exhaust a finite retry budget");
  assert.deepEqual(store.modelWrites, [0]);
  const ranges = [];
  installFetch(CONTENT, ranges);
  await ensureModel(quiet);
  assert.equal(ranges[0][0], 64);
  assert.deepEqual(store.files.get("test.bin"), CONTENT);
  console.log("PASS  H: worker flushes each range before requesting the next");
}

// A short-lived upstream outage followed by an interrupted response body must retry
// the same range. Even bytes yielded by that body must never hit either OPFS path.
for (const syncWrites of [false, true]) {
  store = makeStore({ syncWrites });
  const committedRanges = [];
  installFetch(CONTENT, committedRanges);
  const rangedFetch = globalThis.fetch;
  let attempts = 0;
  globalThis.fetch = async (url, options) => {
    if (options.headers.Range === "bytes=64-127") {
      attempts++;
      if (attempts === 1) return new Response(null, { status: 503 });
      if (attempts === 2) {
        let delivered = false;
        return new Response(new ReadableStream({
          pull(controller) {
            if (delivered) controller.error(new TypeError("connection reset"));
            else {
              controller.enqueue(new Uint8Array(11).fill(0xff));
              delivered = true;
            }
          },
        }), { status: 206, headers: { "Content-Range": "bytes 64-127/1000" } });
      }
    }
    return rangedFetch(url, options);
  };
  const progress = [];
  await ensureModel((event) => {
    if (event.phase === "downloading") progress.push(event.bytesDone);
  });
  const expectedOffsets = committedRanges.map(([start]) => start);
  assert.equal(attempts, 3);
  assert.deepEqual(expectedOffsets, Array.from({ length: 16 }, (_, i) => i * 64));
  assert.deepEqual(store.modelWrites, expectedOffsets);
  assert.deepEqual(progress, expectedOffsets);
  assert.deepEqual(store.files.get("test.bin"), CONTENT);
}
console.log("PASS  I: transient HTTP and body failures retry one range with exact write and progress accounting");

// Keep long server cooldowns and deliberate aborts under caller control.
for (const [failure, expected] of [
  [() => new Response(null, { status: 429, headers: { "Retry-After": "3600" } }), /HTTP 429/],
  [() => { throw new DOMException("cancelled by caller", "AbortError"); }, /cancelled by caller/],
]) {
  store = makeStore();
  let attempts = 0;
  globalThis.fetch = async () => {
    attempts++;
    return failure();
  };
  await assert.rejects(() => ensureModel(quiet), expected);
  assert.equal(attempts, 1);
  assert.deepEqual(store.modelWrites, []);
}
console.log("PASS  J: abort and excessive Retry-After return control with the prefix intact");


// Drive real loader timers with a virtual monotonic clock. Yield through the
// original timer between ticks so every pending microtask runs before moving
// time forward; no test waits a real minute for the inactivity deadline.
async function withRangeClock(run) {
  const realSetTimeout = globalThis.setTimeout;
  const realClearTimeout = globalThis.clearTimeout;
  const performanceDescriptor = Object.getOwnPropertyDescriptor(globalThis, "performance");
  const timers = new Map();
  let now = 0;
  let nextId = 0;
  globalThis.setTimeout = (fn, delay = 0) => {
    const id = ++nextId;
    timers.set(id, { at: now + delay, fn });
    return id;
  };
  globalThis.clearTimeout = (id) => timers.delete(id);
  Object.defineProperty(globalThis, "performance", {
    configurable: true,
    value: { now: () => now },
  });
  const settle = async (promise) => {
    let done = false;
    let value;
    let rejected = false;
    let failure;
    promise.then(
      (result) => { done = true; value = result; },
      (error) => { done = true; rejected = true; failure = error; },
    );
    for (let turn = 0; turn < 512 && !done; turn++) {
      await new Promise((resolve) => realSetTimeout(resolve, 0));
      if (done) break;
      const next = [...timers.entries()].sort((a, b) => a[1].at - b[1].at)[0];
      assert.ok(next, "a pending download must have a deadline or a retry timer");
      now = Math.max(now, next[1].at);
      timers.delete(next[0]);
      next[1].fn();
    }
    assert.ok(done, "the download must settle within the finite retry budget");
    assert.equal(timers.size, 0, "settled downloads must leave no deadline timers");
    if (rejected) throw failure;
    return value;
  };
  try {
    return await run({ settle, now: () => now, elapse: (ms) => { now += ms; } });
  } finally {
    globalThis.setTimeout = realSetTimeout;
    globalThis.clearTimeout = realClearTimeout;
    if (performanceDescriptor) Object.defineProperty(globalThis, "performance", performanceDescriptor);
    else delete globalThis.performance;
  }
}

// Headers that never arrive must abort and retry the same range. The complete
// prefix remains durable in both OPFS modes and no timed-out bytes are counted.
for (const syncWrites of [false, true]) {
  store = makeStore({ syncWrites });
  store.files.set("test.bin", CONTENT.slice(0, 64));
  const ranges = [];
  installFetch(CONTENT, ranges);
  const rangedFetch = globalThis.fetch;
  const stalledSignals = [];
  let attempts = 0;
  globalThis.fetch = (url, options) => {
    if (options.headers.Range === "bytes=64-127" && ++attempts === 1) {
      stalledSignals.push(options.signal);
      return new Promise(() => {});
    }
    return rangedFetch(url, options);
  };
  await withRangeClock(async ({ settle, now }) => {
    await settle(ensureModel(quiet));
    assert.ok(now() >= 60_000, "K: the first range must have hit its inactivity deadline");
  });
  assert.equal(stalledSignals.length, 1);
  assert.equal(stalledSignals[0].aborted, true, "K: stalled header fetch must be aborted");
  assert.equal(ranges[0][0], 64, "K: retry starts at the previously committed prefix");
  assert.deepEqual(store.modelWrites, ranges.map(([start]) => start));
  assert.deepEqual(store.files.get("test.bin"), CONTENT);
  assert.equal(store.openWriters.size, 0);
}
console.log("PASS  K: stalled headers are aborted and the same range recovers without losing its prefix");

// A body that yields only part of its range and then stalls must never be
// committed. Deliberately make cancel() hang too: cleanup cannot hold the
// origin-wide cache lock or either OPFS writer hostage.
for (const syncWrites of [false, true]) {
  store = makeStore({ syncWrites });
  store.files.set("test.bin", CONTENT.slice(0, 64));
  const signals = [];
  let cancelled = 0;
  let released = 0;
  let lockHeld = false;
  navigator.locks = {
    async request(name, operation) {
      assert.equal(name, "ftts-model-cache");
      assert.equal(lockHeld, false);
      lockHeld = true;
      try {
        return await operation();
      } finally {
        lockHeld = false;
      }
    },
  };
  globalThis.fetch = async (url, options) => {
    signals.push(options.signal);
    let reads = 0;
    return {
      status: 206,
      headers: { get: () => "bytes 64-127/1000" },
      body: {
        getReader: () => ({
          read: () => ++reads === 1
            ? Promise.resolve({ done: false, value: new Uint8Array(11).fill(0xff) })
            : new Promise(() => {}),
          cancel: () => { cancelled++; return new Promise(() => {}); },
          releaseLock: () => { released++; },
        }),
      },
    };
  };
  try {
    await withRangeClock(async ({ settle }) => {
      await assert.rejects(() => settle(ensureModel(quiet)), /response body stalled/);
    });
    assert.equal(signals.length, 3, "L: a stalled body exhausts the same finite retry budget");
    assert.ok(signals.every((signal) => signal.aborted));
    assert.equal(cancelled, 3);
    assert.equal(released, 3);
    assert.equal(lockHeld, false, "L: another cache operation can acquire the origin lock");
    assert.equal(store.openWriters.size, 0, "L: every OPFS writer must be closed");
    assert.deepEqual(store.modelWrites, []);
    assert.deepEqual(store.files.get("test.bin"), CONTENT.slice(0, 64));
    const ranges = [];
    installFetch(CONTENT, ranges);
    await ensureModel(quiet);
    assert.equal(ranges[0][0], 64);
    assert.deepEqual(store.files.get("test.bin"), CONTENT);
  } finally {
    delete navigator.locks;
  }
}
console.log("PASS  L: stalled bodies release transport, cache lock and OPFS handles with a resumable prefix");

// Healthy progress refreshes the deadline. This one range takes 80 seconds,
// longer than the 60-second inactivity budget, but delivers bytes every 20.
{
  store = makeStore();
  installFetch(CONTENT, []);
  const rangedFetch = globalThis.fetch;
  let signal;
  let released = 0;
  globalThis.fetch = async (url, options) => {
    if (options.headers.Range !== "bytes=0-63") return rangedFetch(url, options);
    signal = options.signal;
    let offset = 0;
    return {
      status: 206,
      headers: { get: () => "bytes 0-63/1000" },
      body: {
        getReader: () => ({
          read: () => {
            if (offset === 64) return Promise.resolve({ done: true });
            const value = CONTENT.slice(offset, offset + 16);
            offset += value.length;
            return new Promise((resolve) => setTimeout(() => resolve({ done: false, value }), 20_000));
          },
          cancel: () => assert.fail("M: healthy response must not be cancelled"),
          releaseLock: () => { released++; },
        }),
      },
    };
  };
  await withRangeClock(async ({ settle, now }) => {
    await settle(ensureModel(quiet));
    assert.ok(now() >= 80_000);
  });
  assert.equal(signal.aborted, false, "M: duration alone must not abort a progressing range");
  assert.equal(released, 1);
  assert.deepEqual(store.files.get("test.bin"), CONTENT);
}
console.log("PASS  M: slow but progressing ranges outlive the inactivity budget");

// An HTTP failure's body cancellation can also stall. Retrying the request
// must not depend on that cancellation promise ever settling.
{
  store = makeStore();
  installFetch(CONTENT, []);
  const rangedFetch = globalThis.fetch;
  let calls = 0;
  let cancelled = 0;
  let signal;
  globalThis.fetch = async (url, options) => {
    if (calls++ > 0) return rangedFetch(url, options);
    signal = options.signal;
    return {
      status: 503,
      headers: { get: () => null },
      body: { cancel: () => { cancelled++; return new Promise(() => {}); } },
    };
  };
  await withRangeClock(async ({ settle }) => { await settle(ensureModel(quiet)); });
  assert.equal(signal.aborted, true);
  assert.equal(cancelled, 1);
  assert.deepEqual(store.files.get("test.bin"), CONTENT);
}
console.log("PASS  N: a hanging HTTP-error cleanup cannot prevent a successful retry");

// Empty reads are not evidence of progress and must not defeat the watchdog.
{
  store = makeStore();
  const signals = [];
  globalThis.fetch = async (url, options) => {
    signals.push(options.signal);
    let timer;
    return {
      status: 206,
      headers: { get: () => "bytes 0-63/1000" },
      body: {
        getReader: () => ({
          read: () => new Promise((resolve) => {
            timer = setTimeout(() => resolve({ done: false, value: new Uint8Array(0) }), 20_000);
          }),
          cancel: () => { clearTimeout(timer); return Promise.resolve(); },
          releaseLock: () => {},
        }),
      },
    };
  };
  await withRangeClock(async ({ settle }) => {
    await assert.rejects(() => settle(ensureModel(quiet)), /response body stalled/);
  });
  assert.equal(signals.length, 3);
  assert.ok(signals.every((signal) => signal.aborted));
  assert.deepEqual(store.modelWrites, []);
  assert.equal(store.openWriters.size, 0);
}
console.log("PASS  O: zero-byte chunks cannot keep a stalled download alive");


// Already-queued empty reads can resolve before every timer task. The loader
// must both yield to those tasks and check the absolute deadline before reading
// again. Charge deterministic processing time to each immediate empty read.
{
  store = makeStore();
  const signals = [];
  let reads = 0;
  await withRangeClock(async ({ settle, elapse }) => {
    globalThis.fetch = async (url, options) => {
      signals.push(options.signal);
      let yielded = false;
      let rangeReads = 0;
      setTimeout(() => { yielded = true; }, 0);
      return {
        status: 206,
        headers: { get: () => "bytes 0-63/1000" },
        body: {
          getReader: () => ({
            read: () => {
              if (rangeReads++ > 0) assert.ok(yielded, "P: empty reads must yield to timer tasks");
              reads++;
              elapse(20_000);
              return Promise.resolve({ done: false, value: new Uint8Array(0) });
            },
            cancel: () => Promise.resolve(),
            releaseLock: () => {},
          }),
        },
      };
    };
    await assert.rejects(() => settle(ensureModel(quiet)), /response body stalled/);
  });
  assert.equal(signals.length, 3);
  assert.equal(reads, 9, "P: no additional read may begin at an expired deadline");
  assert.ok(signals.every((signal) => signal.aborted));
  assert.deepEqual(store.modelWrites, []);
  assert.equal(store.openWriters.size, 0);
}
console.log("PASS  P: immediately resolved empty reads cannot starve timers or outrun the deadline");


// A JSON document is not necessarily an object. Null, primitive and array
// ledgers must all recover through the normal resume path, as must broken JSON.
for (const marker of ["null", "true", "false", "7", "1e309", '"ready"', "[]", "[1,2]", "{broken"]) {
  store = makeStore();
  store.files.set("verified.json", new TextEncoder().encode(marker));
  store.files.set("test.bin", CONTENT.slice(0, 300));
  const ranges = [];
  installFetch(CONTENT, ranges);
  await ensureModel(quiet);
  assert.equal(ranges[0][0], 300, "Q: malformed metadata must not discard the completed prefix");
  assert.deepEqual(store.files.get("test.bin"), CONTENT);
  const repaired = JSON.parse(new TextDecoder().decode(store.files.get("verified.json")));
  assert.equal(Array.isArray(repaired), false);
  assert.deepEqual(repaired["test.bin"], { bytes: CONTENT.length, sha256: FIXTURE.MODEL_FILES[0].sha256 });
  assert.equal(store.openWriters.size, 0);
}
console.log("PASS  Q: malformed ledger roots recover without losing a resumable prefix");

// Invalid entries must not be trusted, and a pending marker takes precedence
// over stale completed-receipt fields. Keep the existing endpoint fallback for
// a missing/invalid receipt; only a pending download mandates a full digest.
for (const entry of [
  null, [], true, 7, "ready", {},
  { bytes: String(CONTENT.length), sha256: FIXTURE.MODEL_FILES[0].sha256 },
  { bytes: -1, sha256: FIXTURE.MODEL_FILES[0].sha256 },
  { bytes: 1000.5, sha256: FIXTURE.MODEL_FILES[0].sha256 },
  { bytes: Number.MAX_SAFE_INTEGER + 1, sha256: FIXTURE.MODEL_FILES[0].sha256 },
  { bytes: CONTENT.length, sha256: null },
  { bytes: CONTENT.length, sha256: "not-a-digest" },
]) {
  store = makeStore();
  store.files.set("verified.json", new TextEncoder().encode(JSON.stringify({ "test.bin": entry })));
  store.files.set("test.bin", CONTENT.slice());
  const phases = [];
  globalThis.fetch = () => assert.fail("R: a correct cached file does not need a download");
  await ensureModel(({ phase }) => phases.push(phase));
  assert.deepEqual(phases, ["verifying", "cached"]);
  const repaired = JSON.parse(new TextDecoder().decode(store.files.get("verified.json")));
  assert.deepEqual(repaired["test.bin"], { bytes: CONTENT.length, sha256: FIXTURE.MODEL_FILES[0].sha256 });
}
{
  store = makeStore();
  const corrupt = CONTENT.slice();
  corrupt[500] ^= 0xff; // both endpoint windows still match
  store.files.set("test.bin", corrupt);
  store.files.set("verified.json", new TextEncoder().encode(JSON.stringify({
    "test.bin": { downloading: true, bytes: CONTENT.length, sha256: FIXTURE.MODEL_FILES[0].sha256 },
  })));
  installFetch(CONTENT, []);
  await ensureModel(quiet);
  assert.deepEqual(store.removed, ["test.bin"]);
  assert.deepEqual(store.files.get("test.bin"), CONTENT);
}
console.log("PASS  R: invalid receipts are reverified and pending downloads cannot inherit stale trust");

// Valid completed receipts retain the existing memo fast path.
{
  store = makeStore();
  store.files.set("test.bin", CONTENT.slice());
  store.files.set("verified.json", new TextEncoder().encode(JSON.stringify({
    "test.bin": { bytes: CONTENT.length, sha256: FIXTURE.MODEL_FILES[0].sha256 },
  })));
  globalThis.fetch = () => assert.fail("S: a verified cache must not download");
  const phases = [];
  await ensureModel(({ phase }) => phases.push(phase));
  assert.deepEqual(phases, ["cached"], "S: a valid receipt must not trigger a rehash");
  assert.deepEqual(store.modelWrites, []);
}
console.log("PASS  S: completed cache receipts preserve the existing fast path");

// Clearing removes only the known model assets, old staging names and ledger;
// absent entries are a successful no-op, including repeated clears.
{
  store = makeStore();
  const unrelated = new Uint8Array([9, 8, 7]);
  store.files.set("notes.txt", unrelated);
  store.files.set("test.bin", CONTENT.slice());
  store.files.set("test.bin.part", CONTENT.slice(0, 100));
  store.files.set("verified.json", new TextEncoder().encode("{}"));
  await clearCache();
  assert.deepEqual(store.removed, ["verified.json", "test.bin", "test.bin.part"]);
  assert.deepEqual([...store.files.keys()], ["notes.txt"]);
  assert.deepEqual(store.files.get("notes.txt"), unrelated);
  await clearCache();
  assert.deepEqual([...store.files.keys()], ["notes.txt"]);
}
console.log("PASS  T: cache clearing tolerates absent assets and preserves unrelated files");

// A real removal failure must reach the caller. The failed file stays intact,
// the origin lock releases, and a later retry can finish the clear.
{
  store = makeStore();
  store.files.set("notes.txt", new Uint8Array([9]));
  store.files.set("test.bin", CONTENT.slice());
  store.files.set("test.bin.part", CONTENT.slice(0, 100));
  store.files.set("verified.json", new TextEncoder().encode("{}"));
  const remove = store.root.removeEntry;
  const blocked = new DOMException("file is busy", "NoModificationAllowedError");
  store.root.removeEntry = async (name) => {
    if (name === "test.bin") throw blocked;
    return remove(name);
  };
  let lockHeld = false;
  navigator.locks = {
    async request(name, operation) {
      assert.equal(name, "ftts-model-cache");
      assert.equal(lockHeld, false);
      lockHeld = true;
      try { return await operation(); } finally { lockHeld = false; }
    },
  };
  try {
    let failure;
    try { await clearCache(); } catch (error) { failure = error; }
    assert.ok(failure, "U: an occupied model file must not report a successful clear");
    assert.ok(/test.bin.*file is busy/.test(failure.message));
    assert.equal(failure.cause, blocked);
    assert.equal(lockHeld, false);
    assert.deepEqual(store.removed, ["verified.json"], "U: failed clear must invalidate old trust");
    assert.deepEqual(store.files.get("test.bin"), CONTENT);
    assert.deepEqual(store.files.get("test.bin.part"), CONTENT.slice(0, 100));
    assert.deepEqual(store.files.get("notes.txt"), new Uint8Array([9]));
    store.root.removeEntry = remove;
    await clearCache();
    assert.deepEqual([...store.files.keys()], ["notes.txt"]);
    assert.equal(lockHeld, false);
  } finally {
    delete navigator.locks;
  }
}
console.log("PASS  U: removal failures are reported, release the cache lock and allow retry");

// Invalidate trust before touching model bytes. If the marker itself cannot be
// removed, stop immediately instead of leaving stale receipts for deleted files.
{
  store = makeStore();
  store.files.set("verified.json", new TextEncoder().encode("{}"));
  store.files.set("test.bin", CONTENT.slice());
  store.files.set("notes.txt", new Uint8Array([4, 5, 6]));
  const remove = store.root.removeEntry;
  const attempted = [];
  store.root.removeEntry = async (name) => {
    attempted.push(name);
    if (name === "verified.json") throw new DOMException("permission denied", "NotAllowedError");
    return remove(name);
  };
  await assert.rejects(() => clearCache(), /verified.json.*permission denied/);
  assert.deepEqual(attempted, ["verified.json"]);
  assert.deepEqual(store.removed, []);
  assert.deepEqual(store.files.get("test.bin"), CONTENT);
  assert.deepEqual(store.files.get("notes.txt"), new Uint8Array([4, 5, 6]));
  store.root.removeEntry = remove;
  await clearCache();
  assert.deepEqual([...store.files.keys()], ["notes.txt"]);
}
console.log("PASS  V: a marker-removal failure stops before modifying model assets");

// The page probes cache sizes before the worker owns the origin lock. Its
// automatic load may verify a complete cache, but repair requires consent.
for (const cached of [null, CONTENT.slice(0, 300), new Uint8Array(1200), new Uint8Array(1000)]) {
  store = makeStore();
  if (cached) store.files.set("test.bin", cached);
  const ranges = [];
  installFetch(CONTENT, ranges);
  await assert.rejects(() => ensureModel(quiet, { cacheOnly: true }), /needs repair.*test.bin/);
  assert.deepEqual(ranges, []);
  assert.deepEqual(store.removed, []);
  assert.deepEqual(store.modelWrites, []);
  assert.equal(store.files.get("test.bin"), cached ?? undefined);
  await ensureModel(quiet);
  assert.equal(ranges[0][0], cached?.length === 300 ? 300 : 0);
  assert.deepEqual(store.files.get("test.bin"), CONTENT);
}
{
  store = makeStore();
  store.files.set("test.bin", CONTENT.slice());
  globalThis.fetch = () => assert.fail("a complete cache must work offline");
  const files = await ensureModel(quiet, { cacheOnly: true });
  assert.equal(files.fttsq.bytes, CONTENT.length);
}
console.log("PASS  W: automatic cache reads stay offline and explicit repair resumes");

function deferred() {
  let resolve;
  const promise = new Promise((done) => { resolve = done; });
  return { promise, resolve };
}

async function bounded(operation) {
  let timer;
  try {
    return await Promise.race([operation, new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error("cancellation did not settle promptly")), 1000);
    })]);
  } finally { clearTimeout(timer); }
}

// Cancellation must not depend on fetch/read/cancel honoring AbortSignal. Only
// complete ranges are committed, in both sync and transactional OPFS modes.
for (const syncWrites of [true, false]) {
  for (const phase of ["headers", "body"]) {
    store = makeStore({ syncWrites });
    const ranges = [];
    installFetch(CONTENT, ranges);
    const healthyFetch = globalThis.fetch;
    const entered = deferred();
    let transport, bodyCancelled = false;
    globalThis.fetch = (url, options) => {
      if (options.headers.Range === "bytes=0-63") return healthyFetch(url, options);
      transport = options.signal;
      if (phase === "headers") {
        entered.resolve();
        return new Promise(() => {});
      }
      return {
        status: 206,
        headers: new Headers({ "Content-Range": "bytes 64-127/1000" }),
        body: { getReader: () => ({
          read() { entered.resolve(); return new Promise(() => {}); },
          cancel() { bodyCancelled = true; return new Promise(() => {}); },
          releaseLock() {},
        }) },
      };
    };
    const controller = new AbortController();
    const pending = ensureModel(quiet, { signal: controller.signal });
    const cancelled = assert.rejects(pending, { name: "AbortError" });
    await entered.promise;
    controller.abort();
    await bounded(cancelled);
    assert.equal(transport.aborted, true);
    assert.equal(bodyCancelled, phase === "body");
    assert.equal(store.openWriters.size, 0);
    assert.deepEqual(store.files.get("test.bin"), CONTENT.slice(0, 64));
    assert.deepEqual(store.modelWrites, [0]);
    assert.deepEqual(store.removed, []);
    assert.deepEqual(JSON.parse(await makeBlob(store.files.get("verified.json")).text())["test.bin"],
      { downloading: true });
    const resumed = [];
    installFetch(CONTENT, resumed);
    await ensureModel(quiet);
    assert.equal(resumed[0][0], 64);
    assert.deepEqual(store.files.get("test.bin"), CONTENT);
  }
}
console.log("PASS  X: cancellation aborts stalled transports, closes writers and resumes the exact committed prefix");

{
  store = makeStore({ syncWrites: true });
  const retrying = deferred();
  let fetches = 0;
  globalThis.fetch = () => {
    fetches++;
    retrying.resolve();
    return new Response("retry later", { status: 429, headers: { "Retry-After": "30" } });
  };
  const controller = new AbortController();
  const pending = ensureModel(quiet, { signal: controller.signal });
  const cancelled = assert.rejects(pending, { name: "AbortError" });
  await retrying.promise;
  await new Promise((resolve) => setTimeout(resolve, 0));
  controller.abort();
  await bounded(cancelled);
  assert.equal(fetches, 1, "cancelling retry backoff must not issue another request");
  assert.equal(store.openWriters.size, 0);
  assert.equal(store.files.get("test.bin").length, 0);
}
console.log("PASS  Y: cancellation interrupts server-directed retry backoff");

{
  store = makeStore();
  const waiting = deferred();
  let requests = 0;
  navigator.locks = {
    request(name, { signal }, operation) {
      assert.equal(name, "ftts-model-cache");
      assert.equal(typeof operation, "function");
      requests++;
      waiting.resolve();
      return new Promise((_, reject) => {
        signal.addEventListener("abort", () => reject(signal.reason), { once: true });
        // Another tab retains this lock for the entire cancellation.
      });
    },
  };
  const controller = new AbortController();
  try {
    const pending = ensureModel(quiet, { signal: controller.signal });
    const cancelled = assert.rejects(pending, { name: "AbortError" });
    await waiting.promise;
    controller.abort();
    await bounded(cancelled);
    assert.equal(requests, 1);
    assert.equal(store.files.size, 0, "cancelled queued lock must not open or mutate OPFS");
    assert.equal(store.openWriters.size, 0);
  } finally { delete navigator.locks; }
  const ranges = [];
  installFetch(CONTENT, ranges);
  await ensureModel(quiet);
  assert.deepEqual(store.files.get("test.bin"), CONTENT);
}
console.log("PASS  Z: a queued cache-lock request cancels before any storage mutation and can retry");

{
  store = makeStore();
  store.files.set("test.bin", CONTENT.slice());
  const opened = deferred(), read = deferred();
  const getFileHandle = store.root.getFileHandle;
  store.root.getFileHandle = async (name, options) => {
    const handle = await getFileHandle(name, options);
    if (name !== "test.bin") return handle;
    const getFile = handle.getFile;
    handle.getFile = async () => {
      const blob = await getFile();
      const slice = blob.slice;
      blob.slice = (start, end) => {
        const piece = slice(start, end);
        piece.arrayBuffer = async () => {
          opened.resolve();
          await read.promise;
          return CONTENT.slice(start, end).buffer;
        };
        return piece;
      };
      return blob;
    };
    return handle;
  };
  const controller = new AbortController();
  const pending = ensureModel(quiet, { fullVerify: true, signal: controller.signal });
  const cancelled = assert.rejects(pending, { name: "AbortError" });
  await opened.promise;
  controller.abort();
  await bounded(cancelled);
  assert.deepEqual(store.files.get("test.bin"), CONTENT);
  assert.equal(store.files.has("verified.json"), false, "cancelled verification must not publish trust");
  read.resolve();
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(store.files.has("verified.json"), false, "a late read must not publish a receipt");
  store.root.getFileHandle = getFileHandle;
  globalThis.fetch = () => assert.fail("verification retry must stay offline");
  await ensureModel(quiet, { fullVerify: true, cacheOnly: true });
  assert.equal(JSON.parse(await makeBlob(store.files.get("verified.json")).text())["test.bin"].sha256,
    FIXTURE.MODEL_FILES[0].sha256);
}
console.log("PASS AA: cancelled verification preserves bytes and cannot publish late trust");

// GH#10: when OPFS writable.write fails AND writable.close subsequently throws WebKit's
// "Cannot close a writable stream that is closed or errored", the original write error
// must stay primary while attaching closeError and non-sensitive storage diagnostics.
{
  store = makeStore({ syncWrites: false });
  installFetch(CONTENT, []);
  const getFileHandle = store.root.getFileHandle;
  store.root.getFileHandle = async (name, options) => {
    const handle = await getFileHandle(name, options);
    if (name !== "test.bin") return handle;
    const origCreateWritable = handle.createWritable;
    handle.createWritable = async (opts) => {
      const w = await origCreateWritable(opts);
      let writes = 0;
      return {
        async write(chunk) {
          writes++;
          if (writes === 2) {
            const quotaErr = new Error("QuotaExceededError: origin storage full");
            quotaErr.name = "QuotaExceededError";
            throw quotaErr;
          }
          return w.write(chunk);
        },
        async close() {
          throw new TypeError("Cannot close a writable stream that is closed or errored");
        },
      };
    };
    return handle;
  };
  navigator.storage.estimate = async () => ({ usage: 970_000_000, quota: 1_000_000_000 });
  navigator.storage.persisted = async () => false;
  try {
    let caught = null;
    try {
      await ensureModel(quiet);
    } catch (err) {
      caught = err;
    }
    assert.ok(caught, "AB: download failure must reject");
    assert.match(caught.message, /QuotaExceededError: origin storage full/);
    assert.match(caught.message, /close also failed: Cannot close a writable stream/);
    assert.match(caught.message, /usage=970000000/);
    assert.match(caught.message, /quota=1000000000/);
    assert.match(caught.message, /available=30000000/);
    assert.match(caught.message, /persisted=false/);
    assert.equal(caught.cause?.name, "QuotaExceededError");
    assert.equal(caught.closeError?.name, "TypeError");
    assert.equal(caught.writerMode, "writable-stream");
    assert.deepEqual(caught.storageDiagnostics, {
      usage: 970_000_000,
      quota: 1_000_000_000,
      available: 30_000_000,
      persisted: false,
    });
  } finally {
    delete navigator.storage.estimate;
    delete navigator.storage.persisted;
  }
}
console.log("PASS AB: errored writable close preserves original write cause and storage diagnostics");

// GH#10: when every write succeeds and only writable.close fails, the close error stays fatal
// and still carries non-sensitive storage estimate/persistence metadata.
{
  store = makeStore({ syncWrites: false });
  installFetch(CONTENT, []);
  const getFileHandle = store.root.getFileHandle;
  store.root.getFileHandle = async (name, options) => {
    const handle = await getFileHandle(name, options);
    if (name !== "test.bin") return handle;
    const origCreateWritable = handle.createWritable;
    handle.createWritable = async (opts) => {
      const w = await origCreateWritable(opts);
      return {
        write: (chunk) => w.write(chunk),
        async close() {
          throw new TypeError("Cannot close a writable stream that is closed or errored");
        },
      };
    };
    return handle;
  };
  navigator.storage.estimate = async () => ({ usage: 500_000, quota: 2_000_000 });
  navigator.storage.persisted = async () => true;
  try {
    let caught = null;
    try {
      await ensureModel(quiet);
    } catch (err) {
      caught = err;
    }
    assert.ok(caught, "AC: close failure on otherwise complete download must still reject");
    assert.match(caught.message, /Cannot close a writable stream/);
    assert.match(caught.message, /persisted=true/);
    assert.equal(caught.closeError, undefined);
    assert.equal(caught.storageDiagnostics?.available, 1_500_000);
  } finally {
    delete navigator.storage.estimate;
    delete navigator.storage.persisted;
  }
}
console.log("PASS AC: close-only failure stays fatal with storage estimate/persistence metadata");

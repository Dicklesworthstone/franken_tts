// Exercise the deployed Pages handler with actual Fetch/Streams APIs and controlled origins.
import assert from "node:assert/strict";
import test from "node:test";
import { onRequestGet } from "./functions/model/[[path]].js";

const turn = () => new Promise(resolve => setImmediate(resolve));
const deferred = () => {
  let resolve;
  const promise = new Promise(yes => { resolve = yes; });
  return { promise, resolve };
};

function trackedBody(samples = [2, 3, 4, 5], { stuckCancel = false } = {}) {
  let reads = 0, cancelled = 0;
  const body = new ReadableStream({
    pull(controller) {
      if (++reads === 1) controller.enqueue(Uint8Array.from(samples));
      else controller.close();
    },
    cancel() {
      cancelled++;
      if (stuckCancel) return new Promise(() => {});
    },
  }, { highWaterMark: 0 });
  return { body, get reads() { return reads; }, get cancelled() { return cancelled; } };
}

function upstream({ status = 206, headers = {}, source = trackedBody() } = {}) {
  const fields = new Headers({
    "content-type": "application/octet-stream", "content-length": "4",
    "content-range": "bytes 2-5/10", "accept-ranges": "bytes", etag: '"pinned"',
  });
  for (const [name, value] of Object.entries(headers)) {
    if (value === null) fields.delete(name);
    else fields.set(name, value);
  }
  return { response: new Response(source?.body ?? null, { status, headers: fields }), source };
}

function r2({ offset = 2, length = 4, size = 10, source = trackedBody() } = {}) {
  return { size, range: { offset, length }, body: source.body, httpEtag: '"r2-pinned"' };
}

function fixture(t, fetchOrigin, bucket) {
  const calls = [], timers = [];
  t.mock.method(globalThis, "fetch", async request => {
    calls.push(request);
    return fetchOrigin(request, calls.length);
  });
  t.mock.method(globalThis, "setTimeout", (fn, ms) => {
    const timer = { fn, ms, active: true };
    timers.push(timer);
    return timer;
  });
  t.mock.method(globalThis, "clearTimeout", timer => { if (timer) timer.active = false; });
  return {
    calls, timers,
    run(range = "bytes=2-5", signal, asset = "vocab.json") {
      return onRequestGet({
        request: new Request("https://model.test/model/" + asset, {
          headers: range === null ? {} : { range }, signal,
        }),
        params: { path: [asset] }, env: bucket ? { MODEL_BUCKET: bucket } : {},
      });
    },
    expire() {
      const timer = timers.find(entry => entry.active);
      assert.ok(timer, "a pending mirror must have a deadline");
      assert.equal(timer.ms, 12_000);
      timer.active = false;
      timer.fn();
    },
    assertNoTimers() { assert.ok(timers.every(timer => !timer.active)); },
  };
}

test("a healthy HF range streams exact bytes and metadata without touching fallback origins", async t => {
  const expected = upstream();
  const proxy = fixture(t, request => {
    assert.match(request.url, /^https:\/\/huggingface\.co\//);
    assert.equal(request.headers.get("range"), "bytes=2-5");
    assert.equal(request.headers.get("accept-encoding"), "identity");
    assert.match(request.headers.get("user-agent"), /^franken_tts-model-mirror/);
    return expected.response;
  }, { get() { assert.fail("healthy HF must not touch R2"); } });
  const abort = new AbortController();
  const response = await proxy.run(undefined, abort.signal);
  assert.equal(response.status, 206);
  assert.equal(response.headers.get("content-range"), "bytes 2-5/10");
  assert.equal(response.headers.get("etag"), '"pinned"');
  assert.match(response.headers.get("cache-control"), /immutable/);
  assert.equal(expected.source.reads, 0, "headers must not buffer the model body");
  proxy.assertNoTimers();
  assert.deepEqual([...new Uint8Array(await response.arrayBuffer())], [2, 3, 4, 5]);
  abort.abort();
  assert.equal(proxy.calls[0].signal.aborted, false, "completed bodies detach request cancellation");
  assert.equal(proxy.calls.length, 1);
});

test("hung HF headers fail over to R2 and late bodies are cancelled without awaiting cleanup", async t => {
  const late = deferred();
  let r2Calls = 0;
  const proxy = fixture(t, () => late.promise, { get(asset, options) {
    r2Calls++;
    assert.equal(asset, "vocab.json");
    assert.deepEqual(options, { range: { offset: 2, length: 4 } });
    return r2();
  } });
  const pending = proxy.run();
  await turn();
  assert.equal(r2Calls, 0);
  proxy.expire();
  const response = await pending;
  assert.equal(proxy.calls[0].signal.aborted, true);
  assert.equal(r2Calls, 1);
  assert.equal(response.headers.get("content-range"), "bytes 2-5/10");
  assert.deepEqual([...new Uint8Array(await response.arrayBuffer())], [2, 3, 4, 5]);
  const abandoned = upstream({ source: trackedBody([9], { stuckCancel: true }) });
  late.resolve(abandoned.response);
  await turn();
  assert.equal(abandoned.source.cancelled, 1);
  proxy.assertNoTimers();
});

test("hung R2 metadata fails over to GitHub and releases any late bucket body", async t => {
  const late = deferred();
  const failed = upstream({ status: 503, source: trackedBody([9], { stuckCancel: true }) });
  const proxy = fixture(t, (_, index) => index === 1 ? failed.response : upstream().response,
    { get: () => late.promise });
  const pending = proxy.run();
  await turn();
  assert.equal(failed.source.cancelled, 1);
  assert.equal(proxy.calls.length, 1);
  proxy.expire();
  const response = await pending;
  assert.match(proxy.calls[1].url, /^https:\/\/github\.com\//);
  assert.equal(response.status, 206);
  await response.arrayBuffer();
  const abandoned = trackedBody();
  late.resolve(r2({ source: abandoned }));
  await turn();
  assert.equal(abandoned.cancelled, 1);
  proxy.assertNoTimers();
});

test("all stalled mirrors exhaust a finite header budget and return a retryable uncached failure", async t => {
  const proxy = fixture(t, () => new Promise(() => {}), { get: () => new Promise(() => {}) });
  const pending = proxy.run();
  for (let attempt = 0; attempt < 3; attempt++) {
    await turn();
    proxy.expire();
  }
  const response = await pending;
  assert.equal(response.status, 502);
  assert.equal(response.headers.get("cache-control"), "no-store");
  assert.equal(response.headers.get("retry-after"), "1");
  assert.equal(proxy.calls.length, 2);
  assert.ok(proxy.calls.every(request => request.signal.aborted));
  proxy.assertNoTimers();
});

test("HTTP errors and wrong range metadata fall back before any of their bytes are read", async t => {
  const candidates = [
    { status: 503 },
    { status: 302 },
    { status: 200, headers: { "content-range": null, "content-length": "10" } },
    { headers: { "content-range": null } },
    { headers: { "content-range": "bytes 1-4/10" } },
    { headers: { "content-range": "bytes 2-6/10" } },
    { headers: { "content-range": "bytes 2-5/5" } },
    { headers: { "content-range": "bytes 5-2/10" } },
    { headers: { "content-range": "bytes 2-5/9007199254740992" } },
    { headers: { "content-length": "3" } },
    { headers: { "content-length": "not a byte count" } },
    { headers: { "content-encoding": "gzip" } },
    { source: null },
  ];
  for (const candidate of candidates) {
    t.mock.restoreAll();
    const invalid = upstream(candidate);
    let bucketCalls = 0;
    const proxy = fixture(t, () => invalid.response, { get() { bucketCalls++; return r2(); } });
    const response = await proxy.run();
    assert.equal(response.status, 206);
    assert.equal(bucketCalls, 1);
    if (invalid.source) {
      assert.equal(invalid.source.cancelled, 1);
      assert.equal(invalid.source.reads, 0);
    }
    assert.deepEqual([...new Uint8Array(await response.arrayBuffer())], [2, 3, 4, 5]);
    proxy.assertNoTimers();
  }
});

test("only an exact whole-file 200 is accepted for a closed Range request", async t => {
  for (const length of ["4", "3", "5", null]) {
    t.mock.restoreAll();
    let bucketCalls = 0;
    const candidate = upstream({ status: 200, headers: { "content-range": null, "content-length": length } });
    const proxy = fixture(t, () => candidate.response, { get() {
      bucketCalls++;
      return r2({ offset: 0, source: trackedBody([0, 1, 2, 3]) });
    } });
    const response = await proxy.run("bytes=0-3");
    assert.equal(response.status, length === "4" ? 200 : 206);
    assert.equal(bucketCalls, length === "4" ? 0 : 1);
    await response.arrayBuffer();
  }
});

test("R2 closed, open, suffix and EOF-clamped windows use the full object size", async t => {
  const cases = [
    ["bytes=2-5", { offset: 2, length: 4 }, 2, 4],
    ["bytes=7-", { offset: 7 }, 7, 3],
    ["bytes=-3", { suffix: 3 }, 7, 3],
    ["bytes=8-30", { offset: 8, length: 23 }, 8, 2],
    ["bytes=-30", { suffix: 30 }, 0, 10],
    [null, undefined, 0, 10],
  ];
  for (const [header, requested, offset, length] of cases) {
    t.mock.restoreAll();
    const bytes = Array.from({ length }, (_, i) => offset + i);
    const proxy = fixture(t, () => { throw new Error("HF unavailable"); }, { get(_, options) {
      assert.deepEqual(options, requested ? { range: requested } : undefined);
      return r2({ offset, length, source: trackedBody(bytes) });
    } });
    const response = await proxy.run(header);
    assert.equal(response.status, header ? 206 : 200);
    assert.equal(response.headers.get("content-length"), String(length));
    assert.equal(response.headers.get("content-range"), header ? `bytes ${offset}-${offset + length - 1}/10` : null);
    assert.deepEqual([...new Uint8Array(await response.arrayBuffer())], bytes);
  }
});

test("R2 missing objects, ignored ranges and inconsistent spans continue to GitHub", async t => {
  for (const change of [() => null, object => ({ ...object, range: undefined }),
    object => ({ ...object, range: { offset: 3, length: 4 } }),
    object => ({ ...object, range: { offset: 2, length: 5 } })]) {
    t.mock.restoreAll();
    const source = trackedBody();
    const object = change(r2({ source }));
    const proxy = fixture(t, (_, index) => {
      if (index === 1) throw new Error("HF unavailable");
      return upstream().response;
    }, { get: () => object });
    const response = await proxy.run();
    assert.equal(proxy.calls.length, 2);
    if (object) assert.equal(source.cancelled, 1);
    await response.arrayBuffer();
  }
});

test("malformed ranges and unknown assets are refused without contacting any origin", async t => {
  const proxy = fixture(t, () => assert.fail("invalid input contacted an origin"),
    { get: () => assert.fail("invalid input contacted R2") });
  for (const range of ["bytes=-", "bytes=-0", "bytes=5-2", "bytes=0-1,3-4", "items=0-1",
    "bytes=9007199254740992-", "bytes=0-9007199254740991"]) {
    const response = await proxy.run(range);
    assert.equal(response.status, 416);
    assert.equal(response.headers.get("cache-control"), "no-store");
  }
  assert.equal((await proxy.run(null, undefined, "not-model.bin")).status, 404);
  assert.equal(proxy.calls.length, 0);
  assert.equal(proxy.timers.length, 0);
});

test("client cancellation before or during a header wait never spends a fallback attempt", async t => {
  for (const before of [true, false]) {
    t.mock.restoreAll();
    const abort = new AbortController();
    const late = deferred();
    const proxy = fixture(t, () => late.promise, { get: () => assert.fail("cancelled request reached R2") });
    if (before) abort.abort();
    const pending = proxy.run(undefined, abort.signal);
    const rejected = assert.rejects(pending, { name: "AbortError" });
    if (!before) { await turn(); abort.abort(); }
    await rejected;
    assert.equal(proxy.calls.length, before ? 0 : 1);
    if (!before) {
      assert.equal(proxy.calls[0].signal.aborted, true);
      const response = upstream();
      late.resolve(response.response);
      await turn();
      assert.equal(response.source.cancelled, 1);
    }
    proxy.assertNoTimers();
  }
});

test("client cancellation releases a pending body read even when the origin ignores abort", async t => {
  const abort = new AbortController();
  let cancelled = 0;
  const body = new ReadableStream({
    pull: () => new Promise(() => {}),
    cancel() { cancelled++; return new Promise(() => {}); },
  }, { highWaterMark: 0 });
  const proxy = fixture(t, () => upstream({ source: { body } }).response);
  const response = await proxy.run(undefined, abort.signal);
  const reading = assert.rejects(response.arrayBuffer(), { name: "AbortError" });
  await turn();
  abort.abort();
  await reading;
  assert.equal(cancelled, 1);
  assert.equal(proxy.calls[0].signal.aborted, true);
  proxy.assertNoTimers();
});

test("downstream stream cancellation aborts the origin without waiting for its cleanup", async t => {
  const source = trackedBody([2, 3, 4, 5], { stuckCancel: true });
  const proxy = fixture(t, () => upstream({ source }).response);
  const response = await proxy.run();
  await response.body.cancel("consumer left");
  assert.equal(source.cancelled, 1);
  assert.equal(proxy.calls[0].signal.aborted, true);
  proxy.assertNoTimers();
});

test("short or excessive body data fails its stream without mixing fallback bytes", async t => {
  for (const samples of [[2, 3, 4], [2, 3, 4, 5, 6]]) {
    t.mock.restoreAll();
    const source = trackedBody(samples);
    const proxy = fixture(t, () => upstream({ source }).response,
      { get: () => assert.fail("a delivered response must not splice another origin") });
    const response = await proxy.run();
    await assert.rejects(response.arrayBuffer(), /declared length/);
    assert.equal(proxy.calls.length, 1);
    assert.equal(proxy.calls[0].signal.aborted, true);
    proxy.assertNoTimers();
  }
});

test("final HTTP failures cannot become one-year cached responses", async t => {
  const errors = [];
  const proxy = fixture(t, (_, index) => {
    const response = upstream({ status: index === 1 ? 429 : 503 });
    errors.push(response);
    return response.response;
  });
  const response = await proxy.run();
  assert.equal(response.status, 502);
  assert.equal(response.headers.get("cache-control"), "no-store");
  assert.ok(errors.every(error => error.source.cancelled === 1 && error.source.reads === 0));
  proxy.assertNoTimers();
});

// Same-origin model mirror: Hugging Face first (the canonical public home of
// the weights, owner's call 2026-08-12), the R2 bucket second, the pinned
// GitHub release third.
//
// GitHub release assets send no CORS headers, so the browser cannot fetch them
// cross-origin; this Pages Function serves them from the site's own origin.
// The ordered fallbacks exist because a single source has already failed in
// production: GitHub's release-asset limiter 503'd the loader's 32 MiB chunked
// download the day the playground got real traffic. Any one source failing
// degrades to a slower download instead of a dead one. The asset list is a
// strict allowlist — this is a model mirror, not an open proxy.
//
// Every byte served here is still endpoint- and digest-verified by the loader
// against the pinned manifest, so a wrong or stale mirror object is rejected
// client-side rather than trusted.

const HF_BASE =
  "https://huggingface.co/Dicklesworthstone/franken-tts-qwen3-tts-12hz-0.6b-base/resolve/main/";

const RELEASE_BASE =
  "https://github.com/Dicklesworthstone/franken_tts/releases/download/model-qwen3-tts-v1/";

const ALLOWED = new Set([
  "qwen3-tts-12hz-0.6b-base.fttsq",
  "speech_tokenizer_model.safetensors",
  "vocab.json",
  "merges.txt",
  "tokenizer_config.json",
  "config.json",
  "generation_config.json",
]);

const IMMUTABLE = "public, max-age=31536000, immutable";
// Three stalled origins must still fail over within the loader's 60s idle budget.
// This bounds headers/metadata only; successful model bodies remain streamed.
const MIRROR_HEADER_TIMEOUT_MS = 12_000;

function byteCount(value) {
  if ((typeof value !== "number" && !/^\d+$/.test(value ?? "")) ||
      !Number.isSafeInteger(Number(value)) || Number(value) < 0) {
    throw new Error("invalid byte count");
  }
  return Number(value);
}

// Reject malformed/unsafe ranges before R2 can interpret them as whole-file reads.
// Keep suffix and open ranges for direct clients as well as the loader's closed ones.
function parseRange(header) {
  if (header === null) return null;
  const match = /^bytes=(\d*)-(\d*)$/i.exec(header.trim());
  if (!match || (!match[1] && !match[2])) throw new Error("expected one byte range");
  if (match[1] === "") {
    const suffix = byteCount(match[2]);
    if (!suffix) throw new Error("empty suffix range");
    return { suffix };
  }
  const offset = byteCount(match[1]);
  if (match[2] === "") return { offset };
  const end = byteCount(match[2]);
  if (end < offset) throw new Error("reversed byte range");
  return { offset, length: byteCount(end - offset + 1) };
}

function rangeWindow(range, total) {
  const offset = range.suffix === undefined ? range.offset : Math.max(0, total - range.suffix);
  if (offset >= total) throw new Error("range exceeds the mirror object");
  return { offset, length: Math.min(range.length ?? total - offset, total - offset) };
}

function discardBody(value, reason) {
  try { Promise.resolve(value?.body?.cancel(reason)).catch(() => {}); } catch { /* already closed */ }
}

// A fetch or binding can ignore abort, including while returning a late response.
// Race independently and close unused bodies without waiting for their cancel promises.
async function boundedMirror(request, open, describe) {
  request.signal.throwIfAborted();
  const controller = new AbortController();
  let opened;
  let abandoned = false;
  let stopBody;
  let rejectAttempt;
  const interrupted = new Promise((_, reject) => { rejectAttempt = reject; });
  const aborted = () => {
    controller.abort(request.signal.reason);
    stopBody?.(request.signal.reason);
    rejectAttempt(request.signal.reason);
  };
  request.signal.addEventListener("abort", aborted, { once: true });
  const timer = setTimeout(() => {
    const error = new Error("model mirror response headers timed out");
    // Reject with our timeout even when abort immediately rejects the fetch too.
    rejectAttempt(error);
    controller.abort(error);
  }, MIRROR_HEADER_TIMEOUT_MS);
  const detach = () => {
    clearTimeout(timer);
    request.signal.removeEventListener("abort", aborted);
  };
  const opening = Promise.resolve().then(() => {
    request.signal.throwIfAborted();
    return open(controller.signal);
  }).then(value => {
    opened = value;
    if (abandoned) discardBody(value);
    return value;
  });
  try {
    const value = await Promise.race([opening, interrupted]);
    request.signal.throwIfAborted();
    const { body, headers, status, bytes } = describe(value);
    if (!body) throw new Error("model mirror returned no body");
    clearTimeout(timer);
    const reader = body.getReader();
    let ended = false;
    let received = 0;
    const finish = () => {
      ended = true;
      detach();
      try { reader.releaseLock(); } catch { /* a cancelled read may still be pending */ }
    };
    const cancel = (reason) => {
      if (ended) return;
      controller.abort(reason);
      try { Promise.resolve(reader.cancel(reason)).catch(() => {}); } catch { /* already closed */ }
      finish();
    };
    const stream = new ReadableStream({
      start(output) {
        stopBody = (reason) => {
          if (ended) return;
          cancel(reason);
          output.error(reason);
        };
      },
      async pull(output) {
        try {
          const { done, value } = await reader.read();
          if (ended) return;
          if (done) {
            if (bytes !== null && received !== bytes) throw new Error("model mirror body ended before its declared length");
            finish();
            output.close();
          } else {
            if (bytes !== null && value.byteLength > bytes - received) throw new Error("model mirror body exceeds its declared length");
            received += value.byteLength;
            output.enqueue(value);
          }
        } catch (error) {
          if (!ended) stopBody(error);
        }
      },
      cancel,
    }, { highWaterMark: 0 });
    request.signal.throwIfAborted();
    return new Response(stream, { status, headers });
  } catch (error) {
    abandoned = true;
    controller.abort(error);
    if (stopBody) stopBody(error);
    else discardBody(opened, error);
    detach();
    throw error;
  }
}

function fromR2(object, range) {
  if (!object) throw new Error("model mirror object missing");
  const total = byteCount(object.size);
  const window = range ? rangeWindow(range, total) : { offset: 0, length: total };
  // R2 returns the resolved offset/length even for suffix reads. Presence of
  // object.range alone does not mean a partial response; validate its actual span.
  if (object.range && (object.range.offset !== window.offset || object.range.length !== window.length)) {
    throw new Error("R2 returned the wrong byte range");
  }
  if (range && !object.range) throw new Error("R2 ignored the requested byte range");
  const headers = new Headers();
  headers.set("content-type", "application/octet-stream");
  headers.set("accept-ranges", "bytes");
  headers.set("etag", object.httpEtag);
  headers.set("cache-control", IMMUTABLE);
  headers.set("content-length", String(window.length));
  if (range) {
    headers.set("content-range", `bytes ${window.offset}-${window.offset + window.length - 1}/${total}`);
  }
  return { body: object.body, headers, status: range ? 206 : 200, bytes: window.length };
}

function describeUpstream(response, range) {
  const length = response.headers.get("content-length");
  let bytes = length === null ? null : byteCount(length);
  const contentRange = response.headers.get("content-range");
  const encoding = response.headers.get("content-encoding");
  if (encoding && encoding.toLowerCase() !== "identity") throw new Error("model mirror encoded the requested bytes");
  if (response.status === 206 && range) {
    const match = /^bytes (\d+)-(\d+)\/(\d+|\*)$/i.exec(contentRange ?? "");
    if (!match) throw new Error("model mirror omitted Content-Range");
    const offset = byteCount(match[1]), end = byteCount(match[2]);
    const actual = byteCount(end - offset + 1);
    const expected = match[3] === "*" ? range : rangeWindow(range, byteCount(match[3]));
    if (!actual || offset !== expected.offset || actual !== expected.length ||
        (bytes !== null && bytes !== actual)) throw new Error("model mirror returned the wrong byte range");
    bytes = actual;
  } else if (response.status === 200 && contentRange === null) {
    if (range) {
      // Some mirrors ignore Range for a small whole-file request. Accept that
      // only when Content-Length proves that exactly the requested bytes follow.
      const whole = bytes !== null && bytes > 0 && (range.suffix !== undefined
        ? range.suffix >= bytes
        : range.offset === 0 && (range.length === undefined || range.length === bytes));
      if (!whole) throw new Error("model mirror ignored the requested byte range");
    }
  } else {
    throw new Error(`model mirror returned HTTP ${response.status}`);
  }
  const headers = new Headers();
  for (const name of ["content-type", "content-length", "content-range", "accept-ranges", "etag"]) {
    const header = response.headers.get(name);
    if (header !== null) headers.set(name, header);
  }
  headers.set("cache-control", IMMUTABLE);
  return { body: response.body, headers, status: response.status, bytes };
}

function fromUpstream(request, base, asset, range) {
  return boundedMirror(request, signal => {
    const headers = {
      "accept-encoding": "identity",
      "user-agent": "franken_tts-model-mirror (+https://github.com/Dicklesworthstone/franken_tts)",
      ...(range ? { range: request.headers.get("range") } : {}),
    };
    return fetch(new Request(base + asset, { headers, redirect: "follow", signal }));
  }, response => describeUpstream(response, range));
}

export async function onRequestGet({ request, params, env }) {
  request.signal.throwIfAborted();
  const asset = Array.isArray(params.path) ? params.path.join("/") : params.path;
  if (!ALLOWED.has(asset)) {
    return new Response("unknown model asset", { status: 404, headers: { "cache-control": "no-store" } });
  }
  let range;
  try { range = parseRange(request.headers.get("range")); } catch {
    return new Response("expected one valid byte range", { status: 416, headers: { "cache-control": "no-store" } });
  }

  const mirrors = [() => fromUpstream(request, HF_BASE, asset, range)];
  if (env.MODEL_BUCKET) {
    mirrors.push(() => boundedMirror(request,
      () => env.MODEL_BUCKET.get(asset, range ? { range } : undefined),
      object => fromR2(object, range)));
  }
  mirrors.push(() => fromUpstream(request, RELEASE_BASE, asset, range));
  for (const mirror of mirrors) {
    try {
      return await mirror();
    } catch {
      // A disconnected client is terminal, never a reason to spend its next mirror.
      request.signal.throwIfAborted();
    }
  }
  // Transient mirror errors must never inherit the model's one-year cache policy.
  return new Response("Model mirrors are unavailable or returned an invalid byte range. Please retry.", {
    status: 502, headers: { "cache-control": "no-store", "retry-after": "1" },
  });
}

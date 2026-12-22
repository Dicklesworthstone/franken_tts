// Chunked, resumable model loader: /model/* (same-origin proxy) → OPFS → verified bytes.
//
// Each file downloads in CHUNK_BYTES ranges appended to an OPFS staging file, so an
// interrupted 1.3 GB pull resumes from the last complete chunk instead of restarting.
// A file only ever reaches the engine after its full SHA-256 matches the pinned digest;
// a mismatch deletes the staging file and starts that file over.

import { MODEL_FILES, TOTAL_BYTES, CHUNK_BYTES, ENDPOINT_BYTES } from "./model-manifest.js?v=@SITEV@";
import { Sha256, digestBlob, digestRange } from "./sha256.js?v=@SITEV@";

// A verified file records its identity here so it is never re-hashed. Hashing 2 GB in JS costs
// ~10 s on a fast desktop and far more on a phone, all of it on the main thread — long enough for
// iOS to kill the tab as unresponsive. Verification is a property of bytes on disk, not of a page
// load, so it is done ONCE (streamed alongside the download, while the bytes are already in hand)
// and remembered.
const VERIFIED_MARKER = "verified.json";

// Kill switch for the endpoint fast path (DISC-004): `?fullverify` forces the whole-file digest
// on every cached asset, restoring the pre-optimization behavior exactly. It is deliberately a URL
// parameter rather than a build flag so a user who suspects a corrupt cache can prove it in one
// reload, and so the slow path stays continuously exercised rather than rotting.
const FULL_VERIFY = new URLSearchParams(globalThis.location?.search ?? "").has("fullverify");

async function readVerified(root) {
  try {
    const handle = await root.getFileHandle(VERIFIED_MARKER);
    const parsed = JSON.parse(await (await handle.getFile()).text());
    // A truncated or malformed memo is a cache miss, not a reason to brick
    // resume. Always return a writable object: JSON can also contain null,
    // primitives or arrays (whose named properties would not be serialized).
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    const ledger = {};
    for (const file of MODEL_FILES) {
      const entry = parsed[file.asset];
      if (!entry || typeof entry !== "object" || Array.isArray(entry)) continue;
      // A pending download must still be hashed in full even if its memo also
      // contains stale completed-receipt fields.
      if (entry.downloading) {
        ledger[file.asset] = { downloading: true };
      } else if (Number.isSafeInteger(entry.bytes) && entry.bytes >= 0 &&
                 typeof entry.sha256 === "string" && /^[0-9a-f]{64}$/.test(entry.sha256)) {
        ledger[file.asset] = { bytes: entry.bytes, sha256: entry.sha256 };
      }
    }
    return ledger;
  } catch {
    return {};
  }
}

/// Hands the event loop back so a long verification cannot look like a hung page.
///
/// Without this the digest is one unbroken JS run — ~10 s of it for a 2 GB model on a fast
/// desktop, considerably more on a phone — and iOS reclaims tabs that stop answering.
function yieldToEventLoop(signal) {
  return waitForRetry(0, signal);
}

// Fetch implementations and stream cancellation can themselves stop responding.
// Race user cancellation independently, then release the transport in readRange's
// finally block. Never leave an abort listener attached to a completed operation.
function abortable(operation, signal) {
  signal?.throwIfAborted();
  if (!signal) return operation();
  return new Promise((resolve, reject) => {
    const finish = (settle, value) => {
      signal.removeEventListener("abort", aborted);
      settle(value);
    };
    const aborted = () => finish(reject, signal.reason);
    signal.addEventListener("abort", aborted, { once: true });
    Promise.resolve().then(() => {
      signal.throwIfAborted();
      return operation();
    }).then((value) => finish(resolve, value), (error) => finish(reject, error));
  });
}

function waitForRetry(milliseconds, signal) {
  let timer;
  return abortable(() => new Promise((resolve) => {
    timer = setTimeout(resolve, milliseconds);
  }), signal).finally(() => clearTimeout(timer));
}

/**
 * Prove a cached file is still the pinned artifact, cheaply.
 *
 * Exact byte length plus SHA-256 over the first and last ENDPOINT_BYTES. This reads 20 MB where a
 * full digest reads 1.3 GB, which is the difference between a page that loads instantly on a warm
 * cache and one that spends ~10 s hashing on every single visit before it can do anything.
 *
 * The length check is what makes the endpoints strong rather than decorative: a truncated or
 * still-being-written file is caught by size alone, and any resumed download that stopped
 * mid-stream has a short length. The endpoints then cover the two regions that actually differ
 * between artifacts — the safetensors/fttsq header at the front, and the last tensor's payload at
 * the back — so a stale manifest or a swapped file fails immediately.
 *
 * Falls back to the full digest for any file too small to have two disjoint endpoint windows, and
 * for any manifest entry that carries no endpoint hashes.
 */
async function endpointsMatch(blob, file, fullVerify, signal) {
  signal?.throwIfAborted();
  if (blob.size !== file.bytes) return false;
  if (fullVerify || !file.head || !file.tail || file.bytes < 2 * ENDPOINT_BYTES) {
    return (await abortable(() => digestBlob(blob, 8 * 1024 * 1024,
      () => yieldToEventLoop(signal)), signal)) === file.sha256;
  }
  if ((await abortable(() => digestRange(blob, 0, ENDPOINT_BYTES), signal)) !== file.head) return false;
  return (await abortable(() => digestRange(blob, file.bytes - ENDPOINT_BYTES, file.bytes), signal)) === file.tail;
}

async function writeVerified(root, ledger) {
  const handle = await root.getFileHandle(VERIFIED_MARKER, { create: true });
  const writable = await handle.createWritable();
  await writable.write(JSON.stringify(ledger));
  await writable.close();
}

async function opfsRoot() {
  return navigator.storage.getDirectory();
}

/**
 * Collect non-sensitive OPFS quota/persistence metadata for download diagnostics.
 * Never throws if a browser omits `estimate()` or `persisted()` or denies them.
 */
export async function storageDiagnostics() {
  const info = { usage: null, quota: null, available: null, persisted: null };
  const storage = globalThis.navigator?.storage;
  if (!storage) return info;
  if (typeof storage.estimate === "function") {
    try {
      const est = await storage.estimate();
      if (Number.isFinite(est?.usage)) info.usage = est.usage;
      if (Number.isFinite(est?.quota)) info.quota = est.quota;
      if (info.usage !== null && info.quota !== null) {
        info.available = Math.max(0, info.quota - info.usage);
      }
    } catch {
      /* optional diagnostic */
    }
  }
  if (typeof storage.persisted === "function") {
    try {
      const persisted = await storage.persisted();
      if (typeof persisted === "boolean") info.persisted = persisted;
    } catch {
      /* optional diagnostic */
    }
  }
  return info;
}

function formatStorageDiagnostics(info) {
  const parts = [];
  if (info.usage !== null) parts.push(`usage=${info.usage}`);
  if (info.quota !== null) parts.push(`quota=${info.quota}`);
  if (info.available !== null) parts.push(`available=${info.available}`);
  if (info.persisted !== null) parts.push(`persisted=${info.persisted}`);
  return parts.join(", ");
}

async function annotateTransferFailure(error, { asset, offset, bytes, writerMode, closeError }) {
  if (error?.name === "AbortError") return error;
  const storage = await storageDiagnostics();
  const storageSummary = formatStorageDiagnostics(storage);
  const closeSuffix = closeError
    ? `; close also failed: ${closeError?.message ?? closeError}`
    : "";
  const storageSuffix = storageSummary ? ` [storage: ${storageSummary}]` : "";
  const wrapped = new Error(
    `${error?.message ?? error} (asset=${asset}, offset=${offset}/${bytes}, writer=${writerMode}${closeSuffix})${storageSuffix}`,
    { cause: error },
  );
  if (error?.name && error.name !== "Error") wrapped.originalName = error.name;
  wrapped.asset = asset;
  wrapped.offset = offset;
  wrapped.bytes = bytes;
  wrapped.writerMode = writerMode;
  wrapped.storageDiagnostics = storage;
  if (closeError) wrapped.closeError = closeError;
  return wrapped;
}

// Verification reads the file in slices rather than through crypto.subtle, which needs one
// contiguous buffer: hashing a 1.3 GB asset that way allocates 1.3 GB in the JS heap and is what
// killed the tab on iOS before the download could finish. Peak memory here is one slice.

// A retry re-fetches one complete range before the caller writes, counts or hashes it.
const RANGE_RETRY_DELAYS_MS = [250, 1000];
const MAX_RETRY_AFTER_MS = 30_000;
const TRANSIENT_HTTP = new Set([408, 429, 500, 502, 503, 504]);
// This is an inactivity deadline, not a total download budget. A slow connection
// may spend minutes on a range as long as it continues delivering bytes.
const RANGE_IDLE_TIMEOUT_MS = 60_000;

class RetryableRangeError extends Error {
  constructor(message, retryAfterMs = 0, cause) {
    super(message, { cause });
    this.retryAfterMs = retryAfterMs;
  }
}

function retryAfterMs(header) {
  if (!header) return 0;
  if (/^\d+$/.test(header)) return Number(header) * 1000;
  const date = Date.parse(header);
  return Number.isFinite(date) ? Math.max(0, date - Date.now()) : 0;
}

function rangeTransportError(file, start, end, error) {
  if (error?.name === "AbortError" || error instanceof RetryableRangeError) return error;
  return new RetryableRangeError(
    `range fetch for ${file.asset} bytes ${start}-${end}: ${error?.message ?? error}`, 0, error,
  );
}

async function rangeIO(operation, controller, deadline, description) {
  const stalled = () => new RetryableRangeError(
    `${description} stalled for ${RANGE_IDLE_TIMEOUT_MS} ms`,
  );
  // A queued read may resolve immediately, even after the deadline. Check
  // before starting it so it cannot repeatedly win a race against timer tasks.
  if (performance.now() >= deadline) {
    controller.abort();
    throw stalled();
  }
  let timer;
  try {
    return await Promise.race([
      abortable(operation, controller.signal),
      new Promise((_, reject) => {
        timer = setTimeout(() => {
          // Settle with the retryable timeout before aborting the fetch: its
          // AbortError must not look like an intentional cancellation.
          reject(stalled());
          controller.abort();
        }, Math.max(0, deadline - performance.now()));
      }),
    ]);
  } finally {
    clearTimeout(timer);
  }
}

async function fetchRange(file, start, end, signal) {
  for (let attempt = 0; ; attempt++) {
    signal?.throwIfAborted();
    try {
      return await readRange(file, start, end, signal);
    } catch (error) {
      signal?.throwIfAborted();
      if (!(error instanceof RetryableRangeError) || attempt >= RANGE_RETRY_DELAYS_MS.length ||
          error.retryAfterMs > MAX_RETRY_AFTER_MS) throw error;
      const delay = Math.max(RANGE_RETRY_DELAYS_MS[attempt], error.retryAfterMs);
      await waitForRetry(delay, signal);
    }
  }
}

async function readRange(file, start, end, signal) {
  signal?.throwIfAborted();
  const controller = new AbortController();
  const abortTransport = () => controller.abort(signal.reason);
  signal?.addEventListener("abort", abortTransport, { once: true });
  const context = `range fetch for ${file.asset} bytes ${start}-${end}`;
  let response;
  let reader;
  let complete = false;
  try {
    try {
      response = await rangeIO(
        () => fetch(`model/${file.asset}`, {
          headers: { Range: `bytes=${start}-${end}` },
          signal: controller.signal,
        }),
        controller,
        performance.now() + RANGE_IDLE_TIMEOUT_MS,
        `${context}: response headers`,
      );
    } catch (error) {
      throw rangeTransportError(file, start, end, error);
    }
    if (TRANSIENT_HTTP.has(response.status)) {
      throw new RetryableRangeError(
        `${context}: HTTP ${response.status}`,
        retryAfterMs(response.headers.get("Retry-After")),
      );
    }
    const length = end - start + 1;
    const rangeHeader = response.headers.get("Content-Range");
    const range = /^bytes (\d+)-(\d+)\/(\d+|\*)$/i.exec(rangeHeader ?? "");
    // The codec is a prefix of a larger mirror object, so its total can
    // exceed file.bytes. The requested window must match exactly.
    const validPartial = response.status === 206 && range &&
      Number(range[1]) === start && Number(range[2]) === end &&
      (range[3] === "*" || Number(range[3]) >= file.bytes);
    const validWhole = response.status === 200 && start === 0 && length === file.bytes;
    if (!validPartial && !validWhole) {
      throw new Error(
        `range fetch for ${file.asset}: expected bytes ${start}-${end}, ` +
        `got HTTP ${response.status} (${rangeHeader ?? "no Content-Range"})`,
      );
    }

    // Content-Length can be absent or describe compressed bytes. Bound the
    // decoded stream itself: arrayBuffer() could materialize an entire model
    // before we discover that a mirror ignored the requested window.
    reader = response.body?.getReader();
    if (!reader) throw new Error(`range fetch for ${file.asset}: missing body`);
    const bytes = new Uint8Array(length);
    let filled = 0;
    let deadline = performance.now() + RANGE_IDLE_TIMEOUT_MS;
    while (true) {
      let piece;
      try {
        piece = await rangeIO(() => reader.read(), controller, deadline, `${context}: response body`);
      } catch (error) {
        throw rangeTransportError(file, start, end, error);
      }
      const { value, done } = piece;
      if (done) break;
      if (value.byteLength > length - filled) {
        throw new Error(`range fetch for ${file.asset}: response exceeds ${length} bytes`);
      }
      bytes.set(value, filled);
      filled += value.byteLength;
      // Empty chunks are not progress and cannot keep a stalled peer alive.
      // Yield on them so an immediately resolving stream cannot starve timers.
      if (value.byteLength > 0) deadline = performance.now() + RANGE_IDLE_TIMEOUT_MS;
      else await yieldToEventLoop(signal);
    }
    if (filled !== length) {
      throw new RetryableRangeError(`range fetch for ${file.asset}: expected ${length} bytes, received ${filled}`);
    }
    complete = true;
    return bytes;
  } finally {
    signal?.removeEventListener("abort", abortTransport);
    if (!complete) {
      // Abort the network even if the response never produced headers. Do not
      // await cancel(): a broken stream's cancellation promise can itself hang,
      // stranding the retry, the OPFS handle and the origin-wide cache lock.
      controller.abort();
      try {
        Promise.resolve(reader ? reader.cancel() : response?.body?.cancel()).catch(() => {});
      } catch {
        /* the aborted stream may already be closed */
      }
    }
    try {
      reader?.releaseLock();
    } catch {
      /* preserve the original transport error if the reader is already gone */
    }
  }
}

// All tabs share one origin-wide cache and verification ledger. Hold the same
// lock for repair, download and removal so one writer cannot bless (or erase)
// another worker's partial file. The browser releases it when a worker dies.
function withCacheLock(operation, signal) {
  signal?.throwIfAborted();
  return navigator.locks
    ? (signal
        ? navigator.locks.request("ftts-model-cache", { signal }, operation)
        : navigator.locks.request("ftts-model-cache", operation))
    : operation();
}

/**
 * Ensure every model file is present and digest-verified in OPFS.
 * `onProgress({assetsDone, assetsTotal, bytesDone, bytesTotal, phase, asset})`.
 * Returns { fttsq: {asset, bytes}, codec: {asset, bytes}, vocab: string, ... }.
 *
 * The two large files are deliberately NOT returned as buffers. Reading a 1.3 GB artifact into an
 * ArrayBuffer here, then handing it to wasm-bindgen, puts it in memory twice — which is what
 * reclaims the tab on iOS. They stay in OPFS and the worker streams them into wasm linear memory
 * a slice at a time; only the small tokenizer files decode to strings.
 */
export function ensureModel(onProgress, { fullVerify = FULL_VERIFY, cacheOnly = false, signal } = {}) {
  return withCacheLock(() => downloadAndVerify(onProgress, fullVerify, cacheOnly, signal), signal);
}

async function downloadAndVerify(onProgress, fullVerify, cacheOnly, signal) {
  signal?.throwIfAborted();
  const root = await opfsRoot();
  const verified = await readVerified(root);
  const out = {};
  let bytesDone = 0;
  let assetsDone = 0;
  const report = (phase, asset, extra = 0) =>
    onProgress?.({
      assetsDone,
      assetsTotal: MODEL_FILES.length,
      bytesDone: bytesDone + extra,
      bytesTotal: TOTAL_BYTES,
      phase,
      asset,
    });

  for (const file of MODEL_FILES) {
    signal?.throwIfAborted();
    // Fast path: a previously verified copy.
    try {
      const done = await root.getFileHandle(file.asset);
      const blob = await done.getFile();
      if (blob.size === file.bytes) {
        // Two independent reasons to trust a cached file, cheapest first.
        //
        // `verified.json` is the memo from a previous visit and costs one small read. The endpoint
        // check is the fallback, and is what makes a cold cache — a first visit after a download in
        // an earlier session, or a marker that never landed — fast instead of a ~10 s stall. Before
        // endpoints existed, that fallback was a full 1.3 GB rehash on the main thread, which is
        // exactly the "incredibly slow even on desktop" case.
        const noted = verified[file.asset];
        const trusted = !fullVerify && noted && noted.bytes === file.bytes && noted.sha256 === file.sha256;
        if (!trusted) report("verifying", file.asset);
        if (trusted || (await endpointsMatch(blob, file, fullVerify || noted?.downloading, signal))) {
          signal?.throwIfAborted();
          if (!trusted) {
            verified[file.asset] = { bytes: file.bytes, sha256: file.sha256 };
            await writeVerified(root, verified);
          }
          out[file.key] = file.text
            ? new TextDecoder().decode(await blob.arrayBuffer())
            : { asset: file.asset, bytes: file.bytes };
          signal?.throwIfAborted();
          bytesDone += file.bytes;
          assetsDone += 1;
          report("cached", file.asset);
          continue;
        }
        // Full-length but the bytes are wrong: corrupt — clear it for a clean redownload.
        signal?.throwIfAborted();
        if (!cacheOnly) await root.removeEntry(file.asset);
      } else if (blob.size > file.bytes) {
        // Longer than the manifest says: a stale file from an older manifest — clear it.
        signal?.throwIfAborted();
        if (!cacheOnly) await root.removeEntry(file.asset);
      }
      // A SHORTER file is an interrupted download and must survive to the resume path
      // below (`offset = size`). Deleting it here was the bug that made "the download
      // resumes if interrupted" false: every partial restarted from zero.
    } catch (error) {
      if (error?.name !== "NotFoundError") throw error;
    }
    // The page's byte count is only a hint. Another tab can clear files before
    // we acquire this lock, and stale files can have the expected total size.
    if (cacheOnly) {
      throw new Error(`Cached model needs repair (${file.asset}). Choose “Download & load model” to resume.`);
    }

    // Download straight into the final name, through ONE writable held open for the whole file.
    //
    // Both details are WebKit survival, not tidiness. `createWritable` is implemented with a swap
    // file, and `keepExistingData: true` copies the *entire* existing file into it on open — so
    // opening once per chunk meant ~80 full copies of a 1.3 GB artifact, which is what killed the
    // tab on iOS during download. Staging to `.part` and promoting afterwards then copied the
    // whole file a second time. One open, positional writes, no promotion.
    //
    // Resuming stays safe because completeness is decided by size AND digest, never by the file
    // merely existing: a short file resumes from its own length, and a full-length file with the
    // wrong bytes fails verification below and is deleted.
    // A worker can disappear immediately after flushing the final range and
    // before comparing the digest. On restart, this state requires a full hash
    // even when the file has its expected length and both endpoints match.
    signal?.throwIfAborted();
    verified[file.asset] = { downloading: true };
    await writeVerified(root, verified);
    const handle = await root.getFileHandle(file.asset, { create: true });
    let freshDigest = null;
    let offset = (await handle.getFile()).size;
    if (offset > file.bytes) offset = 0; // manifest changed under a stale file
    if (offset < file.bytes) {
      // The engine worker writes each complete range in place. Older browsers
      // without sync access handles retain the transactional writable fallback.
      const sync = handle.createSyncAccessHandle
        ? await handle.createSyncAccessHandle()
        : null;
      const writable = sync ? null : await handle.createWritable({ keepExistingData: true });
      // Hash as the bytes arrive. A fresh download therefore needs NO verification pass at all —
      // the second full read of a 1.3 GB file was pure waste, and on a phone it was fatal. A
      // resume cannot do this (the hash state for the existing prefix is gone), so it falls back
      // to reading the finished file once, with yields.
      const live = offset === 0 ? new Sha256() : null;
      // Preserve the actual download/write failure if closing an already errored
      // writable also throws (notably WebKit's closed/errored stream exception).
      // A successful transfer still treats a close/flush failure as fatal.
      let transferError = null;
      let closeError = null;
      const writerMode = sync ? "sync-access-handle" : "writable-stream";
      try {
        while (offset < file.bytes) {
          signal?.throwIfAborted();
          const end = Math.min(offset + CHUNK_BYTES, file.bytes) - 1;
          report("downloading", file.asset, offset);
          const chunk = await fetchRange(file, offset, end, signal);
          signal?.throwIfAborted();
          if (sync) {
            if (sync.write(chunk, { at: offset }) !== chunk.byteLength) {
              throw new Error(`short OPFS write for ${file.asset} at byte ${offset}`);
            }
            sync.flush();
          } else {
            await writable.write({ type: "write", position: offset, data: chunk });
          }
          live?.update(chunk);
          offset += chunk.byteLength;
        }
      } catch (error) {
        transferError = error;
      } finally {
        try {
          if (sync) {
            sync.close();
          } else {
            await writable.close();
          }
        } catch (err) {
          closeError = err;
        }
      }
      if (transferError) {
        throw await annotateTransferFailure(transferError, {
          asset: file.asset,
          offset,
          bytes: file.bytes,
          writerMode,
          closeError,
        });
      }
      if (closeError) {
        throw await annotateTransferFailure(closeError, {
          asset: file.asset,
          offset,
          bytes: file.bytes,
          writerMode,
          closeError: null,
        });
      }
      // The live hash is only valid for a download that started at zero; a resume leaves it null
      // and falls through to the one-off read below.
      if (live) freshDigest = live.hex();
    }

    const written = await handle.getFile();
    if (!freshDigest) {
      report("verifying", file.asset, file.bytes);
      freshDigest = await abortable(() => digestBlob(written, 8 * 1024 * 1024,
        () => yieldToEventLoop(signal)), signal);
    }
    signal?.throwIfAborted();
    if (written.size !== file.bytes || freshDigest !== file.sha256) {
      await root.removeEntry(file.asset);
      delete verified[file.asset];
      await writeVerified(root, verified);
      throw new Error(`${file.asset}: digest mismatch after download; cleared for retry`);
    }
    verified[file.asset] = { bytes: file.bytes, sha256: file.sha256 };
    await writeVerified(root, verified);

    out[file.key] = file.text
      ? new TextDecoder().decode(await (await (await root.getFileHandle(file.asset)).getFile()).arrayBuffer())
      : { asset: file.asset, bytes: file.bytes };
    signal?.throwIfAborted();
    bytesDone += file.bytes;
    assetsDone += 1;
    report("done", file.asset);
  }

  signal?.throwIfAborted();
  return out;
}

/** Bytes currently cached (verified finals only), for the "storage used" line. */
export async function cachedBytes() {
  const root = await opfsRoot();
  let total = 0;
  for (const file of MODEL_FILES) {
    try {
      total += (await (await root.getFileHandle(file.asset)).getFile()).size;
    } catch {
      /* absent */
    }
  }
  return total;
}

/** Remove every cached model file (user-facing "free up storage"). */
export function clearCache() {
  return withCacheLock(removeCachedFiles);
}

async function removeCachedFiles() {
  const root = await opfsRoot();
  // The trust ledger goes too: a cleared cache must not leave behind a memo claiming files
  // were verified, or a future file planted at the same name and size would inherit trust
  // it never earned.
  for (const name of [
    VERIFIED_MARKER,
    ...MODEL_FILES.flatMap((file) => [file.asset, `${file.asset}.part`]),
  ]) {
    try {
      await root.removeEntry(name);
    } catch (error) {
      if (error?.name === "NotFoundError") continue;
      throw new Error(
        `Could not clear model cache entry "${name}": ${error?.message ?? error}`,
        { cause: error },
      );
    }
  }
}

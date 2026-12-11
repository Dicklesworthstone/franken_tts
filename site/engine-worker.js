// The engine lives in a Worker: hydration takes seconds and synthesis tens of seconds
// at wasm speed, and none of that may block the UI thread. Protocol: postMessage
// {type, ...}; replies mirror the request type with `ok` or `error`.

import { engineSynthesisLanguages, requireSynthesisLanguage } from "./languages.js?v=@SITEV@";
import { normalizeSynthesisSeed } from "./synthesis-seed.js?v=@SITEV@";
import { CODEC_DECODER_SHAPES } from "./codec-layout.js?v=@SITEV@";

/// Whether this engine may use the THREADED build, whose memory is shared and imported.
///
/// Threads are opt-IN rather than opt-out, and the default is the safe one, because getting this
/// wrong does not merely slow the page down — it kills the tab.
///
/// Measured on an iPhone 17 Pro Max: growing a SHARED wasm memory past ~1 GB reclaims the tab,
/// while growing an UNSHARED one to 2.75 GB is fine and flat allocations of either kind are fine
/// to 3.5 GB. Rust's allocator grows linear memory on every heap request, so a 2 GB model
/// guarantees growth, so a shared memory guarantees the crash on that device.
///
/// This cannot be feature-detected: the only test IS the crash. So it is a capability allow-list —
/// browsers known to grow shared memory safely get threads, everything else gets the serial build
/// and still works. Since the team only covers the ~8% of frame time that is talker+microdecoder
/// (the codec is 92% and single-threaded), the cost of guessing "serial" wrongly is small, and the
/// cost of guessing "threaded" wrongly is a dead page.
function threadsAreSafeHere() {
  if (typeof SharedArrayBuffer === "undefined" || !self.crossOriginIsolated) return false;
  const ua = navigator.userAgent;
  // Every iOS browser is WebKit underneath, so Chrome/Firefox on iOS inherit the same behavior.
  const isApple = /iPhone|iPad|iPod/.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1);
  const isSafari = /Safari/.test(ua) && !/Chrome|Chromium|Edg\//.test(ua);
  // The engine token, not just the browser token: `navigator.maxTouchPoints` does not
  // exist on WorkerNavigator, so the "Macintosh + touch" iPad test above is dead here, and
  // an iPadOS browser in desktop mode without a `Safari` UA token (Firefox) would slip
  // through both checks onto the exact WebKit shared-memory-growth crash this allow-list
  // exists to prevent. Any WebKit engine that is not really Blink is treated as unsafe.
  const isWebKitEngine = /AppleWebKit/.test(ua) && !/Chrome|Chromium|Edg\//.test(ua);
  return !isApple && !isSafari && !isWebKitEngine;
}

// A local artifact rejected by an older threaded loader can retry on the serial engine.
const THREADED = threadsAreSafeHere() && new URL(import.meta.url).searchParams.get("serial") !== "1";

/// The package directory for this engine, used for BOTH the glue and the binary.
///
/// One constant, deliberately: loading serial glue against the threaded binary instantiates a
/// module that imports a shared memory without one being supplied. Instantiation fails, the glue's
/// `wasm` binding is never assigned, and the first call surfaces as
/// `undefined is not an object (evaluating 'wasm.modelstaging_new')` — a confusing error a long
/// way from its cause. The two must never be able to disagree.
const PKG_DIR = THREADED ? "./pkg" : "./pkg-serial";
const PKG = `${PKG_DIR}/ftts_wasm.js?v=@SITEV@`;

// ── the inbox MUST be installed before the first `await` in this module ───────────────────────
//
// A module worker starts running its event loop while the module body is still evaluating. A
// `message` event that arrives before `self.onmessage` exists is dispatched to nothing and is GONE
// — it is not queued for a listener attached later. The dynamic `import` below is an await, so any
// message posted during it lands in exactly that window.
//
// app.js posts `init` the instant it constructs the Worker, which is inside the window; `load`
// arrives seconds later, after the handler exists, and survives. That asymmetry is the whole bug:
// the engine only ever saw `load`, so the wasm glue was never bound, and `new ModelStaging(...)`
// then hung on Chrome and threw `undefined is not an object (evaluating 'wasm.modelstaging_new')`
// on iOS. One lost message, two unrecognizable symptoms, and a green Node test suite that never
// loaded this file.
//
// So the handler goes in FIRST and buffers. Nothing here touches wasm; it only remembers.
const inbox = [];
let deliver = (event) => inbox.push(event);
self.onmessage = (event) => deliver(event);

const {
  default: init,
  WasmEngine,
  WasmVoice,
  ModelStaging,
  presets,
  preset_vector,
  publish_team_block,
  arm_worker_team,
  worker_team_width,
  int8_route,
  synthesis_languages,
} = await import(PKG);

// Slice size for streaming OPFS into wasm. Big enough that per-call overhead is noise, small
// enough that the JS heap never holds a meaningful fraction of the model.
const INGEST_SLICE = 8 * 1024 * 1024;

let engine = null;
let supportedLanguages = ["english"];
let activeSynthesis = null;
// The in-flight load's staging handle, held here so the error path can free its wasm-side
// buffers (~2 GB) immediately instead of waiting on the FinalizationRegistry.
let loadStaging = null;
// Non-null once any armed kernel Worker has died (its partition can never report done, so
// every future team dispatch would hang). Set from the Worker's onerror; checked before
// any message that could dispatch. The value is the reason shown to the user.
let teamDead = null;

/// A shared memory for the threaded build, or null when this engine runs the serial one.
///
/// # Two things that were tried here and do NOT work
///
/// **Pre-reserving the whole model up front** (`initial` = 2.75 GB) so growth never happens: Rust's
/// `dlmalloc` calls `memory.grow` for every heap request and never reuses space it did not itself
/// request, so the pre-reserved region below the heap is simply skipped and it grows on top anyway.
///
/// **Pinning `maximum = initial`** to forbid growth outright: the first allocation then fails,
/// `dlmalloc` returns null, and the module aborts with `unreachable` — verified in Node, not
/// theorized. That briefly shipped, and it made the crash worse rather than better.
///
/// So growth is unavoidable, and growth of a SHARED memory is what kills iOS. The fix is not here;
/// it is [`threadsAreSafeHere`], which routes those devices to the unshared serial build entirely.
/// This function only ever runs when threads are already known to be safe.
function createSharedMemory() {
  if (!THREADED) return null;
  try {
    // The maximum matches --max-memory in the build. Growth within it is the normal path.
    return new WebAssembly.Memory({ initial: 512, maximum: 65536, shared: true });
  } catch {
    return null;
  }
}

/// Announces the stage about to be entered, for crash forensics on the page side.
///
/// Posted BEFORE the work starts, never after: the entire point is that this survives a stage
/// that does not.
function stage(name, detail) {
  self.postMessage({ type: "stage", stage: name, detail });
}

/// Bytes of wasm linear memory currently committed, for stage telemetry.
function memoryBytes() {
  try {
    return wasmMemory?.buffer.byteLength ?? 0;
  } catch {
    return 0;
  }
}

let wasmMemory = null;

/// The module+memory captured at init, so the team can be armed AFTER hydration instead of before.
/// See the note in the "init" case: arming first deadlocks shared-memory growth.
let teamPending = null;

// The Rust team is installed once for the lifetime of this Wasm memory. Freeing
// a model does not stop its parked kernel Workers, and hydration may grow shared
// memory, which cannot safely happen while those Workers remain parked. Retain
// the actual armed width even if a later load is cancelled and discards engine.
let armedTeamWidth = 1;

/// Spawns the kernel Workers and arms the team with however many actually parked.
///
/// The order matters and is the whole reason this is not one call: the control block is published
/// first so a Worker can park before a team exists, and the team is sized afterwards from the
/// count that confirmed. Sizing it up front would make one Worker that failed to boot into a
/// dispatcher that waits forever for a partition that will never report done.
async function startTeam(module, memory) {
  // Leave a core for the UI thread and the codec worker; more partitions than cores is pure
  // contention on a memory-bound kernel.
  const desired = Math.max(1, Math.min((navigator.hardwareConcurrency || 2) - 1, 6));
  if (desired <= 1) return 1;
  publish_team_block();

  const workers = [];
  const parked = await Promise.all(
    Array.from({ length: desired - 1 }, (_, slot) => {
      const index = slot + 1;
      let worker;
      try {
        worker = new Worker(new URL("./kernel-worker.js?v=@SITEV@", import.meta.url), {
          type: "module",
        });
      } catch {
        // Resource limits can reject a later constructor after earlier workers
        // already started. Keep that failure in the all-or-nothing cleanup path.
        return false;
      }
      workers.push(worker);
      return new Promise((resolve) => {
        // A Worker that never answers must not hang startup; it costs its partition instead.
        const finish = (ready) => {
          clearTimeout(timer);
          resolve(ready);
        };
        const timer = setTimeout(() => finish(false), 5000);
        worker.onmessage = ({ data }) => finish(Boolean(data.ready));
        worker.onerror = () => finish(false);
        try {
          worker.postMessage({ module, memory, index });
        } catch {
          // A failed structured clone must release its startup timer and retire
          // every spawned worker before any serial fallback can use the memory.
          finish(false);
        }
      });
    }),
  );

  // All-or-nothing, and the reason is stripe arithmetic, not tidiness. A worker computes its
  // partition stripe FROM ITS SPAWN INDEX, and every parked worker decrements the join counter
  // on every dispatch. Arm width 5 with worker 2 dead and stripe 2 is silently never written —
  // the join still completes and the output carries a hole. Arm a smaller width with orphaned
  // parked workers and the counter is decremented more times than it was set, which underflows.
  // A tail failure would happen to stay contiguous, but distinguishing that from a middle
  // failure buys little: boot failures are all-or-nothing in practice, so any failure means
  // terminate the whole set and run serial, which is always correct.
  const ready = parked.filter(Boolean).length;
  if (ready === desired - 1) {
    // Post-arm liveness: `panic = "abort"` means a trap in a parked kernel Worker kills
    // ONLY that Worker; the join counter is never decremented and the next dispatch parks
    // this engine Worker forever inside `memory.atomic.wait` — where no JS can run. So the
    // rescue cannot live here: mark the team dead so every message AFTER the wedged one
    // fails fast with a reason, and the page-side watchdog (app.js) converts the wedged
    // in-flight call itself into an error instead of an eternal spinner.
    for (const worker of workers) {
      worker.onerror = (event) => {
        teamDead = event?.message
          ? `a kernel worker crashed: ${event.message}`
          : "a kernel worker crashed";
        stage("team-dead", teamDead);
      };
    }
    arm_worker_team(desired);
    armedTeamWidth = worker_team_width();
    return armedTeamWidth;
  }
  for (const worker of workers) worker.terminate();
  arm_worker_team(1);
  armedTeamWidth = worker_team_width();
  return armedTeamWidth;
}

function reply(type, payload, transfer = []) {
  self.postMessage({ type, ...payload }, transfer);
}

// Mirror this worker's console.error to the page.
//
// A Worker's console is not the page's console, and Playwright exposes no way to subscribe to it,
// so ANYTHING logged in here — including the Rust panic hook, which is the one thing that explains
// a dead engine — is invisible to the harness. That blindness has now cost two separate
// diagnoses: a fatal worker error read as an innocent stall, and a wasm trap that produced no
// output at all. Forwarding costs one postMessage per error and makes the panic hook worth having.
{
  const passthrough = console.error.bind(console);
  console.error = (...args) => {
    passthrough(...args);
    try {
      self.postMessage({ type: "workerLog", text: args.map(String).join(" ") });
    } catch {
      /* an unpostable argument must never mask the error being reported */
    }
  };
}

/// Messages are handled STRICTLY ONE AT A TIME, in arrival order.
///
/// `self.onmessage` being `async` means the runtime happily starts a second handler while the
/// first is still awaiting. app.js posts `load` as soon as it finds a complete cache, which races
/// `init` — and hydration then runs against a module whose glue has not finished binding. The
/// symptoms were maddening and platform-dependent: iOS threw
/// `undefined is not an object (evaluating 'wasm.modelstaging_new')`, while Chrome simply hung
/// A plan for streaming ONLY the codec's decoder into wasm, rebuilt as a valid safetensors file.
///
/// # Why the whole file is the wrong thing to stage
///
/// `CodecCheckpoint` is decoder-only — every tensor it reads is named `decoder.*`, with no
/// exceptions — but the file is 0.68 GB of which 0.225 GB is the encoder, used only during voice
/// enrollment. Staging all of it allocated 0.68 GB of wasm linear memory to build an object that
/// measured ~38 MB (committed memory right after widening was 0.72 GB, and wasm memory can only
/// grow, so source + widened peaked there).
///
/// That buffer is then freed — and wasm can never return memory to the OS, so it becomes a
/// permanent 0.68 GB hole. Worse, it lands 7 MB short of the 0.69 GB artifact reservation, so the
/// artifact cannot reuse it and grows on top instead. Roughly two thirds of the page's committed
/// memory was dead space, which is why an iPhone died during streaming while carrying far less
/// live data than a desktop that survived.
///
/// So the header is rewritten here to describe the decoder alone, and only those payload bytes are
/// streamed. Nothing is dropped that synthesis reads, nothing is reordered within a tensor, and
/// the engine parses an ordinary safetensors file that happens to be smaller.
// These reads precede Rust's artifact parser. The cache's verified marker avoids
// rehashing unchanged-length files, so even metadata must be treated as untrusted.
const MODEL_HEADER_LIMIT = 64 * 1024 * 1024; // same cap as both native readers
const MODEL_TENSOR_LIMIT = 16_384;
// checked_target_ids admits fewer than 32768 wrapped tokens; row discovery
// also includes the three fixed TTS IDs. Preserve that full Wasm input budget.
const COLD_ROW_BUFFER_LIMIT = (32_768 + 3) * 4096;
const CODEC_TENSOR_LIMIT = 128 * 1024 * 1024; // pinned decoder's largest tensor is 72 MiB
const TEXT_EMBEDDING_ROWS = 151_936;
const TEXT_EMBEDDING_WIDTH = 2_048;

function modelInteger(value, name) {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new Error("invalid nonnegative integer for " + name);
  }
  return value;
}

function modelRange(offset, length, limit, name) {
  modelInteger(offset, name + " offset");
  modelInteger(length, name + " length");
  if (offset > limit || length > limit - offset) {
    throw new Error(name + " lies outside its model file or section");
  }
}

// A selected File is a snapshot for the lifetime of this engine. Expose only the
// chosen entries to the same bounded readers that operate on OPFS handles.
function selectedModelFiles(...entries) {
  if (!entries.some(entry => entry?.file !== undefined)) return null;
  const files = new Map();
  for (const entry of entries) {
    if (typeof entry?.asset !== "string" || !entry.asset || files.has(entry.asset) ||
        typeof entry.file?.slice !== "function" || !Number.isSafeInteger(entry.file.size) ||
        entry.file.size <= 0 || entry.file.size !== entry.bytes) {
      throw new Error("Local model files must be distinct, complete file snapshots with their declared sizes.");
    }
    files.set(entry.asset, entry.file);
  }
  return {
    getFileHandle(name) {
      const file = files.get(name);
      if (!file) throw new Error("Missing selected model file: " + name);
      return { getFile: () => file };
    },
  };
}

async function verifyArtifactSections(file, sections, signal) {
  const { digestBlob } = await import("./sha256.js?v=@SITEV@");
  for (const section of sections) {
    await modelLoadCheckpoint(signal);
    if (!/^[0-9a-fA-F]{64}$/.test(section.sha256 ?? "")) {
      throw new Error("Missing or invalid SHA-256 for artifact section " + section.name);
    }
    const bytes = file.slice(section.offset, section.offset + section.length);
    const actual = await digestBlob(bytes, INGEST_SLICE, () => modelLoadCheckpoint(signal));
    if (actual !== section.sha256.toLowerCase()) {
      throw new Error("Artifact section digest mismatch: " + section.name);
    }
  }
}

// Unlike the pinned safetensors sidecar, a local canonical artifact has no fixed
// whole-file digest. Validate the complete decoder geometry before any Wasm model
// allocation; section hashes are checked separately before these ranges are used.
function planArtifactCodec(directory, sections, asset) {
  const decoderSections = [...sections.values()].filter(section => section.access_class === "HOT_CODEC_DECODER");
  const hasCodec = decoderSections.length > 0 || [...sections.values()].some(
    section => section.access_class === "ENROLLMENT_CODEC_ENCODER",
  ) || directory.tensors.some(tensor => tensor.name.startsWith("decoder."));
  if (!hasCodec) return null;
  const tensors = [];
  const found = new Set();
  for (const entry of directory.tensors) {
    const owner = sections.get(entry.section);
    if (!entry.name.startsWith("decoder.") && owner.access_class !== "HOT_CODEC_DECODER") continue;
    const shape = CODEC_DECODER_SHAPES.get(entry.name);
    if (!shape || owner.access_class !== "HOT_CODEC_DECODER" || entry.dtype !== "f32" ||
        !Array.isArray(entry.shape) || entry.shape.length !== shape.length ||
        shape.some((dimension, index) => dimension !== entry.shape[index]) || entry.scales != null) {
      throw new Error("Invalid pinned F32 decoder tensor: " + entry.name);
    }
    const length = shape.reduce((elements, dimension) => elements * dimension, 4);
    if (entry.length !== length || entry.offset % 4 !== 0 || length > CODEC_TENSOR_LIMIT) {
      throw new Error("Invalid decoder tensor byte range: " + entry.name);
    }
    found.add(entry.name);
    tensors.push({ name: entry.name, at: owner.offset + entry.offset, length });
  }
  for (const name of CODEC_DECODER_SHAPES.keys()) {
    if (!found.has(name)) throw new Error("Combined artifact is missing decoder tensor: " + name);
  }
  tensors.sort((a, b) => a.at - b.at);
  return { asset, tensors, totalBytes: tensors.reduce((sum, tensor) => sum + tensor.length, 0), sections: decoderSections };
}

async function openModelFile(root, asset) {
  const handle = await root.getFileHandle(asset);
  const sync = handle.createSyncAccessHandle ? await handle.createSyncAccessHandle() : null;
  try {
    // Keep one File snapshot in the fallback path; do not recreate a multi-GB
    // snapshot per row. Sync handles retain their exclusive lock until close().
    const file = sync ? null : await handle.getFile();
    const size = modelInteger(sync ? sync.getSize() : file.size, "model file size");
    const readInto = async (offset, view) => {
      modelRange(offset, view.byteLength, size, "model read");
      let read;
      if (sync) {
        read = sync.read(view, { at: offset });
      } else {
        const bytes = new Uint8Array(await file.slice(offset, offset + view.byteLength).arrayBuffer());
        read = bytes.byteLength;
        if (read === view.byteLength) view.set(bytes);
      }
      if (read !== view.byteLength) {
        throw new Error("short model read at " + offset + ": " + read + "/" + view.byteLength);
      }
    };
    return {
      size,
      readInto,
      async read(offset, length) {
        // Validate before allocating, not only when the destination is filled.
        modelRange(offset, length, size, "model read");
        const bytes = new Uint8Array(length);
        await readInto(offset, bytes);
        return bytes;
      },
      close() { sync?.close(); },
    };
  } catch (error) {
    sync?.close();
    throw error;
  }
}

function modelHeaderLength(prefix, offset, available) {
  const value = new DataView(prefix.buffer, prefix.byteOffset, prefix.byteLength).getBigUint64(offset, true);
  // Compare as u64 first: Number() would round values above 2^53.
  if (value > BigInt(MODEL_HEADER_LIMIT) || value > BigInt(available)) {
    throw new Error("model header length exceeds its file or the 64 MiB limit");
  }
  return Number(value);
}

function modelObject(value, name) {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error(name + " must be an object");
  }
  return value;
}

async function planCodecDecoderOnly(root, asset) {
  const file = await openModelFile(root, asset);
  try {
    const prefix = await file.read(0, 8);
    const headerLength = modelHeaderLength(prefix, 0, file.size - 8);
    const header = modelObject(
      JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(await file.read(8, headerLength))),
      "codec header",
    );
    const payloadBase = 8 + headerLength;
    const entries = Object.entries(header).filter(([name]) => name !== "__metadata__");
    if (entries.length > MODEL_TENSOR_LIMIT) throw new Error("too many codec tensors");

    // The cached file intentionally retains the original header but only the
    // decoder payload. Encoder ranges beyond EOF are valid for this prefix.
    const tensors = [];
    for (const [name, value] of entries) {
      if (!name.startsWith("decoder.")) continue;
      const entry = modelObject(value, "codec tensor " + name);
      if (entry.dtype !== "F32") {
        throw new Error("codec tensor " + name + " must use F32");
      }
      if (!Array.isArray(entry.shape) || entry.shape.length > 8) {
        throw new Error("invalid shape for codec tensor " + name);
      }
      let elements = 1;
      for (const dimension of entry.shape) {
        modelInteger(dimension, name + " dimension");
        if (dimension > 2 ** 32 || !Number.isSafeInteger(elements * dimension)) {
          throw new Error("codec tensor " + name + " shape is too large");
        }
        elements *= dimension;
      }
      if (!Array.isArray(entry.data_offsets) || entry.data_offsets.length !== 2) {
        throw new Error("invalid offsets for codec tensor " + name);
      }
      const [start, end] = entry.data_offsets;
      modelInteger(start, name + " start");
      modelInteger(end, name + " end");
      const length = end - start;
      if (length < 0 || length !== elements * 4 || length > CODEC_TENSOR_LIMIT) {
        throw new Error("invalid byte length for codec tensor " + name);
      }
      modelRange(start, length, file.size - payloadBase, "codec tensor " + name);
      tensors.push({ name, at: payloadBase + start, length });
    }
    if (tensors.length === 0) throw new Error("codec file declares no decoder tensors");
    tensors.sort((a, b) => a.at - b.at);
    let previousEnd = payloadBase;
    let totalBytes = 0;
    for (const tensor of tensors) {
      if (tensor.length > 0 && tensor.at < previousEnd) {
        throw new Error("overlapping codec tensor " + tensor.name);
      }
      previousEnd = Math.max(previousEnd, tensor.at + tensor.length);
      totalBytes += tensor.length;
    }
    return { tensors, totalBytes, asset };
  } finally {
    file.close();
  }
}

/// The cold embedding remains in OPFS; only the hot prefix enters Wasm.
let coldLayout = null;
let localColdRoot = null;

async function readColdLayout(root, asset, verifyCold) {
  const file = await openModelFile(root, asset);
  try {
    const head = await file.read(0, 20);
    const magic = [70, 84, 84, 83, 81, 0, 0, 0];
    if (!magic.every((byte, index) => head[index] === byte)) {
      throw new Error("not a .fttsq artifact");
    }
    if (new DataView(head.buffer, head.byteOffset, head.byteLength).getUint32(8, true) !== 1) {
      throw new Error("unsupported .fttsq version; this engine requires version 1");
    }
    const directoryLength = modelHeaderLength(head, 12, file.size - 20);
    const directory = modelObject(
      JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(await file.read(20, directoryLength))),
      ".fttsq directory",
    );
    if (!Array.isArray(directory.sections) || directory.sections.length > 64 ||
        !Array.isArray(directory.tensors) || directory.tensors.length > MODEL_TENSOR_LIMIT) {
      throw new Error("invalid .fttsq section or tensor count");
    }
    const sections = new Map();
    for (const value of directory.sections) {
      const section = modelObject(value, ".fttsq section");
      if (typeof section.name !== "string" || !section.name || sections.has(section.name)) {
        throw new Error("invalid or duplicate .fttsq section name");
      }
      modelRange(section.offset, section.length, file.size, "section " + section.name);
      if (section.offset < 20 + directoryLength) {
        throw new Error("section " + section.name + " overlaps the directory");
      }
      sections.set(section.name, section);
    }
    const sorted = [...sections.values()].sort((a, b) => a.offset - b.offset);
    let previousEnd = 20 + directoryLength;
    for (const section of sorted) {
      if (section.length > 0 && section.offset < previousEnd) {
        throw new Error("overlapping .fttsq section " + section.name);
      }
      previousEnd = Math.max(previousEnd, section.offset + section.length);
    }
    const tensorNames = new Set();
    const ranges = new Map();
    for (const value of directory.tensors) {
      const tensor = modelObject(value, ".fttsq tensor");
      if (typeof tensor.name !== "string" || !tensor.name || tensorNames.has(tensor.name)) {
        throw new Error("invalid or duplicate .fttsq tensor name");
      }
      tensorNames.add(tensor.name);
      const owner = sections.get(tensor.section);
      if (!owner) throw new Error("tensor has no declared section: " + tensor.name);
      modelRange(tensor.offset, tensor.length, owner.length, "tensor " + tensor.name);
      if (!ranges.has(owner.name)) ranges.set(owner.name, []);
      ranges.get(owner.name).push(tensor);
    }
    for (const tensors of ranges.values()) {
      tensors.sort((a, b) => a.offset - b.offset);
      let end = 0;
      for (const tensor of tensors) {
        if (tensor.length && tensor.offset < end) throw new Error("overlapping .fttsq tensor " + tensor.name);
        end = Math.max(end, tensor.offset + tensor.length);
      }
    }
    const cold = sorted.filter((section) => section.access_class === "COLD_TEXT_EMBEDDING");
    if (cold.length === 0) throw new Error("artifact declares no COLD_TEXT_EMBEDDING section");
    const codecPlan = planArtifactCodec(directory, sections, asset);
    const hotBytes = cold[0].offset;
    if (hotBytes > 0x7fff_ffff) throw new Error("Hot prefix exceeds the Wasm32 byte-vector limit");
    const deferred = new Set(["COLD_TEXT_EMBEDDING"]);
    if (codecPlan) {
      deferred.add("HOT_CODEC_DECODER");
      deferred.add("ENROLLMENT_CODEC_ENCODER");
      const coldEnd = Math.max(...cold.map(section => section.offset + section.length));
      if (sorted.some(section => ["HOT_CODEC_DECODER", "ENROLLMENT_CODEC_ENCODER"].includes(section.access_class) &&
          section.offset < coldEnd)) {
        throw new Error("Legacy codec-first bundle cannot be staged safely. Reconvert with the current ftts convert --codec.");
      }
    }
    if (sorted.some((section) => !deferred.has(section.access_class) &&
        (section.offset >= hotBytes || section.offset + section.length > hotBytes))) {
      throw new Error("a retained section sits after the cold prefix boundary; cannot elide");
    }
    const matches = directory.tensors.filter(
      (tensor) => tensor?.name === "talker.model.text_embedding.weight",
    );
    if (matches.length !== 1) throw new Error("artifact must declare exactly one cold text embedding");
    const tensor = matches[0];
    const owner = sections.get(tensor.section);
    if (!owner || owner.access_class !== "COLD_TEXT_EMBEDDING") {
      throw new Error("text embedding must belong to a cold section");
    }
    if (!["bf16", "q8"].includes(tensor.dtype) || !Array.isArray(tensor.shape) ||
        tensor.shape.length !== 2 || tensor.shape[0] !== TEXT_EMBEDDING_ROWS ||
        tensor.shape[1] !== TEXT_EMBEDDING_WIDTH) {
      throw new Error("cold text embedding must be bf16 or q8 [151936, 2048]");
    }
    const q8 = tensor.dtype === "q8";
    const itemBytes = q8 ? 1 : 2;
    const rowBytes = TEXT_EMBEDDING_WIDTH * itemBytes;
    if (tensor.length !== TEXT_EMBEDDING_ROWS * rowBytes || tensor.offset % itemBytes !== 0) {
      throw new Error("invalid cold text embedding byte length or alignment");
    }
    modelRange(tensor.offset, tensor.length, owner.length, "cold text embedding");
    let scaleBase = 0;
    let scaleRowBytes = 0;
    if (q8) {
      const matches = directory.tensors.filter((entry) => entry?.name === tensor.scales);
      if (typeof tensor.scales !== "string" || matches.length !== 1) {
        throw new Error("Q8 cold embedding must reference exactly one scale table");
      }
      const scale = matches[0];
      if (scale.dtype !== "f32" || scale.section !== tensor.section ||
          !Array.isArray(scale.shape) || !(scale.shape.length === 1 || scale.shape.length === 2) ||
          scale.shape[0] !== TEXT_EMBEDDING_ROWS) {
        throw new Error("invalid Q8 cold scale table");
      }
      const groups = scale.shape.length === 1 ? 1 : scale.shape[1];
      if (!Number.isSafeInteger(groups) || groups < 1 || TEXT_EMBEDDING_WIDTH % groups !== 0) {
        throw new Error("invalid Q8 cold scale groups");
      }
      scaleRowBytes = groups * 4;
      modelRange(scale.offset, scale.length, owner.length, "Q8 cold scales");
      if (scale.length !== TEXT_EMBEDDING_ROWS * scaleRowBytes || scale.offset % 4 !== 0 ||
          (tensor.offset < scale.offset + scale.length && scale.offset < tensor.offset + tensor.length)) {
        throw new Error("invalid Q8 cold scale byte range");
      }
      scaleBase = owner.offset + scale.offset;
    }
    if (verifyCold) await verifyCold([...cold, ...(codecPlan?.sections ?? [])]);
    return {
      hotBytes,
      rowBase: owner.offset + tensor.offset,
      rowBytes,
      scaleBase,
      scaleRowBytes,
      rowCount: TEXT_EMBEDDING_ROWS,
      asset,
      codecPlan,
    };
  } finally {
    file.close();
  }
}

/// Read distinct rows in ascending order. Q8 carries all selected values followed by all selected scales.
async function readColdRows(root, layout, ids, signal) {
  signal?.throwIfAborted();
  modelInteger(layout.rowBase, "cold row base");
  modelInteger(layout.rowBytes, "cold row stride");
  modelInteger(layout.rowCount, "cold row count");
  if (layout.rowBytes === 0 || layout.rowCount === 0 ||
      !Number.isSafeInteger(layout.rowCount * layout.rowBytes)) {
    throw new Error("invalid cold row geometry");
  }
  modelInteger(ids.length, "requested cold row count");
  const scaleRowBytes = modelInteger(layout.scaleRowBytes ?? 0, "cold scale stride");
  const valueBytes = ids.length * layout.rowBytes;
  const byteLength = valueBytes + ids.length * scaleRowBytes;
  if (!Number.isSafeInteger(byteLength) || byteLength > COLD_ROW_BUFFER_LIMIT) {
    throw new Error("requested cold rows exceed the Wasm context buffer limit");
  }
  let previousId = -1;
  for (const id of ids) {
    modelInteger(id, "cold row id");
    if (id >= layout.rowCount || id <= previousId) {
      throw new Error("cold row ids must be in range, ascending and distinct");
    }
    previousId = id;
  }
  if (ids.length === 0) return new Uint8Array();
  const file = await openModelFile(root, layout.asset);
  try {
    signal?.throwIfAborted();
    modelRange(layout.rowBase, layout.rowCount * layout.rowBytes, file.size, "cold embedding");
    if (scaleRowBytes) {
      modelRange(layout.scaleBase, layout.rowCount * scaleRowBytes, file.size, "cold embedding scales");
    }
    const out = new Uint8Array(byteLength);
    // Read adjacent token IDs together, never the gaps between them. Limit each
    // group to 64 rows so Blob fallback scratch and sync-handle work stay bounded.
    // Resolved sync reads only yield microtasks; Stop arrives as a worker task.
    const rowsPerTurn = 64;
    let checkpoint = rowsPerTurn;
    let yieldAt = performance.now() + 16;
    for (let index = 0; index < ids.length;) {
      if (index >= checkpoint || (signal && performance.now() >= yieldAt)) {
        if (signal) await modelLoadCheckpoint(signal);
        checkpoint = index + rowsPerTurn;
        yieldAt = performance.now() + 16;
      }
      let end = index + 1;
      while (end < Math.min(ids.length, checkpoint) && ids[end] === ids[end - 1] + 1) end++;
      const at = layout.rowBase + ids[index] * layout.rowBytes;
      await file.readInto(at, out.subarray(index * layout.rowBytes, end * layout.rowBytes));
      signal?.throwIfAborted();
      if (scaleRowBytes) {
        await file.readInto(layout.scaleBase + ids[index] * scaleRowBytes,
          out.subarray(valueBytes + index * scaleRowBytes, valueBytes + end * scaleRowBytes));
        signal?.throwIfAborted();
      }
      index = end;
    }
    return out;
  } finally {
    file.close();
  }
}

/// forever inside `new ModelStaging(...)` with `wasmMemory` still null (reported as `mem 0.00 GB`,
/// the clue that finally identified this).
///
/// Chaining onto the previous handler's promise makes the ordering guarantee explicit rather than
/// depending on which message happens to win.
// Real delivery, now that the glue is bound: strictly one message at a time, in arrival order.
//
// Serialization matters independently of the lost-message bug. `handleMessage` is async, so the
// runtime would otherwise happily start `load` while `init` is still awaiting, and hydration would
// run against a half-initialized module.
//
// `.catch` is not optional: a rejected link poisons the chain and every later `.then` is skipped
// silently, turning one failed message into a worker that ignores all subsequent ones forever.
// `handleMessage` reports its own errors, so swallowing here only keeps the chain alive.
let queue = Promise.resolve();
const modelRequestTypes = new Set(["cachedModel", "download", "load"]);
const modelRequests = new Map();
const speechRequests = new Map();
deliver = (event) => {
  if (event.data.type === "cancelModel") {
    modelRequests.get(event.data.requestId)?.abort(new DOMException("Model loading stopped.", "AbortError"));
    return;
  }
  // Control replies must reach the suspended synthesis directly. Putting an
  // acknowledgement behind its producer in the request queue deadlocks it.
  if (event.data.type === "cancelSynthesis") {
    const requestId = event.data.requestId;
    const request = speechRequests.get(requestId);
    if (!request) return;
    const reason = new DOMException("Synthesis stopped.", "AbortError");
    request.controller.abort(reason);
    if (request.queued) {
      // Retire the page watchdog immediately, even if a different utterance
      // is parked on playback. Drop the queued voice pack at the same time.
      const type = request.queued.data.type;
      request.queued = null;
      speechRequests.delete(requestId);
      reply(type, { ok: false, cancelled: true, requestId, error: reason.message });
    } else if (activeSynthesis && activeSynthesis.requestId === requestId) {
      activeSynthesis.ack?.reject(reason);
    }
    return;
  }
  if (event.data.type === "synthesisAck") {
    const current = activeSynthesis;
    if (!current || event.data.requestId !== current.requestId) return;
    if (event.data.packetIndex === current.packetIndex) {
      if (event.data.ok) current.ack?.resolve();
      else current.ack?.reject(new Error(event.data.error || "Audio consumer stopped."));
    }
    return;
  }
  // Register before enqueueing: cancellation can arrive while this request is
  // still behind initialization or another operation, before its handler runs.
  if (modelRequestTypes.has(event.data.type)) modelRequests.set(event.data.requestId, new AbortController());
  const { type, requestId, stream } = event.data;
  if ((type === "synthesize" && stream) || type === "checkPassageVoice") {
    const request = { queued: event, controller: new AbortController() };
    speechRequests.set(requestId, request);
    queue = queue.then(async () => {
      const pending = request.queued;
      if (!pending) return;
      request.queued = null;
      try { await handleMessage(pending, request.controller.signal); }
      finally { speechRequests.delete(requestId); }
    }).catch(() => {});
  } else {
    queue = queue.then(() => handleMessage(event)).catch(() => {});
  }
};
// Drain whatever arrived while the module was still evaluating, in the order it arrived.
for (const event of inbox.splice(0)) deliver(event);

// The loader and cache removal use the same origin-wide exclusive lock.
// Hold it across hydration so another tab cannot replace/remove a file between
// metadata and payload reads or collide with an exclusive OPFS sync handle.
// Older browsers without Web Locks retain the existing single-worker behavior.
function withModelCacheLock(operation, signal) {
  signal?.throwIfAborted();
  if (!navigator.locks) return operation();
  return signal
    ? navigator.locks.request("ftts-model-cache", { signal }, operation)
    : navigator.locks.request("ftts-model-cache", operation);
}

// Sync OPFS reads and resolved promises do not dispatch worker messages. Yield
// a task between bounded staging chunks so serial builds can receive Cancel.
async function modelLoadCheckpoint(signal) {
  signal.throwIfAborted();
  await new Promise((resolve) => setTimeout(resolve, 0));
  signal.throwIfAborted();
}

// Identify exactly the mono 24 kHz input passed to enrollment, before cleanup.
// This is explicitly PCM provenance, not a claim about the original WAV file.
// A fixed scratch block also makes f32 little-endian encoding independent of
// the JavaScript host's typed-array byte order without copying the recording.
async function quickEnrollmentSource(pcm) {
  const { Sha256 } = await import("./sha256.js?v=@SITEV@");
  const hash = new Sha256();
  const bytes = new Uint8Array(4096);
  const data = new DataView(bytes.buffer);
  for (let offset = 0; offset < pcm.length; offset += 1024) {
    const count = Math.min(1024, pcm.length - offset);
    for (let index = 0; index < count; index++) data.setFloat32(index * 4, pcm[offset + index], true);
    hash.update(bytes.subarray(0, count * 4));
  }
  return { sourcePcmSha256: hash.hex(), sourceFrames: pcm.length };
}

// Match the CLI enrollment gates in diagnostics.rs: 30 ms RMS frames on a
// 10 ms hop, a 10th-percentile floor, and hysteresis for speech activity.
// Run before denoising so cleanup cannot hide a bad recording from its owner.
function enrollmentWarnings(pcm) {
  const frame = 720, hop = 240;
  let rails = 0;
  for (const sample of pcm) {
    if (!Number.isFinite(sample)) throw new Error("The reference contains non-finite audio.");
    if (Math.abs(sample) >= 0.985) rails++;
  }
  const rms = new Float64Array(1 + Math.floor((pcm.length - frame) / hop));
  for (let n = 0; n < rms.length; n++) {
    let sum = 0;
    const start = n * hop;
    for (let i = start; i < start + frame; i++) sum += pcm[i] * pcm[i];
    rms[n] = Math.sqrt(sum / frame);
  }
  const ordered = rms.slice().sort();
  const noise = ordered[Math.round(0.1 * (ordered.length - 1))];
  const floor = Math.max(0.0001, noise);
  let startFrame = -1, speech = false, power = 0, activeFrames = 0;
  for (let n = 0; n <= rms.length; n++) {
    if (startFrame < 0) {
      if (n < rms.length && rms[n] >= 3.16 * floor) {
        startFrame = n;
        speech = true;
      }
    } else if (n === rms.length || rms[n] < floor) {
      // Keep only entire analysis frames inside this active region.
      const end = n === rms.length ? pcm.length : n * hop;
      for (let k = startFrame; k * hop + frame <= end; k++) {
        power += rms[k] * rms[k];
        activeFrames++;
      }
      startFrame = -1;
    }
  }
  if (!speech) throw new Error("No speech activity detected. Choose a passage with clearly spoken words and natural pauses.");
  const warnings = [];
  if (rails > pcm.length * 0.001) {
    warnings.push(`The recording is clipped (${(100 * rails / pcm.length).toFixed(2)}% at full scale). Try a lower recording level.`);
  }
  if (noise > 0 && activeFrames) {
    const snr = 20 * Math.log10(Math.sqrt(power / activeFrames) / noise);
    if (snr < 15) warnings.push(`Low speech-to-noise level (about ${Math.round(snr)} dB). Try a quieter recording.`);
  }
  return warnings;
}

async function emitSynthesisFrame(current, pcm) {
  current.signal?.throwIfAborted();
  if (pcm.length === 0) {
    // Promise.resolve alone yields only microtasks. A task turn is necessary
    // for worker messages, including Stop, on unshared-memory iOS builds.
    await new Promise((resolve) => setTimeout(resolve, 0));
    current.signal?.throwIfAborted();
    return;
  }
  let timer;
  try {
    await new Promise((resolve, reject) => {
      current.ack = { resolve, reject };
      // One transferred packet at a time, with a finite consumer-stall budget.
      // The extra duration accommodates explicitly requested large packets.
      timer = setTimeout(() => reject(new Error("Audio playback stopped responding.")),
        60_000 + Math.ceil(pcm.length / 24));
      reply("synthesisChunk", {
        requestId: current.requestId,
        packetIndex: current.packetIndex,
        pcm: pcm.buffer,
        sampleRate: 24000,
      }, [pcm.buffer]);
    });
  } finally {
    clearTimeout(timer);
    current.ack = null;
  }
  current.packetIndex++;
  current.signal?.throwIfAborted();
}

async function handleMessage({ data }, speechSignal) {
  // Announced before anything is dispatched, so the page can see WHICH messages the worker
  // actually received and in what order — the fact that no amount of reasoning could supply.
  stage(`msg:${data.type}`);
  let importedVoice = null;
  let cancellationProbeEngine = null;
  let synthesisCancellationProbe = null;
  let replacingEngine = false;
  let retrySerialQ8 = false;
  let retryFreshWorker = false;
  const modelController = modelRequestTypes.has(data.type)
    ? (modelRequests.get(data.requestId) ?? new AbortController()) : null;
  if (modelController) modelRequests.set(data.requestId, modelController);
  const modelSignal = modelController?.signal;
  const importVoice = (bytes) => {
    if (typeof WasmVoice !== "function") {
      throw new Error("This engine does not support .ftvoice packs. Reload the page to update it.");
    }
    if (!(bytes instanceof Uint8Array) || bytes.byteLength === 0 || bytes.byteLength > 64 * 1024 * 1024) {
      throw new Error("Choose a .ftvoice pack no larger than 64 MiB.");
    }
    importedVoice = new WasmVoice(bytes);
    return importedVoice;
  };
  try {
    speechSignal?.throwIfAborted();
    modelSignal?.throwIfAborted();
    switch (data.type) {
      case "init": {
        const wasmUrl = new URL(`${PKG_DIR}/ftts_wasm_bg.wasm?v=@SITEV@`, import.meta.url);
        // Compile once and keep the module: kernel Workers must instantiate THE SAME module
        // against THE SAME memory, or they get their own linear memory and the team's shared
        // control block means nothing to them.
        stage("compile-module");
        const module = await WebAssembly.compileStreaming(fetch(wasmUrl));
        stage("create-memory", THREADED ? "shared/threaded" : "unshared/serial");
        const memory = createSharedMemory();
        wasmMemory = memory;
        stage(
          "instantiate",
          `threaded=${THREADED} pkg=${PKG_DIR} memory=${memory ? "made" : "null"} sab=${
            typeof SharedArrayBuffer !== "undefined"
          } isolated=${self.crossOriginIsolated}`,
        );
        const exports = await init({ module_or_path: module, memory: memory ?? undefined });
        wasmMemory = exports?.memory ?? memory;
        supportedLanguages = engineSynthesisLanguages(synthesis_languages);
        stage(
          "instantiated",
          `exports=${typeof exports} exportsMemory=${exports?.memory ? "yes" : "no"} bytes=${
            wasmMemory?.buffer?.byteLength ?? -1
          }`,
        );
        // Arm ONLY if the memory the module actually instantiated against is shared. A build whose
        // memory is defined-and-exported rather than shared-and-imported silently ignores the
        // memory passed above, and every Worker would then get its own linear memory — the team's
        // control block would be a different object in each, the dispatcher would wait forever on
        // partitions that cannot report, and the page would hang instead of merely being slow.
        // Checking the instantiated buffer is the only honest test; the build flags are not.
        // The team is NOT armed here, and the ordering is the fix for a hard deadlock.
        //
        // Arming spawns kernel Workers that park inside Rust on `atomic.wait` for the life of the
        // page. Hydration then asks dlmalloc for ~2 GB, which grows linear memory. Growing a
        // SHARED memory has to coordinate every thread holding a view of it — and a thread parked
        // in `atomic.wait` never reaches that point, so the grow never completes. The page hung
        // forever inside `new ModelStaging(...)` with no error: reproduced in real Chromium, where
        // `staging-detail` printed and `staging-ok` never did.
        //
        // It only ever bit threaded browsers, which is why the serial iOS build was unaffected and
        // why every Node test missed it — those armed the team AFTER hydrating.
        //
        // So: all growth happens first, and the team is armed at the end of `load`, once the
        // model is resident and linear memory has stopped moving.
        teamPending = { module, memory: exports?.memory ?? memory };
        reply("init", {
          ok: true,
          presets: JSON.parse(presets()),
          threads: 1,
          route: int8_route(),
          languages: supportedLanguages,
          streaming: typeof WasmEngine?.prototype?.synthesize_stream === "function",
          voicePacks: typeof WasmVoice === "function" &&
            typeof WasmEngine?.prototype?.synthesize_voice_stream === "function",
          requestId: data.requestId,
        });
        break;
      }
      case "cachedModel":
      case "download": {
        const { ensureModel } = await import("./loader.js?v=@SITEV@");
        const files = await ensureModel(
          (progress) => reply("downloadProgress", { ...progress, requestId: data.requestId }),
          { fullVerify: data.fullVerify === true, cacheOnly: data.type === "cachedModel", signal: modelSignal },
        );
        modelSignal.throwIfAborted();
        reply(data.type, { ok: true, files, requestId: data.requestId });
        break;
      }
      case "load": {
        const selected = selectedModelFiles(data.fttsq, ...(data.codec ? [data.codec] : []));
        // Local snapshots never compete with another tab's cache repair or download.
        const withSource = selected ? operation => operation() : withModelCacheLock;
        await withSource(async () => {
          await modelLoadCheckpoint(modelSignal);
          // Check a local selection while the old engine can still serve requests.
          // The old and new Wasm model allocations must never overlap.
          const root = selected ?? await navigator.storage.getDirectory();
          const nextLayout = await readColdLayout(root, data.fttsq.asset, selected ? sections => {
            stage("verify-local-sections");
            return verifyArtifactSections(data.fttsq.file, sections, modelSignal);
          } : undefined);
          if (nextLayout.codecPlan && !selected) {
            const file = await (await root.getFileHandle(data.fttsq.asset)).getFile();
            await verifyArtifactSections(file, nextLayout.codecPlan.sections, modelSignal);
          }
          if (!nextLayout.codecPlan && !data.codec) {
            throw new Error("This artifact has no embedded decoder. Select its pinned speech_tokenizer/model.safetensors sidecar too.");
          }
          if (nextLayout.codecPlan && typeof ModelStaging.prototype.reserve_fttsq_bundle_prefix !== "function") {
            throw new Error("This engine package predates combined model support. Reload the page to update it.");
          }
          const codecPlan = nextLayout.codecPlan ?? await planCodecDecoderOnly(root, data.codec.asset);
          const codecMeta = nextLayout.codecPlan ? data.fttsq : data.codec;
          await modelLoadCheckpoint(modelSignal);
          if (armedTeamWidth > 1 || data.freshWorker === true) {
            // Finish source validation before asking the page to retire a usable
            // engine. The retry must use these same files in a fresh worker: the
            // OnceLock-backed Rust team cannot be disarmed or resized in place.
            retryFreshWorker = true;
            throw new Error("Loading this model requires a fresh engine worker.");
          }
          replacingEngine = true;
          // A superseded engine's wasm-side buffers (~2 GB) must not wait for the
          // FinalizationRegistry: a second load alongside the orphan doubles peak memory,
          // which is exactly the reclaim threshold on iOS.
          if (engine) {
            const superseded = engine;
            engine = null;
            try {
              superseded.free();
            } catch {
              /* already freed */
            }
          }
          // The large files are streamed OUT of OPFS and straight INTO wasm linear memory. They are
          // never materialized as JS ArrayBuffers: doing that put a 1.3 GB artifact in memory twice
          // (once for JS, once for wasm-bindgen's copy) and is what reclaimed the tab on iOS.
          // The engine still re-verifies the artifact's own digests in wasm before reading a tensor.
          localColdRoot = null;
          coldLayout = null;

          // The talker prefix is hydrated and released before any codec tensor is staged.
          // Combined bundles retain their codec tail in the same source file until that point.
          stage("staging-new", `mem ${(memoryBytes() / 1e9).toFixed(2)} GB`);
          // Freed explicitly on ANY failure below: the handle owns up to ~2 GB of wasm-side
          // staging buffers, and leaving it to the FinalizationRegistry means the retry the
          // error message invites allocates a second 2 GB alongside the orphan → tab death.
          // (`from_staging` consumes the handle on success, making the later free a no-op.)
          await modelLoadCheckpoint(modelSignal);
          const staging = new ModelStaging();
          loadStaging = staging;
          // What will actually be ingested: the decoder-only codec, plus the artifact's hot prefix
          // once the layout is known. Before that it is the codec alone, which is all that streamed.
          const stagedTotal = () => codecPlan.totalBytes + (coldLayout?.hotBytes ?? 0);
          // Read through ONE reused buffer, never through Blob.
          //
          // The previous shape — `getFileHandle().getFile()` then `blob.slice(a, b).arrayBuffer()`
          // per chunk — asks the browser for a fresh 16 MB ArrayBuffer on every iteration, on top of
          // whatever the File object itself materializes for a 1.3 GB OPFS entry. On a phone that is
          // allocation pressure layered directly on the largest allocation the page ever makes, and
          // it is where an iPhone died: during streaming, at roughly 1.4 GB, comfortably BELOW the
          // 1.86 GB peak the same build reaches on a desktop. Dying under your own high-water mark
          // is the signature of the reader, not the totals.
          //
          // `createSyncAccessHandle` reads straight into a buffer we own and reuse, so the steady
          // state is one 8 MB staging buffer regardless of file size and the GC has nothing to
          // chase. It is worker-only, which is fine because this IS the worker — and it is what the
          // browser-side LLM runtimes settled on for the same reason.
          const scratch = new Uint8Array(INGEST_SLICE);
          const drain = async (meta, push, limit) => {
            const handle = await root.getFileHandle(meta.asset);
            const sync = handle.createSyncAccessHandle
              ? await handle.createSyncAccessHandle()
              : null;
            try {
              const size = sync ? sync.getSize() : (await handle.getFile()).size;
              const stop = limit ?? size;
              modelRange(0, stop, size, "artifact prefix");
              for (let offset = 0; offset < stop; offset += INGEST_SLICE) {
                await modelLoadCheckpoint(modelSignal);
                const want = Math.min(INGEST_SLICE, stop - offset);
                if (sync) {
                  // subarray is a VIEW, not a copy: nothing is allocated per chunk.
                  const view = scratch.subarray(0, want);
                  const read = sync.read(view, { at: offset });
                  if (read !== want) throw new Error(`short read at ${offset}: ${read}/${want}`);
                  push(view);
                } else {
                  // Fallback for engines without sync access handles. Same bytes, more garbage.
                  const file = await handle.getFile();
                  const bytes = new Uint8Array(await file.slice(offset, offset + want).arrayBuffer());
                  if (bytes.length !== want) {
                    throw new Error(`short read at ${offset}: ${bytes.length}/${want}`);
                  }
                  push(bytes);
                }
                // The total is reported alongside, because staging no longer ingests the whole
                // artifact: the elided cold section would otherwise leave the bar stalled at ~85%
                // with nothing wrong. Memory rides along so a crash breadcrumb records the size the
                // tab actually died at, which is the number that decides what to cut next.
                reply("loadProgress", {
                  bytesDone: staging.filled(),
                  bytesTotal: stagedTotal(),
                  wasmBytes: memoryBytes(),
                });
              }
            } finally {
              // The handle holds an EXCLUSIVE lock on the file; leaving it open makes every later
              // read — including the cold embedding rows — fail for the life of the page.
              sync?.close();
            }
          };

          // Hand the codec over one tensor at a time, widening each on arrival.
          //
          // A tensor is read whole because the engine widens whole tensors; the largest is ~75 MB,
          // so the transient is that rather than the 0.46 GB the staged file used to cost. Nothing
          // accumulates on this side: each buffer is dropped as soon as wasm has copied it.
          const pushCodecTensors = async (asset, tensors, staging) => {
            const handle = await root.getFileHandle(asset);
            const sync = handle.createSyncAccessHandle
              ? await handle.createSyncAccessHandle()
              : null;
            // ONE buffer, sized to the largest tensor, reused for all 271 of them.
            //
            // Allocating per tensor asked the browser for 271 fresh buffers totalling 0.46 GB, the
            // largest 75.5 MB, right at the page's high-water mark. That is the same per-chunk
            // allocation pattern already removed from the artifact drain, reintroduced here — and
            // it is what put a phone back over its limit after the peak had come DOWN. The wasm
            // side copies out of this synchronously, so one buffer is safe to reuse.
            const widest = tensors.reduce((most, t) => Math.max(most, t.length), 0);
            let pushedSinceReport = 0;
            try {
              const scratchTensor = sync ? new Uint8Array(widest) : null;
              for (const tensor of tensors) {
                modelSignal.throwIfAborted();
                let bytes;
                if (sync) {
                  // A VIEW, not a copy: nothing is allocated per tensor.
                  bytes = scratchTensor.subarray(0, tensor.length);
                  const read = sync.read(bytes, { at: tensor.at });
                  if (read !== tensor.length) {
                    throw new Error(`short codec tensor ${tensor.name}: ${read}/${tensor.length}`);
                  }
                } else {
                  const file = await handle.getFile();
                  bytes = new Uint8Array(
                    await file.slice(tensor.at, tensor.at + tensor.length).arrayBuffer(),
                  );
                  if (bytes.length !== tensor.length) {
                    throw new Error(`short codec tensor ${tensor.name}: ${bytes.length}/${tensor.length}`);
                  }
                }
                staging.push_codec_tensor(tensor.name, bytes);
                // Report on a byte cadence rather than per tensor: 271 postMessages, each
                // allocating a structured-clone payload, is churn of exactly the kind this loop
                // was just cleaned of.
                pushedSinceReport += tensor.length;
                if (pushedSinceReport >= INGEST_SLICE) {
                  pushedSinceReport = 0;
                  reply("loadProgress", {
                    bytesDone: staging.filled(),
                    bytesTotal: stagedTotal(),
                    wasmBytes: memoryBytes(),
                  });
                  await modelLoadCheckpoint(modelSignal);
                }
              }
            } finally {
              sync?.close();
            }
          };

          // ARTIFACT FIRST, codec second — the reverse of the original order, and worth ~0.45 GB.
          //
          // wasm memory only ever grows, so a freed buffer is not returned to anyone; it is a hole,
          // and a hole is only useful if a later allocation can land in it. The codec's staged bytes
          // are freed the instant the checkpoint is built, and that checkpoint is ~0.04 GB against
          // ~0.46 GB of source — so the codec's buffer is the hole, and it wants to be the LAST big
          // claim, where the talker's 0.34 GB of widened tensors can reuse it.
          //
          // Codec-first committed that hole before the artifact ever grew, and the artifact (0.69 GB)
          // could not fit in it, so the page paid for both and streamed the artifact while already
          // carrying ~1.19 GB. That is the phase an iPhone died in, which is the whole reason the
          // order changed.
          //
          // The prefix leaves the cold text embedding on disk: 622 MB, 47% of the artifact, read a
          // few hundred 4 KB rows at a time. A native host pays only for the rows it touches because
          // it maps the file; wasm cannot map and its heap is grow-only, so every staged byte is
          // resident for the life of the page.
          //
          // Both of these run on EVERY browser rather than only the small ones. A path that runs
          // exclusively on phones is a path nothing tests, and this session already paid for that
          // lesson when a Chromium-only harness hid a WebKit-only failure (NE-007).
          coldLayout = nextLayout;
          await modelLoadCheckpoint(modelSignal);
          stage("reserve-artifact", `${(coldLayout.hotBytes / 1e9).toFixed(2)} GB hot prefix`);
          // The full length rides along with the prefix length: the directory's declared ranges are
          // validated against the REAL artifact, since the section left behind necessarily runs past
          // what is staged. Passing the prefix as if it were the whole file is what made the first
          // attempt reject its own artifact.
          if (coldLayout.codecPlan) {
            staging.reserve_fttsq_bundle_prefix(coldLayout.hotBytes, BigInt(data.fttsq.bytes));
          } else {
            staging.reserve_fttsq_hot_prefix(coldLayout.hotBytes, BigInt(data.fttsq.bytes));
          }
          stage("stream-artifact");
          await drain(data.fttsq, (chunk) => staging.push_fttsq(chunk), coldLayout.hotBytes);
          await modelLoadCheckpoint(modelSignal);

          // Hydrate the talker and RELEASE the artifact before the codec is staged at all.
          //
          // This is the ordering the whole memory story turns on. Fusing the int8 tables makes the
          // artifact's 0.69 GB hot prefix dead, and wasm memory only grows — so the hole that
          // release leaves is worth whatever gets allocated next. Staging the codec after it means
          // the codec's source and checkpoint land inside that hole. The other way round, they land
          // on top and the peak was 2.10 GB.
          stage("hydrate-talker", `mem ${(memoryBytes() / 1e9).toFixed(2)} GB`);
          try {
            staging.finish_artifact();
          } catch (error) {
            // Only the legacy compiled loader's exact dtype refusal can switch engines.
            const message = error instanceof Error ? error.message : String(error);
            retrySerialQ8 = Boolean(THREADED && selected && coldLayout.scaleRowBytes &&
              message === "cold text embedding must be bf16 to be supplied row-wise: Q8");
            throw error;
          }

          stage(
            "stream-codec",
            `${(codecPlan.totalBytes / 1e9).toFixed(2)} GB decoder of ${(codecMeta.bytes / 1e9).toFixed(2)} GB`,
          );
          await pushCodecTensors(codecPlan.asset, codecPlan.tensors, staging);
          await modelLoadCheckpoint(modelSignal);
          stage("widen-codec", `mem ${(memoryBytes() / 1e9).toFixed(2)} GB`);
          staging.finish_codec();
          await modelLoadCheckpoint(modelSignal);

          stage("assemble-engine", `mem ${(memoryBytes() / 1e9).toFixed(2)} GB`);
          engine = WasmEngine.from_staging(
            staging,
            data.vocab,
            data.merges,
            data.tokenizerConfig,
          );
          // Keep only the artifact snapshot needed for subsequent token rows.
          localColdRoot = selected && selectedModelFiles(data.fttsq);
          loadStaging = null; // consumed by from_staging
        }, modelSignal);
        await modelLoadCheckpoint(modelSignal);
        // Now that linear memory has finished growing, it is safe to park worker threads on it.
        let threads = armedTeamWidth;
        if (teamPending) {
          const shared =
            typeof SharedArrayBuffer !== "undefined" &&
            teamPending.memory?.buffer instanceof SharedArrayBuffer;
          if (shared) {
            stage("arm-team");
            threads = await startTeam(teamPending.module, teamPending.memory);
          }
          teamPending = null;
        }
        modelSignal.throwIfAborted();
        stage("ready", `threads=${threads}`);
        reply("load", { ok: true, threads, requestId: data.requestId });
        break;
      }
      case "inspectVoice": {
        const voice = importVoice(data.voicePack);
        const vector = voice.speaker_vector();
        reply("inspectVoice", {
          ok: true, vector: vector.buffer, usesReference: voice.uses_reference(), requestId: data.requestId,
        }, [vector.buffer]);
        break;
      }
      case "checkPassageVoice": {
        if (!engine || typeof engine.text_row_ids_for_voice !== "function" ||
            typeof engine.synthesize_voice_with_text_rows !== "function" ||
            (typeof engine.synthesize_stream === "function" && typeof engine.synthesize_voice_stream !== "function")) {
          throw new Error("This engine cannot synthesize .ftvoice packs. Reload the page to update it.");
        }
        if (!Array.isArray(data.sections) || !data.sections.length || data.sections.length > 100) {
          throw new Error("Expected 1–100 reading sections.");
        }
        const voice = importVoice(data.voicePack);
        for (const [index, { text, language }] of data.sections.entries()) {
          if (index && speechSignal) await modelLoadCheckpoint(speechSignal);
          if (typeof text !== "string" || !text.length || text.length > 600) throw new Error("Invalid reading section text.");
          engine.text_row_ids_for_voice(text, voice, requireSynthesisLanguage(language, supportedLanguages), 0);
        }
        reply("checkPassageVoice", { ok: true, requestId: data.requestId });
        break;
      }
      case "synthesize": {
        if (!engine) throw new Error("engine not loaded");
        if (teamDead) {
          throw new Error(`${teamDead}; reload the page to rebuild the worker team`);
        }
        // Zero retains the engine's default. An explicit cap belongs to this
        // utterance and must match QUALITY admission and the generation call.
        // Reject malformed budgets before importing a voice or reading weights.
        // 3750 codec frames match the page's five-minute ceiling at 12.5 Hz.
        const maxFrames = data.maxFrames === undefined ? 0 : data.maxFrames;
        if (!Number.isInteger(maxFrames) || maxFrames < 0 || maxFrames > 3750) {
          throw new Error("maxFrames must be an integer from 0 to 3750.");
        }
        // Validate before tokenization and OPFS reads, and capture the choice once
        // before any await. It belongs to this utterance, never the shared engine.
        const language = requireSynthesisLanguage(data.language, supportedLanguages);
        const seed = BigInt(normalizeSynthesisSeed(data.seed));
        if (data.stream && typeof engine.synthesize_stream !== "function") {
          throw new Error("This engine does not support streaming. Reload the page to update it.");
        }
        const current = {
          requestId: data.requestId, packetIndex: 0, ack: null, signal: speechSignal,
        };
        activeSynthesis = current;
        const controller = speechRequests.get(data.requestId)?.controller;
        if (data.stream && controller && typeof engine.set_cancellation_probe === "function" &&
            typeof SharedArrayBuffer !== "undefined" && data.cancelBuffer instanceof SharedArrayBuffer &&
            data.cancelBuffer.byteLength === Int32Array.BYTES_PER_ELEMENT) {
          const flag = new Int32Array(data.cancelBuffer);
          const shouldCancel = () => {
            if (Atomics.load(flag, 0) !== 0 && !controller.signal.aborted) {
              controller.abort(new DOMException("Synthesis stopped.", "AbortError"));
            }
            return controller.signal.aborted;
          };
          synthesisCancellationProbe = shouldCancel;
          cancellationProbeEngine = engine;
          engine.set_cancellation_probe(shouldCancel);
          shouldCancel();
          controller.signal.throwIfAborted();
        }
        const hasPack = data.voicePack !== undefined && data.voicePack !== null;
        const voice = hasPack ? importVoice(data.voicePack) :
          data.voiceVector ?? Float32Array.from(preset_vector(data.voiceName ?? "matt"));
        if (hasPack && (typeof engine.text_row_ids_for_voice !== "function" ||
            typeof engine.synthesize_voice_with_text_rows !== "function" ||
            (data.stream && typeof engine.synthesize_voice_stream !== "function"))) {
          throw new Error("This engine cannot synthesize .ftvoice packs. Reload the page to update it.");
        }
        // The cold embedding rows this utterance needs, read on demand from OPFS. The ids come
        // from the engine's own tokenizer rather than from anything here: the two sides must agree
        // exactly, and asking the tokenizer that will actually run is the only way to be sure.
        const rowIds = hasPack ? engine.text_row_ids_for_voice(data.text, voice, language, maxFrames) :
          engine.text_row_ids(data.text);
        // Release the cache lock as soon as the selected rows are copied.
        // CPU synthesis owns no OPFS handles and must not block another tab's
        // download, hydration, or explicit cache removal.
        const rows = localColdRoot
          ? await readColdRows(localColdRoot, coldLayout, rowIds, speechSignal)
          : await withModelCacheLock(async () => readColdRows(
              await navigator.storage.getDirectory(), coldLayout, rowIds, speechSignal,
            ), speechSignal);
        speechSignal?.throwIfAborted();
        // Synthesis has its own high-water mark, separate from hydration's, and it is now the one
        // that matters: a phone that reaches "ready to speak" and dies on the first press is being
        // killed by what THIS allocates, not by the model. Recorded before and after so a crash
        // leaves the before-number behind, and the pair says how much synthesis costs.
        const memBefore = memoryBytes();
        stage("synthesize", `mem ${(memBefore / 1e9).toFixed(2)} GB`);
        const started = performance.now();
        // DISC-006 seam taps (frankentts-p16p): per-request, off unless the page asked.
        if (typeof engine.set_debug_taps === "function") {
          engine.set_debug_taps(Boolean(data.debugTaps));
        }
        // Canonical RMSNorm (frankentts-p16p): per-request, off unless the page asked.
        if (typeof engine.set_canonical_norm === "function") {
          engine.set_canonical_norm(Boolean(data.canonicalNorm));
        }
        // Packet size is a pure speed/memory dial: the streaming==batch gate makes output
        // bit-identical under every schedule, so 0 (the engine's default of 4) and any override
        // produce the same samples. Bigger packets mean a larger `m` in every codec GEMM.
        const args = [
          data.text,
          voice,
          seed,
          maxFrames,
          rows,
          data.packetFrames ?? 0,
          language,
        ];
        let pcm;
        let consumerMs = 0;
        if (data.stream) {
          const synthesize = hasPack ? engine.synthesize_voice_stream : engine.synthesize_stream;
          await synthesize.call(engine, ...args, async (packet) => {
            const waiting = performance.now();
            try { await emitSynthesisFrame(current, packet); }
            finally { consumerMs += performance.now() - waiting; }
          });
        } else {
          pcm = hasPack ? engine.synthesize_voice_with_text_rows(...args) :
            engine.synthesize_with_text_rows(...args);
        }
        synthesisCancellationProbe?.();
        speechSignal?.throwIfAborted();
        // Playback backpressure is user pacing, so exclude it from the same
        // generation-time metric reported by the buffered path.
        const elapsedMs = performance.now() - started - consumerMs;
        stage(
          "synthesized",
          `mem ${(memoryBytes() / 1e9).toFixed(2)} GB (+${((memoryBytes() - memBefore) / 1e9).toFixed(2)} GB)`,
        );
        activeSynthesis = null;
        reply("synthesize", {
          ok: true, pcm: pcm?.buffer, sampleRate: 24000, elapsedMs, language,
          streamed: Boolean(data.stream), packetCount: current.packetIndex, requestId: data.requestId,
        }, pcm ? [pcm.buffer] : []);
        break;
      }
      case "enroll": {
        if (!engine) throw new Error("engine not loaded");
        if (teamDead) {
          throw new Error(`${teamDead}; reload the page to rebuild the worker team`);
        }
        if (!(data.pcm instanceof ArrayBuffer) || data.pcm.byteLength % 4 ||
            data.pcm.byteLength < 3 * 24000 * 4 || data.pcm.byteLength > 60 * 24000 * 4) {
          throw new Error("Voice enrollment needs 3–60 seconds of mono 24 kHz audio.");
        }
        const pcm = new Float32Array(data.pcm);
        const warnings = enrollmentWarnings(pcm);
        const source = await quickEnrollmentSource(pcm);
        const vector = engine.enroll(pcm);
        if (!(vector instanceof Float32Array) || vector.length !== 1024 || !vector.every(Number.isFinite)) {
          throw new Error("The speaker encoder returned an invalid voice vector. Try another recording.");
        }
        reply("enroll", { ok: true, vector: vector.buffer, warnings, ...source, requestId: data.requestId }, [
          vector.buffer,
        ]);
        break;
      }
      default:
        throw new Error(`unknown message type ${data.type}`);
    }
  } catch (error) {
    // Stop may arrive while a synchronous operation is failing, before Rust
    // reaches another checkpoint or this worker can dispatch its control message.
    synthesisCancellationProbe?.();
    // Free an abandoned load's staging buffers before inviting a retry (see `loadStaging`).
    if (loadStaging) {
      try {
        loadStaging.free();
      } catch {
        /* already consumed */
      }
      loadStaging = null;
    }
    const cancelled = (modelSignal?.aborted && error?.name === "AbortError") || speechSignal?.aborted;
    if (data.type === "load" && replacingEngine) {
      const abandoned = engine;
      engine = null;
      coldLayout = null;
      localColdRoot = null;
      try { abandoned?.free(); } catch { /* preserve the original failure */ }
    }
    if (data.type === "synthesize") activeSynthesis = null;
    reply(data.type, { ok: false, error: String(error), cancelled, requestId: data.requestId,
      ...(retrySerialQ8 && !cancelled ? { retrySerialQ8: true } : {}),
      ...(retryFreshWorker && !cancelled ? { retryFreshWorker: true } : {}),
      ...(data.type === "load" && engine ? { previousEngineReady: true } : {}),
    });
  } finally {
    if (modelRequests.get(data.requestId) === modelController) modelRequests.delete(data.requestId);
    try { cancellationProbeEngine?.set_cancellation_probe(undefined); }
    finally { importedVoice?.free(); }
  }
}

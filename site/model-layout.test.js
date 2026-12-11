// The actual worker parsers and staging path with sparse OPFS test doubles.
// Run: node site/model-layout.test.js
// No model payloads, browser, or Wasm computation are needed for these boundaries.
import { readFileSync } from "node:fs";
import { digestBlob as realDigestBlob } from "./sha256.js";
import { CODEC_DECODER_SHAPES } from "./codec-layout.js";
import { normalizeSynthesisSeed } from "./synthesis-seed.js";

async function exerciseModelLayoutContract(workerSource) {
  let checks = 0;
  const check = (condition, message) => {
    checks++;
    if (!condition) throw new Error(message);
  };
  const refuses = async (operation, message) => {
    let error;
    try { await operation(); } catch (caught) { error = caught; }
    check(Boolean(error), message);
    return error;
  };
  const copy = (value) => JSON.parse(JSON.stringify(value));
  const encoder = new TextEncoder();
  const embeddingBytes = 151936 * 2048 * 2;
  const baseDirectory = () => ({
    sections: [
      { name: "hot", access_class: "HOT_RECURRENT_TALKER", offset: 4096, length: 16 },
      { name: "cold", access_class: "COLD_TEXT_EMBEDDING", offset: 8192, length: embeddingBytes },
    ],
    tensors: [{
      name: "talker.model.text_embedding.weight",
      section: "cold", dtype: "bf16", shape: [151936, 2048],
      offset: 0, length: embeddingBytes,
    }],
  });
  const artifact = (directory = baseDirectory(), size = 8192 + embeddingBytes) => {
    const json = encoder.encode(JSON.stringify(directory));
    const bytes = new Uint8Array(20 + json.length);
    bytes.set([70, 84, 84, 83, 81, 0, 0, 0]);
    new DataView(bytes.buffer).setUint32(8, 1, true);
    new DataView(bytes.buffer).setBigUint64(12, BigInt(json.length), true);
    bytes.set(json, 20);
    return { bytes, size };
  };
  const baseCodec = () => ({
    "__metadata__": { source: "decoder prefix of full checkpoint" },
    "decoder.a": { dtype: "F32", shape: [1], data_offsets: [0, 4] },
    "decoder.b": { dtype: "F32", shape: [2], data_offsets: [4, 12] },
    // This absent suffix is deliberate in the real browser cache.
    "encoder.a": { dtype: "F32", shape: [100], data_offsets: [12, 412] },
  });
  const codec = (header = baseCodec(), payloadBytes = 12) => {
    const json = encoder.encode(JSON.stringify(header));
    const bytes = new Uint8Array(8 + json.length);
    new DataView(bytes.buffer).setBigUint64(0, BigInt(json.length), true);
    bytes.set(json, 8);
    return { bytes, size: bytes.length + payloadBytes };
  };

  function combinedDirectory() {
    const directory = baseDirectory();
    directory.sections[0].offset = 65536;
    directory.sections[1].offset = 69632;
    const decoder = { name: "decoder", access_class: "HOT_CODEC_DECODER",
      offset: 69632 + embeddingBytes, length: 0 };
    for (const [name, shape] of CODEC_DECODER_SHAPES) {
      const length = shape.reduce((bytes, dimension) => bytes * dimension, 4);
      directory.tensors.push({ name, section: decoder.name, dtype: "f32", shape: [...shape],
        offset: decoder.length, length });
      decoder.length += length;
    }
    directory.sections.push(decoder, { name: "encoder", access_class: "ENROLLMENT_CODEC_ENCODER",
      offset: decoder.offset + decoder.length, length: 16 });
    directory.tensors.push({ name: "encoder.fixture", section: "encoder", dtype: "f32", shape: [4], offset: 0, length: 16 });
    for (const section of directory.sections) section.sha256 = "a".repeat(64);
    return directory;
  }
  function combinedArtifact(directory = combinedDirectory()) {
    return { ...artifact(directory, Math.max(...directory.sections.map(section => section.offset + section.length))), payloadByte: 0 };
  }

  // Files are sparse: the hundreds of MB of cold weights are represented by
  // size alone. Only requested rows are generated, so allocation checks cannot
  // accidentally allocate the malformed sizes they are meant to reject.
  function makeRoot(files, syncMode, short = () => false) {
    const stats = { opens: 0, closes: 0, files: 0, reads: [] };
    const syncFiles = new Set();
    function fill(name, offset, requested, destination) {
      const source = files[name];
      let length = Math.max(0, Math.min(requested, source.size - offset));
      if (short(name, offset, requested)) length = Math.max(0, length - 1);
      stats.reads.push({ name, offset, requested, length });
      if (source.payloadByte !== undefined) {
        destination.fill(source.payloadByte, 0, length);
        if (offset < source.bytes.length) destination.set(source.bytes.subarray(offset, offset + length));
        return length;
      }
      for (let i = 0; i < length; i++) {
        destination[i] = source.bytes[offset + i] ?? ((offset + i) % 251);
      }
      return length;
    }
    const root = {
      async getFileHandle(name) {
        if (!files[name]) throw new Error("missing file " + name);
        const fileHandle = {
          async getFile() {
            stats.files++;
            return {
              size: files[name].size,
              slice(start, end) {
                return {
                  async arrayBuffer() {
                    const out = new Uint8Array(Math.max(0, Math.min(end, files[name].size) - start));
                    const length = fill(name, start, out.length, out);
                    return out.buffer.slice(0, length);
                  },
                };
              },
            };
          },
        };
        if (syncMode) fileHandle.createSyncAccessHandle = async () => {
          if (syncFiles.has(name)) throw new Error("exclusive sync handle already open: " + name);
          syncFiles.add(name);
          stats.opens++;
          let closed = false;
          return {
            getSize: () => files[name].size,
            read(view, { at }) { return fill(name, at, view.byteLength, view); },
            close() {
              check(!closed, "a sync handle is closed exactly once");
              closed = true;
              syncFiles.delete(name);
              stats.closes++;
            },
          };
        };
        return fileHandle;
      },
    };
    return { root, stats };
  }

  const importLine = 'import { engineSynthesisLanguages, requireSynthesisLanguage } from "./languages.js?v=@SITEV@";';
  check(workerSource.split(importLine).length === 2, "one language import boundary");
  check(workerSource.split("} = await import(PKG);").length === 2, "one Wasm import boundary");
  const loaderImport = 'const { ensureModel } = await import("./loader.js?v=@SITEV@");';
  check(workerSource.split(loaderImport).length === 2, "one loader import boundary");
  const executable = workerSource
    .replace(importLine, "")
    .replace('import { normalizeSynthesisSeed } from "./synthesis-seed.js?v=@SITEV@";', "")
    .replace('import { CODEC_DECODER_SHAPES } from "./codec-layout.js?v=@SITEV@";', "")
    .replace("} = await import(PKG);", "} = dependencies;")
    .replace(loaderImport, "const { ensureModel } = loader;")
    .replace('await import("./sha256.js?v=@SITEV@")', "hashing")
    .replaceAll("import.meta.url", "workerUrl");
  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
  const evaluate = new AsyncFunction("dependencies", "self", "navigator", "console", "TextDecoder",
    "requireSynthesisLanguage", "performance", "loader", "hashing", "workerUrl", "CODEC_DECODER_SHAPES", "normalizeSynthesisSeed",
    executable + "\nreturn { planCodecDecoderOnly, readColdLayout, readColdRows, handleMessage, " +
    "verifyArtifactSections, send(data) { self.onmessage({ data }); return queue; } };");
  function makeWorker(root, { locks, onHydration = () => {}, onSynthesis = () => {},
    ensureModel, digestBlob = realDigestBlob, desktop = false, forceSerial = false, boundedCodecCapture = false } = {}) {
    const replies = [];
    const staging = { created: 0, freed: 0, engineFreed: 0, pushed: [], artifactBytes: 0, reservations: [] };
    const model = {
      text_row_ids: () => new Uint32Array([0, 7]),
      synthesize_with_text_rows(...args) {
        onSynthesis(args);
        return new Float32Array([0.125, -0.125]);
      },
      free() { staging.engineFreed++; },
    };
    class ModelStaging {
      constructor() { onHydration("create"); staging.created++; }
      reserve_fttsq_hot_prefix(...args) { onHydration("reserve"); staging.reservations.push(args); }
      reserve_fttsq_bundle_prefix(...args) { onHydration("reserve-bundle"); staging.reservations.push(args); }
      push_fttsq(bytes) { onHydration("artifact"); staging.artifactBytes += bytes.length; }
      finish_artifact() { onHydration("hydrate-artifact"); }
      push_codec_tensor(name, bytes) {
        onHydration("codec");
        staging.pushed.push(boundedCodecCapture ? { name, length: bytes.length, first: bytes[0], last: bytes.at(-1) } : { name, bytes: [...bytes] });
      }
      finish_codec() { onHydration("hydrate-codec"); }
      filled() { return 0; }
      free() { staging.freed++; }
    }
    const dependencies = { ModelStaging, WasmEngine: {
      from_staging: () => { onHydration("assemble"); return model; },
    } };
    return evaluate(
      dependencies, { crossOriginIsolated: desktop, postMessage: (data) => replies.push(data) },
      { userAgent: "model-layout-test", storage: { getDirectory: async () => root }, locks },
      { error() {} }, TextDecoder, (language = "english") => language,
      { now: () => 0 }, { ensureModel }, { digestBlob },
      "https://worker.test/engine-worker.js" + (forceSerial ? "?serial=1" : ""),
      CODEC_DECODER_SHAPES, normalizeSynthesisSeed,
    ).then((api) => ({ api, replies, staging }));
  }
  const { api } = await makeWorker({});
  async function closedAfter(rootState, operation) {
    const result = await operation();
    check(rootState.stats.opens === rootState.stats.closes, "model read releases every sync handle");
    return result;
  }

  for (const syncMode of [true, false]) {
    const fttsq = artifact();
    const st = makeRoot({ model: fttsq }, syncMode);
    const layout = await closedAfter(st, () => api.readColdLayout(st.root, "model"));
    check(layout.hotBytes === 8192 && layout.rowBase === 8192, "hot prefix and cold row base");
    check(layout.rowCount === 151936 && layout.rowBytes === 4096, "fixed Wasm BF16 geometry");
    const readsBefore = st.stats.reads.length;
    const ids = [0, 7, 151935];
    const rows = await closedAfter(st, () => api.readColdRows(st.root, layout, ids));
    check(rows.length === 3 * 4096, "only selected rows are materialized");
    for (let i = 0; i < ids.length; i++) {
      const base = 8192 + ids[i] * 4096;
      check(rows[i * 4096] === base % 251 && rows[(i + 1) * 4096 - 1] === (base + 4095) % 251,
        "row bytes are exact and ordered");
    }
    check(st.stats.reads.length === readsBefore + 3, "one exact read per requested row");
    check((await api.readColdRows(st.root, layout, [])).length === 0, "empty selection needs no allocation");
    if (!syncMode) check(st.stats.files === 2, "one File snapshot per parser/row operation");

    // Contiguous runs in a large prompt are coalesced. A missing ID splits
    // the read even if the neighboring tokens would fit in the same chunk.
    const denseIds = Array.from({ length: 160 }, (_, i) => i + (i < 80 ? 0 : 1));
    const beforeRun = st.stats.reads.length;
    const dense = await api.readColdRows(st.root, layout, denseIds);
    const spans = st.stats.reads.slice(beforeRun);
    check(spans.length === 4 && spans.every(read => read.requested <= 64 * layout.rowBytes),
      "contiguous BF16 reads are bounded and split at holes");
    check(dense.every((byte, i) =>
      byte === (layout.rowBase + denseIds[Math.floor(i / layout.rowBytes)] * layout.rowBytes + i % layout.rowBytes) % 251),
      "coalescing preserves every selected byte");

    const controller = new AbortController();
    const stopped = makeRoot({ model: fttsq }, syncMode, () => {
      if (!stopped.stats.reads.length) setTimeout(() => controller.abort(), 0);
      return false;
    });
    const stop = await refuses(() => api.readColdRows(stopped.root, layout, denseIds, controller.signal),
      "Stop interrupts cold rows after the read has started");
    check(stop.name === "AbortError" && stopped.stats.reads.length === 1,
      "Stop is observed at the first bounded yield, even with sync OPFS");
    check(stopped.stats.opens === stopped.stats.closes, "Stop releases the exclusive handle");
    const afterStop = await api.readColdRows(stopped.root, layout, [7]);
    check(afterStop.length === layout.rowBytes, "next utterance reacquires the file");

    for (const ids of [[-1], [151936], [1.5], [1, 1], [2, 1], [NaN]]) {
      const before = st.stats.reads.length;
      await refuses(() => api.readColdRows(st.root, layout, ids), "invalid row ids refused");
      check(st.stats.reads.length === before, "invalid ids rejected before disk access");
    }
    await refuses(() => api.readColdRows(st.root, layout, { length: 40000 }),
      "oversized row buffer refused before allocation or iteration");
    await refuses(() => api.readColdRows(st.root, { ...layout, rowBase: Number.MAX_SAFE_INTEGER }, [1]),
      "overflowing row address refused");
    check(st.stats.opens === st.stats.closes, "failed row range closes its handle");

    const d = baseDirectory();
    d.sections.push({ name: "cold-two", access_class: "COLD_TEXT_EMBEDDING",
      offset: 16384, length: embeddingBytes });
    d.sections[1].length = 16;
    d.tensors[0].section = "cold-two";
    const multiple = makeRoot({ model: artifact(d, 16384 + embeddingBytes) }, syncMode);
    const later = await api.readColdLayout(multiple.root, "model");
    check(later.hotBytes === 8192 && later.rowBase === 16384,
      "minimum cold prefix and actual tensor owner remain distinct");
    check((await api.readColdRows(multiple.root, later, [0]))[0] === 16384 % 251,
      "later cold section supplies its own embedding bytes");

    const codecState = makeRoot({ codec: codec() }, syncMode);
    const plan = await closedAfter(codecState, () => api.planCodecDecoderOnly(codecState.root, "codec"));
    check(plan.tensors.length === 2 && plan.totalBytes === 12, "decoder-only prefix keeps all decoder tensors");
    check(plan.tensors[0].name === "decoder.a" && plan.tensors[1].at === plan.tensors[0].at + 4,
      "decoder plan uses payload-relative offsets in source order");

    // Exact-read checks include synchronous reads that zero-fill the unread tail,
    // not only truncated Blob slices, and always release the exclusive file lock.
    for (const [name, file, operation, fault] of [
      ["model", artifact(), (root) => api.readColdLayout(root, "model"), (at) => at === 0],
      ["model", artifact(), (root) => api.readColdLayout(root, "model"), (at) => at === 20],
      ["model", artifact(), (root) => api.readColdRows(root, layout, [0]), (at) => at === 8192],
      ["codec", codec(), (root) => api.planCodecDecoderOnly(root, "codec"), (at) => at === 8],
    ]) {
      const state = makeRoot({ [name]: file }, syncMode, (_, at) => fault(at));
      await refuses(() => operation(state.root), "short metadata/row read must fail");
      check(state.stats.opens === state.stats.closes, "short read releases its sync handle");
    }

    // Exercise the real nested pushCodecTensors and error cleanup in handleMessage.
    const model = artifact();
    const audio = codec();
    const files = { model, codec: audio };
    for (const fault of [null, "codec", "model"]) {
      const state = makeRoot(files, syncMode, (name, at, wanted) =>
        fault === "codec" ? name === "codec" && at >= audio.bytes.length
          : fault === "model" && name === "model" && at === 0 && wanted === 8192);
      const worker = await makeWorker(state.root);
      await worker.api.handleMessage({ data: { type: "load", requestId: 1,
        fttsq: { asset: "model", bytes: model.size }, codec: { asset: "codec", bytes: audio.size },
        vocab: "{}", merges: "", tokenizerConfig: "{}" } });
      const reply = worker.replies.find((entry) => entry.type === "load");
      check(reply.ok === (fault === null), "load must refuse short staging reads in either OPFS mode");
      check(worker.staging.pushed.length === (fault === null ? 2 : 0),
        "short payloads never reach Wasm staging");
      check(worker.staging.freed === (fault === null ? 0 : 1), "failed load frees its staging state");
      check(state.stats.opens === state.stats.closes, "load releases every OPFS handle");
    }
  }

  // The browser's row-buffer guard must preserve the full Wasm context budget.
  // Stop at file lookup so this acceptance check allocates no 128 MiB payload.
  const contextRows = Array.from({ length: 32768 + 3 }, (_, index) => index);
  const contextError = await refuses(() => api.readColdRows({
    async getFileHandle() { throw new Error("reached row lookup"); },
  }, { asset: "model", rowBase: 8192, rowBytes: 4096, rowCount: 151936 }, contextRows),
  "context-sized row discovery reaches file lookup");
  check(contextError.message === "reached row lookup", "cold-row cap preserves accepted Wasm contexts");

  for (const [mutate, label] of [
    [(f) => { f.bytes[7] = 1; }, "all eight magic bytes"],
    [(f) => { new DataView(f.bytes.buffer).setUint32(8, 0, true); }, "version zero"],
    [(f) => { new DataView(f.bytes.buffer).setUint32(8, 2, true); }, "future version"],
    [(f) => { f.size = 19; }, "truncated fixed prefix"],
    [(f) => { new DataView(f.bytes.buffer).setBigUint64(12, 2n ** 64n - 1n, true); }, "u64 overflow"],
    [(f) => { new DataView(f.bytes.buffer).setBigUint64(12, 64n * 1024n * 1024n + 1n, true); }, "header cap"],
    [(f) => { f.size = f.bytes.length - 1; }, "directory past EOF"],
    [(f) => { f.bytes[20] = 255; }, "invalid UTF-8"],
  ]) {
    const file = artifact();
    mutate(file);
    const st = makeRoot({ model: file }, true);
    await refuses(() => api.readColdLayout(st.root, "model"), "refuse " + label);
    check(st.stats.reads.every((read) => read.requested <= 4096), "no huge read for " + label);
    check(st.stats.opens === st.stats.closes, "handle closed for " + label);
  }

  // Converter layout: section-relative signed Q8 values followed by f32 scales.
  // Assemble only selected rows, keeping scale lookups at their original token IDs.
  function quantizedDirectory(groups) {
    const d = baseDirectory();
    const weight = d.tensors[0];
    weight.dtype = "q8";
    weight.length = 151936 * 2048;
    weight.scales = weight.name + ".scales";
    const scale = {
      name: weight.scales, dtype: "f32", section: weight.section,
      shape: groups === 1 ? [151936] : [151936, groups],
      offset: weight.length, length: 151936 * groups * 4,
    };
    d.tensors.push(scale);
    d.sections[1].length = weight.length + scale.length;
    return d;
  }
  for (const groups of [1, 32]) {
    const d = quantizedDirectory(groups);
    const scale = d.tensors[1];
    for (const sync of [true, false]) {
      const st = makeRoot({ model: artifact(d, 8192 + d.sections[1].length) }, sync);
      const layout = await api.readColdLayout(st.root, "model");
      const ids = [4, 5, 6, 139, 151935];
      const packed = await api.readColdRows(st.root, layout, ids);
      const scaleBytes = groups * 4;
      check(packed.length === ids.length * (2048 + scaleBytes), "compact Q8 transfer");
      for (const [i, id] of ids.entries()) {
        const valueBase = 8192 + id * 2048;
        const scaleBase = 8192 + scale.offset + id * scaleBytes;
        check(packed.subarray(i * 2048, (i + 1) * 2048).every((v, n) => v === (valueBase + n) % 251),
          "selected Q8 row bytes match file");
        const start = ids.length * 2048 + i * scaleBytes;
        check(packed.subarray(start, start + scaleBytes).every((v, n) => v === (scaleBase + n) % 251),
          "selected Q8 scales match file");
      }
      check(st.stats.opens === st.stats.closes, "all Q8 file handles closed");
    }
    for (const mutate of [
      (bad) => { bad.tensors[0].scales = "missing"; },
      (bad) => { bad.tensors[1].dtype = "bf16"; },
      (bad) => { bad.tensors[1].section = "hot"; },
      (bad) => { bad.tensors[1].shape = [151936, 3]; },
      (bad) => { bad.tensors[1].length--; },
      (bad) => { bad.tensors[1].offset = 0; },
    ]) {
      const bad = copy(d);
      mutate(bad);
      const st = makeRoot({ model: artifact(bad, 8192 + d.sections[1].length) }, true);
      await refuses(() => api.readColdLayout(st.root, "model"), "reject malformed Q8 scales");
    }
  }

  const badDirectories = [
    (d) => { d.sections = null; },
    (d) => { d.sections = Array.from({ length: 65 }, () => d.sections[0]); },
    (d) => { d.sections[1].name = "hot"; },
    (d) => { d.sections[1].offset = -1; },
    (d) => { d.sections[1].offset = 8192.5; },
    (d) => { d.sections[1].offset = Number.MAX_SAFE_INTEGER + 1; },
    (d) => { d.sections[1].offset = Number.MAX_SAFE_INTEGER; },
    (d) => { d.sections[0].offset = 1; },
    (d) => { d.sections[0].length = 8192; },
    (d) => { d.sections[1].access_class = "METADATA"; },
    (d) => { d.sections.push({ name: "late", access_class: "METADATA", offset: 8192 + embeddingBytes, length: 0 }); },
    (d) => { d.tensors[0].section = "hot"; },
    (d) => { d.tensors[0].section = "absent"; },
    (d) => { d.tensors[0].dtype = "f32"; },
    (d) => { d.tensors[0].shape = [151936]; },
    (d) => { d.tensors[0].shape = [151935, 2048]; },
    (d) => { d.tensors[0].shape = [151936, 2047]; },
    (d) => { d.tensors[0].length--; },
    (d) => { d.tensors[0].offset = 2; },
    (d) => { d.tensors.push(copy(d.tensors[0])); },
  ];
  for (const mutate of badDirectories) {
    const d = baseDirectory();
    mutate(d);
    const st = makeRoot({ model: artifact(d) }, true);
    await refuses(() => api.readColdLayout(st.root, "model"), "malformed cold geometry refused");
    check(st.stats.opens === st.stats.closes, "invalid directory releases its handle");
  }

  for (const mutate of [
    (h) => { h["decoder.a"] = null; },
    (h) => { delete h["decoder.a"].data_offsets; },
    (h) => { h["decoder.a"].data_offsets = [0, 1, 4]; },
    (h) => { h["decoder.a"].data_offsets = [4, 0]; },
    (h) => { h["decoder.a"].data_offsets = [-4, 0]; },
    (h) => { h["decoder.a"].data_offsets = [0.5, 4.5]; },
    (h) => { h["decoder.a"].data_offsets = [12, 16]; },
    (h) => { h["decoder.a"].dtype = "BF16"; },
    (h) => { h["decoder.a"].shape = [2]; },
    (h) => { h["decoder.a"].shape = [-1]; },
    (h) => { h["decoder.a"].shape = [1.5]; },
    (h) => { h["decoder.a"].shape = [2 ** 32 + 1]; },
    (h) => { h["decoder.a"].shape = [2 ** 32, 2 ** 32]; },
    (h) => { h["decoder.b"].data_offsets = [0, 8]; },
    (h) => { delete h["decoder.a"]; delete h["decoder.b"]; },
  ]) {
    const h = baseCodec();
    mutate(h);
    const st = makeRoot({ codec: codec(h) }, true);
    await refuses(() => api.planCodecDecoderOnly(st.root, "codec"), "malformed codec geometry refused");
    check(st.stats.opens === st.stats.closes, "invalid codec releases its handle");
  }
  for (const declared of [2n ** 64n - 1n, 64n * 1024n * 1024n + 1n, 1000n]) {
    const f = codec();
    new DataView(f.bytes.buffer).setBigUint64(0, declared, true);
    const st = makeRoot({ codec: f }, true);
    await refuses(() => api.planCodecDecoderOnly(st.root, "codec"), "oversized codec header refused");
    check(st.stats.reads.length === 1, "bad length rejected before header allocation");
    check(st.stats.opens === st.stats.closes, "header refusal closes its handle");
  }
  for (const [shape, bytes, accepted] of [
    [[1536, 768, 16], 75497472, true], // real largest pinned decoder tensor
    [[128 * 1024 * 1024 / 4], 128 * 1024 * 1024, true],
    [[128 * 1024 * 1024 / 4 + 1], 128 * 1024 * 1024 + 4, false],
  ]) {
    const f = codec({ "decoder.large": { dtype: "F32", shape, data_offsets: [0, bytes] } }, bytes);
    const model = artifact();
    const st = makeRoot({ codec: f, model }, true);
    if (accepted) {
      const plan = await api.planCodecDecoderOnly(st.root, "codec");
      check(plan.totalBytes === bytes, "valid large tensor metadata passes without loading its payload");
    } else {
      const worker = await makeWorker(st.root);
      await worker.api.handleMessage({ data: { type: "load", requestId: 3,
        fttsq: { asset: "model", bytes: model.size },
        codec: { asset: "codec", bytes: f.size } } });
      check(worker.replies.find((reply) => reply.type === "load").ok === false, "oversized tensor rejected");
      check(worker.staging.created === 0, "tensor cap enforced before Wasm staging allocation");
    }
    check(st.stats.reads.filter(read => read.name === "codec").length === 2, "metadata validation never reads a tensor payload");
    check(st.stats.opens === st.stats.closes, "large-tensor plan closes its handle");
  }

  // The same lock used by loader download/clear protects worker reads. Exercise
  // the actual message handlers; locking a parser alone would leave gaps between
  // metadata and payload reads where another tab could remove the cache.
  function deferred() {
    let resolve;
    const promise = new Promise((done) => { resolve = done; });
    return { promise, resolve };
  }
  async function promptly(promise) {
    let timer;
    try {
      await Promise.race([promise, new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error("model cancellation did not settle")), 1000);
      })]);
    } finally { clearTimeout(timer); }
  }
  function makeLocks() {
    let tail = Promise.resolve();
    const state = { active: 0, owner: null, requests: 0, releases: 0, rejectNext: false };
    const locks = {
      request(name, options, operation) {
        if (typeof options === "function") operation = options;
        const signal = options?.signal;
        check(name === "ftts-model-cache", "all cache users share the loader lock name");
        const ticket = ++state.requests;
        if (state.rejectNext) {
          state.rejectNext = false;
          return Promise.reject(new Error("cache lock unavailable"));
        }
        const acquired = tail.then(async () => {
          signal?.throwIfAborted();
          check(state.active === 0, "only one cache operation owns the lock");
          state.active++;
          state.owner = ticket;
          try { return await operation({ name, mode: "exclusive" }); }
          finally { state.active--; state.owner = null; state.releases++; }
        });
        tail = acquired.catch(() => {});
        if (!signal) return acquired;
        return new Promise((resolve, reject) => {
          const aborted = () => reject(signal.reason);
          signal.addEventListener("abort", aborted, { once: true });
          acquired.then(resolve, reject).finally(() => signal.removeEventListener("abort", aborted));
        });
      },
    };
    return { locks, state };
  }
  function loadMessage(files, requestId) {
    return { data: { type: "load", requestId,
      fttsq: { asset: "model", bytes: files.model.size },
      codec: { asset: "codec", bytes: files.codec.size },
      vocab: "{}", merges: "", tokenizerConfig: "{}" } };
  }
  function synthesisMessage(requestId) {
    return { data: { type: "synthesize", requestId, text: "Hello.",
      voiceVector: new Float32Array(1024) } };
  }
  const response = (worker, requestId) =>
    worker.replies.find((entry) => entry.requestId === requestId && entry.ok !== undefined);

  for (const syncMode of [true, false]) {
    const directory = combinedDirectory();
    const file = combinedArtifact(directory);
    const source = makeRoot({ model: file }, syncMode);
    const layout = await closedAfter(source, () => api.readColdLayout(source.root, "model"));
    check(layout.hotBytes === 69632 && layout.codecPlan.totalBytes === 457292548 && layout.codecPlan.tensors.length === 271,
      "complete combined metadata produces one exact decoder plan and a small retained prefix");
    check(source.stats.reads.length === 2, "combined planning reads only header and directory");
    check(layout.codecPlan.tensors.every(tensor => tensor.at >= directory.sections[2].offset &&
      tensor.at + tensor.length <= directory.sections[2].offset + directory.sections[2].length),
    "all decoder reads stay inside the declared decoder section");

    let digests = 0;
    const phases = [];
    const worker = await makeWorker(syncMode ? source.root : {
      getFileHandle() { throw new Error("selected combined artifact must not access OPFS"); },
    }, {
      boundedCodecCapture: true,
      async digestBlob(_blob, chunkSize, onProgress) {
        check(chunkSize <= 8 * 1024 * 1024, "embedded codec digests use bounded slices");
        await onProgress(8);
        digests++;
        return "a".repeat(64);
      },
      onHydration(phase) {
        if (phase === "codec") check(phases.includes("hydrate-artifact"), "no decoder tensor enters Wasm before talker hydration/release");
        phases.push(phase);
      },
    });
    const message = { type: "load", requestId: 300, fttsq: { asset: "model", bytes: file.size },
      vocab: "{}", merges: "", tokenizerConfig: "{}" };
    if (!syncMode) message.fttsq.file = await (await source.root.getFileHandle("model")).getFile();
    await worker.api.send(message);
    check(response(worker, 300)?.ok === true, "combined artifact loads without a codec sidecar");
    check(digests === (syncMode ? 1 : 2), "deferred decoder is digest-verified, with cold data also verified for local selections");
    check(phases.includes("reserve-bundle") && !phases.includes("reserve"), "bundle uses the explicit Rust omission mode");
    check(worker.staging.artifactBytes === layout.hotBytes && worker.staging.reservations[0][1] === BigInt(file.size),
      "only the talker prefix is staged while Rust receives the complete artifact length");
    check(worker.staging.pushed.length === 271 && worker.staging.pushed.reduce((sum, tensor) => sum + tensor.length, 0) === 457292548,
      "every complete decoder tensor is streamed exactly once");
    check(worker.staging.pushed.every(tensor => tensor.first === 0 && tensor.last === 0), "tensor streaming preserves the fixture's exact byte values");
    check(phases.indexOf("hydrate-codec") > phases.lastIndexOf("codec") && phases.at(-1) === "assemble",
      "engine assembly follows complete codec finalization");
    check(!source.stats.reads.some(read => read.offset >= directory.sections[3].offset), "unused enrollment encoder payload is never staged");
    check(source.stats.opens === source.stats.closes, "combined load releases all exclusive source handles");
    await worker.api.send(synthesisMessage(301).data);
    check(response(worker, 301)?.ok === true, "combined source remains available for sparse text rows after load");

    for (const fault of ["short", "cancel"]) {
      const broken = makeRoot({ model: file }, syncMode, (_name, offset) => fault === "short" && offset >= directory.sections[2].offset);
      const events = [];
      let retry;
      retry = await makeWorker(broken.root, {
        boundedCodecCapture: true,
        digestBlob: async () => "a".repeat(64),
        onHydration(phase) {
          events.push(phase);
          if (fault === "cancel" && phase === "codec") retry.api.send({ type: "cancelModel", requestId: 302 });
        },
      });
      await retry.api.send({ ...message, requestId: 302, fttsq: { asset: "model", bytes: file.size } });
      check(response(retry, 302)?.ok === false && retry.staging.freed === 1 && !events.includes("assemble"),
        "short reads and Stop after artifact release cannot publish a partial combined engine");
      check(fault !== "cancel" || response(retry, 302)?.cancelled === true, "Stop remains a cancellation outcome");
      check(broken.stats.opens === broken.stats.closes, "failed combined codec stream releases its source handle");
    }
  }

  for (const [label, mutate] of [
    ["missing decoder tensor", directory => { directory.tensors.splice(1, 1); }],
    ["duplicate decoder tensor", directory => { directory.tensors.push(copy(directory.tensors[1])); }],
    ["unknown decoder tensor", directory => { directory.tensors[1].name = "decoder.unknown"; }],
    ["BF16 decoder", directory => { directory.tensors[1].dtype = "bf16"; }],
    ["reshaped decoder", directory => { directory.tensors[1].shape = [1, 1536]; }],
    ["foreign decoder section", directory => { directory.tensors[1].section = "cold"; }],
    ["overlapping tensors", directory => { directory.tensors[2].offset = 0; }],
    ["short tensor range", directory => { directory.tensors[1].length -= 4; }],
    ["overflowing tensor range", directory => { directory.tensors[1].offset = Number.MAX_SAFE_INTEGER; }],
    ["extra tensor in decoder section", directory => { directory.tensors.push({ name: "extra", section: "decoder", dtype: "f32", shape: [0], offset: 0, length: 0 }); }],
    ["legacy codec-first bundle", directory => {
      const decoder = directory.sections[2];
      decoder.offset = 65536;
      directory.sections[0].offset = decoder.offset + decoder.length;
      directory.sections[1].offset = directory.sections[0].offset + 4096;
      directory.sections[3].offset = directory.sections[1].offset + directory.sections[1].length;
    }],
  ]) {
    const directory = combinedDirectory();
    mutate(directory);
    const file = combinedArtifact(directory);
    const source = makeRoot({ model: file }, true);
    const worker = await makeWorker(source.root);
    await worker.api.send({ type: "load", requestId: 303, fttsq: { asset: "model", bytes: file.size } });
    check(response(worker, 303)?.ok === false && worker.staging.created === 0, label + " fails before Wasm staging allocation");
    check(source.stats.reads.length === 2 && source.stats.opens === source.stats.closes, label + " only reads bounded metadata and closes handles");
    if (label === "legacy codec-first bundle") check(response(worker, 303).error.includes("Reconvert"), "legacy layout gives a concrete recovery instruction");
  }

  {
    const file = combinedArtifact();
    const source = makeRoot({ model: file }, false);
    let hashed = 0;
    const worker = await makeWorker({}, { digestBlob: async () => ++hashed === 1 ? "a".repeat(64) : "b".repeat(64) });
    await worker.api.send({ type: "load", requestId: 304, fttsq: { asset: "model", bytes: file.size,
      file: await (await source.root.getFileHandle("model")).getFile() } });
    check(response(worker, 304)?.error.includes("digest mismatch: decoder") && worker.staging.created === 0,
      "an embedded decoder digest mismatch is refused before a staging allocation");
  }

  // Use the same load and synthesis messages as a page-selected folder. Sparse
  // snapshots stand in for the large artifact. The checksum itself is also
  // tested on real bounded Blob slices below, including cancellation and corruption.
  {
    const directory = baseDirectory();
    const checksum = "a".repeat(64);
    directory.sections[1].sha256 = checksum;
    const files = { model: artifact(directory), codec: codec() };
    const source = makeRoot(files, false);
    let digestCalls = 0;
    let rowSamples = 0;
    const local = await makeWorker({
      getFileHandle() { throw new Error("local files must never touch OPFS"); },
    }, {
      locks: { request() { throw new Error("local loading must never wait for the OPFS lock"); } },
      async digestBlob(_section, chunkSize, onProgress) {
        check(chunkSize <= 8 * 1024 * 1024, "local integrity checks use bounded reads");
        await onProgress(8);
        digestCalls++;
        return checksum;
      },
      onSynthesis(args) { rowSamples = args[4].length; },
    });
    const { data } = loadMessage(files, 90);
    for (const [meta, name] of [[data.fttsq, "model"], [data.codec, "codec"]]) {
      meta.file = await (await source.root.getFileHandle(name)).getFile();
    }
    await local.api.send(data);
    check(response(local, 90)?.ok === true && digestCalls === 1, "local model hydrates after cold verification");
    await local.api.send(synthesisMessage(91).data);
    check(response(local, 91)?.ok === true && rowSamples === 8192, "synthesis uses the selected snapshot for sparse rows");
    check(source.stats.reads.some(({ name, offset }) => name === "model" && offset === 8192 + 7 * 4096),
      "second requested token comes from the selected model");
    await local.api.send({ ...data, requestId: 92, codec: { asset: "codec", bytes: files.codec.size } });
    check(response(local, 92)?.ok === false, "a local artifact cannot silently mix with the default cached codec");
    await local.api.send({ ...data, requestId: 93, fttsq: { ...data.fttsq, bytes: data.fttsq.bytes + 1 } });
    check(response(local, 93)?.ok === false, "a stale local file size is rejected");

    check(response(local, 93)?.previousEngineReady === true, "a refused local selection preserves the running engine");
    await local.api.send(synthesisMessage(94).data);
    check(response(local, 94)?.ok === true, "the previous model remains usable after a bad selection");

    const q8 = quantizedDirectory(32);
    q8.sections[1].sha256 = checksum;
    const q8Files = { model: artifact(q8, 8192 + q8.sections[1].length), codec: files.codec };
    const q8Snapshot = await (await makeRoot(q8Files, false).root.getFileHandle("model")).getFile();
    const q8Request = { ...data, fttsq: { asset: "model", bytes: q8Snapshot.size, file: q8Snapshot } };
    const legacyMessage = "cold text embedding must be bf16 to be supplied row-wise: Q8";
    for (const [req, reason, forceSerial, retry] of [
      [q8Request, legacyMessage, false, true],
      [q8Request, legacyMessage, true, false],
      [data, legacyMessage, false, false],
      [q8Request, "invalid staged cold embedding", false, false],
    ]) {
      const worker = await makeWorker({}, { desktop: true, forceSerial,
        digestBlob: async () => checksum,
        onHydration(phase) { if (phase === "hydrate-artifact") throw new Error(reason); },
      });
      await worker.api.send({ ...req, requestId: 95 });
      const failure = response(worker, 95);
      check(failure?.ok === false && Boolean(failure.retrySerialQ8) === retry,
        "only a legacy threaded loader refusing a selected Q8 artifact requests a serial retry");
    }

    const checksumWorker = await makeWorker({});
    const bytes = new Blob(["XabcdefghijY"]);
    const exact = await realDigestBlob(new Blob(["abcdefghij"]), 3);
    const section = { name: "cold", offset: 1, length: 10, sha256: exact };
    await checksumWorker.api.verifyArtifactSections(bytes, [section], new AbortController().signal);
    await refuses(() => checksumWorker.api.verifyArtifactSections(bytes, [{ ...section, length: 9 }],
      new AbortController().signal), "corrupted local cold section refused");
    await refuses(() => checksumWorker.api.verifyArtifactSections(bytes, [{ ...section, sha256: "" }],
      new AbortController().signal), "unverifiable local cold section refused");
    const cancelled = new AbortController();
    cancelled.abort();
    await refuses(() => checksumWorker.api.verifyArtifactSections(bytes, [section], cancelled.signal),
      "cancelled local verification stops before hashing");
  }

  for (const syncMode of [true, false]) {
    const files = { model: artifact(), codec: codec() };
    const storage = makeRoot(files, syncMode);
    const cache = makeLocks();
    const phases = [];
    const guardedRoot = {
      async getFileHandle(name) {
        check(cache.state.owner === 2, "every hydration read owns its own cache lock");
        return storage.root.getFileHandle(name);
      },
    };
    const worker = await makeWorker(guardedRoot, {
      locks: cache.locks,
      onHydration(phase) {
        check(cache.state.owner === 2, "hydration remains locked through " + phase);
        phases.push(phase);
      },
    });
    const entered = deferred();
    const release = deferred();
    const download = cache.locks.request("ftts-model-cache", async () => {
      entered.resolve();
      await release.promise;
    });
    await entered.promise;
    const loading = worker.api.handleMessage(loadMessage(files, 10));
    let removed = false;
    const clearing = cache.locks.request("ftts-model-cache", () => {
      check(phases.at(-1) === "assemble", "clear waits until all hydration inputs are consumed");
      delete files.model;
      delete files.codec;
      removed = true;
    });
    await Promise.resolve();
    check(storage.stats.reads.length === 0 && worker.staging.created === 0,
      "a queued load does not read or allocate while a download owns the cache");
    check(!removed, "queued cache removal cannot pass the waiting load");
    release.resolve();
    await Promise.all([download, loading, clearing]);
    check(response(worker, 10)?.ok === true && removed,
      "hydration completes before the queued cache removal runs");
    check(cache.state.active === 0 && cache.state.releases === 3,
      "download, hydration, and removal all release the lock");
    check(storage.stats.opens === storage.stats.closes, "serialized hydration closes every file");

    // Two independent workers share OPFS. The fake sync handles reject a second
    // simultaneous opener just as the browser does; both real load handlers must succeed.
    const sharedFiles = { model: artifact(), codec: codec() };
    const sharedStorage = makeRoot(sharedFiles, syncMode);
    const sharedCache = makeLocks();
    const first = await makeWorker(sharedStorage.root, { locks: sharedCache.locks });
    const second = await makeWorker(sharedStorage.root, { locks: sharedCache.locks });
    await Promise.all([
      first.api.handleMessage(loadMessage(sharedFiles, 11)),
      second.api.handleMessage(loadMessage(sharedFiles, 12)),
    ]);
    check(response(first, 11)?.ok === true && response(second, 12)?.ok === true,
      "two tabs hydrate without colliding on exclusive OPFS handles");
    check(sharedCache.state.requests === 2 && sharedCache.state.releases === 2,
      "each hydration takes one lock, without nested acquisition");
    check(sharedStorage.stats.opens === sharedStorage.stats.closes, "both workers release file handles");

    // Acquiring the lock may itself fail. Preserve the normal correlated error
    // reply and do not touch the model or leave the next request poisoned.
    const refusalCache = makeLocks();
    refusalCache.state.rejectNext = true;
    const refusalStorage = makeRoot(sharedFiles, syncMode);
    const refusing = await makeWorker(refusalStorage.root, { locks: refusalCache.locks });
    await refusing.api.handleMessage(loadMessage(sharedFiles, 13));
    check(response(refusing, 13)?.ok === false &&
      response(refusing, 13)?.error.includes("cache lock unavailable"),
      "load lock rejection emits the correlated load error");
    check(refusalStorage.stats.reads.length === 0 && refusing.staging.created === 0,
      "lock rejection precedes model reads and staging");
    await refusing.api.handleMessage(loadMessage(sharedFiles, 14));
    check(response(refusing, 14)?.ok === true, "load can retry after lock acquisition failure");

    let shortRows = false;
    const rowStorage = makeRoot(sharedFiles, syncMode,
      (name, at) => shortRows && name === "model" && at === 8192);
    const rowCache = makeLocks();
    let synthesisCalls = 0;
    let rowOwner = 1; // The initial hydration is this cache's first request.
    const rowRoot = {
      async getFileHandle(name) {
        check(rowCache.state.owner === rowOwner, "worker owns the cache lock before cold-file access");
        return rowStorage.root.getFileHandle(name);
      },
    };
    const rowWorker = await makeWorker(rowRoot, {
      locks: rowCache.locks,
      onSynthesis(args) {
        check(rowCache.state.active === 0, "CPU synthesis runs after releasing the cache lock");
        check(args[4].length === 2 * 4096, "synthesis receives only its selected cold rows");
        synthesisCalls++;
      },
    });
    await rowWorker.api.handleMessage(loadMessage(sharedFiles, 15));
    const rowEntered = deferred();
    const rowRelease = deferred();
    const repair = rowCache.locks.request("ftts-model-cache", async () => {
      rowEntered.resolve();
      await rowRelease.promise;
    });
    await rowEntered.promise;
    const readsBefore = rowStorage.stats.reads.length;
    rowOwner = rowCache.state.requests + 1;
    const speaking = rowWorker.api.handleMessage(synthesisMessage(16));
    await Promise.resolve();
    check(rowStorage.stats.reads.length === readsBefore && synthesisCalls === 0,
      "cold-row reads wait for another tab's cache repair");
    rowRelease.resolve();
    await Promise.all([repair, speaking]);
    check(response(rowWorker, 16)?.ok === true && synthesisCalls === 1,
      "synthesis resumes after the cache reader lock is granted");
    check(rowStorage.stats.reads.length === readsBefore + 2,
      "the locked read copies exactly the requested rows");
    check(rowCache.state.active === 0, "successful cold-row read releases the lock");

    rowCache.state.rejectNext = true;
    await rowWorker.api.handleMessage(synthesisMessage(17));
    check(response(rowWorker, 17)?.ok === false &&
      response(rowWorker, 17)?.error.includes("cache lock unavailable"),
      "synthesis lock rejection emits its correlated error");
    check(synthesisCalls === 1, "refused row-lock acquisition never enters model computation");
    shortRows = true;
    rowOwner = rowCache.state.requests + 1;
    await rowWorker.api.handleMessage(synthesisMessage(18));
    check(response(rowWorker, 18)?.ok === false && rowCache.state.active === 0,
      "a short cold-row read fails and releases its cache lock");
    check(rowStorage.stats.opens === rowStorage.stats.closes, "failed row read also closes its file handle");
    shortRows = false;
    rowOwner = rowCache.state.requests + 1;
    await rowWorker.api.handleMessage(synthesisMessage(19));
    check(response(rowWorker, 19)?.ok === true && synthesisCalls === 2,
      "the worker can synthesize after a failed cache read");

    // Download already acquires the cache lock inside ensureModel. The worker
    // must not wrap this handler in a second acquisition of the same lock.
    const ownCache = makeLocks();
    const cacheModes = [];
    const downloader = await makeWorker({}, {
      locks: ownCache.locks,
      ensureModel: async (_, options) => {
        cacheModes.push(options.cacheOnly);
        check(ownCache.state.active === 0, "download enters ensureModel without holding its lock");
        return ownCache.locks.request("ftts-model-cache", () => ({ ready: true }));
      },
    });
    await downloader.api.handleMessage({ data: { type: "download", requestId: 20 } });
    check(response(downloader, 20)?.ok === true && ownCache.state.requests === 1,
      "download keeps its single loader-owned cache lock");
    await downloader.api.handleMessage({ data: { type: "cachedModel", requestId: 21 } });
    check(response(downloader, 21)?.type === "cachedModel" && response(downloader, 21)?.ok,
      "automatic cache read responds to its own request");
    check(cacheModes.length === 2 && cacheModes[0] === false && cacheModes[1] === true,
      "only an explicit download request enables network repair");

    // Model cancellation bypasses the serialized work queue, including before
    // a queued request has entered its handler or acquired another tab's lock.
    const queuedStorage = makeRoot(sharedFiles, syncMode);
    const queuedWorker = await makeWorker(queuedStorage.root);
    const queued = queuedWorker.api.send(loadMessage(sharedFiles, 30).data);
    queuedWorker.api.send({ type: "cancelModel", requestId: 30 });
    await promptly(queued);
    check(response(queuedWorker, 30)?.cancelled === true && !response(queuedWorker, 30)?.ok,
      "cancellation before the model handler starts is retained");
    check(queuedStorage.stats.reads.length === 0 && queuedWorker.staging.created === 0,
      "an already cancelled request cannot read or allocate");

    const waitingCache = makeLocks();
    const lockEntered = deferred(), lockRelease = deferred();
    const holder = waitingCache.locks.request("ftts-model-cache", async () => {
      lockEntered.resolve();
      await lockRelease.promise;
    });
    await lockEntered.promise;
    const waitingStorage = makeRoot(sharedFiles, syncMode);
    const waitingWorker = await makeWorker(waitingStorage.root, { locks: waitingCache.locks });
    const waitingLoad = waitingWorker.api.send(loadMessage(sharedFiles, 31).data);
    // Let the handler enter the Web Locks wait, with the holder still active.
    await Promise.resolve();
    waitingWorker.api.send({ type: "cancelModel", requestId: 31 });
    await promptly(waitingLoad);
    check(response(waitingWorker, 31)?.cancelled === true,
      "load cancels while another tab retains its cache lock");
    check(waitingStorage.stats.reads.length === 0 && waitingWorker.staging.created === 0,
      "cancelled lock wait has no model side effects");
    lockRelease.resolve();
    await holder;
    await waitingWorker.api.send(loadMessage(sharedFiles, 32).data);
    check(response(waitingWorker, 32)?.ok === true, "load retries after a cancelled lock wait");

    for (const cancelAt of ["reserve", "artifact", "codec", "hydrate-codec", "assemble"]) {
      const cancelStorage = makeRoot(sharedFiles, syncMode);
      let cancel = true;
      const phases = [];
      const cancelling = await makeWorker(cancelStorage.root, {
        onHydration(phase) {
          phases.push(phase);
          if (cancel && phase === cancelAt) {
            cancel = false;
            setTimeout(() => cancelling.api.send({ type: "cancelModel", requestId: 33 }), 0);
          }
        },
      });
      await promptly(cancelling.api.send(loadMessage(sharedFiles, 33).data));
      check(response(cancelling, 33)?.cancelled === true && !response(cancelling, 33)?.ok,
        "staging cancellation returns a correlated terminal failure at " + cancelAt);
      check(cancelStorage.stats.opens === cancelStorage.stats.closes,
        "staging cancellation releases every OPFS handle at " + cancelAt);
      check(cancelling.staging.freed + cancelling.staging.engineFreed === 1,
        "staging cancellation releases its Wasm allocation exactly once at " + cancelAt);
      check(cancelAt === "assemble" || !phases.includes("assemble"),
        "cancelled staging never assembles an engine");
      await cancelling.api.send(loadMessage(sharedFiles, 34).data);
      check(response(cancelling, 34)?.ok === true, "a later load succeeds after cancellation at " + cancelAt);
    }

    const downloadEntered = deferred();
    let downloadSignal, downloadAttempts = 0;
    const cancellingDownload = await makeWorker({}, { ensureModel: async (_, { signal }) => {
      downloadAttempts++;
      downloadSignal = signal;
      if (downloadAttempts > 1) return { ready: true };
      downloadEntered.resolve();
      return new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason), { once: true }));
    } });
    const downloading = cancellingDownload.api.send({ type: "download", requestId: 35 });
    await downloadEntered.promise;
    cancellingDownload.api.send({ type: "cancelModel", requestId: 999 });
    check(!downloadSignal.aborted, "a stale cancellation cannot abort another model request");
    cancellingDownload.api.send({ type: "cancelModel", requestId: 35 });
    await promptly(downloading);
    check(response(cancellingDownload, 35)?.cancelled === true && downloadSignal.aborted,
      "worker cancellation reaches the loader's own AbortSignal");
    await cancellingDownload.api.send({ type: "download", requestId: 36 });
    check(response(cancellingDownload, 36)?.ok === true && !downloadSignal.aborted,
      "a retry owns a fresh un-aborted loader signal");

    const writing = deferred();
    const failedWriter = await makeWorker({}, { ensureModel: async (_, { signal }) => {
      writing.resolve();
      await new Promise((resolve) => signal.addEventListener("abort", resolve, { once: true }));
      throw new DOMException("quota exhausted on close", "QuotaExceededError");
    } });
    const outcome = failedWriter.api.send({ type: "download", requestId: 37 });
    await writing.promise;
    failedWriter.api.send({ type: "cancelModel", requestId: 37 });
    await promptly(outcome);
    check(!response(failedWriter, 37)?.cancelled && response(failedWriter, 37)?.error.includes("quota exhausted"),
      "a writer close failure during cancellation remains a storage error");
  }

  return checks;
}

const checked = await exerciseModelLayoutContract(
  readFileSync(new URL("./engine-worker.js", import.meta.url), "utf8"),
);
console.log("ok: " + checked + " model layout and staging assertions (no model/audio certification)");

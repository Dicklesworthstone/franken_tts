// Exercise the installed dispatcher and real transfer ownership without loading
// model weights or Wasm. Native artifact conversion has its own binary contract.
import assert from "node:assert/strict";
import test from "node:test";
import { installVoiceExportWorker } from "./voice-export-worker.js";

const MAX_VOICE_FILE_BYTES = 64 * 1024 * 1024;
const request = (requestId = 1, profile = "private") => ({
  type: "exportVoice", requestId, voicePack: Uint8Array.of(70, 84, 86, 67, 69), profile,
});

function fixture({ workerUrl = "https://example.test/tts/voice-export-worker.js?v=version%2B1&serial=0",
  initialize = async () => {}, convert = () => Uint8Array.of(1, 2, 3), create = () => Uint8Array.of(4, 5, 6), load } = {}) {
  const imports = [], initializations = [], conversions = [], creations = [], replies = [], transfers = [];
  const scope = {
    postMessage(message, transfer = []) {
      transfers.push(transfer);
      replies.push(structuredClone(message, { transfer }));
    },
  };
  const bindings = {
    async default(options) { initializations.push(options); await initialize(options); },
    export_voice_profile(bytes, profile) { conversions.push({ bytes, profile }); return convert(bytes, profile); },
    create_quick_voice(vector, hash, frames, consent) {
      creations.push({ vector, hash, frames, consent });
      return create(vector, hash, frames, consent);
    },
  };
  const dispatch = installVoiceExportWorker(scope, { workerUrl, loadBindings: async url => {
    imports.push(url);
    return load ? load(url, bindings) : bindings;
  } });
  assert.equal(dispatch, scope.onmessage);
  assert.equal(imports.length, 0, "the listener is installed before any Wasm work");
  return { scope, imports, initializations, conversions, creations, replies, transfers,
    send: data => scope.onmessage({ data }) };
}

test("private and minimal exports use only artifact bindings and preserve the worker version", async () => {
  for (const profile of ["private", "minimal"]) {
    const f = fixture();
    const data = request(17, profile);
    await f.send(data);
    assert.equal(f.imports.length, 1);
    assert.equal(f.imports[0].href, "https://example.test/tts/pkg-voice/ftts_voice_wasm.js?v=version%2B1");
    assert.equal(f.initializations.length, 1);
    assert.deepEqual(Object.keys(f.initializations[0]), ["module_or_path"]);
    assert.equal(f.initializations[0].module_or_path.href,
      "https://example.test/tts/pkg-voice/ftts_voice_wasm_bg.wasm?v=version%2B1");
    assert.deepEqual(f.conversions, [{ bytes: data.voicePack, profile }]);
    const result = f.replies[0];
    assert.deepEqual({ ...result, voicePack: [...new Uint8Array(result.voicePack)] },
      { type: "exportVoice", requestId: 17, ok: true, voicePack: [1, 2, 3], profile });
    assert.ok(result.voicePack instanceof ArrayBuffer);
    assert.equal(f.transfers[0].length, 1);
    assert.equal(f.transfers[0][0].byteLength, 0, "the dedicated output was transferred");
    assert.deepEqual(data.voicePack, request().voicePack);
  }
});

const quickRequest = (overrides = {}) => ({
  type: "createQuickVoice", requestId: 13, vector: new Float32Array(1024).fill(0.25),
  sourcePcmSha256: "a".repeat(64), sourceFrames: 72000, consentAttested: true, profile: "private", ...overrides,
});

test("fresh Quick creation passes exact source identity and consent to the artifact-only bindings", async () => {
  const f = fixture();
  const data = quickRequest({ consentAttested: false, sourceFrames: 72001 });
  await f.send(data);
  assert.deepEqual(f.creations, [{ vector: data.vector, hash: data.sourcePcmSha256,
    frames: 72001, consent: false }]);
  assert.equal(f.conversions.length, 0);
  assert.equal(f.initializations.length, 1);
  assert.deepEqual({ ...f.replies[0], voicePack: [...new Uint8Array(f.replies[0].voicePack)] },
    { type: "createQuickVoice", requestId: 13, ok: true, profile: "private", voicePack: [4, 5, 6] });
  assert.equal(data.vector.byteLength, 4096);
  assert.equal(f.transfers[0][0].byteLength, 0);
});

test("malformed Quick identity, consent and vectors are refused before loading any bindings", async () => {
  const f = fixture();
  for (const changes of [
    { vector: new Float32Array(1023) }, { vector: new Float32Array(1024).fill(Infinity) },
    { vector: new ArrayBuffer(4096) }, { sourcePcmSha256: "b".repeat(63) },
    { sourcePcmSha256: "B".repeat(64) }, { consentAttested: 1 }, { consentAttested: undefined },
    { sourceFrames: 71999 }, { sourceFrames: 1440001 }, { sourceFrames: 72000.5 },
    { sourceFrames: NaN }, { profile: "portable" },
  ]) {
    await f.send(quickRequest(changes));
    assert.equal(f.replies.at(-1).type, "createQuickVoice");
    assert.equal(f.replies.at(-1).ok, false);
    assert.match(f.replies.at(-1).error, /Invalid Quick/);
  }
  assert.equal(f.imports.length, 0);
  assert.equal(f.creations.length, 0);
  await f.send(quickRequest());
  assert.equal(f.replies.at(-1).ok, true);
});

test("missing Quick bindings and malformed creation output cannot publish a partial recipe", async () => {
  const missing = fixture({ load(_url, bindings) { return { default: bindings.default,
    export_voice_profile: bindings.export_voice_profile }; } });
  await missing.send(quickRequest());
  assert.equal(missing.replies[0].ok, false);
  assert.match(missing.replies[0].error, /rebuilt voice Wasm package/);
  assert.equal(missing.initializations.length, 0);
  const broken = fixture({ create: () => new Uint8Array() });
  await broken.send(quickRequest());
  assert.equal(broken.replies[0].ok, false);
  assert.equal(broken.transfers[0].length, 0);
});

test("an unversioned worker keeps both artifact resource URLs unversioned", async () => {
  const f = fixture({ workerUrl: "https://example.test/voice-export-worker.js" });
  await f.send(request());
  assert.equal(f.imports[0].href, "https://example.test/pkg-voice/ftts_voice_wasm.js");
  assert.equal(f.initializations[0].module_or_path.href, "https://example.test/pkg-voice/ftts_voice_wasm_bg.wasm");
});

test("invalid requests never import or initialize bindings and do not poison a retry", async () => {
  const f = fixture();
  const invalid = [
    null,
    { ...request(), type: "load" },
    { ...request(), requestId: 0 },
    { ...request(), requestId: "1" },
    { ...request(), voicePack: undefined },
    { ...request(), voicePack: new ArrayBuffer(8) },
    { ...request(), voicePack: new Uint8Array() },
    { ...request(), voicePack: new Uint8Array(MAX_VOICE_FILE_BYTES + 1) },
    ...["portable", "original", "PRIVATE", ""].map(profile => request(1, profile)),
  ];
  for (const data of invalid) {
    await f.send(data);
    const reply = f.replies.at(-1);
    assert.equal(reply.type, "exportVoice");
    assert.equal(reply.requestId, data?.requestId);
    assert.equal(reply.ok, false);
    assert.equal(typeof reply.error, "string");
    assert.equal(f.transfers.at(-1).length, 0);
  }
  assert.equal(f.imports.length, 0);
  assert.equal(f.initializations.length, 0);
  assert.equal(f.conversions.length, 0);
  await f.send(request(29));
  assert.equal(f.replies.at(-1).requestId, 29);
  assert.equal(f.replies.at(-1).ok, true);
});

test("the 64 MiB limit is inclusive and conversion receives only the selected input view", async () => {
  const backing = new Uint8Array(MAX_VOICE_FILE_BYTES + 2);
  backing[0] = 99;
  backing[backing.length - 1] = 88;
  const selected = backing.subarray(1, -1);
  const f = fixture({ convert(bytes) {
    assert.equal(bytes, selected);
    assert.equal(bytes.byteLength, MAX_VOICE_FILE_BYTES);
    assert.equal(bytes[0], 0);
    assert.equal(bytes[bytes.length - 1], 0);
    return Uint8Array.of(4);
  } });
  await f.send({ ...request(), voicePack: selected });
  assert.equal(f.replies[0].ok, true);
  assert.equal(backing[0], 99);
  assert.equal(backing.at(-1), 88);
});

test("export copies an exact owned output view without detaching native or shared backing memory", async () => {
  const backings = [Uint8Array.of(99, 2, 3, 88)];
  if (typeof SharedArrayBuffer !== "undefined") {
    const shared = new Uint8Array(new SharedArrayBuffer(4));
    shared.set([99, 2, 3, 88]);
    backings.push(shared);
  }
  for (const backing of backings) {
    const f = fixture({ convert: () => backing.subarray(1, -1) });
    await f.send(request());
    const output = f.replies[0].voicePack;
    assert.ok(output instanceof ArrayBuffer);
    assert.equal(output.byteLength, 2);
    assert.deepEqual([...new Uint8Array(output)], [2, 3]);
    assert.deepEqual([...backing], [99, 2, 3, 88]);
    backing[1] = 7;
    assert.deepEqual([...new Uint8Array(output)], [2, 3]);
  }
});

test("malformed native output is refused without transferring any bytes", async () => {
  for (const output of [undefined, null, new ArrayBuffer(8), [], new Uint8Array(), new Uint8Array(MAX_VOICE_FILE_BYTES + 1)]) {
    const f = fixture({ convert: () => output });
    await f.send(request(31));
    assert.deepEqual(f.replies[0], { type: "exportVoice", requestId: 31, ok: false,
      error: "Error: The converter returned an invalid voice export." });
    assert.equal(f.transfers[0].length, 0);
  }
});

test("missing bindings and import, initialization or conversion failures release ownership for retry", async () => {
  for (const phase of ["import", "bindings", "initializer", "initialize", "convert"]) {
    let fails = true;
    const f = fixture({
      load(_url, bindings) {
        if (fails && phase === "import") throw new Error("import failed");
        if (fails && phase === "bindings") return { default: bindings.default };
        if (fails && phase === "initializer") return { export_voice_profile: bindings.export_voice_profile };
        return bindings;
      },
      initialize() { if (fails && phase === "initialize") throw new Error("initialization failed"); },
      convert() {
        if (fails && phase === "convert") throw new Error("corrupt reference digest");
        return Uint8Array.of(5);
      },
    });
    await f.send(request(7));
    assert.equal(f.replies[0].ok, false, phase);
    assert.equal(f.replies[0].requestId, 7);
    assert.match(f.replies[0].error, /failed|rebuilt voice Wasm package|corrupt reference digest/);
    if (["import", "bindings", "initializer"].includes(phase)) assert.equal(f.initializations.length, 0);
    fails = false;
    await f.send(request(8, "minimal"));
    assert.equal(f.replies[1].ok, true, `${phase} does not strand the busy guard`);
    assert.equal(f.replies[1].requestId, 8);
    assert.equal(f.replies[1].profile, "minimal");
  }
});

test("a concurrent second message receives its own refusal without disturbing the first export", async () => {
  let release;
  const gate = new Promise(resolve => { release = resolve; });
  const f = fixture({ initialize: () => gate });
  const first = f.send(request(40));
  await f.send(request(41, "minimal"));
  assert.equal(f.imports.length, 1);
  assert.deepEqual(f.replies, [{ type: "exportVoice", requestId: 41, ok: false,
    error: "A voice export is already in progress." }]);
  assert.equal(f.conversions.length, 0);
  release();
  await first;
  assert.equal(f.replies[1].requestId, 40);
  assert.equal(f.replies[1].ok, true);
  assert.equal(f.conversions.length, 1);
  await f.send(request(42, "minimal"));
  assert.equal(f.replies[2].requestId, 42);
  assert.equal(f.replies[2].ok, true);
});

test("a failed success transfer reports an error and leaves the dispatcher reusable", async () => {
  const f = fixture();
  const post = f.scope.postMessage;
  let fail = true;
  f.scope.postMessage = (message, transfer) => {
    if (message.ok && fail) {
      fail = false;
      throw new DOMException("Could not transfer export", "DataCloneError");
    }
    post(message, transfer);
  };
  await f.send(request(50));
  assert.equal(f.replies[0].ok, false);
  assert.equal(f.replies[0].requestId, 50);
  assert.match(f.replies[0].error, /Could not transfer export/);
  await f.send(request(51));
  assert.equal(f.replies[1].ok, true);
  assert.equal(f.replies[1].requestId, 51);
});

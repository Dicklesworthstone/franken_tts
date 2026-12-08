// Check the shipped binaries, not a mock: stale generated glue silently dropped
// the language argument. Run: node --test site/wasm-language-contract.test.js
// Uses local files only; no model loading, inference, audio, or network access.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { SYNTHESIS_LANGUAGES, engineSynthesisLanguages } from "./languages.js";

const expectedLanguages = SYNTHESIS_LANGUAGES.map(({ name }) => name);

// A real format-v1 private voice, independently encoded on the JavaScript side.
// The actual Rust reader must verify its sections before exposing conditioning.
function portableVoice({ transcript = "A reference, exactly as spoken.", codes = 32, profile = "private", legacyDigest = false } = {}) {
  const embedding = Buffer.alloc(1024 * 4);
  for (let i = 0; i < 1024; i++) embedding.writeFloatLE(0.25, i * 4);
  const payloads = [["speaker_embedding", embedding]];
  if (codes !== null) {
    const encoded = Buffer.alloc(codes * 4);
    for (let i = 0; i < codes; i++) encoded.writeUInt32LE(i % 2048, i * 4);
    payloads.push(["reference_codec_codes", encoded]);
  }
  const payloadDigest = (data) => {
    const digest = createHash("sha256").update(data).digest();
    return legacyDigest ? createHash("sha256").update(digest).digest("hex") : digest.toString("hex");
  };
  const document = {
    schema_version: 1,
    profile,
    consent: { attested: true, method: "flag", statement_id: "frankentts-consent-v1" },
    language: "en",
    transcript,
    sections: payloads.map(([name, data]) => ({
      name, offset: 0, length: data.length, sha256: payloadDigest(data),
    })),
  };
  let directory = Buffer.from(JSON.stringify(document));
  for (;;) {
    let offset = 20 + directory.length;
    for (const section of document.sections) {
      section.offset = offset;
      offset += section.length;
    }
    const next = Buffer.from(JSON.stringify(document));
    if (next.length === directory.length) {
      directory = next;
      break;
    }
    directory = next;
  }
  const header = Buffer.alloc(20);
  header.write("FTVCE", 0, "ascii");
  header.writeUInt32LE(1, 8);
  header.writeBigUInt64LE(BigInt(directory.length), 12);
  return Buffer.concat([header, directory, ...payloads.map(([, data]) => data)]);
}

function rejectsVoice(bindings, bytes, expected) {
  assert.throws(() => new bindings.WasmVoice(bytes), (error) => {
    assert.match(String(error), expected);
    return true;
  });
}

for (const [variant, sharedMemory] of [["pkg", true], ["pkg-serial", false]]) {
  test(`${variant} ships language, streaming, cancellation, and portable-voice Wasm contracts`, async () => {
    const directory = new URL(`./${variant}/`, import.meta.url);
    const bindings = await import(new URL("ftts_wasm.js", directory));
    const bytes = await readFile(new URL("ftts_wasm_bg.wasm", directory));
    const wasm = bindings.initSync({ module: new WebAssembly.Module(bytes) });

    assert.equal(wasm.memory.buffer instanceof SharedArrayBuffer, sharedMemory);
    assert.equal(typeof bindings.synthesis_languages, "function", "rebuild stale Wasm bindings");
    assert.equal(typeof wasm.synthesis_languages, "function", "rebuild the stale Wasm binary");
    assert.equal(expectedLanguages.length, 11, "ten explicit languages plus Auto");
    assert.deepEqual(engineSynthesisLanguages(bindings.synthesis_languages), expectedLanguages);
    assert.equal(bindings.WasmEngine.prototype.synthesize.length, 5);
    assert.equal(bindings.WasmEngine.prototype.synthesize_with_text_rows.length, 7);
    assert.equal(bindings.WasmEngine.prototype.synthesize_stream.length, 8);
    assert.equal(typeof wasm.wasmengine_synthesize_stream, "function", "rebuild the streaming Wasm binary");
    assert.equal(typeof bindings.WasmEngine.prototype.set_cancellation_probe, "function", "rebuild the cancellable Wasm bindings");
    assert.equal(bindings.WasmEngine.prototype.set_cancellation_probe.length, 1);
    assert.equal(typeof wasm.wasmengine_set_cancellation_probe, "function", "rebuild the cancellable Wasm binary");
    assert.equal(typeof bindings.WasmVoice, "function", "rebuild the portable-voice bindings");
    assert.equal(typeof wasm.wasmvoice_new, "function", "rebuild the portable-voice Wasm binary");
    assert.equal(bindings.WasmEngine.prototype.text_row_ids_for_voice.length, 4);
    assert.equal(bindings.WasmEngine.prototype.synthesize_voice_with_text_rows.length, 7);
    assert.equal(bindings.WasmEngine.prototype.synthesize_voice_stream.length, 8);
    assert.equal(typeof wasm.wasmengine_synthesize_voice_stream, "function");

    const packedBytes = portableVoice();
    const packed = new bindings.WasmVoice(packedBytes);
    try {
      packedBytes.fill(0); // The Rust voice owns its validated conditioning.
      assert.equal(packed.uses_reference(), true);
      const vector = packed.speaker_vector();
      assert.equal(vector.length, 1024);
      assert.equal(vector[0], 0.25);
      vector[0] = -1;
      assert.equal(packed.speaker_vector()[0], 0.25, "visualization gets an owned copy");
    } finally { packed.free(); }

    // Existing native v1 files recorded SHA256(SHA256(payload)). Their verified
    // identity must remain usable alongside canonical single-SHA producers.
    for (const codes of [32, null]) {
      const legacyPack = new bindings.WasmVoice(portableVoice({ codes, legacyDigest: true }));
      try {
        assert.equal(legacyPack.uses_reference(), codes !== null);
        assert.equal(legacyPack.speaker_vector()[0], 0.25);
      } finally { legacyPack.free(); }
    }

    const minimal = new bindings.WasmVoice(portableVoice({ transcript: null, codes: null, profile: "minimal" }));
    try { assert.equal(minimal.uses_reference(), false); }
    finally { minimal.free(); }
    for (const transcript of ["Quick voice transcript metadata", "é".repeat(524289)]) {
      const quick = new bindings.WasmVoice(portableVoice({ transcript, codes: null }));
      try {
        assert.equal(quick.uses_reference(), false, "transcript metadata alone remains QUICK");
        assert.equal(quick.speaker_vector()[0], 0.25);
      } finally { quick.free(); }
    }
    const raw = Buffer.alloc(4096);
    for (let i = 0; i < 1024; i++) raw.writeFloatLE(-0.125, i * 4);
    const legacy = new bindings.WasmVoice(raw);
    try {
      assert.equal(legacy.uses_reference(), false);
      assert.equal(legacy.speaker_vector()[0], -0.125);
    } finally { legacy.free(); }

    rejectsVoice(bindings, portableVoice({ transcript: null }), /both.*transcript.*codec codes/);
    rejectsVoice(bindings, portableVoice({ transcript: " \n\t" }), /nonempty transcript/);
    rejectsVoice(bindings, portableVoice({ codes: 17 }), /complete.*16-code frames/);
    rejectsVoice(bindings, portableVoice({ transcript: "é".repeat(524289) }), /transcript exceeds.*1048576-byte/);
    rejectsVoice(bindings, portableVoice({ codes: 32768 * 16 }), /codec frames exceed.*context limit/);
    for (const legacyDigest of [false, true]) {
      const corrupt = portableVoice({ legacyDigest });
      corrupt[corrupt.length - 1] ^= 1;
      rejectsVoice(bindings, corrupt, /corrupt/);
    }
    const newer = portableVoice();
    newer.writeUInt32LE(3, 8);
    rejectsVoice(bindings, newer, /format version 3/);
    raw.writeFloatLE(NaN, 28);
    rejectsVoice(bindings, raw, /non-finite.*index 7/);
    rejectsVoice(bindings, raw.subarray(0, raw.length - 1), /exactly 4096 bytes/);

    const declarations = await readFile(new URL("ftts_wasm.d.ts", directory), "utf8");
    assert.match(declarations, /export function synthesis_languages\(\): string/);
    for (const method of ["synthesize", "synthesize_with_text_rows"]) {
      assert.match(
        declarations,
        new RegExp(`\\b${method}\\([^;]+language\\?: string \\| null\\): Float32Array`),
        `${method} must declare its optional language argument`,
      );
    }
    assert.match(declarations, /synthesize_stream\([^;]+on_frame: Function\): Promise<void>/);
    assert.match(declarations, /set_cancellation_probe\(should_cancel\?: Function \| null\): void/);
    assert.match(declarations, /export class WasmVoice\s*\{/);
    assert.match(declarations, /constructor\(bytes: Uint8Array(?: \| number\[\])?\)/);
    assert.match(declarations, /speaker_vector\(\): Float32Array/);
    assert.match(declarations, /uses_reference\(\): boolean/);
    assert.match(declarations, /text_row_ids_for_voice\([^;]+voice: WasmVoice[^;]+language\?: string \| null, max_frames\?: number \| null\): Uint32Array/);
    assert.match(declarations, /synthesize_voice_with_text_rows\([^;]+voice: WasmVoice[^;]+language\?: string \| null\): Float32Array/);
    assert.match(declarations, /synthesize_voice_stream\([^;]+voice: WasmVoice[^;]+on_frame: Function\): Promise<void>/);
  });
}

test("pkg-serial imports the native two-member QUICK voice", async () => {
  const directory = new URL("./pkg-serial/", import.meta.url);
  const bindings = await import(new URL("ftts_wasm.js", directory));
  const bytes = await readFile(new URL("ftts_wasm_bg.wasm", directory));
  bindings.initSync({ module: new WebAssembly.Module(bytes) });
  // Produced by the native writer from MINIMAL members filled with 0.125 and 0.375.
  const meanBytes = await readFile(new URL("./harness/fixtures/mean-quick-v2.ftvoice", import.meta.url));
  assert.equal(meanBytes.readUInt32LE(8), 2);
  const meanVoice = new bindings.WasmVoice(meanBytes);
  try {
    assert.equal(meanVoice.uses_reference(), false);
    const mean = meanVoice.speaker_vector();
    assert.equal(mean.length, 1024);
    assert.ok(mean.every((sample) => sample === 0.25), "every component matches the native mean");
  } finally { meanVoice.free(); }
});

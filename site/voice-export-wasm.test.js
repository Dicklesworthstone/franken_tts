// Exercise the independent converter and import its output with the shipping
// serial runtime. No model loading, inference, audio, or network access.
// Run: node --test site/voice-export-wasm.test.js
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { exportReadingProject, readReadingProject, parseReadingProject } from "./reading-project.js";

const converterDirectory = new URL("./pkg-voice/", import.meta.url);
let bindingsPromise;
function loadBindings() {
  bindingsPromise ??= (async () => {
    const converter = await import(new URL("ftts_voice_wasm.js", converterDirectory));
    const converterBytes = await readFile(new URL("ftts_voice_wasm_bg.wasm", converterDirectory));
    const converterModule = new WebAssembly.Module(converterBytes);
    const wasm = converter.initSync({ module: converterModule });
    const runtimeDirectory = new URL("./pkg-serial/", import.meta.url);
    const runtime = await import(new URL("ftts_wasm.js", runtimeDirectory));
    const runtimeBytes = await readFile(new URL("ftts_wasm_bg.wasm", runtimeDirectory));
    runtime.initSync({ module: new WebAssembly.Module(runtimeBytes) });
    return { converter, converterModule, wasm, runtime };
  })();
  return bindingsPromise;
}

// Independently encode only the test input. The production converter and all
// acceptance checks use the Rust artifact parser/writer, with no JS converter.
function portableVoice({ legacyDigest = false } = {}) {
  const embedding = Buffer.alloc(1024 * 4);
  for (let i = 0; i < 1024; i++) embedding.writeFloatLE(0.25, i * 4);
  const codes = Buffer.alloc(32 * 4);
  for (let i = 0; i < 32; i++) codes.writeUInt32LE(i, i * 4);
  const payloads = [
    ["speaker_embedding", embedding],
    ["reference_codec_codes", codes],
    ["reference_audio", Buffer.alloc(8192, 0x42)],
  ];
  const digest = (bytes) => {
    const hash = createHash("sha256").update(bytes).digest();
    return legacyDigest ? createHash("sha256").update(hash).digest("hex") : hash.toString("hex");
  };
  const document = {
    schema_version: 1,
    profile: "portable",
    consent: { attested: true, method: "flag", statement_id: "frankentts-consent-v1" },
    provenance: { engine: "original enrollment engine", source_audio_sha256: "a".repeat(64), source_frames: 24000 },
    language: "en",
    transcript: "A reference, exactly as spoken.",
    sections: payloads.map(([name, bytes]) => ({ name, offset: 0, length: bytes.length, sha256: digest(bytes) })),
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
  return Buffer.concat([header, directory, ...payloads.map(([, bytes]) => bytes)]);
}

// Inspect output metadata for assertions only; the shipping WasmVoice validates
// complete artifact integrity before exposing any conditioning below.
function voiceDirectory(bytes) {
  const data = Buffer.from(bytes);
  return JSON.parse(data.subarray(20, 20 + Number(data.readBigUInt64LE(12))).toString("utf8"));
}

function meanMemberDirectories(bytes) {
  const data = Buffer.from(bytes);
  const section = voiceDirectory(data).sections.find(({ name }) => name === "mean_members");
  assert.ok(section);
  const members = [];
  const end = section.offset + section.length;
  for (let offset = section.offset; offset < end;) {
    const length = data.readUInt32LE(offset);
    offset += 4;
    assert.ok(offset + length <= end);
    members.push(voiceDirectory(data.subarray(offset, offset + length)));
    offset += length;
  }
  return members;
}

function assertImportedVoice(runtime, bytes, usesReference) {
  const voice = new runtime.WasmVoice(bytes);
  try {
    assert.equal(voice.uses_reference(), usesReference);
    const vector = voice.speaker_vector();
    assert.equal(vector.length, 1024);
    assert.ok(vector.every(value => value === 0.25));
  } finally { voice.free(); }
}

test("reading projects round-trip real private ICL conditioning through the shipping converter and runtime", async () => {
  const { converter, runtime } = await loadBindings();
  const source = portableVoice(), original = Buffer.from(source);
  const identity = voiceDirectory(source);
  const privatePack = async bytes => converter.export_voice_profile(bytes, "private");
  const inspectPack = async bytes => {
    const voice = new runtime.WasmVoice(bytes);
    try { return { vector: voice.speaker_vector(), usesReference: voice.uses_reference() }; }
    finally { voice.free(); }
  };
  const input = {
    format: "jsonl",
    text: '{"text":"GPU tells the story.","voice":"Narrator","language":"en"}\n{"text":"The same speaker returns."}',
    pronunciations: "GPU=gee pee you", language: "english", seed: "18446744073709551615", modelSource: "standard",
    defaultVoice: { recipe: "saved-quality" }, bindings: new Map([["Narrator", "saved-quality"]]),
  };
  const blob = await exportReadingProject(input, {
    privatePack,
    resolveVoice: async id => {
      assert.equal(id, "saved-quality");
      return { name: "Ada", vector: new Float32Array(1024).fill(0.25), pack: source, usesReference: true };
    },
  });
  const document = parseReadingProject(await blob.text());
  assert.equal(document.voices.length, 1);
  assert.equal(document.defaultVoice.recipe, document.cast.Narrator);
  const pack = Buffer.from(document.voices[0].data, "base64"), metadata = voiceDirectory(pack);
  assert.equal(metadata.profile, "private");
  assert.deepEqual(metadata.consent, identity.consent);
  assert.deepEqual(metadata.provenance, identity.provenance);
  assert.equal(metadata.transcript, identity.transcript);
  assert.equal(metadata.language, identity.language);
  assert.deepEqual(metadata.sections.map(section => section.name).sort(), ["reference_codec_codes", "speaker_embedding"]);
  assertImportedVoice(runtime, pack, true);
  assert.deepEqual(source, original, "private export never alters the source recording or saved recipe");

  const restored = await readReadingProject(blob, { privatePack, inspectPack });
  const voice = restored.voices.get(restored.defaultVoice.recipe);
  assert.equal(voice.usesReference, true);
  assert.ok(voice.vector.every(value => value === 0.25));
  assert.deepEqual(Buffer.from(voice.pack), pack, "a validated private recipe is byte-idempotent");
  const exportedAgain = await exportReadingProject({ ...restored, bindings: restored.cast }, {
    privatePack, resolveVoice: async id => restored.voices.get(id),
  });
  assert.deepEqual(parseReadingProject(await exportedAgain.text()), document);

  const fixture = await readFile(new URL("./harness/fixtures/reading-project-icl-v1.ftreading", import.meta.url));
  const shared = await readReadingProject(new Blob([fixture]), { privatePack, inspectPack });
  assert.equal(shared.seed, "18446744073709551615");
  assert.equal(shared.defaultVoice.recipe, shared.cast.get("Narrator"));
  const sharedVoice = shared.voices.get(shared.defaultVoice.recipe);
  assert.equal(sharedVoice.usesReference, true);
  assertImportedVoice(runtime, sharedVoice.pack, true);
  assert.equal(voiceDirectory(sharedVoice.pack).transcript, identity.transcript);

  const corrupt = Buffer.from(pack);
  corrupt[corrupt.length - 1] ^= 1;
  document.voices[0].data = corrupt.toString("base64");
  await assert.rejects(readReadingProject(new Blob([JSON.stringify(document)]), { privatePack, inspectPack }),
    error => /corrupt|digest/.test(String(error)), "a valid manifest never bypasses native artifact integrity");
});

test("the independent unshared converter preserves v1 identity and exports usable private/minimal voices", async () => {
  const { converter, converterModule, wasm, runtime } = await loadBindings();
  assert.equal(typeof converter.export_voice_profile, "function", "rebuild the voice converter bindings");
  assert.equal(typeof wasm.export_voice_profile, "function", "rebuild the voice converter binary");
  assert.equal(wasm.memory.buffer instanceof SharedArrayBuffer, false);
  assert.equal(typeof converter.WasmEngine, "undefined", "artifact conversion exports no inference engine");
  assert.equal(WebAssembly.Module.exports(converterModule).some(({ name }) => name.startsWith("wasmengine_")), false);
  assert.equal(WebAssembly.Module.imports(converterModule).some(({ kind }) => kind === "memory"), false);
  const declarations = await readFile(new URL("ftts_voice_wasm.d.ts", converterDirectory), "utf8");
  assert.match(declarations, /export function export_voice_profile\(bytes: Uint8Array(?: \| number\[\])?, profile: string\): Uint8Array/);
  assert.doesNotMatch(declarations, /class WasmEngine|class WasmVoice/);

  for (const legacyDigest of [false, true]) {
    const source = portableVoice({ legacyDigest });
    const original = Buffer.from(source);
    const originalDirectory = voiceDirectory(source);
    for (const profile of ["private", "minimal"]) {
      const bytes = converter.export_voice_profile(source, profile);
      assert.ok(bytes instanceof Uint8Array);
      assert.ok(bytes.length < source.length, "removing recordings shrinks the exported file");
      const directory = voiceDirectory(bytes);
      assert.equal(directory.profile, profile);
      assert.deepEqual(directory.consent, originalDirectory.consent);
      assert.deepEqual(directory.provenance, originalDirectory.provenance);
      const expectedSections = profile === "private" ? ["reference_codec_codes", "speaker_embedding"] : ["speaker_embedding"];
      assert.deepEqual(directory.sections.map(section => section.name).sort(), expectedSections);
      assert.equal(directory.transcript, profile === "private" ? originalDirectory.transcript : null);
      assert.equal(directory.language, profile === "private" ? "en" : null);
      assertImportedVoice(runtime, bytes, profile === "private");
      assert.deepEqual(Buffer.from(converter.export_voice_profile(bytes, profile)), Buffer.from(bytes), "export is byte-idempotent");
      assert.deepEqual(source, original, "the original portable pack is unchanged");
    }
  }
});

test("the independent converter preserves a native v2 mean voice through both export profiles", async () => {
  const { converter, runtime } = await loadBindings();
  const source = await readFile(new URL("./harness/fixtures/mean-quick-v2.ftvoice", import.meta.url));
  const original = Buffer.from(source);
  const originalDirectory = voiceDirectory(source);
  const originalMembers = meanMemberDirectories(source);
  assert.equal(originalMembers.length, 2);
  assert.equal(source.readUInt32LE(8), 2);
  for (const profile of ["private", "minimal"]) {
    const bytes = converter.export_voice_profile(source, profile);
    assert.equal(Buffer.from(bytes).readUInt32LE(8), 2);
    const directory = voiceDirectory(bytes);
    assert.equal(directory.profile, profile);
    assert.deepEqual(directory.consent, originalDirectory.consent);
    assert.deepEqual(directory.provenance, originalDirectory.provenance);
    assert.deepEqual(directory.sections.map(section => section.name).sort(), ["mean_members", "speaker_embedding"]);
    assertImportedVoice(runtime, bytes, false);
    const members = meanMemberDirectories(bytes);
    assert.equal(members.length, originalMembers.length);
    for (let i = 0; i < members.length; i++) {
      assert.equal(members[i].profile, profile);
      assert.deepEqual(members[i].consent, originalMembers[i].consent);
      assert.deepEqual(members[i].provenance, originalMembers[i].provenance);
      assert.deepEqual(members[i].sections.map(section => section.name), ["speaker_embedding"]);
    }
    assert.deepEqual(Buffer.from(converter.export_voice_profile(bytes, profile)), Buffer.from(bytes));
    assert.deepEqual(source, original);
  }
});

test("the independent converter rejects invalid profiles, corrupt sections, unsupported versions and raw speakers", async () => {
  const { converter } = await loadBindings();
  const source = portableVoice();
  for (const profile of ["portable", "original", "PRIVATE", ""]) {
    assert.throws(() => converter.export_voice_profile(source, profile), error => /profile/.test(String(error)));
  }
  const corrupt = Buffer.from(source);
  corrupt[corrupt.length - 1] ^= 1;
  assert.throws(() => converter.export_voice_profile(corrupt, "minimal"), error => /corrupt/.test(String(error)),
    "even data being removed must pass the native digest check first");
  const future = Buffer.from(source);
  future.writeUInt32LE(3, 8);
  assert.throws(() => converter.export_voice_profile(future, "private"), error => /version/.test(String(error)));
  for (const bytes of [new Uint8Array(), new Uint8Array(4096)]) {
    assert.throws(() => converter.export_voice_profile(bytes, "private"), error => /voice export rejected/.test(String(error)),
      "a .spk cannot be given invented provenance through profile export");
  }
});

test("fresh Quick recipes import with exact embeddings and retain source identity through privacy export", async () => {
  const { converter, wasm, runtime } = await loadBindings();
  assert.equal(typeof converter.create_quick_voice, "function", "rebuild the voice converter bindings");
  assert.equal(typeof wasm.create_quick_voice, "function", "rebuild the voice converter binary");
  const vector = new Float32Array(1024).fill(0.25);
  vector[0] = -0;
  const original = new Uint8Array(vector.buffer).slice();
  const hash = "0123456789abcdef".repeat(4);
  for (const consent of [true, false]) {
    const bytes = converter.create_quick_voice(vector, hash, 72001, consent);
    const directory = voiceDirectory(bytes);
    assert.equal(directory.profile, "private");
    assert.deepEqual(directory.consent, { attested: consent, method: "interactive",
      statement_id: "frankentts-consent-v1" });
    assert.equal(directory.provenance.source_audio_sha256, hash);
    assert.equal(directory.provenance.source_frames, 72001);
    assert.match(directory.provenance.engine, /^ftts-browser .*; source=pcm-f32le-mono-24000$/);
    assert.equal(directory.transcript, null);
    assert.equal(directory.language, null);
    assert.equal(directory.diagnostics, null);
    assert.equal(directory.preprocessing, null);
    assert.deepEqual(directory.sections.map(section => section.name), ["speaker_embedding"]);
    assert.deepEqual(converter.create_quick_voice(vector, hash, 72001, consent), bytes);
    for (const profile of ["private", "minimal"]) {
      const exported = converter.export_voice_profile(bytes, profile);
      const output = voiceDirectory(exported);
      assert.deepEqual(output.consent, directory.consent);
      assert.deepEqual(output.provenance, directory.provenance);
      assert.deepEqual(output.sections.map(section => section.name), ["speaker_embedding"]);
      const voice = new runtime.WasmVoice(exported);
      try {
        assert.equal(voice.uses_reference(), false);
        const imported = voice.speaker_vector();
        assert.deepEqual(new Uint8Array(imported.buffer), original);
      } finally { voice.free(); }
    }
    assert.deepEqual(new Uint8Array(vector.buffer), original);
  }
});

test("the real Quick converter refuses malformed source identity and speaker values", async () => {
  const { converter } = await loadBindings();
  const vector = new Float32Array(1024).fill(0.25);
  const invalid = [
    [new Float32Array(1023), "a".repeat(64), 72000],
    [new Float32Array(1024).fill(NaN), "a".repeat(64), 72000],
    [new Float32Array(1024).fill(Infinity), "a".repeat(64), 72000],
    [vector, "z".repeat(64), 72000], [vector, "a".repeat(63), 72000],
    ...[0, 384, 1440001, 72000.5, NaN, Infinity].map(frames => [vector, "a".repeat(64), frames]),
  ];
  for (const [embedding, hash, frames] of invalid) {
    assert.throws(() => converter.create_quick_voice(embedding, hash, frames, true),
      error => /quick voice rejected/.test(String(error)));
  }
});

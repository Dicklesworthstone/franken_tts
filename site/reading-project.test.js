import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { exportReadingProject, readReadingProject, parseReadingProject, READING_PROJECT_LIMITS } from "./reading-project.js";
import { encodeSpeakerVector } from "./voices.js";
import { loadPassageVoices, preparePassageScript } from "./passage-script.js";

const vector = value => new Float32Array(1024).fill(value);
const base64 = bytes => Buffer.from(bytes).toString("base64");
const file = document => new Blob([typeof document === "string" ? document : JSON.stringify(document)]);
const manifest = overrides => ({
  schema: "franken-tts-reading", version: 1, format: "text", text: "A short reading.",
  pronunciations: "", language: "english", seed: "0", modelSource: "standard",
  defaultVoice: { preset: "matt" }, cast: {}, voices: [], ...overrides,
});
const legacy = (id = "v0", value = 0.25) => ({ id, name: "Legacy voice", format: "spk", data: base64(encodeSpeakerVector(vector(value))) });
const packed = (id = "v0", value = 7) => ({ id, name: "Quality voice", format: "ftvoice", data: base64(Uint8Array.of(value)) });
const options = {
  privatePack: async bytes => bytes,
  inspectPack: async bytes => ({ vector: vector(bytes[0] / 8), usesReference: true }),
};
const parse = document => parseReadingProject(JSON.stringify(document));
const forbidden = () => { throw new Error("This operation must not run."); };

function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

test("preset readings round-trip exact text, applied pronunciations and every seed bit without loading voices", async () => {
  const text = "GPU speaks. Cafe\u0301 stays literal.";
  const blob = await exportReadingProject({ ...manifest({ text, pronunciations: "GPU=gee pee you\nsecret=private name", seed: "18446744073709551615" }), bindings: new Map() },
    { resolveVoice: forbidden, privatePack: forbidden });
  const raw = parseReadingProject(await blob.text());
  assert.equal(raw.text, text);
  assert.equal(raw.pronunciations, "GPU=gee pee you");
  assert.equal(raw.seed, "18446744073709551615");
  const restored = await readReadingProject(blob, { privatePack: forbidden, inspectPack: forbidden });
  assert.equal(restored.text, text);
  assert.equal(restored.voices.size, 0);
  assert.equal(restored.cast.size, 0);
});

test("export preserves ICL recipes, shares one default/cast recipe, retains legacy vectors and excludes unused data", async () => {
  const quality = { name: "Ada", vector: vector(0.25), pack: Uint8Array.of(70, 84, 7), usesReference: true };
  const old = { name: "Legacy", vector: vector(-0.5), pack: null, usesReference: false };
  const conversions = [], resolved = [];
  const input = {
    ...manifest({ format: "jsonl", defaultVoice: { recipe: "saved-a" }, modelSource: "local",
      text: '{"text":"Default."}\n{"text":"GPU replies.","voice":"Narrator","language":"fr"}\n{"text":"Third.","voice":"Guest"}',
      pronunciations: "GPU=gee pee you\nprivate=unrelated" }),
    bindings: new Map([["Narrator", "saved-a"], ["Guest", "saved-b"], ["Unused", "never-read"]]),
  };
  const blob = await exportReadingProject(input, {
    resolveVoice: async id => { resolved.push(id); return id === "saved-a" ? quality : old; },
    privatePack: async bytes => {
      conversions.push(bytes);
      assert.notEqual(bytes.buffer, quality.pack.buffer);
      structuredClone(bytes, { transfer: [bytes.buffer] });
      return Uint8Array.of(7);
    },
  });
  const raw = parseReadingProject(await blob.text());
  assert.deepEqual(resolved, ["saved-a", "saved-b"]);
  assert.equal(conversions.length, 1);
  assert.deepEqual(quality.pack, Uint8Array.of(70, 84, 7));
  assert.deepEqual(raw.defaultVoice, { recipe: "v0" });
  assert.deepEqual(raw.cast, { Narrator: "v0", Guest: "v1" });
  assert.equal(raw.voices[0].format, "ftvoice");
  assert.equal(raw.voices[1].format, "spk");
  assert.equal(raw.pronunciations, "GPU=gee pee you");
  const restored = await readReadingProject(blob, options);
  assert.equal(restored.voices.get("v0").usesReference, true);
  assert.deepEqual(restored.voices.get("v0").pack, Uint8Array.of(7));
  assert.ok(restored.voices.get("v1").vector.every(value => value === -0.5));
  assert.equal(restored.voices.get("v1").pack, null);
  const script = preparePassageScript(restored.text, restored.pronunciations, restored.language, undefined, restored.cast);
  assert.equal(script.passages[1].text, "gee pee you replies.");
  assert.equal(script.passages[1].language, "french");
});

test("all-explicit scripts omit the selected private default and unreferenced library voices", async () => {
  const blob = await exportReadingProject({ ...manifest({ format: "jsonl", defaultVoice: { recipe: "private-selected" },
    text: '{"text":"Bonjour.","voice":"aria","language":"fr"}' }), bindings: new Map([["unused", "secret"]]) },
    { privatePack: forbidden, resolveVoice: forbidden });
  const raw = parseReadingProject(await blob.text());
  assert.deepEqual(raw.defaultVoice, { preset: "matt" });
  assert.deepEqual(raw.cast, {});
  assert.deepEqual(raw.voices, []);
});

test("cast roles can override preset names without changing an unbound preset", async () => {
  const raw = manifest({ format: "jsonl", text: '{"text":"First.","voice":"aria"}\n{"text":"Second.","voice":"matt"}',
    cast: { aria: "v0" }, voices: [legacy()] });
  const imported = await readReadingProject(file(raw), options);
  const script = preparePassageScript(imported.text, imported.pronunciations, imported.language, undefined, imported.cast);
  assert.equal(script.sections[0].savedVoiceId, "v0");
  assert.equal(script.sections[1].savedVoiceId, undefined);
});

test("the complete manifest is checked before any decoder, library or conversion runs", async () => {
  const invalid = [
    manifest({ version: 2 }), manifest({ url: "https://example.test/voice" }),
    manifest({ modelSource: "/tmp/voice.ftvoice" }), manifest({ seed: 9007199254740992 }),
    manifest({ seed: "18446744073709551616" }), manifest({ seed: "01" }),
    manifest({ language: "en" }), manifest({ language: "unsupported" }),
    manifest({ text: "broken\ud800" }), manifest({ text: "embedded\0nul" }),
    manifest({ defaultVoice: { preset: "matt", recipe: "v0" } }),
    manifest({ defaultVoice: { preset: "https://example.test/voice" } }),
    manifest({ defaultVoice: { recipe: "missing" } }),
    manifest({ voices: [legacy()] }),
    manifest({ defaultVoice: { recipe: "v0" }, voices: [legacy(), legacy()] }),
    manifest({ defaultVoice: { recipe: "v0" }, voices: [{ ...legacy(), name: " " }] }),
    manifest({ defaultVoice: { recipe: "v0" }, voices: [{ ...legacy(), name: "x\nname" }] }),
    manifest({ defaultVoice: { recipe: "v0" }, voices: [{ ...legacy(), name: "🙂".repeat(41) }] }),
    manifest({ defaultVoice: { recipe: "v0" }, voices: [{ ...legacy(), format: "url" }] }),
    manifest({ defaultVoice: { recipe: "v0" }, voices: [{ ...legacy(), extra: true }] }),
    manifest({ cast: { unused: "v0" }, voices: [legacy()] }),
    manifest({ format: "jsonl", text: '{"text":"One.","voice":"Narrator"}', cast: { default: "v0" }, voices: [legacy()] }),
    manifest({ format: "jsonl", text: '{"text":"One.","voice":"Narrator"}\n{"text":"bad","extra":1}', cast: { Narrator: "v0" }, voices: [packed()] }),
  ];
  for (const raw of invalid) {
    await assert.rejects(readReadingProject(file(raw), { privatePack: forbidden, inspectPack: forbidden }));
  }
});

test("duplicate escaped keys, nested duplicates and excessive metadata nesting are refused", () => {
  const json = JSON.stringify(manifest());
  for (const source of [
    json.replace('"version":1', '"version":0,"\\u0076ersion":1'),
    json.replace('"preset":"matt"', '"preset":"aria","preset":"matt"'),
    json.replace('"cast":{}', '"cast":{"Role":"v0","Role":"v1"}'),
    json.replace('"voices":[]', '"voices":[[[[[]]]]]'),
  ]) assert.throws(() => parseReadingProject(source), /Duplicate|nested too deeply/);
  assert.throws(() => parseReadingProject(json.replace('"voices":[]', '"voices":[' + '{},'.repeat(17) + '{}]')),
    /at most 17/, "reject excess array elements before building the object graph");
});

test("embedded voice base64 is canonical, bounded and decoded only after complete shape validation", async () => {
  for (const data of ["", "Zg", "Zg=", "Zg===", "Z g=", "Zh==", "Zm9=", "____", "AA=A", "A==="]) {
    const raw = manifest({ defaultVoice: { recipe: "v0" }, voices: [{ ...packed(), data }] });
    await assert.rejects(readReadingProject(file(raw), { privatePack: forbidden, inspectPack: forbidden }), /base64|voice data/);
  }
  assert.throws(() => parse(manifest({ defaultVoice: { recipe: "v0" }, voices: [{ ...legacy(), data: "AA==" }] })), /4,096/);
  const tooLarge = new Uint8Array(READING_PROJECT_LIMITS.recipeBytes + 1);
  await assert.rejects(exportReadingProject({ ...manifest({ defaultVoice: { recipe: "voice" } }), bindings: new Map() }, {
    resolveVoice: async () => ({ name: "Huge", vector: vector(1), pack: Uint8Array.of(1) }),
    privatePack: async () => tooLarge,
  }), /16 MiB/);
});

test("file bounds, exact reads and strict UTF-8 precede project or voice parsing", async () => {
  for (const size of [0, -1, Infinity, 1.5, READING_PROJECT_LIMITS.fileBytes + 1]) {
    await assert.rejects(readReadingProject({ size, arrayBuffer: forbidden }, options), /24 MiB/);
  }
  await assert.rejects(readReadingProject({ size: 20, arrayBuffer: async () => new ArrayBuffer(3) }, options), /changed/);
  await assert.rejects(readReadingProject(new Blob([Uint8Array.of(0xff, 0xfe)]), options), /encoded|encoding|valid/i);
});

test("source and normalized reading limits are enforced before any voice lookup", async () => {
  for (const raw of [
    manifest({ text: "x".repeat(6001) }),
    manifest({ text: "One. ".repeat(101) }),
    manifest({ text: "X".repeat(3001), pronunciations: "X=xx" }),
    manifest({ pronunciations: "x".repeat(READING_PROJECT_LIMITS.pronunciations + 1) }),
    manifest({ format: "jsonl", text: '{"text":"' + "x".repeat(65537) + '"}' }),
  ]) {
    await assert.rejects(exportReadingProject({ ...raw, bindings: new Map() }, { resolveVoice: forbidden, privatePack: forbidden }), /limit|characters|sections|large/);
  }
});

test("a corrupt or non-finite later voice rejects the whole import candidate", async () => {
  const bad = encodeSpeakerVector(vector(1));
  new DataView(bad.buffer).setFloat32(0, NaN, true);
  const raw = manifest({ format: "jsonl", text: '{"text":"One.","voice":"First"}\n{"text":"Two.","voice":"Second"}',
    cast: { First: "v0", Second: "v1" }, voices: [packed(), { ...legacy("v1"), data: base64(bad) }] });
  let checked = 0;
  await assert.rejects(readReadingProject(file(raw), { ...options, inspectPack: async bytes => {
    checked++; return options.inspectPack(bytes);
  } }), /Non-finite/);
  assert.equal(checked, 1, "the first recipe is valid, but no partial candidate is returned");
  await assert.rejects(readReadingProject(file(manifest({ defaultVoice: { recipe: "v0" }, voices: [packed()] })), {
    ...options, privatePack: async () => { throw new Error("digest mismatch"); },
  }), /digest mismatch/);
});

test("missing conditioning is never silently exported as a voiceprint", async () => {
  for (const voice of [undefined, { name: "Missing recipe", vector: vector(1), usesReference: true }]) {
    await assert.rejects(exportReadingProject({ ...manifest({ defaultVoice: { recipe: "saved" } }), bindings: new Map() },
      { resolveVoice: async () => voice, privatePack: forbidden }), /removed|missing its complete recipe/);
  }
});

test("cancellation immediately abandons a stalled file read and ignores its late failure", async () => {
  const reading = deferred(), controller = new AbortController();
  const pending = readReadingProject({ size: 20, arrayBuffer: () => reading.promise }, { ...options, signal: controller.signal });
  controller.abort(new DOMException("Stop reading", "AbortError"));
  await assert.rejects(pending, { name: "AbortError", message: "Stop reading" });
  reading.reject(new Error("late failed read"));
  await Promise.resolve();
});

test("cancellation fences both conversion and inspection without returning any imported voices", async () => {
  for (const stage of ["privatePack", "inspectPack"]) {
    const gate = deferred(), entered = deferred(), controller = new AbortController();
    const pending = readReadingProject(file(manifest({ defaultVoice: { recipe: "v0" }, voices: [packed()] })), {
      ...options, signal: controller.signal, [stage]: () => { entered.resolve(); return gate.promise; },
    });
    await entered.promise;
    controller.abort();
    await assert.rejects(pending, { name: "AbortError" });
    gate.resolve(stage === "privatePack" ? Uint8Array.of(7) : { vector: vector(1), usesReference: true });
    await Promise.resolve();
  }
});

test("session cast lookup works without IndexedDB and preflights complete packs before playback", async () => {
  const imported = await readReadingProject(file(manifest({ format: "jsonl", text: '{"text":"One.","voice":"Narrator"}',
    cast: { Narrator: "v0" }, voices: [packed()] })), options);
  const script = preparePassageScript(imported.text, "", "english", undefined, imported.cast);
  const checked = [];
  const recipes = await loadPassageVoices(script.sections, { list: forbidden }, async (pack, sections) => checked.push({ pack, sections }),
    new AbortController().signal, null, imported.voices);
  assert.equal(recipes.get("v0").voicePack, imported.voices.get("v0").pack);
  assert.equal(recipes.get("v0").voiceVector, undefined);
  assert.deepEqual(checked[0].sections, [{ text: "One.", language: "english" }]);
  await assert.rejects(loadPassageVoices(script.sections, { list: forbidden }, async () => { throw new Error("reference context too long"); },
    new AbortController().signal, null, imported.voices), /reference context too long/);
});

test("native and browser share the committed private ICL project fixture", async () => {
  const bytes = readFileSync(new URL("./harness/fixtures/reading-project-icl-v1.ftreading", import.meta.url));
  const raw = parseReadingProject(bytes.toString("utf8"));
  assert.equal(raw.seed, "18446744073709551615");
  assert.equal(raw.defaultVoice.recipe, raw.cast.Narrator);
  assert.equal(raw.voices[0].format, "ftvoice");
  assert.equal(raw.pronunciations, "GPU=gee pee you");
});

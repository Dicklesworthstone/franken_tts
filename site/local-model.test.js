import assert from "node:assert/strict";
import test from "node:test";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { selectLocalModelFiles, readLocalModel, CLI_CODEC } from "./local-model.js";
import { MODEL_FILES } from "./model-manifest.js";
import { CODEC_DECODER_SHAPES } from "./codec-layout.js";

const sha = bytes => createHash("sha256").update(bytes).digest("hex");
function local(path, data) {
  const file = new File([data], path.split("/").at(-1));
  Object.defineProperty(file, "webkitRelativePath", { value: "model/" + path });
  return file;
}
function folder(full = true) {
  const head = new Uint8Array(23);
  head.set([70, 84, 84, 83, 81]);
  const view = new DataView(head.buffer);
  view.setUint32(8, 1, true); view.setBigUint64(12, 2n, true);
  head.set(new TextEncoder().encode("{}"), 20);
  const model = local("my-converted-q8.fttsq", head);
  const prefix = new Uint8Array(31);
  const data = full ? new Uint8Array(4 * 1024 * 1024 + 5) : prefix;
  const codec = local(full ? "speech_tokenizer/model.safetensors" : "speech_tokenizer_model.safetensors", data);
  const texts = [["vocab", "vocab.json", '{"é":42}'], ["merges", "merges.txt", "a b\n"],
    ["tokenizerConfig", "tokenizer_config.json", '{"test":true}']];
  const pins = [{ key: "codec", asset: "speech_tokenizer_model.safetensors", bytes: prefix.length, sha256: sha(prefix) },
    ...texts.map(([key, asset, value]) => ({ key, asset, bytes: Buffer.byteLength(value), sha256: sha(value) }))];
  const fullPin = { bytes: data.length, sha256: sha(data) };
  const files = [model, codec, ...texts.map(([, name, value]) => local(name, value)),
    local("generation_config.json", "{}"), local("config.json", "{}"), local("denoise/fastenhancer-s-48k.safetensors", "x"),
    local("speech_tokenizer/config.json", "{}"), local("unrelated/vocab.json", "x")];
  const select = (list = files) => selectLocalModelFiles(list, pins, fullPin);
  return { model, codec, files, select, fullPin, pins, head };
}

test("local model sidecars use the same release pins as the CLI and browser download", () => {
  const manifest = JSON.parse(readFileSync(new URL("../crates/ftts-cli/pinned/model_manifest.json", import.meta.url)));
  const full = manifest.files.find(file => file.dest === "speech_tokenizer/model.safetensors");
  assert.deepEqual(CLI_CODEC, { bytes: full.bytes, sha256: full.sha256 });
  for (const entry of MODEL_FILES.filter(file => file.text)) {
    const cli = manifest.files.find(file => file.dest === entry.asset);
    assert.equal(cli.bytes, entry.bytes); assert.equal(cli.sha256, entry.sha256);
  }
});

test("embedded decoder geometry matches every F32 tensor in the pinned conversion inventory", () => {
  const inventory = JSON.parse(readFileSync(new URL("../crates/ftts-cli/pinned/TENSOR_INVENTORY.json", import.meta.url)));
  const pinned = inventory.tensors.filter(tensor => tensor.source === "speech_tokenizer/model.safetensors" && tensor.name.startsWith("decoder."));
  assert.equal(pinned.length, 271);
  assert.ok(pinned.every(tensor => tensor.dtype === "F32"));
  assert.deepEqual([...CODEC_DECODER_SHAPES].sort(([a], [b]) => a.localeCompare(b)),
    pinned.map(tensor => [tensor.name, tensor.shape]).sort(([a], [b]) => a.localeCompare(b)));
  assert.equal([...CODEC_DECODER_SHAPES.values()].reduce((sum, shape) => sum + shape.reduce((size, n) => size * n, 4), 0), 457292548);
});

for (const full of [false, true]) {
  test("reads " + (full ? "installed full codec" : "flat browser decoder prefix") + " in bounded slices and retains File snapshots", async () => {
    const f = folder(full);
    const slices = [];
    for (const file of [f.model, f.codec]) {
      file.arrayBuffer = assert.fail;
      const slice = file.slice.bind(file);
      file.slice = (start, end) => { slices.push([file.name, start, end]); return slice(start, end); };
    }
    const selection = f.select();
    assert.equal(Object.keys(selection.files).length, 5);
    const progress = [];
    const result = await readLocalModel(selection, new AbortController().signal, event => progress.push(event));
    assert.equal(result.fttsq.file, f.model); assert.equal(result.codec.file, f.codec);
    assert.equal(result.fttsq.asset, "local-model.fttsq"); assert.equal(result.codec.asset, "local-codec.safetensors");
    assert.equal(result.vocab, '{"é":42}'); assert.equal(result.merges, "a b\n");
    assert.ok(slices.every(([, start, end]) => end - start <= 4 * 1024 * 1024));
    assert.deepEqual(slices[0], [f.model.name, 0, 20], "the controller leaves all tensor validation to the worker");
    assert.equal(progress.at(-1).bytesDone, progress.at(-1).bytesTotal);
    assert.ok(progress.every((p, i) => !i || p.bytesDone >= progress[i - 1].bytesDone));
  });
}

test("selecting a model refuses missing, duplicate, wrongly sized or ambiguous sidecars before reading contents", () => {
  const f = folder(false);
  assert.throws(() => f.select(f.files.slice(1)), /Missing a top-level/);
  assert.throws(() => f.select([...f.files, local("other.fttsq", "x")]), /more than one .fttsq/);
  assert.throws(() => f.select([...f.files, local("speech_tokenizer/model.safetensors", "x")]), /more than one codec/);
  assert.throws(() => f.select([...f.files, local("vocab.json", "x")]), /more than one vocab/);
  const noCodec = f.files.filter(file => file !== f.codec);
  assert.equal(f.select([...noCodec, local("model.safetensors", "x")]).files.codec, undefined);
  assert.throws(() => f.select([...noCodec, local("speech_tokenizer/model.safetensors", "bad")]), /codec size/);
  assert.throws(() => f.select(f.files.map(file => file.name === "merges.txt" ? local("merges.txt", "x".repeat(10000)) : file)), /Unexpected size/);
  assert.throws(() => f.select([...f.files, { name: "a", webkitRelativePath: "another/a", size: 1 }]), /one model folder/);
});

test("artifact-only selection requires an embedded decoder before preparing a load", async () => {
  const f = folder(false);
  const noCodec = f.files.filter(file => file !== f.codec);
  await assert.rejects(readLocalModel(f.select(noCodec), new AbortController().signal), /Missing speech_tokenizer/);
});

for (const keepSidecar of [false, true]) {
  test("combined artifact uses its decoder without " + (keepSidecar ? "rehashing an unused sidecar" : "a raw checkpoint"), async () => {
    const f = folder(false);
    const directory = new TextEncoder().encode(JSON.stringify({ sections: [{ name: "decoder", access_class: "HOT_CODEC_DECODER" }] }));
    const bytes = new Uint8Array(20 + directory.length + 4);
    bytes.set(f.head.subarray(0, 20));
    new DataView(bytes.buffer).setBigUint64(12, BigInt(directory.length), true);
    bytes.set(directory, 20);
    const model = local("combined.fttsq", bytes);
    const files = [model, ...f.files.filter(file => file !== f.model && (keepSidecar || file !== f.codec))];
    f.codec.slice = () => assert.fail("an unused codec sidecar must not be read");
    const result = await readLocalModel(f.select(files), new AbortController().signal);
    assert.equal(result.fttsq.file, model);
    assert.equal(result.codec, undefined);
    assert.equal(result.vocab, '{"é":42}');
  });
}

test("corruption, unsupported artifacts and cancellation stop preparation before hydration", async () => {
  const f = folder(false), signal = new AbortController().signal;
  for (const change of [bytes => { bytes[0] = 0; }, bytes => { bytes[8] = 2; }, bytes => { bytes[12] = 200; }]) {
    const bytes = f.head.slice(); change(bytes);
    await assert.rejects(readLocalModel(f.select([local("bad.fttsq", bytes), ...f.files.slice(1)]), signal), /header|version|directory/);
  }
  for (const key of ["codec", "merges"]) {
    const selection = f.select();
    selection.pins[key] = { ...selection.pins[key], sha256: "0".repeat(64) };
    await assert.rejects(readLocalModel(selection, signal), /SHA-256 mismatch/);
  }
  const large = folder(true), stop = new AbortController(), events = [];
  await assert.rejects(readLocalModel(large.select(), stop.signal, event => {
    events.push(event); if (event.asset === large.codec.name && event.bytesDone > 1024) stop.abort();
  }), { name: "AbortError" });
  assert.ok(events.at(-1).bytesDone < events.at(-1).bytesTotal);
});

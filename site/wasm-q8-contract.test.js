// Exercise staged cold-embedding admission in the shipped Wasm modules without allocating
// a model. The hot prefix deliberately lacks talker weights: reaching talker hydration
// proves that the Rust reader and the staged cold-embedding check accepted its directory.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { test } from "node:test";

function coldArtifact(dtype, groups, { codec = false, codecFirst = false, retainedTail = false } = {}) {
  const rows = 151936;
  const width = 2048;
  const cold = "talker.model.text_embedding.weight";
  const hot = Buffer.alloc(4);
  const decoder = Buffer.from([0, 0, 0, 128, 1, 0, 0, 0, 1, 0, 128, 63]);
  const hotStart = 4096 + (codecFirst ? decoder.length : 0);
  const coldStart = hotStart + hot.length;
  const values = rows * width * (dtype === "bf16" ? 2 : 1);
  const scaleBytes = groups * rows * 4;
  const section = "text";
  const weight = { name: cold, section, dtype, shape: [rows, width], offset: 0, length: values };
  const tensors = [weight];
  if (dtype === "q8") {
    weight.scales = cold + ".scales";
    tensors.push({ name: weight.scales, section, dtype: "f32",
      shape: groups === 1 ? [rows] : [rows, groups], offset: values, length: scaleBytes });
  }
  const directory = {
    format_version: 1,
    model_family: "qwen3-tts",
    source_sha256: "0".repeat(64),
    license_notice: "Apache-2.0",
    model_config: {},
    quantization_manifest: {},
    sections: [
      { name: "hot", access_class: "HOT_RECURRENT_TALKER", offset: hotStart, length: hot.length,
        sha256: createHash("sha256").update(hot).digest("hex") },
      { name: section, access_class: "COLD_TEXT_EMBEDDING", offset: coldStart, length: values + scaleBytes,
        sha256: "0".repeat(64) },
    ],
    tensors,
  };
  let fullBytes = coldStart + values + scaleBytes;
  if (codec) {
    directory.sections.push({ name: "decoder", access_class: "HOT_CODEC_DECODER",
      offset: codecFirst ? 4096 : fullBytes, length: decoder.length,
      sha256: createHash("sha256").update(decoder).digest("hex") });
    tensors.push({ name: "decoder.fixture", section: "decoder", dtype: "f32",
      shape: [3], offset: 0, length: decoder.length });
    if (!codecFirst) fullBytes += decoder.length;
    directory.sections.push({ name: "encoder", access_class: "ENROLLMENT_CODEC_ENCODER",
      offset: fullBytes, length: 4, sha256: "0".repeat(64) });
    fullBytes += 4;
  }
  if (retainedTail) {
    directory.sections.push({ name: "late-hot", access_class: "HOT_RECURRENT_TALKER",
      offset: fullBytes, length: 4, sha256: "0".repeat(64) });
    fullBytes += 4;
  }
  directory.sections.sort((a, b) => a.offset - b.offset);
  const prefix = Buffer.alloc(coldStart);
  prefix.write("FTTSQ", 0, "ascii");
  prefix.writeUInt32LE(1, 8);
  const json = Buffer.from(JSON.stringify(directory));
  assert.ok(20 + json.length <= 4096, "fixture directory fits before the first section");
  prefix.writeBigUInt64LE(BigInt(json.length), 12);
  json.copy(prefix, 20);
  hot.copy(prefix, hotStart);
  if (codecFirst) decoder.copy(prefix, 4096);
  return { prefix, fullBytes };
}

function stageColdEmbedding(bindings, dtype, groups, { bundled = false, cut = 0, ...layout } = {}) {
  const { prefix, fullBytes } = coldArtifact(dtype, groups, layout);
  const staging = new bindings.ModelStaging();
  try {
    const reserve = bundled ? "reserve_fttsq_bundle_prefix" : "reserve_fttsq_hot_prefix";
    staging[reserve](prefix.length - cut, BigInt(fullBytes));
    staging.push_fttsq(prefix.subarray(0, prefix.length - cut));
    staging.finish_artifact();
  } finally {
    staging.free();
  }
}

for (const variant of ["pkg", "pkg-serial"]) {
  test(`${variant} validates exact bundled prefixes and staged codec tensors`, async () => {
    const directory = new URL(`./${variant}/`, import.meta.url);
    const bindings = await import(new URL("ftts_wasm.js", directory));
    const bytes = await readFile(new URL("ftts_wasm_bg.wasm", directory));
    const wasm = bindings.initSync({ module: new WebAssembly.Module(bytes) });
    assert.equal(typeof bindings.ModelStaging.prototype.reserve_fttsq_bundle_prefix, "function",
      "rebuild stale bundle-staging glue");
    assert.equal(typeof wasm.modelstaging_reserve_fttsq_bundle_prefix, "function",
      "rebuild the stale bundle-staging binary");
    for (const [dtype, groups] of [["bf16", 0], ["q8", 1], ["q8", 32]]) {
      assert.throws(() => stageColdEmbedding(bindings, dtype, groups), /talker hydration failed/);
      assert.throws(() => stageColdEmbedding(bindings, dtype, groups, { bundled: true, codec: true }),
        /talker hydration failed/);
    }
    assert.throws(() => stageColdEmbedding(bindings, "q8", 3), /invalid Q8 scale table shape/);
    assert.throws(() => stageColdEmbedding(bindings, "bf16", 0, { codec: true }),
      /embedded codec requires bundled-prefix staging/);
    assert.throws(() => stageColdEmbedding(bindings, "bf16", 0, { bundled: true }),
      /combined artifact has no codec decoder/);
    assert.throws(() => stageColdEmbedding(bindings, "bf16", 0,
      { bundled: true, codec: true, codecFirst: true }), /layout does not permit eliding/);
    assert.throws(() => stageColdEmbedding(bindings, "bf16", 0,
      { bundled: true, codec: true, retainedTail: true }), /layout does not permit eliding/);
    assert.throws(() => stageColdEmbedding(bindings, "bf16", 0,
      { bundled: true, codec: true, cut: 1 }), /prefix splits section/);

    const reserved = new bindings.ModelStaging();
    try {
      const { prefix, fullBytes } = coldArtifact("bf16", 0);
      reserved.reserve_fttsq_hot_prefix(prefix.length, BigInt(fullBytes));
      assert.throws(() => reserved.reserve_fttsq_bundle_prefix(prefix.length, BigInt(fullBytes)),
        /artifact reservation rejected/);
      reserved.push_fttsq(prefix);
      assert.throws(() => reserved.finish_artifact(), /talker hydration failed/,
        "a refused second reservation cannot change the first reservation's mode");
    } finally { reserved.free(); }

    const staging = new bindings.ModelStaging();
    try {
      const finite = Buffer.alloc(16);
      [0x80000000, 1, 0x3f800001, 0xc0500000].forEach((bits, i) => finite.writeUInt32LE(bits, i * 4));
      staging.push_codec_tensor("decoder.fixture", finite);
      assert.equal(staging.filled(), finite.length);
      assert.throws(() => staging.push_codec_tensor("decoder.fixture", finite), /already staged/);
      for (const bits of [0x7f800000, 0xff800000, 0x7fc00001]) {
        const invalid = Buffer.alloc(4);
        invalid.writeUInt32LE(bits);
        assert.throws(() => staging.push_codec_tensor("decoder.invalid", invalid), /non-finite value/);
      }
      assert.throws(() => staging.push_codec_tensor("decoder.partial", finite.subarray(0, 3)),
        /decoder\.partial/);
      assert.equal(staging.filled(), finite.length, "rejected tensors do not advance staging");
      assert.throws(() => staging.finish_codec(), /codec.*(incomplete|invalid|tensor|hydration)/i,
        "an incomplete tensor stream never publishes a codec");
    } finally { staging.free(); }
    const declarations = await readFile(new URL("ftts_wasm.d.ts", directory), "utf8");
    assert.match(declarations, /reserve_fttsq_bundle_prefix\(hot_bytes: number, full_bytes: bigint\): void/);
  });
}

// Exercise staged cold-embedding admission in the shipped Wasm modules without allocating
// a model. The hot prefix deliberately lacks talker weights: reaching talker hydration
// proves that the Rust reader and the staged cold-embedding check accepted its directory.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { test } from "node:test";

function stageColdEmbedding(bindings, dtype, groups) {
  const rows = 151936;
  const width = 2048;
  const cold = "talker.model.text_embedding.weight";
  const hot = Buffer.alloc(4);
  const hotStart = 4096;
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
  const prefix = Buffer.alloc(coldStart);
  prefix.write("FTTSQ", 0, "ascii");
  prefix.writeUInt32LE(1, 8);
  const json = Buffer.from(JSON.stringify(directory));
  prefix.writeBigUInt64LE(BigInt(json.length), 12);
  json.copy(prefix, 20);
  hot.copy(prefix, hotStart);
  const staging = new bindings.ModelStaging();
  try {
    staging.reserve_fttsq_hot_prefix(coldStart, BigInt(coldStart + values + scaleBytes));
    staging.push_fttsq(prefix);
    staging.finish_artifact();
  } finally {
    staging.free();
  }
}

for (const variant of ["pkg-serial"]) {
  test(`${variant} admits BF16 and both converter Q8 scale layouts`, async () => {
    const directory = new URL(`./${variant}/`, import.meta.url);
    const bindings = await import(new URL("ftts_wasm.js", directory));
    const bytes = await readFile(new URL("ftts_wasm_bg.wasm", directory));
    bindings.initSync({ module: new WebAssembly.Module(bytes) });
    for (const [dtype, groups] of [["bf16", 0], ["q8", 1], ["q8", 32]]) {
      assert.throws(() => stageColdEmbedding(bindings, dtype, groups), /talker hydration failed/);
    }
    assert.throws(() => stageColdEmbedding(bindings, "q8", 3), /invalid Q8 scale table shape/);
  });
}

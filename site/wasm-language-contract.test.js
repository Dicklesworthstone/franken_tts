// Check the shipped binaries, not a mock: stale generated glue silently dropped
// the language argument. Run: node --test site/wasm-language-contract.test.js
// Uses local files only; no model loading, inference, audio, or network access.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { SYNTHESIS_LANGUAGES, engineSynthesisLanguages } from "./languages.js";

const expectedLanguages = SYNTHESIS_LANGUAGES.map(({ name }) => name);

for (const [variant, sharedMemory] of [["pkg", true], ["pkg-serial", false]]) {
  test(`${variant} ships the target-language Wasm contract`, async () => {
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
  });
}

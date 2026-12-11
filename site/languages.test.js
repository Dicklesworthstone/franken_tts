// Language controls and the production worker protocol, without model weights.
// Run: node site/languages.test.js
// These execute the real worker handler with fake Wasm/OPFS boundaries. They do NOT
// certify browser loading, generated Wasm, multilingual audio, or listening quality.
import { readFileSync } from "node:fs";
import * as languageApi from "./languages.js";
import { normalizeSynthesisSeed } from "./synthesis-seed.js";

async function exerciseLanguageContract(api, workerSource, coreSource) {
  let checks = 0;
  const check = (condition, message) => {
    checks += 1;
    if (!condition) throw new Error(message);
  };
  const refuses = (call, message) => {
    let rejected = false;
    try { call(); } catch { rejected = true; }
    check(rejected, message);
  };
  const names = api.SYNTHESIS_LANGUAGES.map((language) => language.name);
  const rustAll = /pub const ALL:[\s\S]*?= \[([\s\S]*?)\];/.exec(coreSource);
  check(Boolean(rustAll), "Rust must declare the canonical language roster");
  const rustNames = [...rustAll[1].matchAll(/Self::(\w+)/g)].map((match) => match[1].toLowerCase());
  check(JSON.stringify(names) === JSON.stringify(rustNames), "browser and Rust language rosters differ");
  check(names.length === 11 && new Set(names).size === 11, "ten languages plus Auto");
  check(api.DEFAULT_SYNTHESIS_LANGUAGE === "english", "English remains the default");
  for (const value of [null, undefined]) {
    check(api.normalizeSynthesisLanguage(value) === "english", "omission preserves English");
  }
  for (const language of api.SYNTHESIS_LANGUAGES) {
    check(api.normalizeSynthesisLanguage(language.name) === language.name, "canonical name accepted");
    check(
      api.normalizeSynthesisLanguage(` ${language.name.toUpperCase()} `) === language.name,
      "case and whitespace agree with Rust",
    );
    if (language.alias) {
      check(api.normalizeSynthesisLanguage(language.alias.toUpperCase()) === language.name, "ISO alias accepted");
    }
  }
  for (const invalid of ["", "dutch", "en-US", {}, 17, false]) {
    refuses(() => api.normalizeSynthesisLanguage(invalid), "unsupported input must not become English");
  }
  check(JSON.stringify(api.engineSynthesisLanguages(undefined)) === '["english"]', "old bundles advertise English only");
  check(
    JSON.stringify(api.engineSynthesisLanguages(() => JSON.stringify(names))) === JSON.stringify(names),
    "new bundles advertise their real choices",
  );
  for (const invalid of ["null", "{}", "[]", '["auto"]', '["english","english"]', '["english","ja"]', '["english","dutch"]']) {
    refuses(() => api.engineSynthesisLanguages(() => invalid), "malformed capability list must fail");
  }
  refuses(() => api.requireSynthesisLanguage("auto", ["english"]), "old bundles must refuse Auto");
  check(api.requireSynthesisLanguage("en", ["english"]) === "english", "old bundles retain explicit English");

  // Load the production worker body, replacing only ES-module boundaries. The
  // injected state hook avoids hydrating 1.8 GB merely to test argument forwarding.
  const importLine = 'import { engineSynthesisLanguages, requireSynthesisLanguage } from "./languages.js?v=@SITEV@";';
  check(workerSource.split(importLine).length === 2, "one language-helper import");
  check(workerSource.split("} = await import(PKG);").length === 2, "one generated-Wasm import");
  const executable = workerSource
    .replace(importLine, "")
    .replace('import { normalizeSynthesisSeed } from "./synthesis-seed.js?v=@SITEV@";', "")
    .replace('import { CODEC_DECODER_SHAPES } from "./codec-layout.js?v=@SITEV@";', "")
    .replace("} = await import(PKG);", "} = dependencies;")
    .replaceAll("import.meta.url", '"https://worker.test/engine-worker.js"');
  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;

  async function makeWorker(advertise) {
    const replies = [];
    const calls = [];
    const counters = { tokenizations: 0, rowReads: 0 };
    const voice = new Float32Array([0.25, -0.5]);
    const fakeEngine = {
      text_row_ids() { counters.tokenizations += 1; return [7]; },
      synthesize_with_text_rows(...args) {
        calls.push(args);
        return new Float32Array([0.125]);
      },
    };
    const self = { crossOriginIsolated: false, postMessage: (reply) => replies.push(reply) };
    const navigator = {
      userAgent: "language-contract-test",
      storage: {
        async getDirectory() {
          counters.rowReads += 1;
          return {
            async getFileHandle() {
              return {
                async createSyncAccessHandle() {
                  return { getSize: () => 32, read: (view) => view.length, close() {} };
                },
              };
            },
          };
        },
      },
    };
    const dependencies = {
      default: async () => ({ memory: { buffer: new ArrayBuffer(8) } }),
      presets: () => "[]",
      preset_vector: () => voice,
      int8_route: () => "test",
      synthesis_languages: advertise,
    };
    const evaluate = new AsyncFunction(
      "dependencies", "self", "navigator", "WebAssembly", "fetch", "URL", "performance", "console",
      "engineSynthesisLanguages", "requireSynthesisLanguage", "normalizeSynthesisSeed",
      executable + `
return {
  setEngine(value) {
    engine = value;
    coldLayout = { asset: "test.fttsq", rowBase: 0, rowBytes: 4, rowCount: 8 };
  },
  request(data) { self.onmessage({ data }); return queue; }
};`,
    );
    const worker = await evaluate(
      dependencies, self, navigator,
      { compileStreaming: async () => ({}) }, async () => ({}),
      class { constructor(value) { this.href = value; } },
      { now: () => 1 }, { error() {} },
      api.engineSynthesisLanguages, api.requireSynthesisLanguage, normalizeSynthesisSeed,
    );
    await worker.request({ type: "init", requestId: 1 });
    worker.setEngine(fakeEngine);
    return { worker, calls, counters, voice, replies };
  }

  const current = await makeWorker(() => JSON.stringify(names));
  const hello = current.replies.find((reply) => reply.type === "init");
  check(hello.ok && JSON.stringify(hello.languages) === JSON.stringify(names), "worker advertises its Wasm capabilities");
  // Queue all requests without waiting. The real inbox must preserve each request's
  // choice across the asynchronous cold-row read and the next queued utterance.
  await Promise.all(names.map((language, index) => current.worker.request({
    type: "synthesize", requestId: index + 10, text: "test", language,
    seed: 42, packetFrames: 2, voiceVector: current.voice,
  })));
  check(current.calls.length === names.length, "every supported language reaches synthesis");
  for (let index = 0; index < names.length; index += 1) {
    const args = current.calls[index];
    check(args[6] === names[index], "request language reaches the seventh Wasm argument");
    check(args[1] === current.voice && args[2] === 42n && args[5] === 2, "voice, seed and packet size remain intact");
    const reply = current.replies.find((entry) => entry.requestId === index + 10 && entry.type === "synthesize");
    check(reply.ok && reply.language === names[index], "success reports the effective language");
  }
  await current.worker.request({ type: "synthesize", requestId: 30, text: "default" });
  check(current.calls.at(-1)[6] === "english", "omitted request language preserves English");
  await current.worker.request({ type: "synthesize", requestId: 31, text: "alias", language: " JA " });
  check(current.calls.at(-1)[6] === "japanese", "worker canonicalizes ISO aliases");
  const before = { ...current.counters };
  for (const [index, language] of ["", "dutch", "en-US", {}].entries()) {
    await current.worker.request({ type: "synthesize", requestId: 40 + index, text: "invalid", language });
    const reply = current.replies.find((entry) => entry.type === "synthesize" && entry.requestId === 40 + index);
    check(reply.ok === false && reply.error.includes("Unsupported speech language"), "worker refuses invalid request");
  }
  check(JSON.stringify(current.counters) === JSON.stringify(before), "refusals precede tokenization and OPFS");

  for (const [index, seed] of ["9007199254740993", "18446744073709551615"].entries()) {
    await current.worker.request({ type: "synthesize", requestId: 60 + index, text: "exact seed", seed });
    check(current.calls.at(-1)[2] === BigInt(seed), "all 64 seed bits reach buffered Wasm synthesis");
    check(current.replies.at(-1).ok === true, "the full u64 range remains usable");
  }
  const beforeSeeds = { ...current.counters };
  for (const [index, seed] of ["-1", "12oops", "1e3", "18446744073709551616", 9007199254740992].entries()) {
    await current.worker.request({ type: "synthesize", requestId: 70 + index, text: "invalid seed", seed });
    check(current.replies.at(-1).ok === false && current.replies.at(-1).error.includes("Seed must"),
      "worker rejects invalid or already-rounded seeds instead of silently changing them");
  }
  check(JSON.stringify(current.counters) === JSON.stringify(beforeSeeds), "invalid seeds precede tokenization and OPFS");
  await current.worker.request({ type: "synthesize", requestId: 80, text: "after invalid seeds", seed: "0" });
  check(current.replies.at(-1).ok === true && current.calls.at(-1)[2] === 0n,
    "invalid seeds do not poison the worker inbox");

  const old = await makeWorker(undefined);
  const oldHello = old.replies.find((reply) => reply.type === "init");
  check(oldHello.ok && JSON.stringify(oldHello.languages) === '["english"]', "stale glue is recognized");
  for (const language of ["auto", "japanese"]) {
    await old.worker.request({ type: "synthesize", requestId: 2, text: "unsupported", language });
    const reply = old.replies.at(-1);
    check(reply.ok === false && reply.error.includes("cannot synthesize"), "stale glue must not silently drop language");
  }
  check(old.calls.length === 0 && old.counters.rowReads === 0, "unsupported choices never load rows or synthesize");
  await old.worker.request({ type: "synthesize", requestId: 3, text: "English still works" });
  check(old.calls.length === 1 && old.calls[0][6] === "english", "stale glue still accepts the original English path");
  check(old.replies.at(-1).ok === true, "a refused request does not poison the worker inbox");
  return checks;
}

const checked = await exerciseLanguageContract(
  languageApi,
  readFileSync(new URL("./engine-worker.js", import.meta.url), "utf8"),
  readFileSync(new URL("../crates/ftts-core/src/language.rs", import.meta.url), "utf8"),
);
console.log(`ok: ${checked} language and worker-protocol assertions (no model/audio certification)`);

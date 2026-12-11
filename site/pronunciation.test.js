import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { preparePronunciation } from "./pronunciation.js";
import { preparePassageScript } from "./passage-script.js";
import { normalizeSynthesisSeed } from "./synthesis-seed.js";

const fixtures = JSON.parse(readFileSync(new URL(
  "../crates/ftts-model-qwen/tests/fixtures/pronunciation.json", import.meta.url), "utf8"));

test("browser pronunciation matches native fixtures before the browser tokenizer runs", () => {
  for (const [source, rules, expected] of fixtures) {
    const result = preparePronunciation(source, rules.map(pair => pair.join("=")).join("\n"), 600);
    assert.equal(result.text, expected, source);
  }
});

test("empty dictionaries preserve the original input and explicit rules disclose exactly what matched", () => {
  const original = "Cafe\u0301 GPU gpu GPUs";
  assert.deepEqual(preparePronunciation(original, "\n \r\n", 600), { text: original, matches: [] });
  assert.equal(preparePronunciation(original, "absent=unused", 600).text, original);
  const result = preparePronunciation(original, "unused=private name\r\nGPU=gee pee you\nCafe\u0301=coffee", 600);
  assert.equal(result.text, "coffee gee pee you gpu gee pee yous");
  assert.deepEqual(result.matches.map(({ line, count }) => [line, count]), [["GPU=gee pee you", 2], ["Cafe\u0301=coffee", 1]]);
});

test("malformed dictionaries and oversized utterances fail before model work", () => {
  for (const invalid of ["missing separator", "=spoken", "surface=  ", " =spoken"]) {
    assert.throws(() => preparePronunciation("x", invalid, 600), /line 1/);
  }
  assert.throws(() => preparePronunciation("é", "é=x\ne\u0301=y", 600), /line 2 repeats/);
  assert.equal(preparePronunciation("X", "X=" + "é".repeat(512), 600).text.length, 512);
  assert.throws(() => preparePronunciation("X", "X=" + "é".repeat(513), 600), /1,024 UTF-8/);
  assert.throws(() => preparePronunciation("X", "🙂".repeat(257) + "=x", 600), /1,024 UTF-8/);
  const rules = Array.from({ length: 64 }, (_, n) => "w" + n + "=word").join("\n");
  assert.equal(preparePronunciation("w63", rules, 600).text, "word");
  assert.throws(() => preparePronunciation("x", rules + "\nmore=rules", 600), /64 pronunciation/);
  assert.throws(() => preparePronunciation("x", " ".repeat(131201), 600), /too large/);
  assert.throws(() => preparePronunciation("Too long", "", 2), /up to 2/);
  assert.throws(() => preparePronunciation("zxz", "x=three", 6), /exceeds 6/);
  assert.equal(preparePronunciation("zxz", "x=three", 7).text, "zthreez");
});

test("shared pronunciations reproduce speech, omit unused names, and reject malformed settings atomically", async () => {
  const app = readFileSync(new URL("./app.js", import.meta.url), "utf8");
  const boot = app.slice(app.indexOf("async function boot()"), app.indexOf("/// True on devices"));
  const handlers = app.slice(app.indexOf("function base64UrlEncode("), app.indexOf('ui.clearCache.addEventListener("click"'));
  const ui = {
    voice: { value: "matt" }, text: { value: "GPU is fast.", maxLength: 600 }, language: { value: "english" },
    seed: { value: "18446744073709551615" }, readSections: { checked: false }, readingFormat: { value: "text" }, pronunciationEditor: {}, synthStatus: {}, dlStatus: {},
    share: { addEventListener() {} }, pronunciations: { value: "GPU=gee pee you\nprivate name=unused secret" },
  };
  const location = { origin: "https://example.test", pathname: "/playground", hash: "" };
  const errors = [];
  const castBindings = new Map();
  const api = new Function("ui", "location", "preparePronunciation", "preparePassageScript", "normalizeSynthesisSeed", "castBindings", "showError",
    "let activeLocalModel = null, sharedLocalSource = false; const READING_TEXT_LIMIT = 6000, normalizeSynthesisLanguage = l => l ?? 'english', updateReadingLimit = () => {}, updateVoiceCharacter = () => {};\n" +
    handlers + boot + "\nconst reportPreviousCrash = () => null, clearStage = () => {}, initializeWorker = () => { throw Error('unexpected standard model initialization'); };" +
    "\nreturn { buildShareUrl, applySharedFragment, boot, setLocal: model => { activeLocalModel = model; } };")(ui, location, preparePronunciation, preparePassageScript, normalizeSynthesisSeed, castBindings, e => errors.push(e));
  const url = new URL(api.buildShareUrl());
  assert.ok(url.hash.startsWith("#v=1&"));
  assert.equal(new URLSearchParams(url.hash.slice(1)).get("pron"), "GPU=gee pee you");
  assert.equal(new URLSearchParams(url.hash.slice(1)).get("s"), "18446744073709551615");
  assert.doesNotMatch(decodeURIComponent(url.hash), /private|unused|secret/);
  ui.text.value = "edited";
  ui.pronunciations.value = "";
  ui.seed.value = "3";
  location.hash = url.hash;
  api.applySharedFragment();
  assert.deepEqual(errors, []);
  assert.equal(ui.text.value, "GPU is fast.");
  assert.equal(ui.seed.value, "18446744073709551615", "share links retain all 64 seed bits");
  assert.equal(preparePronunciation(ui.text.value, ui.pronunciations.value, 600).text, "gee pee you is fast.");
  assert.ok(ui.pronunciationEditor.open);
  location.hash = "#v=1&t=WA&pron=bad";
  api.applySharedFragment();
  assert.match(errors[0], /Cannot load.*line 1/);
  assert.equal(ui.text.value, "GPU is fast.");
  assert.equal(ui.pronunciations.value, "GPU=gee pee you");
  for (const seed of ["18446744073709551616", "-1", "2e3", "17oops"]) {
    location.hash = "#v=1&t=WA&voice=aria&lang=french&read=1&s=" + seed;
    api.applySharedFragment();
    assert.match(errors.at(-1), /Cannot load.*Seed must/);
    assert.equal(ui.text.value, "GPU is fast.");
    assert.equal(ui.seed.value, "18446744073709551615");
    assert.equal(ui.voice.value, "matt");
    assert.equal(ui.language.value, "english");
    assert.equal(ui.readSections.checked, false);
  }
  location.hash = "#v=1&t=V1NBTA";
  api.applySharedFragment();
  assert.equal(ui.pronunciations.value, "");
  assert.equal(ui.text.value, "WSAL");
  assert.equal(ui.seed.value, "0", "older links with no seed retain the default");

  const script = '{"text":"Bonjour GPU.","language":"fr","voice":"aria"}\n{"text":"GPU is fast."}';
  ui.text.value = script;
  ui.readSections.checked = true;
  ui.readingFormat.value = "jsonl";
  ui.pronunciations.value = "GPU=gee pee you\nlanguage=private unused name";
  const shared = new URL(api.buildShareUrl());
  assert.doesNotMatch(decodeURIComponent(shared.hash), /private|unused/);
  ui.text.value = "reset";
  ui.readSections.checked = false;
  ui.readingFormat.value = "text";
  location.hash = shared.hash;
  api.applySharedFragment();
  assert.equal(ui.readingFormat.value, "jsonl");
  assert.ok(ui.readSections.checked);
  assert.equal(ui.text.value, script);
  assert.deepEqual(preparePassageScript(ui.text.value, ui.pronunciations.value, ui.language.value).sections, [
    { text: "Bonjour gee pee you.", language: "french", voice: "aria" },
    { text: "gee pee you is fast.", language: "english" },
  ]);
  ui.text.value = '{"text":"First.","voice":"aria"}\n{"text":"Second.","voice":"leo"}';
  ui.voice.value = "__cloned__";
  const presetCast = new URLSearchParams(new URL(api.buildShareUrl()).hash.slice(1));
  assert.equal(presetCast.get("voice"), "matt");
  assert.equal(presetCast.has("vec"), false);
  assert.equal(presetCast.has("name"), false);
  castBindings.set("aria", "private-local-id");
  assert.throws(() => api.buildShareUrl(), /local cast/);
  castBindings.clear();
  castBindings.set("unused-role", "another-private-id");
  assert.doesNotMatch(api.buildShareUrl(), /private-id|unused-role/);
  ui.text.value = script;
  ui.voice.value = "matt";
  location.hash = shared.hash.replace("read=1", "read=0");
  api.applySharedFragment();
  assert.match(errors.at(-1), /Unsupported shared reading format/);
  assert.equal(ui.text.value, script);

  api.setLocal({ name: "private-work-project.fttsq" });
  const localLink = new URL(api.buildShareUrl());
  assert.equal(new URLSearchParams(localLink.hash.slice(1)).get("model"), "local");
  assert.doesNotMatch(localLink.href, /private-work-project/);
  api.setLocal(null);
  location.hash = localLink.hash;
  api.applySharedFragment();
  await api.boot();
  assert.match(ui.dlStatus.textContent, /matching local model folder/);
  assert.match(ui.synthStatus.textContent, /same local model/);
  assert.equal(new URLSearchParams(new URL(api.buildShareUrl()).hash.slice(1)).get("model"), "local",
    "forwarding before choosing files retains the local-source hint");
});

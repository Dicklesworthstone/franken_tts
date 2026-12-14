// Run the production page handlers with real project preparation. Only browser
// I/O and the model-free worker boundary are substituted; no model is loaded.
import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { exportReadingProject, readReadingProject, parseReadingProject } from "./reading-project.js";
import { encodeSpeakerVector, PRESETS } from "./voices.js";
import { loadPassageVoices, preparePassageScript } from "./passage-script.js";

const app = readFileSync(new URL("./app.js", import.meta.url), "utf8");
function section(start, end) {
  const from = app.indexOf(start), to = app.indexOf(end, from);
  assert.ok(from >= 0 && to > from, "production page section still exists");
  return app.slice(from, to);
}
const vector = value => new Float32Array(1024).fill(value);
const encoded = bytes => Buffer.from(bytes).toString("base64");
const manifest = overrides => ({
  schema: "franken-tts-reading", version: 1, format: "text", text: "A new reading.",
  pronunciations: "", language: "english", seed: "42", modelSource: "standard",
  defaultVoice: { preset: "matt" }, cast: {}, voices: [], ...overrides,
});
function mixedProject() {
  return manifest({
    format: "jsonl", modelSource: "local", seed: "18446744073709551615",
    text: '{"text":"GPU speaks.","voice":"Narrator","language":"en"}\n{"text":"Bonjour.","voice":"aria","language":"fr"}\n{"text":"Shared default."}\n{"text":"Legacy replies.","voice":"Guest"}',
    pronunciations: "GPU=gee pee you",
    defaultVoice: { recipe: "v0" }, cast: { Narrator: "v0", Guest: "v1" },
    voices: [
      { id: "v0", name: "Ada", format: "ftvoice", data: encoded(Uint8Array.of(7)) },
      { id: "v1", name: "Legacy", format: "spk", data: encoded(encodeSpeakerVector(vector(-0.5))) },
    ],
  });
}
const projectFile = value => new Blob([JSON.stringify(value)]);
function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

function element() {
  const listeners = new Map(), classes = new Set();
  return {
    value: "", textContent: "", checked: false, disabled: false, files: [], options: [], children: [], clicks: 0,
    classList: {
      toggle(name, enabled) { if (enabled) classes.add(name); else classes.delete(name); },
      contains(name) { return classes.has(name); },
    },
    addEventListener(name, listener) {
      if (!listeners.has(name)) listeners.set(name, []);
      listeners.get(name).push(listener);
    },
    emit(name) { return Promise.all((listeners.get(name) ?? []).map(listener => listener({ target: this }))); },
    click() { this.clicks++; return this.emit("click"); },
    replaceChildren(...children) { this.children = children; this.options = children; },
    appendChild(child) { this.children.push(child); this.options = this.children; },
    setAttribute() {},
  };
}

function page({ list, convert, inspect, initial = {} } = {}) {
  const ui = new Proxy({}, { get(target, key) { return target[key] ??= element(); } });
  const oldVoice = { name: "Existing voice", vector: vector(0.125), pack: Uint8Array.of(2), usesReference: true };
  const context = {
    errors: [], calls: [], conversions: [], downloads: [], blobs: new Map(), revoked: [], timers: [],
    libraryReads: 0, libraryWrites: [], initializations: 0, previewStops: 0,
    oldVoice, cast: initial.cast ?? [["OldRole", "old-project"]],
    sessionVoices: initial.sessionVoices ?? [["old-project", oldVoice]],
    list: list ?? (() => { throw new Error("The saved library must not be opened."); }),
    convert: convert ?? (async bytes => ({ voicePack: bytes.slice().buffer })),
    inspect: inspect ?? (async () => ({ vector: vector(0.25).buffer, usesReference: true })),
  };
  Object.assign(ui.text, { value: initial.text ?? "Existing reading." });
  ui.readingFormat.value = initial.format ?? "text";
  ui.readSections.checked = true;
  ui.pronunciations.value = "";
  ui.language.value = "english";
  ui.seed.value = "7";
  ui.voice.value = initial.voice ?? "__cloned__";
  ui.voice.options = ["matt", "aria", "__cloned__"].map(value => ({ value, disabled: false }));
  ui.cloneName.value = oldVoice.name;
  ui.cloneConsent.checked = true;
  const windowEvents = element();
  const document = {
    createElement(tag) {
      const node = element();
      if (tag === "a") node.click = () => context.downloads.push({ href: node.href, filename: node.download });
      return node;
    },
  };
  const urls = {
    createObjectURL(blob) { const id = "blob:reading-" + context.blobs.size; context.blobs.set(id, blob); return id; },
    revokeObjectURL(url) { context.revoked.push(url); },
  };
  const setup = new Function("ui", "ctx", "document", "window", "URL", "setTimeout",
    "exportReadingProject", "readReadingProject", "PRESETS", [
      'let engineReady = true, engineStreaming = true, engineBusy = false, modelLoading = false, cacheClearing = false;',
      'let recordingState = "idle", voiceLibraryBusy = false, voiceExportBusy = false, voiceSelectionRevision = 0;',
      'let activeSavedVoiceId = null, clonedVector = ctx.oldVoice.vector, clonedPack = ctx.oldVoice.pack;',
      'let clonedUsesReference = true, clonedName = ctx.oldVoice.name, clonedPreview = null, activePreview = null;',
      'let localCandidate = null, activeLocalModel = null, sharedLocalSource = false, modelLoadCancelled = false;',
      'let unfinishedReading = { from: { sections: 1 } };',
      'const castBindings = new Map(ctx.cast), sessionProjectVoices = new Map(ctx.sessionVoices);',
      'let savedCastVoiceNames = new Map([["saved-voice", "Library voice"]]), castVoiceNames = new Map();',
      'const RECORDING_NEEDS_MODEL = "Load the model before recording your voice.";',
      'const voiceLibrary = { list() { ctx.libraryReads++; return ctx.list(); } };',
      'function rememberSavedSelection(id) { ctx.libraryWrites.push(id); }',
      'function clearError() { ctx.errors.length = 0; }',
      'function showError(error) { ctx.errors.push(error); }',
      'function stopPreview() { ctx.previewStops++; }',
      'function updateSavedVoiceControls() {}',
      'function updatePreviewControl() {}',
      'function updatePronunciationPreview() {}',
      'function updateReadingLimit() {}',
      'async function initializeWorker() { ctx.initializations++; }',
      'async function call(action, payload) { ctx.calls.push({ action, payload }); return ctx.inspect(payload.voicePack); }',
      'async function exportVoiceProfile(bytes, profile, options) { ctx.conversions.push({ bytes: bytes.slice(), profile }); return ctx.convert(bytes, profile, options); }',
      section("function engineOccupied()", "\nupdateEngineControls();"),
      section("function updateVoiceCharacter()", "function updateSavedVoiceControls()"),
      section("function renderCastVoiceChoices()", 'ui.castAssign.addEventListener("click"'),
      section("// Reading projects are explicit files", "\nboot().catch("),
      'updateEngineControls();',
      'return {',
      '  state: () => ({ text: ui.text.value, format: ui.readingFormat.value, language: ui.language.value, seed: ui.seed.value,',
      '    pronunciations: ui.pronunciations.value, selection: ui.voice.value, name: clonedName, vector: clonedVector, pack: clonedPack,',
      '    usesReference: clonedUsesReference, cast: new Map(castBindings), voices: new Map(sessionProjectVoices),',
      '    sharedLocalSource, unfinishedReading }),',
      '  occupied: engineOccupied, chooseVoice: selectClonedVoice,',
      '  setBusy(value) { engineBusy = value; updateEngineControls(); },',
      '};',
    ].join("\n"));
  const api = setup(ui, context, document, windowEvents, urls,
    callback => context.timers.push(callback), exportReadingProject, readReadingProject, PRESETS);
  return {
    ...api, ui, context, windowEvents,
    import(file) { ui.readingProjectFile.files = [file]; return ui.readingProjectFile.emit("change"); },
    export() { return ui.exportReadingProject.emit("click"); },
  };
}

test("the page atomically opens a complete ICL cast for immediate existing reading preflight without saving voices", async () => {
  const fixture = page(), project = mixedProject();
  await fixture.import(projectFile(project));
  const state = fixture.state(), ctx = fixture.context;
  assert.equal(state.text, project.text);
  assert.equal(state.format, "jsonl");
  assert.equal(fixture.ui.readSections.checked, true);
  assert.equal(state.pronunciations, project.pronunciations);
  assert.equal(state.seed, project.seed);
  assert.equal(state.language, "english");
  assert.equal(state.sharedLocalSource, true);
  assert.equal(state.selection, "__cloned__");
  assert.equal(state.name, "Ada");
  assert.equal(state.usesReference, true);
  assert.equal(state.unfinishedReading, null);
  assert.deepEqual(state.pack, Uint8Array.of(7));
  assert.equal(state.voices.size, 2);
  assert.equal(state.cast.size, 2);
  assert.equal(state.voices.get(state.cast.get("Narrator")).vector, state.vector);
  assert.equal(state.voices.get(state.cast.get("Narrator")).pack, state.pack);
  assert.deepEqual(ctx.libraryWrites, []);
  assert.equal(ctx.libraryReads, 0);
  assert.equal(ctx.initializations, 1);
  assert.deepEqual(ctx.calls.map(call => call.action), ["inspectVoice"]);
  assert.deepEqual(ctx.conversions.map(item => item.profile), ["private"]);
  assert.ok(fixture.ui.castVoice.options.some(option => option.textContent === "Ada · project"));
  assert.match(fixture.ui.readingProjectStatus.textContent, /matching local model folder/);
  assert.equal(fixture.occupied(), false);
  const script = preparePassageScript(state.text, state.pronunciations, state.language, undefined, state.cast);
  const admitted = [];
  const recipes = await loadPassageVoices(script.sections, { list: ctx.list }, async (pack, sections) => admitted.push({ pack, sections }),
    new AbortController().signal, state.pack, state.voices);
  assert.deepEqual(admitted.map(item => item.sections), [
    [{ text: "Shared default.", language: "english" }],
    [{ text: "gee pee you speaks.", language: "english" }],
  ]);
  assert.equal(recipes.get(state.cast.get("Narrator")).voicePack, state.pack);
  assert.ok(recipes.get(state.cast.get("Guest")).voiceVector.every(value => value === -0.5));
});

test("the page re-exports a restored project with one shared private recipe and exact source settings", async () => {
  const fixture = page(), original = mixedProject();
  await fixture.import(projectFile(original));
  const before = structuredClone(fixture.state());
  await fixture.export();
  assert.equal(fixture.context.errors.length, 0);
  assert.equal(fixture.context.downloads.length, 1);
  const download = fixture.context.downloads[0];
  assert.equal(download.filename, "franken_tts.ftreading");
  const exported = parseReadingProject(await fixture.context.blobs.get(download.href).text());
  assert.deepEqual(exported, original);
  assert.deepEqual(fixture.state(), before);
  assert.equal(fixture.context.libraryReads, 0);
  assert.deepEqual(fixture.context.conversions.map(item => item.profile), ["private", "private"]);
  assert.match(fixture.ui.readingProjectStatus.textContent, /voice identity.*reference transcripts.*no source recordings/);
  fixture.context.timers.forEach(callback => callback());
  assert.deepEqual(fixture.context.revoked, [download.href]);
});

test("a corrupt later voice never replaces any part of the existing page draft or cast", async () => {
  const fixture = page(), original = structuredClone(fixture.state()), project = mixedProject();
  const corrupt = encodeSpeakerVector(vector(1));
  new DataView(corrupt.buffer).setFloat32(0, NaN, true);
  project.voices[1].data = encoded(corrupt);
  await fixture.import(projectFile(project));
  assert.deepEqual(fixture.state(), original);
  assert.equal(fixture.context.calls.length, 1, "an earlier voice was valid");
  assert.match(fixture.context.errors[0].message, /Non-finite/);
  assert.match(fixture.ui.readingProjectStatus.textContent, /unchanged/);
  assert.equal(fixture.occupied(), false);
});

test("editing during a stalled file read cancels immediately and ignores a late read failure", async () => {
  const fixture = page(), reading = deferred();
  const pending = fixture.import({ size: 20, arrayBuffer: () => reading.promise });
  assert.equal(fixture.occupied(), true);
  assert.equal(fixture.ui.speak.disabled, true);
  assert.equal(fixture.ui.loadModel.disabled, true);
  fixture.ui.text.value = "A newer user draft.";
  await fixture.ui.text.emit("input");
  await pending;
  assert.equal(fixture.occupied(), false);
  assert.equal(fixture.ui.speak.disabled, false);
  assert.equal(fixture.ui.cancelReadingProject.classList.contains("hidden"), true);
  reading.reject(new Error("late failed read"));
  await Promise.resolve();
  assert.equal(fixture.state().text, "A newer user draft.");
  assert.equal(fixture.context.errors.length, 0);
  assert.equal(fixture.context.initializations, 0);
});

test("a cancelled converter cannot replace a newer import or release its busy controls", async () => {
  const conversion = deferred(), entered = deferred(), reading = deferred();
  const fixture = page({ convert() { entered.resolve(); return conversion.promise; } });
  const oldImport = fixture.import(projectFile(mixedProject()));
  await entered.promise;
  await fixture.ui.cancelReadingProject.emit("click");
  await oldImport;
  const replacement = projectFile(manifest({ text: "The newer import." }));
  const newImport = fixture.import({ size: replacement.size, arrayBuffer: () => reading.promise });
  conversion.resolve({ voicePack: Uint8Array.of(7).buffer });
  await Promise.resolve();
  assert.equal(fixture.occupied(), true);
  assert.equal(fixture.ui.speak.disabled, true);
  assert.equal(fixture.ui.importReadingProject.disabled, true);
  reading.resolve(await replacement.arrayBuffer());
  await newImport;
  assert.equal(fixture.state().text, "The newer import.");
  assert.equal(fixture.state().selection, "matt");
  assert.equal(fixture.state().voices.size, 0);
  assert.equal(fixture.context.initializations, 0);
  assert.equal(fixture.occupied(), false);
});

test("a newer asynchronous voice selection fences an import even without a DOM change event", async () => {
  const conversion = deferred(), entered = deferred();
  const fixture = page({ convert() { entered.resolve(); return conversion.promise; } });
  const pending = fixture.import(projectFile(mixedProject()));
  await entered.promise;
  fixture.chooseVoice(vector(0.75), "Newer selected voice", { remember: false });
  conversion.resolve({ voicePack: Uint8Array.of(7).buffer });
  await pending;
  assert.equal(fixture.state().text, "Existing reading.");
  assert.equal(fixture.state().name, "Newer selected voice");
  assert.ok(fixture.state().vector.every(value => value === 0.75));
  assert.equal(fixture.state().pack, null);
  assert.equal(fixture.context.initializations, 0);
  assert.equal(fixture.context.errors.length, 0);
  assert.equal(fixture.occupied(), false);
});

test("an edit during a saved-voice lookup prevents a stale export and leaves the current draft intact", async () => {
  const lookup = deferred(), entered = deferred();
  const fixture = page({
    initial: { format: "jsonl", voice: "matt", text: '{"text":"A cast passage.","voice":"Narrator"}',
      cast: [["Narrator", "saved-voice"]], sessionVoices: [] },
    list() { entered.resolve(); return lookup.promise; },
  });
  const pending = fixture.export();
  await entered.promise;
  fixture.ui.text.value = "A different reading.";
  await fixture.ui.text.emit("input");
  await pending;
  lookup.resolve({ voices: [{ id: "saved-voice", name: "Saved", vector: vector(1), pack: null }] });
  await Promise.resolve();
  assert.equal(fixture.state().text, "A different reading.");
  assert.equal(fixture.context.downloads.length, 0);
  assert.equal(fixture.context.errors.length, 0);
  assert.equal(fixture.occupied(), false);
});

test("builtin-only project import and export need neither the voice library nor an engine", async () => {
  const fixture = page();
  await fixture.import(projectFile(manifest()));
  await fixture.export();
  assert.equal(fixture.context.downloads.length, 1);
  assert.equal(fixture.context.libraryReads, 0);
  assert.equal(fixture.context.initializations, 0);
  assert.equal(fixture.context.conversions.length, 0);
  assert.equal(fixture.context.calls.length, 0);
  assert.equal(fixture.state().voices.size, 0);
  assert.equal(fixture.state().cast.size, 0);
});

test("active synthesis and oversized input are refused before reading files or initializing the engine", async () => {
  const fixture = page();
  fixture.setBusy(true);
  await fixture.import({ size: 20, arrayBuffer() { assert.fail("must not read during synthesis"); } });
  await fixture.export();
  assert.equal(fixture.ui.importReadingProject.disabled, true);
  assert.equal(fixture.context.downloads.length, 0);
  fixture.setBusy(false);
  await fixture.import({ size: 24 * 1024 * 1024 + 1, arrayBuffer() { assert.fail("must bound before reading"); } });
  assert.equal(fixture.context.initializations, 0);
  assert.match(fixture.context.errors[0].message, /24 MiB/);
  assert.equal(fixture.state().text, "Existing reading.");
});

test("leaving the page cancels a pending import and exposes explicit project privacy controls", async () => {
  const fixture = page(), reading = deferred();
  const pending = fixture.import({ size: 20, arrayBuffer: () => reading.promise });
  await fixture.windowEvents.emit("pagehide");
  await pending;
  assert.equal(fixture.occupied(), false);
  assert.equal(fixture.state().text, "Existing reading.");
  reading.reject(new Error("late page read"));
  await Promise.resolve();
  const html = readFileSync(new URL("./index.html", import.meta.url), "utf8");
  for (const id of ["export-reading-project", "import-reading-project", "reading-project-file", "cancel-reading-project", "reading-project-status"]) {
    assert.ok(html.includes('id="' + id + '"'));
  }
  assert.match(html, /Private export: voice identity/i);
  assert.match(html, /source recordings are removed/i);
});

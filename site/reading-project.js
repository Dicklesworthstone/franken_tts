// A portable reading keeps the exact text recipe and every voice it actually
// uses. Model files, recordings, generated audio and unrelated saved voices are
// never part of an export. Native `say --document=project` reads the same v1 JSON.
import { preparePassageScript, assignCastRole, PASSAGE_SOURCE_LIMIT } from "./passage-script.js?v=@SITEV@";
import { preparePronunciation } from "./pronunciation.js?v=@SITEV@";
import { readingSections, READING_TEXT_LIMIT } from "./reading.js?v=@SITEV@";
import { normalizeSynthesisLanguage } from "./languages.js?v=@SITEV@";
import { normalizeSynthesisSeed } from "./synthesis-seed.js?v=@SITEV@";
import { PRESETS, encodeSpeakerVector, decodeSpeakerVector, MAX_VOICE_FILE_BYTES } from "./voices.js?v=@SITEV@";

export const READING_PROJECT_LIMITS = Object.freeze({
  fileBytes: 24 * 1024 * 1024,
  recipeBytes: 16 * 1024 * 1024,
  voices: 17,
  roles: 16,
  pronunciations: 131200,
});
const SCHEMA = "franken-tts-reading";
const ID = /^[A-Za-z0-9_-]{1,64}$/u;
const ROOT_FIELDS = ["schema", "version", "format", "text", "pronunciations", "language", "seed",
  "modelSource", "defaultVoice", "cast", "voices"];

function object(value, fields, label) {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error(`Invalid ${label}.`);
  if (fields && (Object.keys(value).length !== fields.length || fields.some(key => !Object.hasOwn(value, key)))) {
    throw new Error(`Unexpected or missing ${label} fields.`);
  }
  return value;
}

function unicode(value, maximum, label) {
  if (typeof value !== "string" || value.length > maximum || /\p{Surrogate}|\0/u.test(value)) {
    throw new Error(`Invalid ${label} or its length limit was exceeded.`);
  }
  return value;
}

function voiceName(value) {
  unicode(value, 80, "voice name");
  if (!value.trim() || value !== value.trim() || [...value].length > 40 || /[\u0000-\u001f\u007f]/u.test(value)) {
    throw new Error("Voice names need 1–40 characters without control characters.");
  }
  return value;
}

function voiceReference(value) {
  object(value, null, "default voice");
  if (Object.keys(value).length !== 1) throw new Error("Choose one default voice reference.");
  if (Object.hasOwn(value, "preset") && PRESETS.some(preset => preset.name === value.preset)) return;
  if (Object.hasOwn(value, "recipe") && typeof value.recipe === "string" && ID.test(value.recipe)) return;
  throw new Error("The default voice must be a built-in preset or an embedded recipe.");
}

// Reject excessive nesting and duplicate keys before JSON.parse allocates an
// object graph. Strings are scanned without a giant regular-expression match;
// embedded base64 is bounded separately before it is ever decoded.
function checkJsonStructure(source) {
  const stack = [];
  for (let pos = 0; pos < source.length; pos++) {
    const token = source[pos];
    if (token === '"') {
      const start = pos++;
      while (pos < source.length && source[pos] !== '"') {
        if (source[pos] === "\\") pos++;
        pos++;
      }
      if (pos === source.length) throw new Error("Unterminated reading project string.");
      const frame = stack.at(-1);
      if (frame?.key) {
        if (pos - start > 512 || frame.keys.size >= 32) throw new Error("Reading project metadata is too large.");
        const name = JSON.parse(source.slice(start, pos + 1));
        if (frame.keys.has(name)) throw new Error(`Duplicate reading project field: ${name}.`);
        frame.keys.add(name);
        frame.key = false;
      }
    } else if (token === "{" || token === "[") {
      if (stack.length >= 4) throw new Error("Reading project metadata is nested too deeply.");
      stack.push(token === "{" ? { key: true, keys: new Set() } : { elements: 1 });
    } else if (token === "}" || token === "]") {
      stack.pop();
    } else if (token === ",") {
      const frame = stack.at(-1);
      if (frame?.keys) frame.key = true;
      else if (frame?.elements && ++frame.elements > READING_PROJECT_LIMITS.voices) {
        throw new Error("A reading project accepts at most 17 embedded voices.");
      }
    }
  }
}

function base64Value(code) {
  if (code >= 65 && code <= 90) return code - 65;
  if (code >= 97 && code <= 122) return code - 71;
  if (code >= 48 && code <= 57) return code + 4;
  return code === 43 ? 62 : code === 47 ? 63 : -1;
}

function base64Length(text) {
  if (typeof text !== "string" || !text.length || text.length % 4 ||
      text.length > 4 * Math.ceil(READING_PROJECT_LIMITS.recipeBytes / 3)) {
    throw new Error("Invalid or oversized embedded voice data.");
  }
  const padding = text.endsWith("==") ? 2 : text.endsWith("=") ? 1 : 0;
  for (let index = 0; index < text.length - padding; index++) {
    if (base64Value(text.charCodeAt(index)) < 0) throw new Error("Embedded voices need canonical base64 data.");
  }
  const tail = base64Value(text.charCodeAt(text.length - padding - 1));
  if ((padding === 2 && (tail & 15)) || (padding === 1 && (tail & 3))) {
    throw new Error("Embedded voices need canonical base64 padding.");
  }
  return text.length / 4 * 3 - padding;
}

function encodeBase64(bytes) {
  const parts = [];
  for (let offset = 0; offset < bytes.length; offset += 0x8000) {
    parts.push(String.fromCharCode(...bytes.subarray(offset, offset + 0x8000)));
  }
  return btoa(parts.join(""));
}

function decodeBase64(text) {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < bytes.length; index++) bytes[index] = binary.charCodeAt(index);
  return bytes;
}

function prepare(document, bindings) {
  unicode(document.text, document.format === "jsonl" ? PASSAGE_SOURCE_LIMIT : READING_TEXT_LIMIT, "reading text");
  unicode(document.pronunciations, READING_PROJECT_LIMITS.pronunciations, "pronunciation dictionary");
  if (document.format === "jsonl") {
    return preparePassageScript(document.text, document.pronunciations, document.language, undefined, bindings);
  }
  if (document.format !== "text") throw new Error("Reading format must be text or jsonl.");
  const draft = preparePronunciation(document.text, document.pronunciations, READING_TEXT_LIMIT);
  readingSections(draft.text); // Enforce nonempty text and the same section budget as playback.
  return { ...draft, passages: [{ text: draft.text }] };
}

/** Parse and preflight the whole manifest before a voice decoder or converter runs. */
export function parseReadingProject(source) {
  if (typeof source !== "string" || source.length > READING_PROJECT_LIMITS.fileBytes) {
    throw new Error("Reading projects must be no larger than 24 MiB.");
  }
  checkJsonStructure(source);
  const document = object(JSON.parse(source), ROOT_FIELDS, "reading project");
  if (document.schema !== SCHEMA || document.version !== 1) throw new Error("Unsupported reading project version.");
  if (typeof document.language !== "string" || normalizeSynthesisLanguage(document.language) !== document.language) {
    throw new Error("A reading project needs a canonical speech language.");
  }
  if (typeof document.seed !== "string" || document.seed.length > 20 || normalizeSynthesisSeed(document.seed) !== document.seed) {
    throw new Error("A reading project needs a canonical unsigned 64-bit seed.");
  }
  if (document.modelSource !== "standard" && document.modelSource !== "local") throw new Error("Invalid model source hint.");
  voiceReference(document.defaultVoice);
  const bindings = new Map();
  for (const [role, id] of Object.entries(object(document.cast, null, "reading cast"))) {
    if (typeof id !== "string" || !ID.test(id)) throw new Error("Invalid cast voice identifier.");
    assignCastRole(bindings, role, id);
  }
  if (!Array.isArray(document.voices) || document.voices.length > READING_PROJECT_LIMITS.voices) {
    throw new Error("A reading project accepts at most 17 embedded voices.");
  }
  const voices = new Set();
  let bytes = 0;
  for (const voice of document.voices) {
    object(voice, ["id", "name", "format", "data"], "embedded voice");
    if (typeof voice.id !== "string" || !ID.test(voice.id) || voices.has(voice.id)) throw new Error("Invalid or duplicate voice identifier.");
    voiceName(voice.name);
    const size = base64Length(voice.data);
    if (voice.format !== "ftvoice" && voice.format !== "spk") throw new Error("Embedded voices must be ftvoice or spk files.");
    if (voice.format === "spk" && size !== 4096) throw new Error("An embedded .spk voice must contain exactly 4,096 bytes.");
    bytes += size;
    if (bytes > READING_PROJECT_LIMITS.recipeBytes) throw new Error("Embedded voices exceed the 16 MiB reading budget.");
    voices.add(voice.id);
  }
  const draft = prepare(document, bindings);
  const usedRoles = new Set(draft.passages.filter(passage => passage.savedVoiceId).map(passage => passage.voice));
  if ([...bindings.keys()].some(role => !usedRoles.has(role))) throw new Error("The project contains an unused cast assignment.");
  const referenced = new Set([...usedRoles].map(role => bindings.get(role)));
  if (document.defaultVoice.recipe) {
    if (!draft.passages.some(passage => !passage.voice)) throw new Error("The embedded default voice is unused.");
    referenced.add(document.defaultVoice.recipe);
  }
  if ([...referenced].some(id => !voices.has(id))) throw new Error("A reading voice recipe is missing.");
  if ([...voices].some(id => !referenced.has(id))) throw new Error("The project contains an unreferenced voice recipe.");
  return document;
}

async function abortable(work, signal) {
  signal?.throwIfAborted();
  if (!signal) return work;
  let abort;
  const cancelled = new Promise((_, reject) => {
    abort = () => reject(signal.reason ?? new DOMException("Reading project cancelled.", "AbortError"));
    signal.addEventListener("abort", abort, { once: true });
    if (signal.aborted) abort();
  });
  try { return await Promise.race([work, cancelled]); }
  finally { signal.removeEventListener("abort", abort); }
}

function checkedPack(bytes) {
  if (!(bytes instanceof Uint8Array) || !bytes.length || bytes.length > MAX_VOICE_FILE_BYTES) {
    throw new Error("The voice converter returned an invalid private recipe.");
  }
  return bytes;
}

/** Build a private project from captured source voices, never mutating a library. */
export async function exportReadingProject(input, { resolveVoice, privatePack, signal } = {}) {
  signal?.throwIfAborted();
  const document = {
    schema: SCHEMA, version: 1, format: input.format, text: input.text,
    pronunciations: input.pronunciations, language: normalizeSynthesisLanguage(input.language),
    seed: normalizeSynthesisSeed(input.seed), modelSource: input.modelSource,
    defaultVoice: { ...input.defaultVoice }, cast: {}, voices: [],
  };
  voiceReference(document.defaultVoice);
  const bindings = new Map(input.bindings);
  const draft = prepare(document, bindings);
  document.pronunciations = draft.matches.map(match => match.line).join("\n");
  const ids = new Map();
  const reference = id => {
    if (!ids.has(id)) ids.set(id, `v${ids.size}`);
    return ids.get(id);
  };
  if (!draft.passages.some(passage => !passage.voice)) document.defaultVoice = { preset: "matt" };
  else if (document.defaultVoice.recipe) document.defaultVoice = { recipe: reference(document.defaultVoice.recipe) };
  const usedRoles = new Map();
  for (const passage of draft.passages) {
    if (passage.savedVoiceId) usedRoles.set(passage.voice, reference(passage.savedVoiceId));
  }
  document.cast = Object.fromEntries(usedRoles);
  if (ids.size > READING_PROJECT_LIMITS.voices || usedRoles.size > READING_PROJECT_LIMITS.roles) {
    throw new Error("A reading project accepts 16 cast roles and one default voice.");
  }
  let total = 0;
  for (const [sourceId, id] of ids) {
    const voice = await abortable(Promise.resolve().then(() => resolveVoice(sourceId)), signal);
    signal?.throwIfAborted();
    if (!voice) throw new Error("A voice used by this reading was removed. Assign it again before exporting.");
    const name = voiceName(voice.name);
    const speaker = encodeSpeakerVector(voice.vector);
    let bytes = speaker;
    if (voice.pack != null) {
      checkedPack(voice.pack);
      bytes = checkedPack(await abortable(privatePack(voice.pack.slice(), { signal }), signal));
    } else if (voice.usesReference) throw new Error("The transcript-backed voice is missing its complete recipe.");
    signal?.throwIfAborted();
    total += bytes.length;
    if (total > READING_PROJECT_LIMITS.recipeBytes) throw new Error("Embedded voices exceed the 16 MiB reading budget.");
    document.voices.push({ id, name, format: voice.pack == null ? "spk" : "ftvoice", data: encodeBase64(bytes) });
  }
  const source = JSON.stringify(document) + "\n";
  parseReadingProject(source);
  const blob = new Blob([source], { type: "application/vnd.franken-tts.reading+json" });
  if (blob.size > READING_PROJECT_LIMITS.fileBytes) throw new Error("Reading projects must be no larger than 24 MiB.");
  signal?.throwIfAborted();
  return blob;
}

/** Validate all voices before returning a session-owned import candidate. */
export async function readReadingProject(file, { privatePack, inspectPack, signal } = {}) {
  signal?.throwIfAborted();
  if (!Number.isSafeInteger(file?.size) || file.size < 1 || file.size > READING_PROJECT_LIMITS.fileBytes) {
    throw new Error("Choose a reading project no larger than 24 MiB.");
  }
  const bytes = await abortable(file.arrayBuffer(), signal);
  signal?.throwIfAborted();
  if (!(bytes instanceof ArrayBuffer) || bytes.byteLength !== file.size) throw new Error("The reading project changed while it was read.");
  const document = parseReadingProject(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
  const voices = new Map();
  let retained = 0;
  for (const recipe of document.voices) {
    signal?.throwIfAborted();
    const source = decodeBase64(recipe.data);
    let pack = null, vector, usesReference = false;
    if (recipe.format === "ftvoice") {
      // A hand-edited project cannot smuggle recordings into the retained
      // session or lie about its private profile. Native conversion checks all
      // digests and recursively strips recordings while retaining ICL.
      pack = checkedPack(await abortable(privatePack(source, { signal }), signal));
      signal?.throwIfAborted();
      const inspected = await abortable(inspectPack(pack), signal);
      encodeSpeakerVector(inspected.vector);
      if (typeof inspected.usesReference !== "boolean") throw new Error("Invalid imported voice description.");
      vector = new Float32Array(inspected.vector);
      usesReference = inspected.usesReference;
    } else vector = decodeSpeakerVector(source);
    signal?.throwIfAborted();
    retained += pack?.length ?? 4096;
    if (retained > READING_PROJECT_LIMITS.recipeBytes) throw new Error("Private voices exceed the 16 MiB reading budget.");
    voices.set(recipe.id, { name: recipe.name, vector, pack, usesReference });
  }
  signal?.throwIfAborted();
  return { ...document, voices, cast: new Map(Object.entries(document.cast)) };
}

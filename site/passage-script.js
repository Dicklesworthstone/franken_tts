// The same JSONL passage schema as ftts say --document=jsonl, with browser budgets.
import { normalizeSynthesisLanguage, requireSynthesisLanguage } from "./languages.js?v=@SITEV@";
import { compilePronunciation } from "./pronunciation.js?v=@SITEV@";
import { PRESETS } from "./voices.js?v=@SITEV@";
import { READING_TEXT_LIMIT, readingSections } from "./reading.js?v=@SITEV@";

// JSON escaping and field names may need more space than the spoken text.
export const PASSAGE_SOURCE_LIMIT = 65536;

export function assignCastRole(bindings, role, savedVoiceId) {
  if (typeof role !== "string" || !/^[A-Za-z0-9_-]{1,64}$/u.test(role) || role === "default") {
    throw new Error("Use 1–64 letters (A–Z or a–z), digits, underscores or hyphens for a role. The name default is reserved.");
  }
  if (!savedVoiceId) throw new Error("Choose a saved voice to assign.");
  if (!bindings.has(role) && bindings.size >= 16) throw new Error("A reading accepts up to 16 assigned roles.");
  bindings.set(role, savedVoiceId);
}

export function preparePassageScript(source, dictionary, defaultLanguage, supportedLanguages, bindings) {
  if (source.length > PASSAGE_SOURCE_LIMIT) throw new Error(`Passage scripts accept up to ${PASSAGE_SOURCE_LIMIT} characters of JSONL.`);
  const pronounce = compilePronunciation(dictionary);
  const sections = [];
  const passages = [];
  const matches = new Map();
  let inputLength = 0;
  let spokenLength = 0;
  for (const [index, line] of source.split("\n").entries()) {
    if (/^\p{White_Space}*$/u.test(line)) continue;
    try {
      let row;
      try { row = JSON.parse(line); } catch { throw new Error("Invalid JSON. Enter one object per line."); }
      if (row === null || Array.isArray(row) || typeof row !== "object") throw new Error("Expected a passage object.");
      const fields = Object.keys(row);
      if (fields.some(key => key !== "text" && key !== "language" && key !== "voice")) throw new Error("Expected text, language, or voice fields.");
      // JSON.parse silently keeps the last duplicate. All allowed values are
      // scalars, so count property-name strings in the original valid JSON.
      const keys = line.matchAll(/"(?:\\.|[^"\\])*"\s*(:)?/gu);
      let fieldCount = 0;
      for (const key of keys) if (key[1]) fieldCount++;
      if (fieldCount !== fields.length) throw new Error("Passage contains duplicate fields or a nested object.");
      if (typeof row.text !== "string" || /\p{Surrogate}/u.test(row.text) || row.text.includes("\0")) {
        throw new Error("text must be a Unicode string without NUL.");
      }
      const voice = row.voice;
      const savedVoiceId = bindings?.get(voice);
      if (voice != null && !savedVoiceId && !PRESETS.some(p => p.name === voice)) {
        throw new Error("Unknown passage voice. Assign the role to a saved voice or choose a built-in preset such as aria.");
      }
      const selection = voice == null ? {} : savedVoiceId ? { voice, savedVoiceId } : { voice };
      const language = supportedLanguages
        ? requireSynthesisLanguage(row.language ?? defaultLanguage, supportedLanguages)
        : normalizeSynthesisLanguage(row.language ?? defaultLanguage);
      inputLength += row.text.length;
      if (inputLength > READING_TEXT_LIMIT) throw new Error(`Passages together exceed ${READING_TEXT_LIMIT} characters.`);
      const prepared = pronounce(row.text, READING_TEXT_LIMIT);
      if (/^\p{White_Space}*$/u.test(prepared.text)) throw new Error("Passage has no spoken text.");
      spokenLength += prepared.text.length;
      if (spokenLength > READING_TEXT_LIMIT) throw new Error(`Spoken passages together exceed ${READING_TEXT_LIMIT} characters after pronunciation.`);
      const parts = readingSections(prepared.text);
      if (sections.length + parts.length > 100) throw new Error("Reading mode accepts up to 100 sections at a time.");
      for (const text of parts) sections.push({ text, language, ...selection });
      passages.push({ text: prepared.text, language, ...selection });
      for (const match of prepared.matches) {
        const previous = matches.get(match.line);
        if (previous) previous.count += match.count;
        else matches.set(match.line, match);
      }
    } catch (error) {
      throw new Error(`Passage line ${index + 1}: ${error.message}`);
    }
  }
  if (!passages.length) throw new Error("Enter at least one JSONL passage.");
  return { sections, passages, matches: [...matches.values()] };
}


// Resolve only roles this script actually uses. A library ID retains its recipe
// across renames. Resume owns the snapshot even if the saved voice is later deleted.
export async function loadPassageVoices(sections, library, checkPack, signal, defaultPack, sessionVoices = new Map()) {
  async function admit(pack, group, label) {
    signal.throwIfAborted();
    try {
      await checkPack(pack, group.map(({ text, language }) => ({ text, language })));
    } catch (error) {
      signal.throwIfAborted();
      throw new Error(`Cannot read as ${label}: ${error.message}`);
    }
    signal.throwIfAborted();
  }
  if (defaultPack) {
    const inherited = sections.filter(section => !section.voice);
    if (inherited.length) await admit(defaultPack, inherited, "the selected default voice");
  }
  const groups = new Map();
  for (const section of sections) {
    if (!section.savedVoiceId) continue;
    if (!groups.has(section.savedVoiceId)) groups.set(section.savedVoiceId, []);
    groups.get(section.savedVoiceId).push(section);
  }
  const recipes = new Map();
  if (!groups.size) return recipes;
  // Imported reading projects own their recipes for this tab. They do not
  // require IndexedDB permission or silently add voices to a saved library.
  const { voices } = [...groups.keys()].some(id => !sessionVoices.has(id))
    ? await library.list() : { voices: [] };
  for (const [id, group] of groups) {
    signal.throwIfAborted();
    const saved = sessionVoices.get(id) ?? voices.find(voice => voice.id === id);
    if (!saved) throw new Error(`The saved voice for role "${group[0].voice}" was removed. Assign a new voice before reading.`);
    if (saved.pack) await admit(saved.pack, group, `"${group[0].voice}"`);
    recipes.set(id, saved.pack ? { voicePack: saved.pack } : { voiceVector: saved.vector });
  }
  signal.throwIfAborted();
  return recipes;
}

// The playground accepts the CLI's --pronounce SURFACE=SPOKEN entries, one per line.
// The source and both limits are checked before replacement text reaches the worker.
const MAX_RULES = 64;
const MAX_COMPONENT_BYTES = 1024;
const MAX_DICTIONARY_LENGTH = MAX_RULES * (2 * MAX_COMPONENT_BYTES + 2);
const utf8 = new TextEncoder();
const blank = /^\p{White_Space}*$/u;

export function compilePronunciation(dictionary) {
  if (dictionary.length > MAX_DICTIONARY_LENGTH) throw new Error("Pronunciation dictionary is too large.");
  const rules = [];
  const surfaces = new Set();
  for (const [index, line] of dictionary.split(/\r\n|[\n\r]/u).entries()) {
    if (blank.test(line)) continue;
    if (rules.length >= MAX_RULES) throw new Error("Use up to 64 pronunciation rules.");
    const at = line.indexOf("=");
    const surface = line.slice(0, at);
    const spoken = line.slice(at + 1);
    const where = `Pronunciation line ${index + 1}`;
    if (at < 0 || blank.test(surface) || blank.test(spoken)) {
      throw new Error(`${where} needs a nonempty SURFACE=SPOKEN pair.`);
    }
    if (utf8.encode(surface).length > MAX_COMPONENT_BYTES || utf8.encode(spoken).length > MAX_COMPONENT_BYTES) {
      throw new Error(`${where} exceeds 1,024 UTF-8 bytes on one side.`);
    }
    const normalized = surface.normalize("NFC");
    if (surfaces.has(normalized)) throw new Error(`${where} repeats a surface after Unicode NFC normalization.`);
    surfaces.add(normalized);
    rules.push({ surface: normalized, spoken, line });
  }

  // At one starting position, matching longer strings are always extensions of
  // shorter ones. Sorting by UTF-16 length thus chooses the same rule as the
  // Rust UTF-8 scanner. Advance only over original Unicode scalars or matches.
  const longestFirst = [...rules].sort((a, b) => b.surface.length - a.surface.length);
  return (source, maxLength) => applyPronunciation(source, maxLength, rules, longestFirst);
}

export function preparePronunciation(source, dictionary, maxLength) {
  return compilePronunciation(dictionary)(source, maxLength);
}

function applyPronunciation(source, maxLength, rules, longestFirst) {
  if (source.length > maxLength) throw new Error(`This mode accepts up to ${maxLength} characters.`);
  if (!rules.length) return { text: source, matches: [] };
  const counts = new Map();
  const original = source.normalize("NFC");
  let text = "";
  for (let pos = 0; pos < original.length;) {
    const rule = longestFirst.find(({ surface }) => original.startsWith(surface, pos));
    const width = rule?.surface.length ?? (original.codePointAt(pos) > 0xffff ? 2 : 1);
    const piece = rule ? rule.spoken : original.slice(pos, pos + width);
    if (text.length + piece.length > maxLength) {
      throw new Error(`Spoken text exceeds ${maxLength} characters after pronunciation. Shorten the passage or a replacement.`);
    }
    text += piece;
    if (rule) counts.set(rule, (counts.get(rule) ?? 0) + 1);
    pos += width;
  }
  const matches = rules.filter(rule => counts.has(rule)).map(rule => ({ ...rule, count: counts.get(rule) }));
  // An unused dictionary must leave section boundaries and share-link replays
  // identical to the ordinary reading, including decomposed source text.
  return { text: matches.length ? text : source, matches };
}

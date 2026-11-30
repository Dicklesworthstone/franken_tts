// Target speech language is a per-utterance control, independent of the chosen voice.
// Keep canonical names aligned with ftts-core/src/language.rs. The loaded engine
// advertises what it can honor; stale glue must never silently ignore a choice.
export const SYNTHESIS_LANGUAGES = [
  { name: "auto", label: "Auto (infer from text)" },
  { name: "chinese", label: "Chinese", alias: "zh" },
  { name: "english", label: "English", alias: "en" },
  { name: "german", label: "German", alias: "de" },
  { name: "italian", label: "Italian", alias: "it" },
  { name: "portuguese", label: "Portuguese", alias: "pt" },
  { name: "spanish", label: "Spanish", alias: "es" },
  { name: "japanese", label: "Japanese", alias: "ja" },
  { name: "korean", label: "Korean", alias: "ko" },
  { name: "french", label: "French", alias: "fr" },
  { name: "russian", label: "Russian", alias: "ru" },
];

export const DEFAULT_SYNTHESIS_LANGUAGE = "english";

export function normalizeSynthesisLanguage(value) {
  if (value == null) return DEFAULT_SYNTHESIS_LANGUAGE;
  const normalized = typeof value === "string" ? value.trim().toLowerCase() : "";
  const match = SYNTHESIS_LANGUAGES.find(
    (language) => language.name === normalized || language.alias === normalized,
  );
  if (!match) throw new Error(`Unsupported speech language: ${String(value)}`);
  return match.name;
}

// This export and the optional language argument were introduced together. Older
// generated glue accepts extra JS arguments but drops them: it can promise English only.
export function engineSynthesisLanguages(advertise) {
  if (typeof advertise !== "function") return [DEFAULT_SYNTHESIS_LANGUAGE];
  const languages = JSON.parse(advertise());
  if (
    !Array.isArray(languages) ||
    !languages.includes(DEFAULT_SYNTHESIS_LANGUAGE) ||
    languages.length > SYNTHESIS_LANGUAGES.length ||
    new Set(languages).size !== languages.length ||
    languages.some((name) => typeof name !== "string" || normalizeSynthesisLanguage(name) !== name)
  ) {
    throw new Error("The speech engine returned an invalid language list; reload the page");
  }
  return languages;
}

export function requireSynthesisLanguage(value, supportedLanguages) {
  const language = normalizeSynthesisLanguage(value);
  if (!supportedLanguages.includes(language)) {
    throw new Error(
      `This speech engine cannot synthesize ${language}. Reload to check for an updated version.`,
    );
  }
  return language;
}

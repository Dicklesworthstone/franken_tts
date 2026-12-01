// Each call uses the shipped whole-utterance Wasm ABI. Play one completed
// section while the worker generates the next. Keep a single playback buffer
// and retain bounded original PCM for the complete replay and exports.
export const READING_TEXT_LIMIT = 6000;
const SECTION_LIMIT = 600;
const SAMPLE_RATE = 24000;
const SAMPLE_LIMIT = SAMPLE_RATE * 60 * 5;

export function readingSections(text) {
  if (text.length > READING_TEXT_LIMIT) throw new Error(`Reading mode accepts up to ${READING_TEXT_LIMIT} characters.`);
  // Western terminators at word boundaries, CJK terminators without spaces,
  // and line breaks. Keep punctuation and closing quotes with their sentence.
  const sentences = text.match(/[^\n\r]+?(?:[。！？]+[”’」』）)]*|[.!?]+["'”’)\]]*(?=\s|$)|(?=[\n\r]|$))/gu) ?? [];
  const sections = [];
  for (let sentence of sentences) {
    sentence = sentence.trim();
    while (sentence.length > SECTION_LIMIT) {
      const prefix = sentence.slice(0, SECTION_LIMIT);
      const lastSpace = prefix.search(/\s+\S*$/u);
      // Keep surrogate pairs intact when splitting an unspaced passage.
      const end = lastSpace > 0 ? lastSpace : /[\uD800-\uDBFF]$/u.test(prefix) ? SECTION_LIMIT - 1 : SECTION_LIMIT;
      sections.push(sentence.slice(0, end));
      sentence = sentence.slice(end).trimStart();
    }
    if (sentence) sections.push(sentence);
  }
  if (!sections.length) throw new Error("Enter text to read aloud.");
  if (sections.length > 100) throw new Error("Reading mode accepts up to 100 sections at a time.");
  return sections;
}

export async function readSections({ text, signal, synthesize, onProgress, createContext = () => new AudioContext() }) {
  const sections = readingSections(text);
  signal.throwIfAborted();
  let context;
  let live = true;
  let played = false;
  let finishPlayback;
  const chunks = [];
  let total = 0;
  let elapsedMs = 0;
  let playing = Promise.resolve();
  // A suspended device or a denied autoplay request must still produce a
  // downloadable recording. Never wait for a resume or ended event on it.
  function releasePlayback() {
    live = false;
    finishPlayback?.();
  }
  try {
    try {
      context = createContext();
      if (context.state !== "running") void context.resume().catch(releasePlayback);
      context.onstatechange = () => {
        if (context.state !== "running" && finishPlayback) releasePlayback();
      };
    } catch { live = false; }
    signal.addEventListener("abort", releasePlayback, { once: true });
    for (const [index, section] of sections.entries()) {
      signal.throwIfAborted();
      onProgress(index, sections.length);
      const result = await synthesize(section);
      signal.throwIfAborted();
      const pcm = new Float32Array(result.pcm);
      if (result.sampleRate !== SAMPLE_RATE || !pcm.length) throw new Error("The engine returned invalid reading audio.");
      if (pcm.length > SAMPLE_LIMIT - total) throw new Error("Recording exceeds five minutes. Read a shorter passage.");
      chunks.push(pcm);
      total += pcm.length;
      elapsedMs += result.elapsedMs;
      await playing;
      signal.throwIfAborted();
      if (context?.state !== "running") live = false;
      if (live) {
        try {
          const buffer = context.createBuffer(1, pcm.length, SAMPLE_RATE);
          buffer.copyToChannel(pcm, 0);
          const source = context.createBufferSource();
          source.buffer = buffer;
          source.connect(context.destination);
          playing = new Promise((resolve) => {
            finishPlayback = () => {
              source.onended = null;
              source.disconnect();
              finishPlayback = null;
              resolve();
            };
            source.onended = finishPlayback;
          });
          source.start();
          played = true;
        } catch { releasePlayback(); }
      }
    }
    onProgress(sections.length, sections.length);
    await playing;
    signal.throwIfAborted();
    const joined = new Float32Array(total);
    let offset = 0;
    for (const chunk of chunks) {
      joined.set(chunk, offset);
      offset += chunk.length;
    }
    return { pcm: joined.buffer, sampleRate: SAMPLE_RATE, elapsedMs, played };
  } finally {
    signal.removeEventListener("abort", releasePlayback);
    releasePlayback();
    if (context) {
      context.onstatechange = null;
      void context.close().catch(() => {});
    }
  }
}

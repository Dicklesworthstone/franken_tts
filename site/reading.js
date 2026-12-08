// Own playback and bounded original PCM for one utterance or a sectioned reading.
// Streamed calls deliver packets before completion; buffered callers can also
// overlap playback of a completed section with generation of the next.
export const READING_TEXT_LIMIT = 6000;
const SECTION_LIMIT = 600;
const SAMPLE_RATE = 24000;
export const SPEECH_SAMPLE_LIMIT = SAMPLE_RATE * 60 * 5;

export function joinSpeech(chunks, total) {
  const joined = new Float32Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    joined.set(chunk, offset);
    offset += chunk.length;
  }
  return joined.buffer;
}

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

// Use the same millisecond floor and literal-text escaping as native --subtitles.
export function readingSrt(cues, sampleRate) {
  const timestamp = (ms) => {
    const hours = String(Math.floor(ms / 3600000)).padStart(2, "0");
    const minutes = String(Math.floor(ms / 60000) % 60).padStart(2, "0");
    const seconds = String(Math.floor(ms / 1000) % 60).padStart(2, "0");
    return `${hours}:${minutes}:${seconds},${String(ms % 1000).padStart(3, "0")}`;
  };
  const blocks = [];
  for (const { text, startSample, endSample } of cues) {
    const start = Math.floor(startSample * 1000 / sampleRate);
    const end = Math.floor(endSample * 1000 / sampleRate);
    if (end <= start) continue;
    const literal = text.trim().replace(/\p{White_Space}+/gu, " ")
      .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
    blocks.push(`${blocks.length + 1}\n${timestamp(start)} --> ${timestamp(end)}\n${literal}\n\n`);
  }
  return blocks.join("");
}

export async function readSections({
  text, signal, synthesize, onProgress, split = true, playWhileGenerating = false, onAudio = () => {},
  streamPackets = playWhileGenerating, onInterrupted = () => {}, resumeFrom = null,
  passageSections = null, createContext = () => new AudioContext(),
}) {
  const sections = passageSections ?? (split ? readingSections(text) : [text]).map(text => ({ text }));
  // Each section must have the same text, target language and speaker on resume.
  const passageKey = passageSections ? JSON.stringify(sections.map(s => [s.text, s.language, s.voice, s.savedVoiceId])) : undefined;
  signal.throwIfAborted();
  // Only whole sections can be reused. A failed section may already have sent
  // playable packets, but its model state cannot be continued after a restart.
  if (resumeFrom && (!split || resumeFrom.text !== text || resumeFrom.passageKey !== passageKey ||
      !Number.isInteger(resumeFrom.sections) || resumeFrom.sections < 1 ||
      resumeFrom.sections >= sections.length || !(resumeFrom.prefix instanceof Float32Array) ||
      !resumeFrom.prefix.length || resumeFrom.prefix.length > SPEECH_SAMPLE_LIMIT)) {
    throw new Error("This saved reading does not match the requested sections.");
  }
  const firstSection = resumeFrom?.sections ?? 0;
  const prefixLength = resumeFrom?.prefix.length ?? 0;
  const sectionEnds = resumeFrom?.sectionEnds?.slice() ?? [];
  if (sectionEnds.length !== firstSection || (firstSection && sectionEnds.at(-1) !== prefixLength) ||
      sectionEnds.some((end, i) => !Number.isSafeInteger(end) || end <= (sectionEnds[i - 1] ?? 0))) {
    throw new Error("This saved reading has invalid section timings.");
  }
  let context;
  let live = true;
  let scheduled = false;
  let playedSamples = prefixLength;
  const sources = [];
  let nextStart = 0;
  const chunks = resumeFrom ? [resumeFrom.prefix] : [];
  let total = prefixLength;
  let elapsedMs = resumeFrom?.elapsedMs ?? 0;
  let accepting = true;
  function recording(interrupted) {
    const pcm = joinSpeech(chunks, total);
    const completedSections = sectionEnds.length;
    const cues = sectionEnds.map((endSample, i) => ({
      text: sections[i].text, voice: sections[i].voice, language: sections[i].language,
      startSample: sectionEnds[i - 1] ?? 0, endSample,
    }));
    return {
      pcm, sampleRate: SAMPLE_RATE, elapsedMs, cues,
      // The download includes the partial section. The retry view shares its
      // buffer and ends exactly at the last confirmed section boundary.
      resumeFrom: interrupted && split && completedSections > 0 && completedSections < sections.length
        ? { text, passageKey, sections: completedSections, sectionEnds, prefix: new Float32Array(pcm, 0, sectionEnds.at(-1)), elapsedMs }
        : null,
      played: playedSamples === total,
      resumeSample: (scheduled || prefixLength > 0) && playedSamples < total ? playedSamples : null,
      interrupted, completedSections, totalSections: sections.length,
    };
  }
  // A suspended device or a denied autoplay request must still produce a
  // downloadable recording. Never wait for a resume or ended event on it.
  function releasePlayback() {
    live = false;
    for (const entry of [...sources]) entry.finish(true);
  }
  async function receive(packet, streamed, completesSection = false) {
    signal.throwIfAborted();
    if (!accepting) throw new Error("This reading has ended.");
    if (!(packet?.pcm instanceof ArrayBuffer) || packet.pcm.byteLength % 4 ||
        packet.sampleRate !== SAMPLE_RATE || !packet.pcm.byteLength) {
      throw new Error("The engine returned invalid reading audio.");
    }
    const pcm = new Float32Array(packet.pcm);
    if (pcm.length > SPEECH_SAMPLE_LIMIT - total) throw new Error("Recording exceeds five minutes. Read a shorter passage.");
    if (!pcm.every(Number.isFinite)) throw new Error("The engine returned invalid reading audio.");
    const sampleOffset = total;
    chunks.push(pcm);
    total += pcm.length;
    // A finished section counts when its validated PCM arrives, even if Stop
    // interrupts playback or scheduling of the buffer we have already received.
    if (completesSection) sectionEnds.push(total);
    onAudio(total / SAMPLE_RATE);
    signal.throwIfAborted();
    // Collection stays live even when playback is deferred. A failed current
    // section then has recoverable audio without ever having played it aloud.
    if (streamed ? playWhileGenerating : split || playWhileGenerating) {
      await play(pcm, streamed, sampleOffset);
    }
  }
  async function play(pcm, streamed, sampleOffset) {
    // Streamed packets schedule at most two one-second buffers ahead. The
    // acknowledgement waits here when playback lags, bounding both workers'
    // queues. Buffered section callers retain their single-source overlap.
    const chunkSize = streamed ? SAMPLE_RATE : pcm.length;
    const queueLimit = streamed ? 2 : 1;
    for (let offset = 0; offset < pcm.length; offset += chunkSize) {
      while (sources.length >= queueLimit) await sources[0].done;
      signal.throwIfAborted();
      if (context?.state !== "running") live = false;
      if (!live) return;
      try {
        const samples = pcm.subarray(offset, offset + chunkSize);
        const buffer = context.createBuffer(1, samples.length, SAMPLE_RATE);
        buffer.copyToChannel(samples, 0);
        const source = context.createBufferSource();
        source.buffer = buffer;
        source.connect(context.destination);
        const start = Math.max(context.currentTime || 0, nextStart);
        const entry = { source, started: false };
        entry.done = new Promise((resolve) => {
          entry.finish = (stop = false) => {
            source.onended = null;
            // A suspended context freezes its clock. Count only the part of a
            // scheduled source that reached that clock, excluding future buffers.
            const reached = stop
              ? Math.max(0, Math.min(samples.length, Math.floor(((context.currentTime || 0) - start) * SAMPLE_RATE)))
              : samples.length;
            if (entry.started && reached > 0) playedSamples = Math.max(playedSamples, sampleOffset + offset + reached);
            if (stop) {
              try { source.stop(); } catch { /* already ended */ }
            }
            source.disconnect();
            const index = sources.indexOf(entry);
            if (index !== -1) sources.splice(index, 1);
            resolve();
          };
          source.onended = () => entry.finish();
        });
        sources.push(entry);
        source.start(start);
        entry.started = scheduled = true;
        nextStart = start + samples.length / SAMPLE_RATE;
      } catch { releasePlayback(); }
    }
  }
  try {
    if (split || playWhileGenerating) {
      try {
        context = createContext();
        if (context.state !== "running") void context.resume().catch(releasePlayback);
        context.onstatechange = () => {
          if (context.state !== "running" && sources.length) releasePlayback();
        };
      } catch { live = false; }
    } else {
      // Default single-utterance playback belongs to the completed WAV player.
      // Receiving recoverable packets must not wake a second audio device.
      live = false;
    }
    signal.addEventListener("abort", releasePlayback, { once: true });
    for (let index = firstSection; index < sections.length; index++) {
      const section = sections[index];
      signal.throwIfAborted();
      onProgress(index, sections.length);
      const firstPacket = chunks.length;
      const firstSample = total;
      let streamed = false;
      let sectionOpen = true;
      let result;
      try {
        result = await synthesize(section.text, streamPackets ? async (packet) => {
          if (!accepting || !sectionOpen) throw new Error("This reading has ended for this packet stream.");
          streamed = true;
          await receive(packet, true);
        } : undefined, section.language, section.voice, section.savedVoiceId);
      } finally {
        sectionOpen = false;
      }
      signal.throwIfAborted();
      elapsedMs += result.elapsedMs;
      if (!streamed) {
        await receive(result, false, true);
      } else {
        if (total === firstSample) throw new Error("The speech stream ended without a complete recording.");
        sectionEnds.push(total);
        if (split && !playWhileGenerating) {
          if (context?.state !== "running") live = false;
          if (live) {
            // The section is complete now. Play its collected packets exactly
            // once, while the next section is generated, without recording them twice.
            const pcm = new Float32Array(joinSpeech(chunks.slice(firstPacket), total - firstSample));
            await play(pcm, false, firstSample);
          }
        }
      }
    }
    accepting = false;
    onProgress(sections.length, sections.length);
    await Promise.all(sources.map((entry) => entry.done));
    signal.throwIfAborted();
    return recording(false);
  } catch (error) {
    accepting = false;
    releasePlayback();
    // Keep complete, validated packets already received, including a partial
    // current section. Recovery is a separate notification: cancellation and
    // synthesis failure still reject with the original error, never success.
    if (total > prefixLength) {
      try { await onInterrupted(recording(true), error); } catch { /* Preserve the original failure if recovery also fails. */ }
    }
    throw error;
  } finally {
    accepting = false;
    signal.removeEventListener("abort", releasePlayback);
    releasePlayback();
    if (context) {
      context.onstatechange = null;
      void context.close().catch(() => {});
    }
  }
}

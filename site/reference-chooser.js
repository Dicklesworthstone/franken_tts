// Reference suggestions never select a voice. The user owns the interval, and
// every scan and preview belongs to this one open chooser.
import { readReferenceWav, referenceInterval } from "./reference-audio.js?v=@SITEV@";
import { analyzeReferenceWav } from "./reference-selection.js?v=@SITEV@";

export function referencePreviewWav({ pcm, sampleRate }) {
  if (!(pcm instanceof Float32Array) || !Number.isInteger(sampleRate) ||
      sampleRate < 8000 || sampleRate > 192000 || !pcm.length || pcm.length > 60 * sampleRate) {
    throw new Error("The excerpt preview has invalid audio.");
  }
  const buffer = new ArrayBuffer(44 + pcm.length * 2);
  const view = new DataView(buffer);
  const tag = (offset, value) => {
    for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i));
  };
  tag(0, "RIFF");
  view.setUint32(4, buffer.byteLength - 8, true);
  tag(8, "WAVE");
  tag(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  tag(36, "data");
  view.setUint32(40, pcm.length * 2, true);
  for (let i = 0; i < pcm.length; i++) {
    if (!Number.isFinite(pcm[i])) throw new Error("The excerpt preview contains a non-finite audio sample.");
    const sample = Math.max(-1, Math.min(1, pcm[i]));
    view.setInt16(44 + i * 2, Math.round(sample * (sample < 0 ? 32768 : 32767)), true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

export async function chooseReferenceInterval(file, info, {
  signal, ui,
  analyze = analyzeReferenceWav,
  read = readReferenceWav,
  createObjectURL = (blob) => URL.createObjectURL(blob),
  revokeObjectURL = (url) => URL.revokeObjectURL(url),
} = {}) {
  signal?.throwIfAborted();
  const duration = info.frames / info.sampleRate;
  const listeners = new AbortController();
  const options = { signal: listeners.signal };
  let active = true;
  let scan = null;
  let preview = null;
  let previewUrl = null;
  let buttons = [];

  function clearPreview() {
    preview?.abort();
    preview = null;
    ui.wavListen.disabled = false;
    ui.wavListen.textContent = "Listen to excerpt";
    ui.wavPreview.pause();
    ui.wavPreview.removeAttribute("src");
    ui.wavPreview.load();
    if (previewUrl) revokeObjectURL(previewUrl);
    previewUrl = null;
  }

  function interval() {
    const startSeconds = ui.wavStart.valueAsNumber;
    const endSeconds = ui.wavEnd.valueAsNumber;
    referenceInterval(startSeconds, endSeconds, info);
    return { startSeconds, endSeconds };
  }

  function changed() {
    clearPreview();
    ui.wavError.textContent = "";
    for (const button of buttons) button.setAttribute("aria-pressed", "false");
  }

  async function listen() {
    let choice;
    try { choice = interval(); }
    catch (error) { ui.wavError.textContent = error.message; return; }
    clearPreview();
    const owner = new AbortController();
    preview = owner;
    ui.wavError.textContent = "";
    ui.wavListen.disabled = true;
    ui.wavListen.textContent = "Preparing excerpt…";
    try {
      // Reading just this interval also bounds the browser's audio decoder.
      // A URL for the full source would let it decode a multi-hour recording.
      const audio = await read(file, { signal: owner.signal, chooseInterval: () => choice });
      if (!active || preview !== owner) return;
      owner.signal.throwIfAborted();
      previewUrl = createObjectURL(referencePreviewWav(audio));
      ui.wavPreview.src = previewUrl;
      await ui.wavPreview.play();
    } catch (error) {
      if (active && preview === owner && error.name !== "AbortError") {
        ui.wavError.textContent = `Could not play the excerpt: ${error.message}`;
      }
    } finally {
      if (active && preview === owner) {
        ui.wavListen.disabled = false;
        ui.wavListen.textContent = "Listen to excerpt";
      }
    }
  }

  async function findExcerpts() {
    scan?.abort();
    const owner = new AbortController();
    scan = owner;
    buttons = [];
    ui.wavCandidates.replaceChildren();
    ui.wavFind.textContent = "Restart excerpt scan";
    ui.wavScanStatus.textContent = "Looking for active, unclipped excerpts… You can still choose an interval manually.";
    try {
      const result = await analyze(file, {
        signal: owner.signal,
        onProgress: ({ secondsDone, secondsTotal }) => {
          if (!active || scan !== owner) return;
          ui.wavScanStatus.textContent = `Analyzing ${secondsDone.toFixed(1)} of ${secondsTotal.toFixed(1)} seconds… You can still choose an interval manually.`;
        },
      });
      if (!active || scan !== owner) return;
      owner.signal.throwIfAborted();
      buttons = result.candidates.map((candidate, index) => {
        // Validate suggestions through the same contract as manual selection.
        referenceInterval(candidate.startSeconds, candidate.endSeconds, info);
        const button = ui.wavCandidates.ownerDocument.createElement("button");
        button.type = "button";
        button.className = "pg-btn";
        button.textContent = `${index + 1} · ${candidate.startSeconds.toFixed(2)}–${candidate.endSeconds.toFixed(2)} s`;
        button.setAttribute("aria-pressed", "false");
        button.addEventListener("click", () => {
          if (!active || scan !== owner) return;
          changed();
          // Display rounding belongs in the label, never in the source bounds.
          ui.wavStart.value = String(candidate.startSeconds);
          ui.wavEnd.value = String(candidate.endSeconds);
          button.setAttribute("aria-pressed", "true");
        }, { signal: owner.signal });
        return button;
      });
      ui.wavCandidates.replaceChildren(...buttons);
      const outcome = buttons.length
        ? `${buttons.length} signal-based suggestion${buttons.length === 1 ? "" : "s"}. Choose one, then listen before cloning.`
        : "No suitable signal-based suggestions found. Choose an interval manually if you have a clean passage.";
      const scope = result.limited ? ` Only the first ${result.analyzedSeconds.toFixed(1)} seconds were analyzed.` : "";
      ui.wavScanStatus.textContent = `${outcome}${scope}${result.warnings?.length ? " " + result.warnings.join(" ") : ""}`;
    } catch (error) {
      if (active && scan === owner && error.name !== "AbortError") {
        ui.wavScanStatus.textContent = `Could not find excerpts: ${error.message} You can still choose an interval manually.`;
      }
    } finally {
      if (active && scan === owner) ui.wavFind.textContent = "Find excerpts again";
    }
  }

  try {
    clearPreview();
    ui.wavDuration.textContent = `${file.name} · ${duration.toFixed(2)} seconds. Choose 3–60 seconds with one speaker.`;
    ui.wavStart.value = "0";
    ui.wavEnd.value = String(Math.min(30, duration));
    ui.wavStart.max = ui.wavEnd.max = String(duration);
    ui.wavError.textContent = "";
    ui.wavCandidates.replaceChildren();
    ui.wavExcerpt.classList.remove("hidden");
    ui.wavStart.focus();
    return await new Promise((resolve, reject) => {
      const cancel = () => reject(new DOMException("Recording selection cancelled.", "AbortError"));
      signal?.addEventListener("abort", cancel, options);
      ui.wavCancel.addEventListener("click", cancel, options);
      ui.wavUse.addEventListener("click", () => {
        try { resolve(interval()); }
        catch (error) { ui.wavError.textContent = error.message; }
      }, options);
      ui.wavStart.addEventListener("input", changed, options);
      ui.wavEnd.addEventListener("input", changed, options);
      ui.wavListen.addEventListener("click", () => { void listen(); }, options);
      ui.wavFind.addEventListener("click", () => { void findExcerpts(); }, options);
      void findExcerpts();
    });
  } finally {
    active = false;
    listeners.abort();
    scan?.abort();
    clearPreview();
    ui.wavCandidates.replaceChildren();
    ui.wavExcerpt.classList.add("hidden");
  }
}

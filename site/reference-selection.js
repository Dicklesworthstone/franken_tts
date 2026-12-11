// Reference discovery is a conservative signal heuristic, not a speaker, music,
// intelligibility or perceptual-quality classifier. Original frame coordinates
// are retained so a suggestion selects exactly the audio that was inspected.
import { inspectReferenceWav, readReferenceBlocks } from "./reference-audio.js?v=@SITEV@";

export const REFERENCE_ANALYSIS_LIMITS = Object.freeze({
  seconds: 10 * 60,
  frames: 32_000_000,
  bytes: 256 * 1024 * 1024,
  bins: 32_000,
  candidates: 5,
});
const BIN_SECONDS = 0.02;
const MIN_ACTIVITY_RMS = 10 ** (-50 / 20);
const MAX_CLIPPED_FRACTION = 0.02;

async function yieldToPage(signal) {
  signal?.throwIfAborted();
  // Blob reads usually yield, but immediately resolved reads must not starve
  // Stop or manual selection. A promise-only yield would not service UI tasks.
  await new Promise(resolve => setTimeout(resolve, 0));
  signal?.throwIfAborted();
}

function scoreWindow(bins, from, to, sampleRate) {
  const { counts, energy, rms, peaks, rails, starts } = bins;
  const startFrame = starts[from], endFrame = starts[to];
  const frames = endFrame - startFrame;
  const durationSeconds = frames / sampleRate;
  if (durationSeconds < 3 || durationSeconds > 12) return null;

  let clippedFraction = 0;
  for (const channel of rails) {
    clippedFraction = Math.max(clippedFraction, (channel[to] - channel[from]) / frames);
  }
  if (clippedFraction >= MAX_CLIPPED_FRACTION) return null;

  // Estimate the floor within this candidate, never from distant silence in a
  // long recording. A steady tone or steady background cannot become "active"
  // solely because the rest of the file is quiet. These 20 ms AC-energy bins
  // approximate activity; enrollment still performs its own finer checks.
  const ordered = rms.slice(from, to).sort();
  const floor = ordered[Math.round(0.1 * (ordered.length - 1))];
  const threshold = Math.max(MIN_ACTIVITY_RMS, 3.16 * floor);
  let activeFrames = 0, quietFrames = 0, longestQuiet = 0, leadingQuiet = 0;
  let sawActivity = false, peak = 0, power = 0;
  for (let index = from; index < to; index++) {
    peak = Math.max(peak, peaks[index]);
    power += energy[index];
    if (rms[index] >= threshold) {
      activeFrames += counts[index];
      quietFrames = 0;
      sawActivity = true;
    } else {
      quietFrames += counts[index];
      longestQuiet = Math.max(longestQuiet, quietFrames);
      if (!sawActivity) leadingQuiet += counts[index];
    }
  }
  const activeSeconds = activeFrames / sampleRate;
  const activeFraction = activeFrames / frames;
  if (activeSeconds < 2 || activeFraction < 0.55 || longestQuiet > sampleRate ||
      leadingQuiet > sampleRate * 0.5 || quietFrames > sampleRate * 0.5) return null;

  // Favor enough usable activity, continuity and headroom. Quantization gives
  // reproducible ties without letting insignificant summation noise determine
  // which of otherwise equivalent passages is shown first.
  const coverage = Math.min(activeSeconds / 4, 1);
  const continuity = 1 - longestQuiet / frames;
  const score = Math.round(10_000 * coverage * (1 - clippedFraction / MAX_CLIPPED_FRACTION) *
    (0.65 + 0.25 * activeFraction + 0.10 * continuity)) / 10_000;
  return {
    startSeconds: startFrame / sampleRate,
    endSeconds: endFrame / sampleRate,
    startFrame, endFrame, durationSeconds, score, activeSeconds, activeFraction,
    rmsDbfs: 10 * Math.log10(power / frames),
    peak, clippedFraction,
  };
}

async function rankWindows(bins, seconds, sampleRate, signal) {
  const candidates = [];
  const count = bins.counts.length;
  const width = Math.ceil(seconds * sampleRate / bins.binFrames);
  let checked = 0;
  for (let from = 0; from + width <= count; from++) {
    const candidate = scoreWindow(bins, from, from + width, sampleRate);
    if (candidate) candidates.push(candidate);
    if (++checked % 128 === 0) await yieldToPage(signal);
  }
  // Include the recording endpoint even when its last bin is partial. Moving
  // the start back one bin keeps the requested minimum duration intact.
  const tail = Math.max(0, Math.floor((bins.starts[count] - seconds * sampleRate) / bins.binFrames));
  if (tail + width !== count) {
    const candidate = scoreWindow(bins, tail, count, sampleRate);
    if (candidate) candidates.push(candidate);
  }
  signal?.throwIfAborted();
  candidates.sort((left, right) => right.score - left.score || left.startFrame - right.startFrame);
  const selected = [];
  for (const candidate of candidates) {
    if (selected.every(other => candidate.endFrame <= other.startFrame || candidate.startFrame >= other.endFrame)) {
      selected.push(candidate);
      if (selected.length === REFERENCE_ANALYSIS_LIMITS.candidates) break;
    }
  }
  return selected;
}

/** Scan a bounded prefix of a PCM WAV without decoding the whole recording.
 * Progress refers to the inspected prefix; limited explicitly marks any unseen
 * remainder. This does not replace listening or the enrollment validation.
 */
export async function analyzeReferenceWav(file, { signal, onProgress } = {}) {
  const layout = await inspectReferenceWav(file, { signal });
  const { info, format } = layout;
  const binFrames = Math.round(info.sampleRate * BIN_SECONDS);
  const analyzedFrames = Math.min(info.frames,
    REFERENCE_ANALYSIS_LIMITS.seconds * info.sampleRate,
    REFERENCE_ANALYSIS_LIMITS.frames,
    Math.floor(REFERENCE_ANALYSIS_LIMITS.bytes / format.blockAlign),
    REFERENCE_ANALYSIS_LIMITS.bins * binFrames);
  const analyzedSeconds = analyzedFrames / info.sampleRate;
  const count = Math.ceil(analyzedFrames / binFrames);
  const counts = new Uint32Array(count);
  const sums = new Float64Array(count);
  const squares = new Float64Array(count);
  const peaks = new Float32Array(count);
  const rails = Array.from({ length: info.channels }, () => new Uint32Array(count + 1));
  const progress = framesDone => onProgress?.({ framesDone, framesTotal: analyzedFrames,
    secondsDone: framesDone / info.sampleRate, secondsTotal: analyzedSeconds });
  progress(0);
  let bin = 0, framesDone = 0, blocks = 0;
  for await (const block of readReferenceBlocks(file, layout, { start: 0, end: analyzedFrames },
    { signal, includeClipping: true })) {
    for (let index = 0; index < block.pcm.length; index++) {
      const sample = block.pcm[index];
      counts[bin]++;
      sums[bin] += sample;
      squares[bin] += sample * sample;
      peaks[bin] = Math.max(peaks[bin], Math.abs(sample));
      const mask = block.clipping[index];
      if (mask) {
        for (let channel = 0; channel < info.channels; channel++) {
          if (mask & (1 << channel)) rails[channel][bin + 1]++;
        }
      }
      if (counts[bin] === binFrames) bin++;
    }
    framesDone += block.pcm.length;
    progress(framesDone);
    signal?.throwIfAborted();
    if (++blocks % 2 === 0) await yieldToPage(signal);
  }

  const rms = new Float64Array(count);
  const starts = new Uint32Array(count + 1);
  for (let index = 0; index < count; index++) {
    const mean = sums[index] / counts[index];
    // Removing each bin's DC component prevents a nonzero constant offset from
    // passing the activity gate. Clipping still uses the unmodified channels.
    rms[index] = Math.sqrt(Math.max(0, squares[index] / counts[index] - mean * mean));
    starts[index + 1] = starts[index] + counts[index];
    for (const channel of rails) channel[index + 1] += channel[index];
  }
  // Keep per-bin energy instead of subtracting large cumulative sums: a finite
  // out-of-range float earlier in the file must not erase a later quiet clip's
  // energy through catastrophic cancellation.
  const bins = { counts, energy: squares, rms, peaks, rails, starts, binFrames };
  signal?.throwIfAborted();
  let candidates;
  if (analyzedSeconds <= 6) {
    const whole = scoreWindow(bins, 0, count, info.sampleRate);
    candidates = whole ? [whole] : [];
  } else {
    candidates = await rankWindows(bins, 6, info.sampleRate, signal);
  }
  if (!candidates.length && analyzedSeconds > 3) {
    candidates = await rankWindows(bins, 3, info.sampleRate, signal);
  }
  signal?.throwIfAborted();
  const limited = analyzedFrames < info.frames;
  const warnings = ["Signal checks do not identify speakers, music or room echo. Listen before choosing an excerpt."];
  if (limited) warnings.push(`Only the first ${analyzedSeconds.toFixed(1)} seconds were scanned because of analysis limits. You can select a later interval manually.`);
  if (!candidates.length) warnings.push("No continuous passage with enough activity and low clipping was found. Choose an interval manually or try another recording.");
  return { info, candidates, analyzedFrames, analyzedSeconds, limited, warnings };
}

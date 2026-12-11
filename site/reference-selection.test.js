import assert from "node:assert/strict";
import test from "node:test";
import { analyzeReferenceWav, REFERENCE_ANALYSIS_LIMITS } from "./reference-selection.js";
import { readReferenceWav } from "./reference-audio.js";

function chunk(name, payload) {
  const header = Buffer.alloc(8);
  header.write(name);
  header.writeUInt32LE(payload.length, 4);
  return Buffer.concat([header, payload, Buffer.alloc(payload.length % 2)]);
}

function wav({ seconds = 12, rate = 8000, channels = 1, bits = 16, float = false,
  sample = () => 0, cuts = [] } = {}) {
  const frames = Math.round(seconds * rate);
  const stride = channels * bits / 8;
  const data = Buffer.alloc(frames * stride);
  for (let frame = 0; frame < frames; frame++) {
    for (let channel = 0; channel < channels; channel++) {
      const value = sample(frame / rate, channel, frame);
      const offset = frame * stride + channel * bits / 8;
      if (float) data.writeFloatLE(value, offset);
      else if (bits === 8) data.writeUInt8(Math.min(255, Math.max(0, Math.round(value * 128 + 128))), offset);
      else data.writeIntLE(Math.min(2 ** (bits - 1) - 1,
        Math.max(-(2 ** (bits - 1)), Math.round(value * 2 ** (bits - 1)))), offset, bits / 8);
    }
  }
  const format = Buffer.alloc(16);
  format.writeUInt16LE(float ? 3 : 1);
  format.writeUInt16LE(channels, 2);
  format.writeUInt32LE(rate, 4);
  format.writeUInt32LE(rate * stride, 8);
  format.writeUInt16LE(stride, 12);
  format.writeUInt16LE(bits, 14);
  const parts = [Buffer.from("WAVE"), chunk("fmt ", format)];
  let from = 0;
  for (const to of [...cuts, frames]) {
    parts.push(chunk("data", data.subarray(from * stride, to * stride)));
    if (to !== frames) parts.push(chunk("JUNK", Buffer.from([1, 2, 3])));
    from = to;
  }
  const body = Buffer.concat(parts);
  const header = Buffer.alloc(8);
  header.write("RIFF");
  header.writeUInt32LE(body.length, 4);
  return new Blob([header, body]);
}

// A deterministic varying signal with natural-sized pauses. This fixture tests
// energy/continuity checks, not recognition of actual human speech.
function passage(time) {
  const phase = ((time % 0.8) + 0.8) % 0.8;
  return phase < 0.6 ? 0.22 * Math.sin(2 * Math.PI * 190 * time) *
    (0.7 + 0.3 * Math.sin(2 * Math.PI * 3 * time) ** 2) : 0;
}

function trackReads(blob) {
  const reads = [];
  let pending = 0, maxPending = 0;
  return {
    reads,
    get maxPending() { return maxPending; },
    file: { size: blob.size, slice(start, end) {
      reads.push([start, end]);
      return { async arrayBuffer() {
        maxPending = Math.max(maxPending, ++pending);
        try { return await blob.slice(start, end).arrayBuffer(); }
        finally { pending--; }
      } };
    } },
  };
}

test("silence, DC offsets, sub-threshold audio and steady tones have no suggestions", async () => {
  for (const sample of [() => 0, () => 0.25,
    time => passage(time) * 0.001, time => 0.2 * Math.sin(2 * Math.PI * 200 * time)]) {
    const result = await analyzeReferenceWav(wav({ sample }));
    assert.deepEqual(result.candidates, []);
    assert.equal(result.limited, false);
    assert.ok(result.warnings.some(warning => /No continuous passage/.test(warning)));
  }
});

test("long silent lead-ins do not win or change the local floor of an interior passage", async () => {
  const result = await analyzeReferenceWav(wav({ seconds: 32,
    sample: time => time >= 21 && time < 27 ? passage(time - 21) : 0 }));
  assert.ok(result.candidates.length > 0);
  assert.ok(result.candidates[0].startSeconds >= 20.5);
  assert.ok(result.candidates[0].endSeconds <= 27.5);
  const steady = await analyzeReferenceWav(wav({ seconds: 32,
    sample: time => time >= 21 && time < 27 ? 0.2 * Math.sin(2 * Math.PI * 200 * time) : 0 }));
  // Entirely steady interiors must fail their local floor. A boundary window
  // that actually contains a pause can pass this signal heuristic, illustrating
  // why it must never be presented as speech or music identification.
  assert.ok(steady.candidates.every(candidate => candidate.durationSeconds === 3 &&
    ((candidate.startSeconds < 21 && candidate.endSeconds > 21) ||
      (candidate.startSeconds < 27 && candidate.endSeconds > 27))));
});

test("suggestions are deterministic, bounded, nonoverlapping and prefer six seconds", async () => {
  const file = wav({ seconds: 48, sample: passage });
  const first = await analyzeReferenceWav(file);
  const second = await analyzeReferenceWav(file);
  assert.deepEqual(first, second);
  assert.equal(first.candidates.length, REFERENCE_ANALYSIS_LIMITS.candidates);
  for (const candidate of first.candidates) {
    assert.equal(candidate.durationSeconds, 6);
    assert.equal(candidate.startFrame, Math.round(candidate.startSeconds * first.info.sampleRate));
    assert.equal(candidate.endFrame, Math.round(candidate.endSeconds * first.info.sampleRate));
    assert.ok(candidate.startFrame >= 0 && candidate.endFrame <= first.info.frames);
    assert.ok(candidate.score > 0 && candidate.score <= 1);
    assert.ok(candidate.activeSeconds >= 2 && candidate.activeFraction >= 0.55);
    assert.ok(Number.isFinite(candidate.rmsDbfs));
    for (const other of first.candidates) {
      if (other !== candidate) assert.ok(candidate.endFrame <= other.startFrame || candidate.startFrame >= other.endFrame);
    }
  }
  assert.ok(first.warnings.some(warning => /do not identify speakers, music/.test(warning)));
});

test("clean short recordings stay whole and awkward rates retain exact source coordinates", async () => {
  for (const [seconds, rate] of [[3, 8000], [4.7, 11025], [12.007, 11025]]) {
    const result = await analyzeReferenceWav(wav({ seconds, rate, sample: passage }));
    assert.ok(result.candidates.length > 0);
    for (const candidate of result.candidates) {
      assert.ok(candidate.durationSeconds >= 3 && candidate.durationSeconds <= 12);
      const excerpt = await readReferenceWav(wav({ seconds, rate, sample: passage }),
        { chooseInterval: () => candidate });
      assert.equal(excerpt.pcm.length, candidate.endFrame - candidate.startFrame);
    }
    if (seconds <= 6) {
      assert.equal(result.candidates[0].startFrame, 0);
      assert.equal(result.candidates[0].endFrame, Math.round(seconds * rate));
    }
  }
});

test("saturated recordings and clipping hidden in one channel are rejected", async () => {
  for (const channels of [1, 8]) {
    const result = await analyzeReferenceWav(wav({ channels, sample: (time, channel) =>
      channel === 0 && ((time % 0.8) < 0.6) ? Math.sign(Math.sin(2 * Math.PI * 190 * time)) : passage(time) * 0.05 }));
    assert.deepEqual(result.candidates, []);
  }
});

test("opposite stereo channels cannot hide clipping or create activity after cancellation", async () => {
  for (const scale of [1, 8]) {
    const result = await analyzeReferenceWav(wav({ channels: 2,
      sample: (time, channel) => (channel ? -1 : 1) * passage(time) * scale }));
    assert.deepEqual(result.candidates, []);
  }
});

test("three-second fallback finds an off-grid clean island between clipped regions", async () => {
  const result = await analyzeReferenceWav(wav({ seconds: 9,
    sample: time => time >= 2.27 && time < 5.47 ? passage(time - 2.27) : 1 }));
  assert.ok(result.candidates.length > 0);
  const best = result.candidates[0];
  assert.equal(best.durationSeconds, 3);
  assert.ok(best.startSeconds >= 2.27 && best.endSeconds <= 5.47);
  assert.equal(best.clippedFraction, 0);
});

test("split data chunks and odd metadata preserve selection and excerpt sample binding", async () => {
  const options = { seconds: 20, channels: 2, sample: (time, channel) => passage(time) * (channel ? 0.5 : 1) };
  const original = wav(options);
  const split = wav({ ...options, cuts: [7 * 8000 + 31, 15 * 8000 + 17] });
  const first = await analyzeReferenceWav(original);
  const second = await analyzeReferenceWav(split);
  assert.deepEqual(second, first);
  const crossing = first.candidates.find(candidate => candidate.startSeconds < 7 && candidate.endSeconds > 7) ??
    { startSeconds: 6.5, endSeconds: 12.5 };
  const plainPcm = await readReferenceWav(original, { chooseInterval: () => crossing });
  const splitPcm = await readReferenceWav(split, { chooseInterval: () => crossing });
  assert.deepEqual(splitPcm, plainPcm);
});

test("payload reads stay bounded and sequential while progress is monotone", async () => {
  const tracked = trackReads(wav({ seconds: 30, channels: 2, rate: 48000, sample: passage }));
  const progress = [];
  const result = await analyzeReferenceWav(tracked.file, { onProgress: update => progress.push(update) });
  assert.equal(tracked.maxPending, 1);
  assert.ok(tracked.reads.every(([start, end]) => end - start <= 256 * 1024));
  assert.ok(tracked.reads.filter(([start, end]) => end - start > 40).length > 1);
  assert.equal(progress[0].framesDone, 0);
  assert.equal(progress.at(-1).framesDone, result.analyzedFrames);
  for (let index = 1; index < progress.length; index++) {
    assert.ok(progress[index].framesDone > progress[index - 1].framesDone);
    assert.equal(progress[index].framesTotal, result.analyzedFrames);
    assert.equal(progress[index].secondsTotal, result.analyzedSeconds);
  }
});

test("abort before parsing or after one progress update stops further reads", async () => {
  const preaborted = new AbortController();
  preaborted.abort();
  await assert.rejects(analyzeReferenceWav({ size: 100, slice: assert.fail }, { signal: preaborted.signal }), { name: "AbortError" });
  const controller = new AbortController();
  const tracked = trackReads(wav({ seconds: 30, sample: passage }));
  await assert.rejects(analyzeReferenceWav(tracked.file, { signal: controller.signal,
    onProgress: ({ framesDone }) => { if (framesDone) controller.abort(); } }), { name: "AbortError" });
  assert.equal(tracked.reads.filter(([start, end]) => end - start > 40).length, 1);
});

test("immediately resolved reads still yield so a task can cancel a scan", async () => {
  const blob = wav({ seconds: 60, channels: 2, sample: passage });
  const encoded = Buffer.from(await blob.arrayBuffer());
  const controller = new AbortController();
  let payloadReads = 0;
  const file = { size: encoded.length, slice(start, end) {
    if (end - start > 40) payloadReads++;
    return { arrayBuffer: async () => Uint8Array.from(encoded.subarray(start, end)).buffer };
  } };
  const cancellation = setTimeout(() => controller.abort(), 0);
  try { await assert.rejects(analyzeReferenceWav(file, { signal: controller.signal }), { name: "AbortError" }); }
  finally { clearTimeout(cancellation); }
  assert.ok(payloadReads >= 1 && payloadReads <= 2);
});

test("candidate ranking yields and observes cancellation after the final PCM block", async () => {
  // Three payload blocks leave ranking, rather than the every-second-block
  // read yield, responsible for servicing this final-progress cancellation.
  const tracked = trackReads(wav({ seconds: 48, sample: passage }));
  const controller = new AbortController();
  let cancellation, reachedEnd = false;
  try {
    await assert.rejects(analyzeReferenceWav(tracked.file, { signal: controller.signal,
      onProgress: ({ framesDone, framesTotal }) => {
        if (framesDone === framesTotal) {
          reachedEnd = true;
          cancellation = setTimeout(() => controller.abort(), 0);
        }
      } }), { name: "AbortError" });
  } finally { clearTimeout(cancellation); }
  assert.equal(reachedEnd, true);
  assert.equal(tracked.reads.filter(([start, end]) => end - start > 40).length, 3);
});

test("non-finite float samples fail even in a channel hidden by the downmix", async () => {
  for (const value of [NaN, Infinity, -Infinity]) {
    await assert.rejects(analyzeReferenceWav(wav({ bits: 32, float: true, channels: 2,
      sample: (time, channel, frame) => frame === 12345 && channel === 1 ? value : passage(time) })), /non-finite/);
  }
});

test("large finite floats before a clean passage cannot corrupt its energy diagnostics", async () => {
  const result = await analyzeReferenceWav(wav({ seconds: 15, bits: 32, float: true,
    sample: time => time < 5 ? 1e30 : passage(time - 5) }));
  assert.ok(result.candidates.length > 0);
  for (const candidate of result.candidates) {
    assert.ok(candidate.startSeconds >= 5);
    assert.ok(Number.isFinite(candidate.rmsDbfs) && candidate.rmsDbfs < 0);
  }
});

function sparseFile({ frames, rate, channels = 1, bits = 16 }) {
  const stride = channels * bits / 8;
  const header = Buffer.alloc(44);
  header.write("RIFF");
  header.writeUInt32LE(36 + frames * stride, 4);
  header.write("WAVEfmt ", 8);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(channels, 22);
  header.writeUInt32LE(rate, 24);
  header.writeUInt32LE(rate * stride, 28);
  header.writeUInt16LE(stride, 32);
  header.writeUInt16LE(bits, 34);
  header.write("data", 36);
  header.writeUInt32LE(frames * stride, 40);
  let payloadBytes = 0;
  return {
    get payloadBytes() { return payloadBytes; },
    file: { size: 44 + frames * stride, slice(start, end) {
      assert.ok(end - start <= 256 * 1024);
      if (end <= 44) return new Blob([header.subarray(start, end)]);
      assert.ok(start >= 44);
      payloadBytes += end - start;
      return new Blob([Buffer.alloc(end - start, bits === 8 ? 128 : 0)]);
    } },
  };
}

test("long recordings scan only the first ten minutes and report the uninspected remainder", async () => {
  const sparse = sparseFile({ frames: 8000 * 3600, rate: 8000 });
  const result = await analyzeReferenceWav(sparse.file);
  assert.equal(result.info.frames, 8000 * 3600);
  assert.equal(result.analyzedSeconds, 600);
  assert.equal(result.analyzedFrames, 8000 * 600);
  assert.equal(result.limited, true);
  assert.equal(sparse.payloadBytes, result.analyzedFrames * 2);
  assert.deepEqual(result.candidates, []);
  assert.ok(result.warnings.some(warning => /Only the first 600\.0 seconds/.test(warning)));
});

test("frame and byte budgets cap work before any PCM payload is read", async () => {
  for (const [options, expected] of [
    [{ frames: 192000 * 1000, rate: 192000, bits: 8 }, 32_000_000],
    [{ frames: 192000 * 100, rate: 192000, bits: 32, channels: 8 }, 256 * 1024 * 1024 / 32],
  ]) {
    const sparse = sparseFile(options);
    const controller = new AbortController();
    await assert.rejects(analyzeReferenceWav(sparse.file, { signal: controller.signal,
      onProgress: update => {
        assert.equal(update.framesTotal, expected);
        assert.equal(update.secondsTotal, expected / options.rate);
        controller.abort();
      } }), { name: "AbortError" });
    assert.equal(sparse.payloadBytes, 0);
  }
});

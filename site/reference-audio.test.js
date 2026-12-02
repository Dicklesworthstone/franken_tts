import assert from "node:assert/strict";
import test from "node:test";
import { MAX_REFERENCE_FILE_BYTES, readReferenceWav } from "./reference-audio.js";

function chunk(name, bytes) {
  const header = Buffer.alloc(8);
  header.write(name);
  header.writeUInt32LE(bytes.length, 4);
  return Buffer.concat([header, bytes, Buffer.alloc(bytes.length % 2)]);
}

function wav({ bits = 16, encoding = 1, channels = 1, rate = 8000, seconds = 3, values,
  extensible = false, before = [], after = [], split = false } = {}) {
  const frames = rate * seconds;
  const data = Buffer.alloc(frames * channels * bits / 8);
  const samples = values ?? Array(channels).fill(0.25);
  for (let sample = 0; sample < frames * channels; sample++) {
    const value = samples[sample % samples.length];
    const offset = sample * bits / 8;
    if (encoding === 3) data.writeFloatLE(value, offset);
    else if (bits === 8) data.writeUInt8(Math.round(value * 128 + 128), offset);
    else data.writeIntLE(Math.round(value * (2 ** (bits - 1))), offset, bits / 8);
  }
  const format = Buffer.alloc(extensible ? 40 : 16);
  format.writeUInt16LE(extensible ? 0xfffe : encoding, 0);
  format.writeUInt16LE(channels, 2);
  format.writeUInt32LE(rate, 4);
  format.writeUInt32LE(rate * channels * bits / 8, 8);
  format.writeUInt16LE(channels * bits / 8, 12);
  format.writeUInt16LE(bits, 14);
  if (extensible) {
    format.writeUInt16LE(22, 16);
    format.writeUInt16LE(bits, 18);
    format.writeUInt32LE(encoding, 24);
    Buffer.from([0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]).copy(format, 28);
  }
  const parts = split
    ? [chunk("data", data.subarray(0, data.length / 2)), chunk("data", data.subarray(data.length / 2))]
    : [chunk("data", data)];
  const body = Buffer.concat([Buffer.from("WAVE"), ...before, chunk("fmt ", format), ...parts, ...after]);
  const header = Buffer.alloc(8);
  header.write("RIFF");
  header.writeUInt32LE(body.length, 4);
  return Buffer.concat([header, body]);
}

test("PCM widths and float WAV produce the known mono sample values", async () => {
  for (const bits of [8, 16, 24, 32]) {
    const result = await readReferenceWav(new Blob([wav({ bits, values: [-1, 0, 0.5] })]));
    assert.equal(result.sampleRate, 8000);
    assert.equal(result.pcm.length, 24000);
    assert.deepEqual([...result.pcm.slice(0, 6)], [-1, 0, 0.5, -1, 0, 0.5]);
  }
  for (const extensible of [false, true]) {
    const result = await readReferenceWav(new Blob([wav({ encoding: 3, bits: 32, extensible,
      values: [0.125, -0.875], channels: 2 })]));
    assert.equal(result.pcm[0], -0.375);
    assert.equal(result.pcm.at(-1), -0.375);
  }
});

test("extensible PCM, odd metadata and consecutive data chunks preserve every frame", async () => {
  const encoded = wav({ bits: 24, extensible: true, channels: 2, values: [-0.75, 0.25], split: true,
    before: [chunk("JUNK", Buffer.from([1, 2, 3]))], after: [chunk("LIST", Buffer.from([4]))] });
  const result = await readReferenceWav(new Blob([encoded]));
  assert.equal(result.pcm.length, 24000);
  assert.equal(result.pcm[0], -0.25);
  assert.equal(result.pcm[11999], -0.25);
  assert.equal(result.pcm[12000], -0.25);
  assert.equal(result.pcm.at(-1), -0.25);
});

test("declared duration and file size are refused before reading audio payload", async () => {
  const encoded = wav({ seconds: 61 });
  const requests = [];
  const blob = new Blob([encoded]);
  await assert.rejects(readReferenceWav({ size: blob.size, slice(start, end) {
    requests.push(end - start);
    return blob.slice(start, end);
  } }), /3–60 second/);
  assert.ok(requests.every(length => length <= 40));
  await assert.rejects(readReferenceWav({ size: MAX_REFERENCE_FILE_BYTES + 1, slice: assert.fail }), /4 GiB/);
  await assert.rejects(readReferenceWav(new Blob([wav({ seconds: 2 })])), /3–60 second/);
});

test("truncation, incompatible formats and non-finite PCM fail before enrollment", async () => {
  const original = wav();
  await assert.rejects(readReferenceWav(new Blob([original.subarray(0, -1)])), /truncated/);
  const compressed = Buffer.from(original);
  compressed.writeUInt16LE(2, 20);
  await assert.rejects(readReferenceWav(new Blob([compressed])), /uncompressed/);
  const wrongStride = Buffer.from(original);
  wrongStride.writeUInt16LE(4, 32);
  await assert.rejects(readReferenceWav(new Blob([wrongStride])), /sample layout/);
  const corruptGuid = wav({ extensible: true });
  corruptGuid[48] = 1;
  await assert.rejects(readReferenceWav(new Blob([corruptGuid])), /PCM/);
  const nonfinite = wav({ bits: 32, encoding: 3 });
  nonfinite.writeFloatLE(NaN, 44 + 8);
  await assert.rejects(readReferenceWav(new Blob([nonfinite])), /non-finite/);
  const chunkLength = Buffer.from(original);
  chunkLength.writeUInt32LE(0xffffffff, 40);
  await assert.rejects(readReferenceWav(new Blob([chunkLength])), /truncated chunk/);
});

test("audio reads are bounded and cancellation stops later blocks", async () => {
  const blob = new Blob([wav({ seconds: 60, channels: 2, rate: 48000 })]);
  const controller = new AbortController();
  const requests = [];
  await assert.rejects(readReferenceWav({ size: blob.size, slice(start, end) {
    requests.push(end - start);
    if (end - start > 40) controller.abort();
    return blob.slice(start, end);
  } }, { signal: controller.signal }), { name: "AbortError" });
  assert.ok(requests.every(length => length <= 256 * 1024));
  assert.equal(requests.filter(length => length > 40).length, 1);
});

test("a selected interval seeks across discontinuous data chunks without reading other samples", async () => {
  const rate = 8000;
  const framesPerChunk = 40 * rate;
  const first = Buffer.alloc(framesPerChunk * 2);
  const second = Buffer.alloc(framesPerChunk * 2);
  for (let i = 0; i < framesPerChunk; i++) {
    first.writeInt16LE((i % 1024) + 1, i * 2);
    second.writeInt16LE(-((i % 1024) + 1), i * 2);
  }
  const fmt = wav().subarray(12, 36);
  const gap = chunk("JUNK", Buffer.from([1, 2, 3, 4, 5]));
  const body = Buffer.concat([Buffer.from("WAVE"), fmt, chunk("data", first), gap, chunk("data", second)]);
  const header = Buffer.alloc(8);
  header.write("RIFF");
  header.writeUInt32LE(body.length, 4);
  const blob = new Blob([header, body]);
  const payloads = [];
  const start = framesPerChunk - rate - 11;
  const end = start + rate * 3;
  const result = await readReferenceWav({ size: blob.size, slice(begin, stop) {
    if (stop - begin > 40) payloads.push([begin, stop]);
    return blob.slice(begin, stop);
  } }, { chooseInterval: ({ frames, sampleRate }) => {
    assert.equal(sampleRate, rate);
    assert.equal(frames, 2 * framesPerChunk);
    assert.deepEqual(payloads, []);
    return { startSeconds: start / rate, endSeconds: end / rate };
  } });
  const dataBegin = 44;
  const nextData = dataBegin + first.length + gap.length + 8;
  assert.deepEqual(payloads, [
    [dataBegin + start * 2, dataBegin + first.length],
    [nextData, nextData + (end - framesPerChunk) * 2],
  ]);
  assert.equal(result.pcm.length, rate * 3);
  for (let i = 0; i < result.pcm.length; i++) {
    const position = start + i;
    const expected = position < framesPerChunk ? first.readInt16LE(position * 2)
      : second.readInt16LE((position - framesPerChunk) * 2);
    assert.equal(result.pcm[i], expected / 32768);
  }
});

test("a multi-gigabyte sparse recording reads only its selected tail", async () => {
  const rate = 48000;
  const frames = 1500000000;
  const bytes = frames * 2;
  const header = wav({ rate }).subarray(0, 44);
  header.writeUInt32LE(bytes + 36, 4);
  header.writeUInt32LE(bytes, 40);
  const start = frames - 3 * rate;
  let payloadBytes = 0;
  const file = { size: 44 + bytes, slice(begin, end) {
    if (end <= 44) return new Blob([header.subarray(begin, end)]);
    assert.ok(begin >= 44 + start * 2, "never reads the unselected source");
    assert.ok(end <= 44 + bytes);
    assert.ok(end - begin <= 256 * 1024);
    payloadBytes += end - begin;
    return new Blob([new Uint8Array(end - begin)]);
  } };
  const result = await readReferenceWav(file, { chooseInterval: info => ({
    startSeconds: start / rate, endSeconds: info.frames / rate,
  }) });
  assert.equal(result.pcm.length, 3 * rate);
  assert.equal(payloadBytes, 3 * rate * 2);
});

test("invalid excerpt choices and cancellation never start PCM reads", async () => {
  const blob = new Blob([wav({ seconds: 70 })]);
  const file = { size: blob.size, slice(begin, end) {
    assert.ok(end - begin <= 40, "only reads the WAV headers");
    return blob.slice(begin, end);
  } };
  for (const [startSeconds, endSeconds] of [[-1, 4], [2, 4], [4, 70], [68, 71], [NaN, 5], [1, Infinity]]) {
    await assert.rejects(readReferenceWav(file, { chooseInterval: () => ({ startSeconds, endSeconds }) }), /3–60 second/);
  }
  const controller = new AbortController();
  await assert.rejects(readReferenceWav(file, { signal: controller.signal, chooseInterval: () => {
    controller.abort();
    return { startSeconds: 1, endSeconds: 4 };
  } }), { name: "AbortError" });
});

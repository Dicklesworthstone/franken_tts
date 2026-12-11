import assert from "node:assert/strict";
import test from "node:test";
import { createReferenceAuditioner, MAX_AUDITION_SECONDS } from "./reference-audition.js";

const RATE = 24000;

function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

async function until(predicate) {
  for (let attempt = 0; attempt < 30; attempt++) {
    if (predicate()) return;
    await new Promise(setImmediate);
  }
  assert.fail("The expected operation did not start.");
}

function reference({ rate = RATE, seconds = 15 } = {}) {
  const frames = rate * seconds;
  const bytes = Buffer.alloc(44 + frames * 2);
  bytes.write("RIFF");
  bytes.writeUInt32LE(bytes.length - 8, 4);
  bytes.write("WAVEfmt ", 8);
  bytes.writeUInt32LE(16, 16);
  bytes.writeUInt16LE(1, 20);
  bytes.writeUInt16LE(1, 22);
  bytes.writeUInt32LE(rate, 24);
  bytes.writeUInt32LE(rate * 2, 28);
  bytes.writeUInt16LE(2, 32);
  bytes.writeUInt16LE(16, 34);
  bytes.write("data", 36);
  bytes.writeUInt32LE(frames * 2, 40);
  for (let frame = 0; frame < frames; frame++) {
    bytes.writeInt16LE(Math.floor(frame / rate) % 2 ? 12288 : 4096, 44 + frame * 2);
  }
  return { file: new File([bytes], "reference.wav"), info: { frames, sampleRate: rate } };
}

function fixture(options = {}) {
  const input = options.input ?? reference();
  const states = [], enrolled = [], synthesized = [];
  const controller = options.controller ?? new AbortController();
  const owner = createReferenceAuditioner({
    ...input,
    signal: controller.signal,
    isReady: options.isReady ?? (() => true),
    read: options.read,
    createOfflineContext: options.createOfflineContext,
    enroll: async (pcm, signal) => {
      enrolled.push({ pcm, signal });
      return options.enroll ? options.enroll(pcm, signal)
        : { vector: new Float32Array(1024).fill(pcm[0]).buffer };
    },
    synthesize: async (vector, signal) => {
      synthesized.push({ vector, signal });
      return options.synthesize ? options.synthesize(vector, signal)
        : { pcm: new Float32Array(RATE).fill(vector[0]), sampleRate: RATE };
    },
    onState: state => states.push(state),
  });
  return { owner, states, enrolled, synthesized, controller };
}

const interval = (start = 0) => ({ startSeconds: start, endSeconds: start + 3 });

test("auditions read the exact WAV interval through the production recorder without publishing a voice", async () => {
  const f = fixture();
  const result = await f.owner.audition(interval(1));
  assert.equal(f.enrolled.length, 1);
  assert.equal(f.enrolled[0].pcm.length, 3 * RATE);
  assert.equal(f.enrolled[0].pcm[0], 0.375);
  assert.equal(f.enrolled[0].pcm[RATE], 0.125);
  assert.equal(f.enrolled[0].pcm.at(-1), 0.375);
  assert.equal(f.synthesized[0].vector.length, 1024);
  assert.equal(f.synthesized[0].vector[0], 0.375);
  assert.equal(f.enrolled[0].signal, f.synthesized[0].signal);
  assert.deepEqual(Object.keys(result).sort(), ["pcm", "sampleRate"]);
  assert.equal(result.sampleRate, RATE);
  assert.equal(result.pcm.length, RATE);
  assert.equal(result.pcm[0], 0.375);
  assert.deepEqual(f.states, ["reading", "enrolling", "synthesizing", "idle"]);
  f.owner.dispose();
});

test("48 kHz reference conversion uses the recorder's single offline render before enrollment", async () => {
  const renders = [];
  const f = fixture({
    input: reference({ rate: 48000 }),
    createOfflineContext(channels, length, rate) {
      assert.deepEqual([channels, length, rate], [1, 3 * RATE, RATE]);
      let input;
      return {
        destination: {},
        createBuffer(inputChannels, inputLength, inputRate) {
          assert.deepEqual([inputChannels, inputLength, inputRate], [1, 3 * 48000, 48000]);
          input = new Float32Array(inputLength);
          return { getChannelData: () => input };
        },
        createBufferSource: () => ({ connect() {}, start() {} }),
        async startRendering() {
          renders.push(input);
          return { copyFromChannel(output, channel) {
            assert.equal(channel, 0);
            for (let i = 0; i < output.length; i++) output[i] = input[i * 2];
          } };
        },
      };
    },
  });
  await f.owner.audition(interval(1));
  assert.equal(renders.length, 1);
  assert.equal(f.enrolled[0].pcm.length, 3 * RATE);
  assert.equal(f.enrolled[0].pcm[0], 0.375);
  assert.equal(f.enrolled[0].pcm[RATE], 0.125);
  f.owner.dispose();
});

test("cache keys use exact source frames and returned audio cannot corrupt the saved audition", async () => {
  const output = new Float32Array(RATE).fill(0.5);
  let ready = true;
  const f = fixture({ isReady: () => ready, synthesize: () => ({ pcm: output, sampleRate: RATE }) });
  const first = await f.owner.audition(interval(1));
  first.pcm.fill(-1);
  output.fill(0);
  ready = false; // A cached comparison remains playable after a model is unloaded.
  const cached = await f.owner.audition(interval(1 + 0.4 / RATE));
  assert.equal(cached.pcm[0], 0.5);
  assert.equal(f.enrolled.length, 1);
  ready = true;
  await f.owner.audition(interval(1 + 1 / RATE));
  assert.equal(f.enrolled.length, 2);
  f.owner.dispose();
});

test("audition cache retains at most three recently used intervals", async () => {
  const f = fixture();
  for (const start of [0, 3, 6, 0, 9, 6]) await f.owner.audition(interval(start));
  assert.equal(f.enrolled.length, 4);
  await f.owner.audition(interval(3));
  assert.equal(f.enrolled.length, 5, "the least recently used interval was evicted");
  f.owner.dispose();
});

test("large auditions also obey the retained-byte ceiling", async () => {
  const f = fixture({ synthesize: () => ({
    pcm: new Float32Array((MAX_AUDITION_SECONDS - 0.01) * RATE), sampleRate: RATE,
  }) });
  for (const start of [0, 3, 6]) await f.owner.audition(interval(start));
  assert.equal(f.enrolled.length, 3);
  await f.owner.audition(interval(0));
  assert.equal(f.enrolled.length, 4, "three near-limit results cannot all remain cached");
  f.owner.dispose();
});

test("only one reference audition may acquire the engine at a time", async () => {
  const pending = deferred();
  let reads = 0;
  const f = fixture({ read: () => { reads++; return pending.promise; } });
  const first = f.owner.audition(interval());
  await assert.rejects(f.owner.audition(interval(3)), /current reference audition/);
  assert.equal(reads, 1);
  pending.resolve({ pcm: new Float32Array(3 * RATE), sampleRate: RATE });
  await first;
  f.owner.dispose();
});

test("cancellation rejects a stalled source read promptly and ignores its late result", async () => {
  const pending = deferred();
  let readSignal;
  const f = fixture({ read: (_, { signal }) => { readSignal = signal; return pending.promise; } });
  const result = f.owner.audition(interval());
  f.controller.abort();
  await assert.rejects(result, { name: "AbortError" });
  assert.equal(readSignal.aborted, true);
  assert.deepEqual(f.states, ["reading", "disposed"]);
  pending.resolve({ pcm: new Float32Array(3 * RATE), sampleRate: RATE });
  await new Promise(setImmediate);
  assert.equal(f.enrolled.length, 0);
  assert.deepEqual(f.states, ["reading", "disposed"]);
  await assert.rejects(f.owner.audition(interval()), { name: "AbortError" });
});

test("cancellation during offline conversion never reaches the encoder", async () => {
  const pending = deferred();
  let rendering = false;
  const f = fixture({
    input: reference({ rate: 48000 }),
    createOfflineContext: (_, length) => ({
      destination: {},
      createBuffer: (_, inputLength) => ({ getChannelData: () => new Float32Array(inputLength) }),
      createBufferSource: () => ({ connect() {}, start() {} }),
      startRendering: () => { rendering = true; return pending.promise; },
    }),
  });
  const result = f.owner.audition(interval());
  await until(() => rendering);
  f.controller.abort();
  await assert.rejects(result, { name: "AbortError" });
  pending.resolve({ copyFromChannel(output) { output.fill(0.25); } });
  await new Promise(setImmediate);
  assert.equal(f.enrolled.length, 0);
  assert.equal(f.states.at(-1), "disposed");
});

test("cancellation during encoding passes the abort to its owner and prevents synthesis", async () => {
  const pending = deferred();
  const f = fixture({ enroll: () => pending.promise });
  const result = f.owner.audition(interval());
  await until(() => f.enrolled.length === 1);
  f.controller.abort();
  await assert.rejects(result, { name: "AbortError" });
  assert.equal(f.enrolled[0].signal.aborted, true);
  pending.resolve({ vector: new Float32Array(1024) });
  await new Promise(setImmediate);
  assert.equal(f.synthesized.length, 0);
  assert.deepEqual(f.states, ["reading", "enrolling", "disposed"]);
});

test("dispose during synthesis rejects promptly, quarantines the reply, and is idempotent", async () => {
  const pending = deferred();
  const f = fixture({ synthesize: () => pending.promise });
  const result = f.owner.audition(interval());
  await until(() => f.synthesized.length === 1);
  f.owner.dispose();
  f.owner.dispose();
  await assert.rejects(result, { name: "AbortError" });
  assert.equal(f.synthesized[0].signal.aborted, true);
  pending.resolve({ pcm: new Float32Array(RATE), sampleRate: RATE });
  await new Promise(setImmediate);
  assert.deepEqual(f.states, ["reading", "enrolling", "synthesizing", "disposed"]);
  await assert.rejects(f.owner.audition(interval()), { name: "AbortError" });
});

test("already-aborted sessions, unavailable models, and invalid intervals never read the reference", async () => {
  const controller = new AbortController();
  controller.abort();
  const aborted = fixture({ controller, read: assert.fail });
  await assert.rejects(aborted.owner.audition(interval()), { name: "AbortError" });
  const unavailable = fixture({ isReady: () => false, read: assert.fail });
  await assert.rejects(unavailable.owner.audition(interval()), /Load the model/);
  unavailable.owner.dispose();
  const f = fixture({ read: assert.fail });
  for (const value of [null, {}, interval(-1), interval(14),
    { startSeconds: NaN, endSeconds: 4 }, { startSeconds: 1, endSeconds: 3 }]) {
    await assert.rejects(f.owner.audition(value), /3–60 second/);
  }
  assert.deepEqual(f.states, []);
  f.owner.dispose();
});

test("invalid speaker vectors are refused before synthesis and are not cached", async () => {
  const invalid = [new Float32Array(1023), new Int32Array(1024), new ArrayBuffer(4095),
    new Float32Array(1024).fill(NaN), new Float32Array(1024).fill(Infinity), null];
  let index = 0;
  const f = fixture({ enroll: () => ({ vector: invalid[index++] ?? null }) });
  for (const _ of invalid) await assert.rejects(f.owner.audition(interval()), /invalid audition voice/);
  assert.equal(f.enrolled.length, invalid.length);
  assert.equal(f.synthesized.length, 0);
  assert.equal(f.states.at(-1), "idle");
  f.owner.dispose();
});

test("invalid, non-finite, or overlong synthesized audio is refused without poisoning retries", async () => {
  const invalid = [
    { pcm: new Float32Array(10), sampleRate: 48000 },
    { pcm: new Float32Array(), sampleRate: RATE },
    { pcm: new ArrayBuffer(3), sampleRate: RATE },
    { pcm: new Uint8Array(12), sampleRate: RATE },
    { pcm: new Float32Array([NaN]), sampleRate: RATE },
    { pcm: new Float32Array([Infinity]), sampleRate: RATE },
    { pcm: new Float32Array(MAX_AUDITION_SECONDS * RATE), sampleRate: RATE },
    { pcm: new Float32Array(MAX_AUDITION_SECONDS * RATE + 1), sampleRate: RATE },
  ];
  let index = 0;
  const f = fixture({ synthesize: () => invalid[index++] ?? { pcm: new Float32Array(RATE).buffer, sampleRate: RATE } });
  for (const _ of invalid) await assert.rejects(f.owner.audition(interval()), /invalid audition|non-finite audition|reached.*limit/);
  const recovered = await f.owner.audition(interval());
  assert.equal(recovered.pcm.length, RATE);
  assert.equal(f.enrolled.length, invalid.length + 1);
  await f.owner.audition(interval());
  assert.equal(f.enrolled.length, invalid.length + 1);
  f.owner.dispose();
});

test("read and engine failures release ownership so the same interval can be retried", async () => {
  for (const stage of ["read", "enroll", "synthesize"]) {
    let fail = true;
    const f = fixture({ [stage]: () => {
      if (fail) throw new Error(`${stage} failed`);
      if (stage === "read") return { pcm: new Float32Array(3 * RATE), sampleRate: RATE };
      if (stage === "enroll") return new Float32Array(1024);
      return { pcm: new Float32Array(RATE), sampleRate: RATE };
    } });
    await assert.rejects(f.owner.audition(interval()), new RegExp(`${stage} failed`));
    fail = false;
    await f.owner.audition(interval());
    assert.equal(f.states.at(-1), "idle");
    f.owner.dispose();
  }
});

test("losing model readiness during source preparation refuses the pending enrollment", async () => {
  const pending = deferred();
  let ready = true;
  const f = fixture({ isReady: () => ready, read: () => pending.promise });
  const result = f.owner.audition(interval());
  ready = false;
  pending.resolve({ pcm: new Float32Array(3 * RATE), sampleRate: RATE });
  await assert.rejects(result, /no longer ready/);
  assert.equal(f.enrolled.length, 0);
  assert.equal(f.states.at(-1), "idle");
  f.owner.dispose();
});

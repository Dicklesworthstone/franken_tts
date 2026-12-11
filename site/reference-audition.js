import { readReferenceWav, referenceInterval } from "./reference-audio.js?v=@SITEV@";
import { createVoiceRecorder } from "./recording.js?v=@SITEV@";

export const MAX_AUDITION_SECONDS = 30;
const SAMPLE_RATE = 24000;
const MAX_CACHED_AUDITIONS = 3;
const MAX_CACHED_BYTES = 8 * 1024 * 1024;

function cancelled() {
  return new DOMException("Reference audition cancelled.", "AbortError");
}

function checkedVector(result) {
  const value = result?.vector ?? result;
  const vector = value instanceof ArrayBuffer && value.byteLength === 1024 * 4
    ? new Float32Array(value) : value;
  if (!(vector instanceof Float32Array) || vector.length !== 1024 || !vector.every(Number.isFinite)) {
    throw new Error("The speaker encoder returned an invalid audition voice.");
  }
  return new Float32Array(vector);
}

function checkedAudio(result) {
  const value = result?.pcm;
  const pcm = value instanceof ArrayBuffer && value.byteLength % 4 === 0
    ? new Float32Array(value) : value;
  if (result?.sampleRate !== SAMPLE_RATE || !(pcm instanceof Float32Array) || pcm.length === 0) {
    throw new Error("The engine returned invalid audition audio.");
  }
  // The engine's bounded generation can stop at the frame ceiling without an
  // EOS indication in its reply. Do not present that boundary as a complete
  // comparison of the fixed sentence, even if all returned samples are valid.
  if (pcm.length >= SAMPLE_RATE * MAX_AUDITION_SECONDS) {
    throw new Error(`The audition reached the ${MAX_AUDITION_SECONDS}-second limit. Try another excerpt.`);
  }
  if (!pcm.every(Number.isFinite)) throw new Error("The engine returned non-finite audition audio.");
  // A callback may reuse its backing buffer. Keep only a tightly sized copy,
  // independent of the engine result and of audio handed back to the chooser.
  return { pcm: new Float32Array(pcm), sampleRate: SAMPLE_RATE };
}

function copyAudio(result) {
  return { pcm: new Float32Array(result.pcm), sampleRate: result.sampleRate };
}

// A chooser owns this controller for one File snapshot. It never publishes a
// voice: an ephemeral recorder reuses normal enrollment resampling, then only
// the generated comparison audio is retained. The caller supplies the same
// synthesis text/settings for each vector and owns worker cancellation. Abort
// is passed to both engine hooks; disposing here quarantines late replies but
// cannot interrupt a synchronous encoder inside someone else's worker.
export function createReferenceAuditioner({
  file,
  info,
  signal,
  isReady,
  enroll,
  synthesize,
  onState = () => {},
  read = readReferenceWav,
  createRecorder = createVoiceRecorder,
  createOfflineContext,
}) {
  let disposed = false;
  let active = null;
  let cachedBytes = 0;
  const cache = new Map();

  function dispose(reason = cancelled()) {
    if (disposed) return;
    disposed = true;
    signal?.removeEventListener("abort", abort);
    cache.clear();
    cachedBytes = 0;
    const operation = active;
    operation?.controller.abort(reason);
    // Do not wait for a file read, resampler, or engine hook to acknowledge
    // cancellation before the chooser can close and release its controls.
    if (operation?.recorder) void Promise.resolve(operation.recorder.dispose()).catch(() => {});
    onState("disposed");
  }

  const abort = () => dispose(signal.reason ?? cancelled());
  if (signal?.aborted) disposed = true;
  else signal?.addEventListener("abort", abort, { once: true });

  async function audition(interval) {
    if (disposed) throw signal?.reason ?? cancelled();
    if (active) throw new Error("Wait for the current reference audition to finish.");
    const range = referenceInterval(interval?.startSeconds, interval?.endSeconds, info);
    const key = `${range.start}:${range.end}`;
    const saved = cache.get(key);
    if (saved) {
      cache.delete(key);
      cache.set(key, saved);
      return copyAudio(saved);
    }
    if (!isReady()) throw new Error("Load the model and wait for it to be idle before auditioning a reference.");

    const operation = { controller: new AbortController(), recorder: null };
    active = operation;
    const operationSignal = operation.controller.signal;
    const current = () => active === operation && !disposed && !operationSignal.aborted;
    const check = () => {
      operationSignal.throwIfAborted();
      if (!current()) throw cancelled();
    };
    let rejectAbort;
    const stopped = new Promise((_, reject) => { rejectAbort = () => reject(operationSignal.reason ?? cancelled()); });
    operationSignal.addEventListener("abort", rejectAbort, { once: true });
    const work = (async () => {
      let result;
      let failure;
      operation.recorder = createRecorder({
        isReady: () => current() && isReady(),
        createOfflineContext,
        readRecording: () => read(file, {
          signal: operationSignal,
          chooseInterval: () => ({
            startSeconds: range.start / info.sampleRate,
            endSeconds: range.end / info.sampleRate,
          }),
        }),
        enroll: async (pcm) => {
          check();
          onState("enrolling");
          const enrolled = await enroll(pcm, operationSignal);
          check();
          const vector = checkedVector(enrolled);
          onState("synthesizing");
          const speech = await synthesize(vector, operationSignal);
          check();
          return checkedAudio(speech);
        },
        onState: (state) => {
          if (current() && state === "reading") onState("reading");
        },
        onComplete: (value) => { if (current()) result = value; },
        onError: (error) => { if (current()) failure = error; },
      });
      check();
      const completed = await operation.recorder.importFile(file);
      check();
      if (!completed || !result) throw failure ?? new Error("The reference audition did not complete.");
      return result;
    })();
    try {
      const result = await Promise.race([work, stopped]);
      check();
      while (cache.size >= MAX_CACHED_AUDITIONS || cachedBytes + result.pcm.byteLength > MAX_CACHED_BYTES) {
        const oldest = cache.keys().next().value;
        cachedBytes -= cache.get(oldest).pcm.byteLength;
        cache.delete(oldest);
      }
      cache.set(key, result);
      cachedBytes += result.pcm.byteLength;
      return copyAudio(result);
    } finally {
      operationSignal.removeEventListener("abort", rejectAbort);
      if (operation.recorder) void Promise.resolve(operation.recorder.dispose()).catch(() => {});
      if (active === operation) {
        active = null;
        if (!disposed) onState("idle");
      }
    }
  }

  return { audition, dispose };
}

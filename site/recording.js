// Own the microphone from permission acquisition through bounded recording and enrollment.
// The browser/engine hooks are injected so the real lifecycle can be tested without a model.
export const RECORDING_SAMPLE_RATE = 24000;
const MIN_SECONDS = 3;
const MAX_SECONDS = 60;
export const MIN_RECORDING_SAMPLES = RECORDING_SAMPLE_RATE * MIN_SECONDS;
export const MAX_RECORDING_SAMPLES = RECORDING_SAMPLE_RATE * MAX_SECONDS;

export function createVoiceRecorder({
  isReady,
  getUserMedia,
  createAudioContext,
  createOfflineContext = (...args) => new OfflineAudioContext(...args),
  readRecording,
  enroll,
  onState = () => {},
  onProgress = () => {},
  onComplete = () => {},
  onError = () => {},
  setTimer = setTimeout,
  clearTimer = clearTimeout,
}) {
  let state = "idle";
  let session = null;
  let disposed = false;

  const current = (value) => !disposed && session === value;
  const changeState = (value) => {
    state = value;
    onState(value);
  };

  // Take each resource out of the session BEFORE awaiting close. Disposal can race
  // permission or close; a late microphone is still released by a second call here.
  async function releaseMedia(value) {
    if (value.timer !== null) {
      clearTimer(value.timer);
      value.timer = null;
    }
    const { node, source, stream, context } = value;
    value.node = value.source = value.stream = value.context = null;
    if (node) {
      node.onaudioprocess = null;
      try { node.disconnect(); } catch { /* already disconnected */ }
    }
    try { source?.disconnect(); } catch { /* already disconnected */ }
    for (const track of stream?.getTracks() ?? []) {
      try { track.stop(); } catch { /* release the remaining tracks too */ }
    }
    try { await context?.close(); } catch { /* tracks are already stopped */ }
  }

  // Keep the live graph at the device rate. Some browsers cannot connect a
  // microphone to a 24 kHz context when the hardware runs at 44.1 or 48 kHz.
  // Render the whole bounded reference in one pass to preserve filter state
  // across capture blocks, then give the worker a transferable mono buffer.
  async function enrollmentPcm(value) {
    const needsResampling = value.sampleRate !== RECORDING_SAMPLE_RATE;
    const outputLength = Math.round(value.samples * RECORDING_SAMPLE_RATE / value.sampleRate);
    const pcm = new Float32Array(outputLength);
    const offline = needsResampling ? createOfflineContext(1, outputLength, RECORDING_SAMPLE_RATE) : null;
    const input = offline?.createBuffer(1, value.samples, value.sampleRate);
    const destination = input ? input.getChannelData(0) : pcm;
    let offset = 0;
    for (const chunk of value.chunks) {
      destination.set(chunk, offset);
      offset += chunk.length;
    }
    value.chunks = [];
    if (offline) {
      const source = offline.createBufferSource();
      source.buffer = input;
      source.connect(offline.destination);
      source.start();
      const rendered = await offline.startRendering();
      rendered.copyFromChannel(pcm, 0);
    }
    return pcm;
  }

  async function finish(value) {
    changeState("enrolling");
    try {
      await releaseMedia(value);
      if (!current(value)) return false;
      if (value.samples < value.sampleRate * MIN_SECONDS) {
        throw new Error("recording too short; read at least a few seconds of the script");
      }
      const pcm = await enrollmentPcm(value);
      if (!current(value)) return false;
      if (!isReady()) {
        throw new Error("The model is no longer ready; load it again before recording a voice.");
      }
      const result = await enroll(pcm, { signal: value.abort.signal });
      if (!current(value)) return false;
      onComplete(result, value.name);
      return true;
    } catch (error) {
      if (current(value)) onError(error);
      return false;
    } finally {
      value.chunks = [];
      if (current(value)) {
        session = null;
        changeState("idle");
      }
    }
  }

  function stop() {
    const value = session;
    if (!value) return Promise.resolve();
    if (state === "recording") {
      // finish changes state before its first await, so a second stop is inert.
      value.finishing = finish(value);
    }
    return value.finishing ?? Promise.resolve();
  }

  async function start() {
    if (disposed || state !== "idle") return false;
    if (!isReady()) {
      onError(new Error("Load the model and wait for it to be idle before recording a voice."));
      return false;
    }
    const value = {
      stream: null, context: null, source: null, node: null,
      timer: null, finishing: null, chunks: [], samples: 0,
      abort: new AbortController(),
    };
    session = value;
    changeState("acquiring");
    try {
      value.stream = await getUserMedia({ audio: true });
      if (!current(value)) {
        await releaseMedia(value);
        return false;
      }
      const context = createAudioContext();
      value.context = context;
      value.sampleRate = context.sampleRate;
      if (!Number.isInteger(value.sampleRate) || value.sampleRate < 8000 || value.sampleRate > 192000) {
        throw new Error(`Unsupported microphone sample rate: ${value.sampleRate} Hz.`);
      }
      const sampleLimit = value.sampleRate * MAX_SECONDS;
      const source = context.createMediaStreamSource(value.stream);
      value.source = source;
      const node = context.createScriptProcessor(4096, 1, 1);
      value.node = node;
      if (context.state === "suspended") await context.resume();
      if (!current(value)) {
        await releaseMedia(value);
        return false;
      }
      node.onaudioprocess = (event) => {
        if (!current(value) || state !== "recording") return;
        const input = event.inputBuffer.getChannelData(0);
        const count = Math.min(input.length, sampleLimit - value.samples);
        if (count > 0) {
          value.chunks.push(new Float32Array(input.subarray(0, count)));
          value.samples += count;
          onProgress(value.samples / value.sampleRate);
        }
        // Timers may be throttled in a background tab. The sample bound is the
        // authoritative memory/duration limit, including the final partial block.
        if (value.samples >= sampleLimit) void stop();
      };
      source.connect(node);
      node.connect(context.destination);
      changeState("recording");
      value.timer = setTimer(() => {
        if (current(value) && state === "recording") void stop();
      }, MAX_SECONDS * 1000);
      return true;
    } catch (error) {
      await releaseMedia(value);
      value.chunks = [];
      if (current(value)) {
        session = null;
        changeState("idle");
        onError(error);
      }
      return false;
    }
  }

  async function importFile(file) {
    if (disposed || state !== "idle") return false;
    if (!isReady()) {
      onError(new Error("Load the model and wait for it to be idle before cloning a recording."));
      return false;
    }
    const value = {
      stream: null, context: null, source: null, node: null,
      timer: null, finishing: null, chunks: [], samples: 0,
      abort: new AbortController(), name: file.name?.replace(/\.wav$/i, ""),
    };
    session = value;
    changeState("reading");
    try {
      const { pcm, sampleRate } = await readRecording(file, { signal: value.abort.signal });
      if (!current(value)) return false;
      value.sampleRate = sampleRate;
      value.samples = pcm.length;
      value.chunks = [pcm];
      value.finishing = finish(value);
      return await value.finishing;
    } catch (error) {
      if (current(value) && error?.name !== "AbortError") onError(error);
      return false;
    } finally {
      value.chunks = [];
      if (current(value)) {
        session = null;
        changeState("idle");
      }
    }
  }

  async function dispose() {
    if (disposed) return;
    disposed = true;
    const value = session;
    session = null;
    changeState("disposed");
    if (value) {
      value.abort?.abort();
      value.chunks = [];
      await releaseMedia(value);
    }
  }

  return { start, stop, importFile, dispose, get state() { return state; } };
}

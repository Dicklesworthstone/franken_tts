// Own the microphone from permission acquisition through bounded recording and enrollment.
// The browser/engine hooks are injected so the real lifecycle can be tested without a model.
export const RECORDING_SAMPLE_RATE = 24000;
export const MIN_RECORDING_SAMPLES = RECORDING_SAMPLE_RATE * 3;
export const MAX_RECORDING_SAMPLES = RECORDING_SAMPLE_RATE * 60;

export function createVoiceRecorder({
  isReady,
  getUserMedia,
  createAudioContext,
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

  async function finish(value) {
    changeState("enrolling");
    try {
      await releaseMedia(value);
      if (!current(value)) return;
      if (value.samples < MIN_RECORDING_SAMPLES) {
        throw new Error("recording too short; read at least a few seconds of the script");
      }
      if (!isReady()) {
        throw new Error("The model is no longer ready; load it again before recording a voice.");
      }
      const pcm = new Float32Array(value.samples);
      let offset = 0;
      for (const chunk of value.chunks) {
        pcm.set(chunk, offset);
        offset += chunk.length;
      }
      value.chunks = [];
      const result = await enroll(pcm);
      if (current(value)) onComplete(result);
    } catch (error) {
      if (current(value)) onError(error);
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
    };
    session = value;
    changeState("acquiring");
    try {
      value.stream = await getUserMedia({ audio: true });
      if (!current(value)) {
        await releaseMedia(value);
        return false;
      }
      const context = createAudioContext({ sampleRate: RECORDING_SAMPLE_RATE });
      value.context = context;
      if (context.sampleRate !== RECORDING_SAMPLE_RATE) {
        throw new Error("The microphone could not provide 24 kHz audio; try another browser.");
      }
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
        const count = Math.min(input.length, MAX_RECORDING_SAMPLES - value.samples);
        if (count > 0) {
          value.chunks.push(new Float32Array(input.subarray(0, count)));
          value.samples += count;
          onProgress(value.samples / RECORDING_SAMPLE_RATE);
        }
        // Timers may be throttled in a background tab. The sample bound is the
        // authoritative memory/duration limit, including the final partial block.
        if (value.samples >= MAX_RECORDING_SAMPLES) void stop();
      };
      source.connect(node);
      node.connect(context.destination);
      changeState("recording");
      value.timer = setTimer(() => {
        if (current(value) && state === "recording") void stop();
      }, 60_000);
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

  async function dispose() {
    if (disposed) return;
    disposed = true;
    const value = session;
    session = null;
    changeState("disposed");
    if (value) {
      value.chunks = [];
      await releaseMedia(value);
    }
  }

  return { start, stop, dispose, get state() { return state; } };
}

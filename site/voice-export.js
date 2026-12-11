import { MAX_VOICE_FILE_BYTES } from "./voices.js?v=@SITEV@";

// The caller passes its own snapshot, which is transferred to a short-lived
// serial worker. The loaded synthesis worker and its parked team are untouched.
export async function exportVoiceProfile(voicePack, profile, {
  createWorker = (url, options) => new Worker(url, options),
  schedule = setTimeout,
  unschedule = clearTimeout,
  timeoutMs = 120_000,
} = {}) {
  if (!(voicePack instanceof Uint8Array) || !voicePack.byteLength || voicePack.byteLength > MAX_VOICE_FILE_BYTES) {
    throw new Error("Choose a .ftvoice pack no larger than 64 MiB.");
  }
  if (profile !== "private" && profile !== "minimal") {
    throw new Error("Voice export profile must be private or minimal.");
  }
  const bytes = voicePack.byteOffset || voicePack.byteLength !== voicePack.buffer.byteLength ||
    !(voicePack.buffer instanceof ArrayBuffer) ? voicePack.slice() : voicePack;
  const url = new URL("./voice-export-worker.js", import.meta.url);
  url.search = new URL(import.meta.url).search;
  return new Promise((resolve, reject) => {
    let worker = null, timer = null, finished = false;
    const finish = (error, result) => {
      if (finished) return;
      finished = true;
      if (timer !== null) unschedule(timer);
      if (worker) {
        worker.onmessage = worker.onerror = worker.onmessageerror = null;
        worker.terminate();
      }
      if (error) reject(error);
      else resolve(result);
    };
    try {
      worker = createWorker(url, { type: "module" });
      worker.onmessage = ({ data }) => {
        if (data?.type !== "exportVoice" || data.requestId !== 1) return;
        if (data.ok !== true) {
          finish(new Error(data.error || "Could not export the voice profile."));
          return;
        }
        if (data.profile !== profile || !(data.voicePack instanceof ArrayBuffer) ||
            !data.voicePack.byteLength || data.voicePack.byteLength > MAX_VOICE_FILE_BYTES) {
          finish(new Error("The converter returned an invalid voice export."));
          return;
        }
        finish(null, { voicePack: data.voicePack, profile });
      };
      worker.onerror = (event) => {
        event.preventDefault?.();
        finish(new Error(event.message || "Voice export worker failed."));
      };
      worker.onmessageerror = () => finish(new Error("Could not read the voice export worker response."));
      timer = schedule(() => finish(new Error("Voice export timed out. Your original voice is unchanged.")), timeoutMs);
      worker.postMessage({ type: "exportVoice", requestId: 1, voicePack: bytes, profile }, [bytes.buffer]);
    } catch (error) {
      finish(error);
    }
  });
}

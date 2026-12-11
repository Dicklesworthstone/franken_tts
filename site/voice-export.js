import { MAX_VOICE_FILE_BYTES } from "./voices.js?v=@SITEV@";

// The caller passes its own snapshot, which is transferred to a short-lived
// serial worker. The loaded synthesis worker and its parked team are untouched.
export async function exportVoiceProfile(voicePack, profile, options = {}) {
  options.signal?.throwIfAborted();
  if (!(voicePack instanceof Uint8Array) || !voicePack.byteLength || voicePack.byteLength > MAX_VOICE_FILE_BYTES) {
    throw new Error("Choose a .ftvoice pack no larger than 64 MiB.");
  }
  if (profile !== "private" && profile !== "minimal") {
    throw new Error("Voice export profile must be private or minimal.");
  }
  const bytes = voicePack.byteOffset || voicePack.byteLength !== voicePack.buffer.byteLength ||
    !(voicePack.buffer instanceof ArrayBuffer) ? voicePack.slice() : voicePack;
  return requestVoiceArtifact({ type: "exportVoice", voicePack: bytes, profile }, [bytes.buffer], options);
}

// Only a fresh enrollment calls this. Imported .spk files have no source identity
// or consent record to recover, so importing them never manufactures a recipe.
export async function createQuickVoicePack(vector, sourcePcmSha256, sourceFrames, consentAttested, options = {}) {
  options.signal?.throwIfAborted();
  if (!(vector instanceof Float32Array) || vector.length !== 1024 || !vector.every(Number.isFinite)) {
    throw new Error("A new voice needs exactly 1,024 finite speaker values.");
  }
  if (typeof sourcePcmSha256 !== "string" || !/^[0-9a-f]{64}$/.test(sourcePcmSha256) ||
      !Number.isSafeInteger(sourceFrames) || sourceFrames < 3 * 24000 || sourceFrames > 60 * 24000) {
    throw new Error("The enrollment returned an invalid recording identity.");
  }
  if (typeof consentAttested !== "boolean") throw new Error("Voice cloning requires an explicit consent record.");
  // Keep the successful encoder result usable after the artifact worker takes
  // ownership. This is only a 4 KiB copy; no reference audio enters that worker.
  const snapshot = vector.slice();
  return requestVoiceArtifact({ type: "createQuickVoice", vector: snapshot, sourcePcmSha256,
    sourceFrames, consentAttested, profile: "private" }, [snapshot.buffer], options);
}

function requestVoiceArtifact(message, transfer, {
  createWorker = (url, options) => new Worker(url, options),
  schedule = setTimeout,
  unschedule = clearTimeout,
  timeoutMs = 120_000,
  signal,
} = {}) {
  signal?.throwIfAborted();
  const { type, profile } = message;
  const url = new URL("./voice-export-worker.js", import.meta.url);
  url.search = new URL(import.meta.url).search;
  return new Promise((resolve, reject) => {
    let worker = null, timer = null, finished = false;
    const finish = (error, result) => {
      if (finished) return;
      finished = true;
      signal?.removeEventListener("abort", abort);
      if (timer !== null) unschedule(timer);
      if (worker) {
        worker.onmessage = worker.onerror = worker.onmessageerror = null;
        worker.terminate();
      }
      if (error) reject(error);
      else resolve(result);
    };
    const abort = () => finish(signal.reason ?? new DOMException("Voice cloning cancelled.", "AbortError"));
    try {
      worker = createWorker(url, { type: "module" });
      worker.onmessage = ({ data }) => {
        if (data?.type !== type || data.requestId !== 1) return;
        if (signal?.aborted) { abort(); return; }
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
      signal?.addEventListener("abort", abort, { once: true });
      if (signal?.aborted) { abort(); return; }
      timer = schedule(() => finish(new Error("Voice export timed out. Your original voice is unchanged.")), timeoutMs);
      worker.postMessage({ ...message, requestId: 1 }, transfer);
    } catch (error) {
      finish(error);
    }
  });
}

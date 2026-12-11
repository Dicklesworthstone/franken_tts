// Artifact conversion has its own small serial Wasm module and heap. A warm
// synthesis engine may have parked workers; its memory stays untouched.
// The page owns this worker's watchdog and terminates it after every outcome.
const MAX_VOICE_FILE_BYTES = 64 * 1024 * 1024;

export function installVoiceExportWorker(scope, {
  workerUrl = import.meta.url,
  loadBindings = (url) => import(url.href),
} = {}) {
  const source = new URL(workerUrl);
  const bindingsUrl = new URL("./pkg-voice/ftts_voice_wasm.js", source);
  const wasmUrl = new URL("./pkg-voice/ftts_voice_wasm_bg.wasm", source);
  const version = source.searchParams.get("v");
  if (version !== null) {
    bindingsUrl.searchParams.set("v", version);
    wasmUrl.searchParams.set("v", version);
  }
  let busy = false;

  // Install synchronously, before importing or initializing anything. A message
  // posted immediately after Worker construction must always find its listener.
  scope.onmessage = async ({ data }) => {
    const reply = { type: "exportVoice", requestId: data?.requestId };
    if (busy) {
      scope.postMessage({ ...reply, ok: false, error: "A voice export is already in progress." });
      return;
    }
    try {
      if (data?.type !== "exportVoice" || !Number.isSafeInteger(data.requestId) || data.requestId < 1) {
        throw new Error("Invalid voice export request.");
      }
      if (!(data.voicePack instanceof Uint8Array) || !data.voicePack.byteLength || data.voicePack.byteLength > MAX_VOICE_FILE_BYTES) {
        throw new Error("Choose a .ftvoice pack no larger than 64 MiB.");
      }
      if (data.profile !== "private" && data.profile !== "minimal") {
        throw new Error("Voice export profile must be private or minimal.");
      }
      busy = true;
      const bindings = await loadBindings(bindingsUrl);
      if (typeof bindings?.default !== "function" || typeof bindings.export_voice_profile !== "function") {
        throw new Error("The voice converter is unavailable. Reload the page to update it. Self-hosted copies need a rebuilt voice Wasm package.");
      }
      await bindings.default({ module_or_path: wasmUrl });
      const bytes = bindings.export_voice_profile(data.voicePack, data.profile);
      if (!(bytes instanceof Uint8Array) || !bytes.byteLength || bytes.byteLength > MAX_VOICE_FILE_BYTES) {
        throw new Error("The converter returned an invalid voice export.");
      }
      // Copy only the returned view into an owned, unshared transfer buffer.
      // Neither a native heap view nor unrelated bytes from its backing buffer
      // may be detached or included in the downloaded artifact.
      const voicePack = new Uint8Array(bytes).buffer;
      scope.postMessage({ ...reply, ok: true, voicePack, profile: data.profile }, [voicePack]);
    } catch (error) {
      scope.postMessage({ ...reply, ok: false, error: String(error) });
    } finally {
      busy = false;
    }
  };
  return scope.onmessage;
}

if (typeof WorkerGlobalScope !== "undefined" && globalThis instanceof WorkerGlobalScope) {
  installVoiceExportWorker(globalThis);
}

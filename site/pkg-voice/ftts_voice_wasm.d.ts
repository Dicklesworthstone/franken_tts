/* tslint:disable */
/* eslint-disable */

/**
 * Create a private `.ftvoice` from a freshly enrolled QUICK speaker embedding.
 *
 * Before enrollment cleanup, the host must hash the finite mono 24 kHz input as
 * consecutive little-endian `f32` values and retain its sample count. The source
 * digest identifies that exact PCM representation, not a WAV container. The
 * constructor records the representation alongside the browser engine version.
 * No recording, transcript, codec tokens or invented preprocessing are embedded.
 *
 * `consent_attested` is the answer captured by the host's interactive enrollment
 * interface; it is never silently promoted to `true`. This API is for fresh
 * enrollment and must not replace an imported pack's original provenance.
 *
 * The count is a JavaScript number so fractional and non-finite inputs can be
 * rejected before any integer conversion.
 *
 * # Errors
 *
 * Throws for an embedding that is not exactly 1,024 finite values, malformed
 * source hashes, or a non-integer source count outside 385..=1,440,000 samples.
 */
export function create_quick_voice(embedding: Float32Array | number[], source_pcm_sha256: string, source_frames: number, consent_attested: boolean): Uint8Array;

/**
 * Export a retained `.ftvoice` as `private` or `minimal`, without loading a model.
 *
 * Private removes every embedded recording while preserving available reference
 * transcript and codec features. Minimal also removes those features, retaining
 * speaker embeddings and the original consent and provenance. Multi-reference
 * members are converted with the same policy. The original input is never changed.
 *
 * The complete retained artifact is required: synthesis conditioning alone cannot
 * reconstruct consent or source recipes.
 *
 * # Errors
 *
 * Throws for unknown profiles, oversized files, unsupported formats or corrupt
 * sections. A raw `.spk` has no provenance to preserve and cannot be converted.
 */
export function export_voice_profile(bytes: Uint8Array | number[], profile: string): Uint8Array;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly create_quick_voice: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number, number];
    readonly export_voice_profile: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;

/* tslint:disable */
/* eslint-disable */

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
